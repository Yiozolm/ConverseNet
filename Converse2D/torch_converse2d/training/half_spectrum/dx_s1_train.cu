// Clean, theory-driven cuFFTDx 1-pass SMEM forward & recomputing VJP backward
// for s=1 shared-prior Converse2D training (including fused circular padding).
// Standard C++ CUDA + official cuFFTDx Block API only: no inline PTX, no
// spinlocks, no undocumented macros, no sub-byte packing, no ATen headers.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "dx_s1_train.h"
#include <atomic>
#include <cstdint>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "pad_ops.cuh"
#include "../../inference/dx_s1_kernels.cuh"

#ifndef CONVERSE2D_DX_ARCH
#ifdef CONVERSE2D_FIXED_FILTER_SM
#define CONVERSE2D_DX_ARCH CONVERSE2D_FIXED_FILTER_SM
#else
#define CONVERSE2D_DX_ARCH 800
#endif
#endif
#ifndef CONVERSE2D_SM_CC
#define CONVERSE2D_SM_CC CONVERSE2D_DX_ARCH
#endif

namespace converse2d::half_training {
namespace {

namespace dx = converse2d::dx;
using converse2d::taps_detail::eval_taps;
constexpr unsigned ARCH = CONVERSE2D_DX_ARCH;

template <class FusedBase, unsigned PS>
struct ZSplitTrain : FusedBase {
    static constexpr unsigned PS_ = PS;
    static constexpr unsigned HH = cufftdx::size_of<typename FusedBase::ColF>::value;
    static constexpr unsigned WW = cufftdx::size_of<typename FusedBase::RowF>::value;
    static_assert(PS >= FusedBase::WH && 2 * PS >= WW, "Z rows must fit two pitches");
    static_assert(FusedBase::TX % 2 == 0, "row parity must be threadIdx.x parity");

    static constexpr unsigned red_bytes =
        dx::round16(FusedBase::WH * FusedBase::TX * 7u * 8u + FusedBase::threads * 8u);
    static constexpr unsigned buf_bytes =
        dx::round16(dx::umax(dx::umax(dx::umax(HH * PS * 8u, HH * WW * 4u),
                                      FusedBase::work_bytes),
                             red_bytes));
    static constexpr unsigned tap_bytes = dx::round16(FusedBase::WH * 7u * 8u);
    static constexpr unsigned twid_bytes = dx::round16(HH * 8u);
    static constexpr unsigned fwd_smem = buf_bytes + tap_bytes + twid_bytes;
    static constexpr unsigned bwd_dual_smem = 2u * buf_bytes + tap_bytes + twid_bytes;
    static constexpr unsigned bwd_single_smem = fwd_smem;

    __host__ __device__ static constexpr unsigned sub_part_warps(unsigned blocks, unsigned warps) {
        return (blocks * warps + 3u) / 4u;
    }
    __host__ __device__ static constexpr unsigned fwd_min_blocks(unsigned sm_cc) {
        constexpr unsigned warps = (FusedBase::threads + 31u) / 32u;
        const unsigned fit_smem = dx::arch_optin_smem(sm_cc) / fwd_smem;
        const unsigned fit_thr = dx::arch_max_threads_per_sm(sm_cc) / (warps * 32u);
        const unsigned est_regs = 48u + 2u * FusedBase::storage;
        const unsigned regs_per_warp = ((est_regs + 7u) / 8u) * 256u;
        if (fit_smem >= 3u && fit_thr >= 3u &&
            sub_part_warps(3u, warps) * regs_per_warp <= 16384u)
            return 3u;
        if (fit_smem >= 2u && fit_thr >= 2u &&
            sub_part_warps(2u, warps) * regs_per_warp <= 16384u)
            return 2u;
        return 1u;
    }
    __host__ __device__ static constexpr unsigned bwd_min_blocks(unsigned sm_cc, bool dual) {
        constexpr unsigned warps = (FusedBase::threads + 31u) / 32u;
        const unsigned smem = dual ? bwd_dual_smem : bwd_single_smem;
        const unsigned fit_smem = dx::arch_optin_smem(sm_cc) / smem;
        const unsigned fit_thr = dx::arch_max_threads_per_sm(sm_cc) / (warps * 32u);
        const unsigned est_regs = 84u + 2u * FusedBase::storage;
        const unsigned regs_per_warp = ((est_regs + 7u) / 8u) * 256u;
        return (fit_smem >= 2u && fit_thr >= 2u &&
                sub_part_warps(2u, warps) * regs_per_warp <= 16384u)
                   ? 2u
                   : 1u;
    }
};

template <class P, bool BATCH_KERNELS, int KH>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::fwd_min_blocks(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(P::threads, P::fwd_min_blocks(CONVERSE2D_SM_CC))
#endif
    zsplit_s1_train_fwd_kernel(const float *__restrict__ x,
                               const float2 *__restrict__ tab,
                               const float2 *__restrict__ twid,
                               const float *__restrict__ lamv,
                               float *__restrict__ out,
                               unsigned batches, unsigned channels,
                               unsigned H0, unsigned W0, unsigned pad,
                               int pad_mode, float inv_hw) {
    using RowF = typename P::RowF;
    using RowI = typename P::RowI;
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned H = cufftdx::size_of<ColF>::value;
    constexpr unsigned W = cufftdx::size_of<RowF>::value;
    constexpr unsigned WH = P::WH, TX = P::TX, PS = P::PS_;

    extern __shared__ __align__(16) unsigned char smem[];
    C *spectrum = reinterpret_cast<C *>(smem);
    float *real = reinterpret_cast<float *>(smem);
    void *work = smem;
    float2 *stab = reinterpret_cast<float2 *>(smem + P::buf_bytes);
    float2 *stwid = reinterpret_cast<float2 *>(smem + P::buf_bytes + P::tap_bytes);

    unsigned plane = blockIdx.x;
    unsigned chan = plane % channels;
    if constexpr (!BATCH_KERNELS) {
        if (batches > 1u) {
            chan = blockIdx.x / batches;
            const unsigned b = blockIdx.x - chan * batches;
            plane = b * channels + chan;
        }
    }
    const unsigned gplane = BATCH_KERNELS ? plane : chan;
    const float *xp = x + static_cast<size_t>(plane) * H0 * W0;
    float *op = out + static_cast<size_t>(plane) * H0 * W0;
    const unsigned t = threadIdx.x, j = threadIdx.y, tid = t + j * TX;
    C reg[P::storage];

    // 0. Preload Chebyshev tap table, vertical twiddles, and circular-padded x.
    const float2 *gtab = tab + static_cast<size_t>(gplane) * WH * KH;
    for (unsigned e = tid; e < WH * static_cast<unsigned>(KH); e += P::threads)
        stab[e] = __ldg(gtab + e);
    for (unsigned e = tid; e < H; e += P::threads)
        stwid[e] = __ldg(twid + e);

    if (pad == 0u) {
        if (((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) && (W % 4u == 0u)) {
            const float4 *xp4 = reinterpret_cast<const float4 *>(xp);
            float4 *r4 = reinterpret_cast<float4 *>(real);
            for (unsigned e = tid; e < H * W / 4u; e += P::threads)
                r4[e] = xp4[e];
        } else {
            for (unsigned e = tid; e < H * W; e += P::threads)
                real[e] = xp[e];
        }
    } else {
        for (unsigned e = tid; e < H * W; e += P::threads) {
            const unsigned r = e / W, c = e - r * W;
            real[e] = load_padded_sample(xp, r, c, H0, W0, pad, pad_mode);
        }
    }
    __syncthreads();

    // 1. Packed real row pairs: Z_j = FFT(x[2j] + i x[2j+1]).
    const bool pair = j < P::PAIRS;
#pragma unroll
    for (unsigned i = 0; i < RowF::elements_per_thread; ++i) {
        const unsigned w = t + i * TX;
        reg[i] = pair ? C{real[2 * j * W + w], real[(2 * j + 1) * W + w]} : C{0.f, 0.f};
    }
    __syncthreads();
    RowF().execute(reg, work);
    __syncthreads();
    C *zrow = spectrum + 2 * j * PS;
    if (pair) {
#pragma unroll
        for (unsigned i = 0; i < RowF::elements_per_thread; ++i)
            zrow[t + i * TX] = reg[i];
    }
    __syncthreads();

    // 2. Column FFT with fused Hermitian split, IEEE-rounded tap filter, ColI.
    const bool column = j < WH;
    const unsigned mv = j == 0u ? 0u : W - j;
    const bool odd = t & 1u;
    const C *zp = spectrum + (t >> 1) * 2 * PS;
#pragma unroll
    for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
        C z{0.f, 0.f};
        if (column) {
            const C *zr = zp + i * TX * PS;
            const C a = zr[j], b = zr[mv];
            const float p1 = odd ? a.y : a.x, q1 = odd ? b.y : b.x;
            const float p2 = odd ? b.x : a.y, q2 = odd ? a.x : b.y;
            z = C{0.5f * (p1 + q1), 0.5f * (p2 - q2)};
        }
        reg[i] = z;
    }
    __syncthreads();
    ColF().execute(reg, work);
    if (column) {
        float2 ctab_local[KH];
#pragma unroll
        for (int m = 0; m < KH; ++m)
            ctab_local[m] = stab[j * KH + m];
        const float lam = __ldg(lamv + chan);
#pragma unroll
        for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
            const float2 fb = eval_taps<KH>(ctab_local, stwid[t + i * TX]);
            const float r = inv_hw / fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, lam));
            reg[i] = dx::cmul(reg[i], C{(lam + fb.x) * r, -fb.y * r});
        }
    }
    ColI().execute(reg, work);
    __syncthreads();
    if (column) {
#pragma unroll
        for (unsigned i = 0; i < ColI::elements_per_thread; ++i)
            spectrum[(t + i * TX) * PS + j] = reg[i];
    }
    __syncthreads();

    // 3. Inverse row pairs + fused center crop.
#pragma unroll
    for (unsigned i = 0; i < RowI::elements_per_thread; ++i) {
        const unsigned k = t + i * TX;
        C z{0.f, 0.f};
        if (pair) {
            if (k <= W / 2u) {
                C a = zrow[k], b = zrow[PS + k];
                if (k == 0u || k == W / 2u)
                    a.y = b.y = 0.f;
                z = C{a.x - b.y, a.y + b.x};
            } else {
                const C a = zrow[W - k], b = zrow[PS + W - k];
                z = C{a.x + b.y, b.x - a.y};
            }
        }
        reg[i] = z;
    }
    __syncthreads();
    RowI().execute(reg, work);
    __syncthreads();
    if (pair) {
#pragma unroll
        for (unsigned i = 0; i < RowI::elements_per_thread; ++i) {
            const unsigned w = t + i * TX;
            real[2 * j * W + w] = reg[i].x;
            real[(2 * j + 1) * W + w] = reg[i].y;
        }
    }
    __syncthreads();

    if (pad == 0u) {
        if (((reinterpret_cast<uintptr_t>(op) & 15u) == 0u) && (W % 4u == 0u)) {
            const float4 *r4 = reinterpret_cast<const float4 *>(real);
            float4 *op4 = reinterpret_cast<float4 *>(op);
            for (unsigned e = tid; e < H * W / 4u; e += P::threads)
                op4[e] = r4[e];
        } else {
            for (unsigned e = tid; e < H * W; e += P::threads)
                op[e] = real[e];
        }
    } else {
        for (unsigned e = tid; e < H0 * W0; e += P::threads) {
            const unsigned r0 = e / W0, c0 = e - r0 * W0;
            op[e] = real[(r0 + pad) * W + (c0 + pad)];
        }
    }
}

template <class P, bool BATCH_KERNELS, bool DUAL_SMEM, int KH>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::bwd_min_blocks(__CUDA_ARCH__, DUAL_SMEM))
#else
__global__ void __launch_bounds__(P::threads, P::bwd_min_blocks(CONVERSE2D_SM_CC, DUAL_SMEM))
#endif
    zsplit_s1_train_bwd_kernel(const float *__restrict__ x,
                               const float *__restrict__ grad_out,
                               const float2 *__restrict__ tab,
                               const float2 *__restrict__ twid,
                               const float *__restrict__ lamv,
                               void *__restrict__ y_scratch_raw,
                               float *__restrict__ grad_x,
                               float2 *__restrict__ grad_tab_partials,
                               double *__restrict__ grad_lam_partials,
                               unsigned batches, unsigned channels,
                               unsigned H0, unsigned W0, unsigned pad,
                               int pad_mode, float inv_hw, bool need_x,
                               bool need_k, bool need_b) {
    using RowF = typename P::RowF;
    using RowI = typename P::RowI;
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    constexpr unsigned H = cufftdx::size_of<ColF>::value;
    constexpr unsigned W = cufftdx::size_of<RowF>::value;
    constexpr unsigned WH = P::WH, TX = P::TX, PS = P::PS_;

    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char *buf0 = smem;
    unsigned char *buf1 = DUAL_SMEM ? (smem + P::buf_bytes) : smem;
    float2 *stab = reinterpret_cast<float2 *>(
        smem + (DUAL_SMEM ? 2u * P::buf_bytes : P::buf_bytes));
    float2 *stwid = reinterpret_cast<float2 *>(
        reinterpret_cast<unsigned char *>(stab) + P::tap_bytes);

    unsigned plane = blockIdx.x;
    unsigned chan = plane % channels;
    if constexpr (!BATCH_KERNELS) {
        if (batches > 1u) {
            chan = blockIdx.x / batches;
            const unsigned b = blockIdx.x - chan * batches;
            plane = b * channels + chan;
        }
    }
    const unsigned gplane = BATCH_KERNELS ? plane : chan;
    const float *xp = x + static_cast<size_t>(plane) * H0 * W0;
    const float *gop = grad_out + static_cast<size_t>(plane) * H0 * W0;
    C *y_plane = DUAL_SMEM
                     ? nullptr
                     : (reinterpret_cast<C *>(y_scratch_raw) +
                        static_cast<size_t>(plane) * H * WH);
    const unsigned t = threadIdx.x, j = threadIdx.y, tid = t + j * TX;
    const bool pair = j < P::PAIRS;
    const bool column = j < WH;
    const unsigned mv = j == 0u ? 0u : W - j;
    const bool odd = t & 1u;
    C reg[P::storage];

    // 0. Preload tap table and vertical twiddles; recompute Y = rfft2(pad(x))
    //    only when parameter/regularizer gradients need Y!
    const float2 *gtab = tab + static_cast<size_t>(gplane) * WH * KH;
    for (unsigned e = tid; e < WH * static_cast<unsigned>(KH); e += P::threads)
        stab[e] = __ldg(gtab + e);
    for (unsigned e = tid; e < H; e += P::threads)
        stwid[e] = __ldg(twid + e);

    if (need_k || need_b) {
        float *x_real = reinterpret_cast<float *>(buf0);
        if (pad == 0u) {
            if (((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) && (W % 4u == 0u)) {
                const float4 *xp4 = reinterpret_cast<const float4 *>(xp);
                float4 *r4 = reinterpret_cast<float4 *>(x_real);
                for (unsigned e = tid; e < H * W / 4u; e += P::threads)
                    r4[e] = xp4[e];
            } else {
                for (unsigned e = tid; e < H * W; e += P::threads)
                    x_real[e] = xp[e];
            }
        } else {
            for (unsigned e = tid; e < H * W; e += P::threads) {
                const unsigned r = e / W, c = e - r * W;
                x_real[e] = load_padded_sample(xp, r, c, H0, W0, pad, pad_mode);
            }
        }
        __syncthreads();

#pragma unroll
        for (unsigned i = 0; i < RowF::elements_per_thread; ++i) {
            const unsigned w = t + i * TX;
            reg[i] = pair ? C{x_real[2 * j * W + w], x_real[(2 * j + 1) * W + w]}
                          : C{0.f, 0.f};
        }
        __syncthreads();
        RowF().execute(reg, buf0);
        __syncthreads();
        C *z0 = reinterpret_cast<C *>(buf0);
        if (pair) {
#pragma unroll
            for (unsigned i = 0; i < RowF::elements_per_thread; ++i)
                z0[2 * j * PS + t + i * TX] = reg[i];
        }
        __syncthreads();

        const C *zp0 = z0 + (t >> 1) * 2 * PS;
#pragma unroll
        for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
            C z{0.f, 0.f};
            if (column) {
                const C *zr = zp0 + i * TX * PS;
                const C a = zr[j], b = zr[mv];
                const float p1 = odd ? a.y : a.x, q1 = odd ? b.y : b.x;
                const float p2 = odd ? b.x : a.y, q2 = odd ? a.x : b.y;
                z = C{0.5f * (p1 + q1), 0.5f * (p2 - q2)};
            }
            reg[i] = z;
        }
        __syncthreads();
        ColF().execute(reg, buf0);
        __syncthreads();
        if (column) {
            if constexpr (DUAL_SMEM) {
#pragma unroll
                for (unsigned i = 0; i < ColF::elements_per_thread; ++i)
                    z0[(t + i * TX) * PS + j] = reg[i];
            } else {
#pragma unroll
                for (unsigned i = 0; i < ColF::elements_per_thread; ++i)
                    y_plane[(t + i * TX) * WH + j] = reg[i];
            }
        }
        __syncthreads();
    }

    // 1. Zero-embed grad_out into buf1 and transform U = rfft2(zero_embed(grad_out)).
    float *g_real = reinterpret_cast<float *>(buf1);
    if (pad == 0u) {
        if (((reinterpret_cast<uintptr_t>(gop) & 15u) == 0u) && (W % 4u == 0u)) {
            const float4 *gp4 = reinterpret_cast<const float4 *>(gop);
            float4 *r4 = reinterpret_cast<float4 *>(g_real);
            for (unsigned e = tid; e < H * W / 4u; e += P::threads)
                r4[e] = gp4[e];
        } else {
            for (unsigned e = tid; e < H * W; e += P::threads)
                g_real[e] = gop[e];
        }
    } else {
        for (unsigned e = tid; e < H * W; e += P::threads) {
            const unsigned r = e / W, c = e - r * W;
            const int sr = static_cast<int>(r) - static_cast<int>(pad);
            const int sc = static_cast<int>(c) - static_cast<int>(pad);
            g_real[e] = (sr >= 0 && sr < static_cast<int>(H0) &&
                         sc >= 0 && sc < static_cast<int>(W0))
                            ? gop[static_cast<unsigned>(sr) * W0 + static_cast<unsigned>(sc)]
                            : 0.f;
        }
    }
    __syncthreads();

#pragma unroll
    for (unsigned i = 0; i < RowF::elements_per_thread; ++i) {
        const unsigned w = t + i * TX;
        reg[i] = pair ? C{g_real[2 * j * W + w], g_real[(2 * j + 1) * W + w]}
                      : C{0.f, 0.f};
    }
    __syncthreads();
    RowF().execute(reg, buf1);
    __syncthreads();
    C *z1 = reinterpret_cast<C *>(buf1);
    if (pair) {
#pragma unroll
        for (unsigned i = 0; i < RowF::elements_per_thread; ++i)
            z1[2 * j * PS + t + i * TX] = reg[i];
    }
    __syncthreads();

    const C *zp1 = z1 + (t >> 1) * 2 * PS;
#pragma unroll
    for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
        C z{0.f, 0.f};
        if (column) {
            const C *zr = zp1 + i * TX * PS;
            const C a = zr[j], b = zr[mv];
            const float p1 = odd ? a.y : a.x, q1 = odd ? b.y : b.x;
            const float p2 = odd ? b.x : a.y, q2 = odd ? a.x : b.y;
            z = C{0.5f * (p1 + q1), 0.5f * (p2 - q2)};
        }
        reg[i] = z;
    }
    __syncthreads();
    ColF().execute(reg, buf1);

    // 2. Analytic column VJP + immediate SMEM reduction before ColI/RowI so
    //    gt_acc and gd_sum never overlap live ranges with inverse FFT butterflies.
    {
        float2 gt_acc[KH];
#pragma unroll
        for (int m = 0; m < KH; ++m)
            gt_acc[m] = make_float2(0.f, 0.f);
        double gd_sum = 0.0;

        if (column) {
            float2 ctab_local[KH];
#pragma unroll
            for (int m = 0; m < KH; ++m)
                ctab_local[m] = stab[j * KH + m];
            const float lam = __ldg(lamv + chan);
            const float mult = (j == 0u || 2u * j == W) ? 1.0f : 2.0f;
            const C *y_col = DUAL_SMEM
                                 ? (reinterpret_cast<const C *>(buf0) + j)
                                 : (y_plane + j);
            constexpr unsigned y_stride = DUAL_SMEM ? PS : WH;

#pragma unroll
            for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
                const unsigned u = t + i * TX;
                const float2 t1 = stwid[u];
                const float2 kv = eval_taps<KH>(ctab_local, t1);
                const float d = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, lam));
                const float inv_d = 1.0f / d;
                const C u_val = reg[i];
                const C g_tilde{u_val.x * inv_hw, u_val.y * inv_hw};
                const C kg{fmaf(kv.x, g_tilde.x, -kv.y * g_tilde.y),
                           fmaf(kv.x, g_tilde.y, kv.y * g_tilde.x)};
                const C r_tilde{kg.x * inv_d, kg.y * inv_d};
                const C kcr{fmaf(kv.x, r_tilde.x, kv.y * r_tilde.y),
                            fmaf(kv.x, r_tilde.y, -kv.y * r_tilde.x)};
                reg[i] = C{r_tilde.x + (g_tilde.x - kcr.x),
                           r_tilde.y + (g_tilde.y - kcr.y)};

                if (need_k || need_b) {
                    const C y_uv = y_col[u * y_stride];
                    const C ky{fmaf(kv.x, y_uv.x, -kv.y * y_uv.y),
                               fmaf(kv.x, y_uv.y, kv.y * y_uv.x)};
                    const C q{(y_uv.x - ky.x) * inv_d, (y_uv.y - ky.y) * inv_d};
                    const C r{r_tilde.x * mult, r_tilde.y * mult};
                    const float gd = -fmaf(r.x, q.x, r.y * q.y);
                    if (need_b)
                        gd_sum += static_cast<double>(gd);
                    if (need_k) {
                        const C g{g_tilde.x * mult, g_tilde.y * mult};
                        const float gkr = fmaf(
                            2.0f * gd, kv.x,
                            fmaf(g.x, q.x, g.y * q.y) -
                                fmaf(y_uv.x, r.x, y_uv.y * r.y));
                        const float gki = fmaf(
                            2.0f * gd, kv.y,
                            fmaf(g.x, q.y, -g.y * q.x) -
                                fmaf(y_uv.x, r.y, -y_uv.y * r.x));
                        gt_acc[0].x += gkr;
                        gt_acc[0].y += gki;
                        if constexpr (KH >= 3) {
                            gt_acc[1].x = fmaf(t1.x, gkr, gt_acc[1].x);
                            gt_acc[1].y = fmaf(t1.x, gki, gt_acc[1].y);
                            gt_acc[2].x = fmaf(t1.y, gkr, gt_acc[2].x);
                            gt_acc[2].y = fmaf(t1.y, gki, gt_acc[2].y);
                        }
                        if constexpr (KH >= 5) {
                            const float c2 = fmaf(2.0f * t1.x, t1.x, -1.0f);
                            const float s2 = 2.0f * t1.x * t1.y;
                            gt_acc[3].x = fmaf(c2, gkr, gt_acc[3].x);
                            gt_acc[3].y = fmaf(c2, gki, gt_acc[3].y);
                            gt_acc[4].x = fmaf(s2, gkr, gt_acc[4].x);
                            gt_acc[4].y = fmaf(s2, gki, gt_acc[4].y);
                            if constexpr (KH >= 7) {
                                const float c3 = fmaf(2.0f * t1.x, c2, -t1.x);
                                const float s3 = fmaf(2.0f * t1.x, s2, -t1.y);
                                gt_acc[5].x = fmaf(c3, gkr, gt_acc[5].x);
                                gt_acc[5].y = fmaf(c3, gki, gt_acc[5].y);
                                gt_acc[6].x = fmaf(s3, gkr, gt_acc[6].x);
                                gt_acc[6].y = fmaf(s3, gki, gt_acc[6].y);
                            }
                        }
                    }
                }
            }
        }

        if (need_k || need_b) {
            __syncthreads();
            float2 *s_gt = reinterpret_cast<float2 *>(buf1);
            double *s_gd = reinterpret_cast<double *>(
                buf1 + dx::round16(WH * TX * static_cast<unsigned>(KH) * 8u));
            if (need_k && column) {
                float2 *dst = s_gt + (j * TX + t) * KH;
#pragma unroll
                for (int m = 0; m < KH; ++m)
                    dst[m] = gt_acc[m];
            }
            if (need_b)
                s_gd[tid] = gd_sum;
            __syncthreads();

            if (need_k) {
                float2 *out_tab =
                    grad_tab_partials + static_cast<size_t>(plane) * WH * KH;
                for (unsigned idx = tid; idx < WH * static_cast<unsigned>(KH);
                     idx += P::threads) {
                    const unsigned col_j = idx / static_cast<unsigned>(KH);
                    const unsigned m = idx - col_j * static_cast<unsigned>(KH);
                    float sx = 0.f, sy = 0.f;
                    const float2 *base = s_gt + col_j * TX * KH + m;
#pragma unroll
                    for (unsigned tx_i = 0; tx_i < TX; ++tx_i) {
                        const float2 v = base[tx_i * KH];
                        sx += v.x;
                        sy += v.y;
                    }
                    out_tab[idx] = make_float2(sx, sy);
                }
            }
            if (need_b) {
                for (unsigned s_step = 512u; s_step >= 32u; s_step >>= 1u) {
                    if (P::threads > s_step) {
                        if (tid < s_step && tid + s_step < P::threads)
                            s_gd[tid] += s_gd[tid + s_step];
                        __syncthreads();
                    }
                }
                if (tid == 0u) {
                    const unsigned rem = P::threads < 32u ? P::threads : 32u;
                    double total = 0.0;
                    for (unsigned k = 0; k < rem; ++k)
                        total += s_gd[k];
                    grad_lam_partials[plane] = total;
                }
            }
        }
        if (!need_x)
            return;
        __syncthreads();
    }

    // 3. Inverse column & row FFTs -> exact circular-pad fold into grad_x.
    C *spectrum = reinterpret_cast<C *>(buf0);
    float *real = reinterpret_cast<float *>(buf0);
    ColI().execute(reg, buf0);
    __syncthreads();
    if (column) {
#pragma unroll
        for (unsigned i = 0; i < ColI::elements_per_thread; ++i)
            spectrum[(t + i * TX) * PS + j] = reg[i];
    }
    __syncthreads();

    C *zrow = spectrum + 2 * j * PS;
#pragma unroll
    for (unsigned i = 0; i < RowI::elements_per_thread; ++i) {
        const unsigned k = t + i * TX;
        C z{0.f, 0.f};
        if (pair) {
            if (k <= W / 2u) {
                C a = zrow[k], b = zrow[PS + k];
                if (k == 0u || k == W / 2u)
                    a.y = b.y = 0.f;
                z = C{a.x - b.y, a.y + b.x};
            } else {
                const C a = zrow[W - k], b = zrow[PS + W - k];
                z = C{a.x + b.y, b.x - a.y};
            }
        }
        reg[i] = z;
    }
    __syncthreads();
    RowI().execute(reg, buf0);
    __syncthreads();
    if (pair) {
#pragma unroll
        for (unsigned i = 0; i < RowI::elements_per_thread; ++i) {
            const unsigned w = t + i * TX;
            real[2 * j * W + w] = reg[i].x;
            real[(2 * j + 1) * W + w] = reg[i].y;
        }
    }
    __syncthreads();

    float *gxp = grad_x + static_cast<size_t>(plane) * H0 * W0;
    if (pad == 0u) {
        if (((reinterpret_cast<uintptr_t>(gxp) & 15u) == 0u) && (W % 4u == 0u)) {
            const float4 *r4 = reinterpret_cast<const float4 *>(real);
            float4 *gp4 = reinterpret_cast<float4 *>(gxp);
            for (unsigned e = tid; e < H * W / 4u; e += P::threads)
                gp4[e] = r4[e];
        } else {
            for (unsigned e = tid; e < H * W; e += P::threads)
                gxp[e] = real[e];
        }
    } else {
        for (unsigned e = tid; e < H0 * W0; e += P::threads) {
            const unsigned r0 = e / W0, c0 = e - r0 * W0;
            gxp[e] = fold_padded_grad(real, r0, c0, H0, W0, W, pad, pad_mode);
        }
    }
}

using Train32x40 = ZSplitTrain<dx::FusedPairs<32, 40, 8, 10, 21, ARCH>, 23>;
using Train64 = ZSplitTrain<dx::FusedPairs<64, 64, 8, 8, 33, ARCH>, 35>;
using Train64x96 = ZSplitTrain<dx::FusedPairs<64, 96, 8, 12, 49, ARCH>, 51>;
using Train64x128 = ZSplitTrain<dx::FusedPairs<64, 128, 8, 16, 65, ARCH>, 67>;
using Train80 = ZSplitTrain<dx::FusedPairs<80, 80, 10, 10, 41, ARCH>, 43>;
using Train96x64 = ZSplitTrain<dx::FusedPairs<96, 64, 12, 8, 48, ARCH>, 35>;
using Train96 = ZSplitTrain<dx::FusedPairs<96, 96, 12, 12, 49, ARCH>, 51>;
using Train96x128 = ZSplitTrain<dx::FusedPairs<96, 128, 12, 16, 65, ARCH>, 67>;
using Train100 = ZSplitTrain<dx::FusedPairs<100, 100, 10, 10, 51, ARCH>, 53>;
using Train128x64 = ZSplitTrain<dx::FusedPairs<128, 64, 16, 8, 64, ARCH>, 35>;
using Train128x96 = ZSplitTrain<dx::FusedPairs<128, 96, 16, 12, 64, ARCH>, 51>;
using Train128 = ZSplitTrain<dx::FusedPairs<128, 128, 16, 16, 65, ARCH>, 67>;

template <class Result, class Visitor>
Result visit_train_shape(int64_t H, int64_t W, Result fallback, Visitor visit) {
    if (H == 32 && W == 40) return visit(Train32x40{});
    if (H == 64 && W == 64) return visit(Train64{});
    if (H == 64 && W == 96) return visit(Train64x96{});
    if (H == 64 && W == 128) return visit(Train64x128{});
    if (H == 80 && W == 80) return visit(Train80{});
    if (H == 96 && W == 64) return visit(Train96x64{});
    if (H == 96 && W == 96) return visit(Train96{});
    if (H == 96 && W == 128) return visit(Train96x128{});
    if (H == 100 && W == 100) return visit(Train100{});
    if (H == 128 && W == 64) return visit(Train128x64{});
    if (H == 128 && W == 96) return visit(Train128x96{});
    if (H == 128 && W == 128) return visit(Train128{});
    return fallback;
}

template <class P, int KH>
cudaError_t launch_fwd_kh(const float *x, const void *tab, const void *twid,
                          const float *lamv, float *out, int64_t B, int64_t C,
                          int64_t H0, int64_t W0, int64_t pad, int pad_mode,
                          bool batch_kernels, cudaStream_t stream, int dev) {
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    const float inv_hw =
        static_cast<float>(1.0 / (static_cast<double>(H) * static_cast<double>(W)));
    cudaError_t error;
    auto kernel = batch_kernels
        ? dx::configure_kernel<zsplit_s1_train_fwd_kernel<P, true, KH>>(
              error, P::fwd_smem, stream, dev)
        : dx::configure_kernel<zsplit_s1_train_fwd_kernel<P, false, KH>>(
              error, P::fwd_smem, stream, dev);
    if (error)
        return error;
    kernel<<<static_cast<unsigned>(B * C), dim3(P::TX, P::ColF::ffts_per_block),
             P::fwd_smem, stream>>>(
        x, static_cast<const float2 *>(tab), static_cast<const float2 *>(twid),
        lamv, out, static_cast<unsigned>(B), static_cast<unsigned>(C),
        static_cast<unsigned>(H0), static_cast<unsigned>(W0),
        static_cast<unsigned>(pad), pad_mode, inv_hw);
    return cudaGetLastError();
}

template <class P, bool DUAL_SMEM, int KH>
cudaError_t launch_bwd_kh(const float *x, const float *grad_out,
                          const void *tab, const void *twid, const float *lamv,
                          void *y_scratch, float *grad_x,
                          void *grad_tab_partials, double *grad_lam_partials,
                          int64_t B, int64_t C, int64_t H0, int64_t W0,
                          int64_t pad, int pad_mode, bool batch_kernels,
                          bool need_x, bool need_k, bool need_b,
                          cudaStream_t stream, int dev) {
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    const float inv_hw =
        static_cast<float>(1.0 / (static_cast<double>(H) * static_cast<double>(W)));
    constexpr unsigned smem = DUAL_SMEM ? P::bwd_dual_smem : P::bwd_single_smem;
    cudaError_t error;
    auto kernel = batch_kernels
        ? dx::configure_kernel<zsplit_s1_train_bwd_kernel<P, true, DUAL_SMEM, KH>>(
              error, smem, stream, dev)
        : dx::configure_kernel<zsplit_s1_train_bwd_kernel<P, false, DUAL_SMEM, KH>>(
              error, smem, stream, dev);
    if (error)
        return error;
    kernel<<<static_cast<unsigned>(B * C), dim3(P::TX, P::ColF::ffts_per_block),
             smem, stream>>>(
        x, grad_out, static_cast<const float2 *>(tab),
        static_cast<const float2 *>(twid), lamv, y_scratch, grad_x,
        static_cast<float2 *>(grad_tab_partials), grad_lam_partials,
        static_cast<unsigned>(B), static_cast<unsigned>(C),
        static_cast<unsigned>(H0), static_cast<unsigned>(W0),
        static_cast<unsigned>(pad), pad_mode, inv_hw, need_x, need_k, need_b);
    return cudaGetLastError();
}

} // namespace

int64_t dx_s1_train_bwd_smem(int64_t H, int64_t W, bool dual_smem) {
    return visit_train_shape(H, W, int64_t{0}, [dual_smem](auto shape) {
        using P = decltype(shape);
        return static_cast<int64_t>(dual_smem ? P::bwd_dual_smem : P::bwd_single_smem);
    });
}

bool dx_s1_train_supported(int64_t H, int64_t W, int64_t kh, int dev) {
    if (kh != 3 && kh != 5 && kh != 7)
        return false;
    const int max_smem = max_optin_smem_bytes(dev);
    return visit_train_shape(H, W, false, [max_smem](auto shape) {
        using P = decltype(shape);
        return static_cast<int>(P::fwd_smem + 1024u) <= max_smem &&
               static_cast<int>(P::bwd_single_smem + 1024u) <= max_smem;
    });
}

cudaError_t launch_dx_s1_train_forward(
    const float *x, const void *tab, const void *twid, const float *lamv,
    float *out, int64_t B, int64_t C, int64_t H0, int64_t W0, int64_t pad,
    int pad_mode, int kh, bool batch_kernels, cudaStream_t stream, int dev) {
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    return visit_train_shape(H, W, cudaErrorInvalidValue, [&](auto shape) {
        using P = decltype(shape);
        switch (kh) {
        case 3:
            return launch_fwd_kh<P, 3>(x, tab, twid, lamv, out, B, C, H0, W0,
                                       pad, pad_mode, batch_kernels, stream, dev);
        case 5:
            return launch_fwd_kh<P, 5>(x, tab, twid, lamv, out, B, C, H0, W0,
                                       pad, pad_mode, batch_kernels, stream, dev);
        case 7:
            return launch_fwd_kh<P, 7>(x, tab, twid, lamv, out, B, C, H0, W0,
                                       pad, pad_mode, batch_kernels, stream, dev);
        default:
            return cudaErrorInvalidValue;
        }
    });
}

cudaError_t launch_dx_s1_train_backward(
    const float *x, const float *grad_out, const void *tab, const void *twid,
    const float *lamv, void *y_scratch, float *grad_x, void *grad_tab_partials,
    double *grad_lam_partials, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int pad_mode, int kh, bool batch_kernels, bool dual_smem,
    bool need_x, bool need_k, bool need_b, cudaStream_t stream, int dev) {
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    return visit_train_shape(H, W, cudaErrorInvalidValue, [&](auto shape) {
        using P = decltype(shape);
        if (dual_smem) {
            switch (kh) {
            case 3:
                return launch_bwd_kh<P, true, 3>(
                    x, grad_out, tab, twid, lamv, y_scratch, grad_x,
                    grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad,
                    pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev);
            case 5:
                return launch_bwd_kh<P, true, 5>(
                    x, grad_out, tab, twid, lamv, y_scratch, grad_x,
                    grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad,
                    pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev);
            case 7:
                return launch_bwd_kh<P, true, 7>(
                    x, grad_out, tab, twid, lamv, y_scratch, grad_x,
                    grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad,
                    pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev);
            default:
                return cudaErrorInvalidValue;
            }
        }
        switch (kh) {
        case 3:
            return launch_bwd_kh<P, false, 3>(
                x, grad_out, tab, twid, lamv, y_scratch, grad_x,
                grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad,
                pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev);
        case 5:
            return launch_bwd_kh<P, false, 5>(
                x, grad_out, tab, twid, lamv, y_scratch, grad_x,
                grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad,
                pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev);
        case 7:
            return launch_bwd_kh<P, false, 7>(
                x, grad_out, tab, twid, lamv, y_scratch, grad_x,
                grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad,
                pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev);
        default:
            return cudaErrorInvalidValue;
        }
    });
}

} // namespace converse2d::half_training
#else
namespace converse2d::half_training {
int64_t dx_s1_train_bwd_smem(int64_t, int64_t, bool) { return 0; }
bool dx_s1_train_supported(int64_t, int64_t, int64_t, int) { return false; }
cudaError_t launch_dx_s1_train_forward(
    const float *, const void *, const void *, const float *, float *,
    int64_t, int64_t, int64_t, int64_t, int64_t, int, int, bool,
    cudaStream_t, int) {
    return cudaErrorNotSupported;
}
cudaError_t launch_dx_s1_train_backward(
    const float *, const float *, const void *, const void *, const float *,
    void *, float *, void *, double *, int64_t, int64_t, int64_t, int64_t,
    int64_t, int, int, bool, bool, bool, bool, bool, cudaStream_t, int) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::half_training
#endif

namespace converse2d::half_training {
int max_optin_smem_bytes(int dev) {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess)
            return 48 * 1024;
    }
    static std::atomic<int> cached[64]{};
    if (dev >= 0 && dev < 64) {
        const int v = cached[dev].load(std::memory_order_acquire);
        if (v > 0)
            return v;
    }
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
            cudaSuccess ||
        optin <= 0)
        optin = 48 * 1024;
    if (dev >= 0 && dev < 64)
        cached[dev].store(optin, std::memory_order_release);
    return optin;
}
} // namespace converse2d::half_training
