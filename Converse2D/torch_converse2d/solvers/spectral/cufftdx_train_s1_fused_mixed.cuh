#pragma once
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_train.h"

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../runtime/cufftdx_s1.cuh"
#include "../../runtime/mixed_io.cuh"
#include "train_ops.cuh"
#include <cstdint>
#include <type_traits>

#ifndef CONVERSE2D_DX_ARCH
#define CONVERSE2D_DX_ARCH 800
#endif

namespace converse2d::half_training::mixed_detail {

namespace dx = converse2d::dx;
using converse2d::taps_detail::eval_taps;
constexpr unsigned ARCH = CONVERSE2D_DX_ARCH;

template <class FusedBase, unsigned PS>
struct ZSplitTrainMixed : FusedBase {
    static constexpr unsigned PS_ = PS;
    static constexpr unsigned HH = cufftdx::size_of<typename FusedBase::ColF>::value;
    static constexpr unsigned WW = cufftdx::size_of<typename FusedBase::RowF>::value;
    static constexpr unsigned EPT_C = FusedBase::ColF::elements_per_thread;
    static constexpr unsigned TURNS =
        (EPT_C % 4u == 0u && HH % 4u == 0u) ? 4u
                                            : ((EPT_C % 2u == 0u && HH % 2u == 0u) ? 2u : 1u);
    static constexpr unsigned TW_N = HH / TURNS;
    static_assert(PS >= FusedBase::WH && 2 * PS >= WW, "Z rows must fit two pitches");
    static_assert(FusedBase::TX % 2 == 0, "row parity must be threadIdx.x parity");

    static constexpr unsigned red_bytes =
        dx::round16(FusedBase::WH * FusedBase::TX * 7u * 8u) + dx::round16(32u * 8u);
    static constexpr unsigned buf_bytes =
        dx::round16(dx::umax(dx::umax(dx::umax(HH * PS * 8u, HH * WW * 4u),
                                      FusedBase::work_bytes),
                             red_bytes));
    static constexpr unsigned tap_bytes = dx::round16(FusedBase::WH * 7u * 8u);
    static constexpr unsigned twid_bytes = dx::round16(TW_N * 8u);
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

struct ZSplitOtf {
    const float2 *fb_exact = nullptr;
    const int *needs_df64 = nullptr;
    unsigned kc = 0;
};

template <class P>
__device__ __forceinline__ float2 sym_twid_mixed(const float2 *stwid, unsigned t, unsigned i) {
    return dx::sym_twid<P::EPT_C, P::TURNS, P::TX>(stwid, t, i);
}

template <class P, typename IoT, bool BATCH_KERNELS, int KH>
__device__ __forceinline__ void
    zsplit_s1_train_fwd_mixed_impl(const IoT *__restrict__ x,
                                   const float2 *__restrict__ tab,
                                   const float2 *__restrict__ twid,
                                   const float *__restrict__ lamv,
                                   IoT *__restrict__ out,
                                   unsigned batches, unsigned channels,
                                   unsigned H0, unsigned W0, unsigned pad,
                                   int pad_mode, float inv_hw,
                                   const ZSplitOtf otf) {
    using RowF = typename P::RowF;
    using RowI = typename P::RowI;
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    using Traits = converse2d::IoTraits<IoT>;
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
    const IoT *xp = x + static_cast<size_t>(plane) * H0 * W0;
    IoT *op = out + static_cast<size_t>(plane) * H0 * W0;
    const unsigned t = threadIdx.x, j = threadIdx.y, tid = t + j * TX;
    C reg[P::storage];

    const float2 *gtab = tab + static_cast<size_t>(gplane) * WH * KH;
    for (unsigned e = tid; e < WH * static_cast<unsigned>(KH); e += P::threads)
        stab[e] = __ldg(gtab + e);
    for (unsigned e = tid; e < P::TW_N; e += P::threads)
        stwid[e] = __ldg(twid + e);

    converse2d::load_padded_plane_vec<IoT, H, W, P::threads>(
        real, xp, tid, H0, W0, pad, pad_mode);
    __syncthreads();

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
        const float2 *fb_col = dx::resolve_s1_fb_col(
            otf.fb_exact, otf.needs_df64, plane, channels, otf.kc, BATCH_KERNELS, H, WH, j);
        float2 ctab_local[KH];
        if (!fb_col) {
#pragma unroll
            for (int m = 0; m < KH; ++m)
                ctab_local[m] = stab[j * KH + m];
        }
        const float lam = __ldg(lamv + chan);
        auto apply_fwd = [&](unsigned idx, float2 fb) {
            const float r = inv_hw / fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, lam));
            reg[idx] = dx::cmul(reg[idx], C{(lam + fb.x) * r, -fb.y * r});
        };
        if constexpr (P::TURNS == 4u && KH >= 5) {
            constexpr unsigned Q = P::EPT_C / 4u;
#pragma unroll
            for (unsigned r_idx = 0; r_idx < Q; ++r_idx) {
                float2 fb_q[4];
                if (__builtin_expect(fb_col != nullptr, 0)) {
#pragma unroll
                    for (unsigned q_idx = 0; q_idx < 4u; ++q_idx)
                        fb_q[q_idx] = __ldg(&fb_col[t + (r_idx + q_idx * Q) * TX]);
                } else {
                    taps_detail::eval_taps_quad<KH>(
                        ctab_local, stwid[t + r_idx * TX],
                        fb_q[0], fb_q[1], fb_q[2], fb_q[3]);
                }
#pragma unroll
                for (unsigned q_idx = 0; q_idx < 4u; ++q_idx)
                    apply_fwd(r_idx + q_idx * Q, fb_q[q_idx]);
            }
        } else {
#pragma unroll
            for (unsigned i = 0; i < ColF::elements_per_thread; ++i) {
                const float2 fb = __builtin_expect(fb_col != nullptr, 0)
                    ? __ldg(&fb_col[t + i * TX])
                    : eval_taps<KH>(ctab_local, sym_twid_mixed<P>(stwid, t, i));
                apply_fwd(i, fb);
            }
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

    converse2d::store_cropped_plane_vec<IoT, H, W, P::threads>(
        op, real, tid, H0, W0, pad);
}

template <class P, typename IoT, bool BATCH_KERNELS, int KH>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::fwd_min_blocks(__CUDA_ARCH__))
#else
__global__ void __launch_bounds__(P::threads, P::fwd_min_blocks(CONVERSE2D_DX_ARCH))
#endif
    zsplit_s1_train_fwd_mixed_kernel(const IoT *__restrict__ x,
                                     const float2 *__restrict__ tab,
                                     const float2 *__restrict__ twid,
                                     const float *__restrict__ lamv,
                                     IoT *__restrict__ out,
                                     unsigned batches, unsigned channels,
                                     unsigned H0, unsigned W0, unsigned pad,
                                     int pad_mode, float inv_hw,
                                     const ZSplitOtf otf) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    zsplit_s1_train_fwd_mixed_impl<P, IoT, BATCH_KERNELS, KH>(
        x, tab, twid, lamv, out, batches, channels, H0, W0, pad, pad_mode, inv_hw, otf);
}

template <class P, typename IoT, bool BATCH_KERNELS, bool DUAL_SMEM, int KH>
__device__ __forceinline__ void
    zsplit_s1_train_bwd_mixed_impl(const IoT *__restrict__ x,
                                   const IoT *__restrict__ grad_out,
                                   const float2 *__restrict__ tab,
                                   const float2 *__restrict__ twid,
                                   const float *__restrict__ lamv,
                                   void *__restrict__ y_scratch_raw,
                                   IoT *__restrict__ grad_x,
                                   float2 *__restrict__ grad_tab_partials,
                                   double *__restrict__ grad_lam_partials,
                                   unsigned batches, unsigned channels,
                                   unsigned H0, unsigned W0, unsigned pad,
                                   int pad_mode, float inv_hw, bool need_x,
                                   bool need_k, bool need_b,
                                   const ZSplitOtf otf) {
    using RowF = typename P::RowF;
    using RowI = typename P::RowI;
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    using Traits = converse2d::IoTraits<IoT>;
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
    const IoT *xp = x + static_cast<size_t>(plane) * H0 * W0;
    const IoT *gop = grad_out + static_cast<size_t>(plane) * H0 * W0;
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

    const float2 *gtab = tab + static_cast<size_t>(gplane) * WH * KH;
    for (unsigned e = tid; e < WH * static_cast<unsigned>(KH); e += P::threads)
        stab[e] = __ldg(gtab + e);
    for (unsigned e = tid; e < P::TW_N; e += P::threads)
        stwid[e] = __ldg(twid + e);

    if (need_k || need_b) {
        float *x_real = reinterpret_cast<float *>(buf0);
        converse2d::load_padded_plane_vec<IoT, H, W, P::threads>(
            x_real, xp, tid, H0, W0, pad, pad_mode);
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

    float *g_real = reinterpret_cast<float *>(buf1);
    converse2d::load_zero_embed_vec<IoT, H, W, P::threads>(
        g_real, gop, tid, H0, W0, pad);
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

    {
        constexpr bool smem_gt = (KH >= 7 && P::EPT_C >= 16u);
        float2 *s_gt = reinterpret_cast<float2 *>(buf1);
        [[maybe_unused]] float2 gt_acc[smem_gt ? 1 : KH];
        if constexpr (!smem_gt) {
#pragma unroll
            for (int m = 0; m < KH; ++m)
                gt_acc[m] = make_float2(0.f, 0.f);
        } else if (need_k) {
            __syncthreads();
            if (column) {
                float2 *dst = s_gt + (j * TX + t) * KH;
#pragma unroll
                for (int m = 0; m < KH; ++m)
                    dst[m] = make_float2(0.f, 0.f);
            }
        }
        float gd_hi = 0.f, gd_lo = 0.f;

        if (column) {
            const float2 *ctab_smem = stab + j * KH;
            const float2 *fb_col = dx::resolve_s1_fb_col(
                otf.fb_exact, otf.needs_df64, plane, channels, otf.kc, BATCH_KERNELS, H, WH, j);
            const float lam = __ldg(lamv + chan);
            const float mult = (j == 0u || 2u * j == W) ? 1.0f : 2.0f;
            const C *y_col = DUAL_SMEM
                                 ? (reinterpret_cast<const C *>(buf0) + j)
                                 : (y_plane + j);
            constexpr unsigned y_stride = DUAL_SMEM ? PS : WH;

#pragma unroll
            for (unsigned r_idx = 0; r_idx < P::EPT_C / P::TURNS; ++r_idx) {
                const float2 tw0 = stwid[t + r_idx * TX];
                if constexpr (P::TURNS == 4u && KH >= 7) {
                    constexpr unsigned Q = P::EPT_C / 4u;
                    float2 fb_q[4];
                    if (__builtin_expect(fb_col != nullptr, 0)) {
#pragma unroll
                        for (unsigned q_idx = 0; q_idx < 4u; ++q_idx)
                            fb_q[q_idx] = __ldg(&fb_col[t + (r_idx + q_idx * Q) * TX]);
                    } else {
                        taps_detail::eval_taps_quad<KH>(
                            ctab_smem, tw0, fb_q[0], fb_q[1], fb_q[2], fb_q[3]);
                    }
                    float2 g_q[4];
#pragma unroll
                    for (unsigned q_idx = 0; q_idx < 4u; ++q_idx) {
                        const unsigned i = r_idx + q_idx * Q;
                        const unsigned u = t + i * TX;
                        const float2 kv = fb_q[q_idx];
                        const float d = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, lam));
                        const float inv_d = 1.0f / d;
                        const C g_tilde{reg[i].x * inv_hw, reg[i].y * inv_hw};
                        float gkr = 0.f, gki = 0.f;
                        if (need_k || need_b) {
                            const C y_uv = y_col[u * y_stride];
                            const float c_re = s1_shared_cre(kv.x, kv.y);
                            const float s_md = __fmul_rn(mult, inv_d);
                            const float mpr = __fmul_rn(
                                __fmaf_rn(g_tilde.x, y_uv.x, __fmul_rn(g_tilde.y, y_uv.y)), s_md);
                            const float mpi = __fmul_rn(
                                __fmaf_rn(g_tilde.x, y_uv.y, -__fmul_rn(g_tilde.y, y_uv.x)), s_md);
                            float gd = 0.f;
                            s1_shared_param_grads(kv.x, kv.y, c_re, inv_d, mpr, mpi, need_k, gd, gkr, gki);
                            if (need_b)
                                converse2d::two_sum_f32(gd_hi, gd_lo, gd);
                        }
                        g_q[q_idx] = make_float2(gkr, gki);
                        const float2 gy = s1_shared_vjp_full_f32(
                            kv.x, kv.y, lam, inv_d, g_tilde.x, g_tilde.y);
                        reg[i] = C{gy.x, gy.y};
                    }
                    if (need_k) {
                        if constexpr (smem_gt) {
                            accumulate_tap_gradient_quad_ptr<KH>(
                                s_gt + (j * TX + t) * KH, tw0, g_q[0], g_q[1], g_q[2], g_q[3]);
                        } else {
                            accumulate_tap_gradient_quad<KH>(
                                gt_acc, tw0, g_q[0], g_q[1], g_q[2], g_q[3]);
                        }
                    }
                } else {
#pragma unroll
                    for (unsigned q_idx = 0; q_idx < P::TURNS; ++q_idx) {
                        const unsigned i = r_idx + q_idx * (P::EPT_C / P::TURNS);
                        const unsigned u = t + i * TX;
                        float2 t1 = tw0;
                        if constexpr (P::TURNS == 4u) {
                            if (q_idx == 1u) t1 = make_float2(tw0.y, -tw0.x);
                            else if (q_idx == 2u) t1 = make_float2(-tw0.x, -tw0.y);
                            else if (q_idx == 3u) t1 = make_float2(-tw0.y, tw0.x);
                        } else if constexpr (P::TURNS == 2u) {
                            if (q_idx == 1u) t1 = make_float2(-tw0.x, -tw0.y);
                        }
                        const float2 kv = __builtin_expect(fb_col != nullptr, 0)
                            ? __ldg(&fb_col[u])
                            : eval_taps<KH>(ctab_smem, t1);
                        const float d = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, lam));
                        const float inv_d = 1.0f / d;
                        const C g_tilde{reg[i].x * inv_hw, reg[i].y * inv_hw};

                        if (need_k || need_b) {
                            const C y_uv = y_col[u * y_stride];
                            const float c_re = s1_shared_cre(kv.x, kv.y);
                            const float s_md = __fmul_rn(mult, inv_d);
                            const float mpr = __fmul_rn(
                                __fmaf_rn(g_tilde.x, y_uv.x, __fmul_rn(g_tilde.y, y_uv.y)), s_md);
                            const float mpi = __fmul_rn(
                                __fmaf_rn(g_tilde.x, y_uv.y, -__fmul_rn(g_tilde.y, y_uv.x)), s_md);
                            float gd = 0.f, gkr = 0.f, gki = 0.f;
                            s1_shared_param_grads(kv.x, kv.y, c_re, inv_d, mpr, mpi, need_k, gd, gkr, gki);
                            if (need_b)
                                converse2d::two_sum_f32(gd_hi, gd_lo, gd);
                            if (need_k) {
                                if constexpr (smem_gt) {
                                    accumulate_tap_gradient_ptr<KH>(s_gt + (j * TX + t) * KH, t1, gkr, gki);
                                } else {
                                    accumulate_tap_gradient<KH>(gt_acc, t1, gkr, gki);
                                }
                            }
                        }

                        const float2 gy = s1_shared_vjp_full_f32(
                            kv.x, kv.y, lam, inv_d, g_tilde.x, g_tilde.y);
                        reg[i] = C{gy.x, gy.y};
                    }
                }
            }
        }

        if (need_k || need_b) {
            if constexpr (!smem_gt)
                __syncthreads();
            else if (!need_k)
                __syncthreads();
            float2 *s_gd_warp = reinterpret_cast<float2 *>(
                buf1 + dx::round16(WH * TX * static_cast<unsigned>(KH) * 8u));
            if constexpr (!smem_gt) {
                if (need_k && column) {
                    float2 *dst = s_gt + (j * TX + t) * KH;
#pragma unroll
                    for (int m = 0; m < KH; ++m)
                        dst[m] = gt_acc[m];
                }
            }
            if (need_b)
                converse2d::warp_reduce_two_sum_f32<P::threads>(gd_hi, gd_lo, s_gd_warp, tid);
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
                converse2d::warp0_finalize_two_sum_f32<P::threads>(
                    s_gd_warp, tid, &grad_lam_partials[plane]);
            }
        }
        if (!need_x)
            return;
        __syncthreads();
    }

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

    IoT *gxp = grad_x + static_cast<size_t>(plane) * H0 * W0;
    converse2d::fold_and_store_grad_x_vec<IoT, H, W, P::threads>(
        gxp, real, tid, H0, W0, pad, pad_mode);
}

template <class P, typename IoT, bool BATCH_KERNELS, bool DUAL_SMEM, int KH>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::bwd_min_blocks(__CUDA_ARCH__, DUAL_SMEM))
#else
__global__ void __launch_bounds__(P::threads, P::bwd_min_blocks(CONVERSE2D_DX_ARCH, DUAL_SMEM))
#endif
    zsplit_s1_train_bwd_mixed_kernel(const IoT *__restrict__ x,
                                     const IoT *__restrict__ grad_out,
                                     const float2 *__restrict__ tab,
                                     const float2 *__restrict__ twid,
                                     const float *__restrict__ lamv,
                                     void *__restrict__ y_scratch_raw,
                                     IoT *__restrict__ grad_x,
                                     float2 *__restrict__ grad_tab_partials,
                                     double *__restrict__ grad_lam_partials,
                                     unsigned batches, unsigned channels,
                                     unsigned H0, unsigned W0, unsigned pad,
                                     int pad_mode, float inv_hw,
                                     bool need_x, bool need_k, bool need_b,
                                     const ZSplitOtf otf) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    if constexpr (std::is_same_v<IoT, __nv_bfloat16>) return;
    else
#endif
    zsplit_s1_train_bwd_mixed_impl<P, IoT, BATCH_KERNELS, DUAL_SMEM, KH>(
        x, grad_out, tab, twid, lamv, y_scratch_raw, grad_x, grad_tab_partials, grad_lam_partials,
        batches, channels, H0, W0, pad, pad_mode, inv_hw, need_x, need_k, need_b, otf);
}

using Train32x40 = ZSplitTrainMixed<dx::FusedPairs<32, 40, 8, 10, 21, ARCH>, 23>;
using Train64 = ZSplitTrainMixed<dx::FusedPairs<64, 64, 8, 8, 33, ARCH>, 35>;
using Train64x96 = ZSplitTrainMixed<dx::FusedPairs<64, 96, 8, 12, 49, ARCH>, 51>;
using Train64x128 = ZSplitTrainMixed<dx::FusedPairs<64, 128, 8, 16, 65, ARCH>, 67>;
using Train80 = ZSplitTrainMixed<dx::FusedPairs<80, 80, 10, 10, 41, ARCH>, 43>;
using Train96x64 = ZSplitTrainMixed<dx::FusedPairs<96, 64, 12, 8, 48, ARCH>, 35>;
using Train96 = ZSplitTrainMixed<dx::FusedPairs<96, 96, 12, 12, 49, ARCH>, 51>;
using Train96x128 = ZSplitTrainMixed<dx::FusedPairs<96, 128, 12, 16, 65, ARCH>, 67>;
using Train100 = ZSplitTrainMixed<dx::FusedPairs<100, 100, 10, 10, 51, ARCH>, 53>;
using Train128x64 = ZSplitTrainMixed<dx::FusedPairs<128, 64, 16, 8, 64, ARCH>, 35>;
using Train128x96 = ZSplitTrainMixed<dx::FusedPairs<128, 96, 16, 12, 64, ARCH>, 51>;
using Train128 = ZSplitTrainMixed<dx::FusedPairs<128, 128, 16, 16, 65, ARCH>, 67>;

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

template <typename IoT, class P, int KH>
cudaError_t launch_fwd_kh(const IoT *x, const void *tab, const void *twid,
                          const float *lamv, IoT *out, int64_t B, int64_t C,
                          int64_t H0, int64_t W0, int64_t pad, int pad_mode,
                          bool batch_kernels, cudaStream_t stream, int dev,
                          DxS1TrainOtf otf) {
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    const float inv_hw =
        static_cast<float>(1.0 / (static_cast<double>(H) * static_cast<double>(W)));
    const ZSplitOtf zotf{static_cast<const float2 *>(otf.fb_exact), otf.needs_df64,
                         static_cast<unsigned>(otf.kc > 0 ? otf.kc : 0)};
    cudaError_t error;
    auto kernel = batch_kernels
        ? dx::configure_kernel<zsplit_s1_train_fwd_mixed_kernel<P, IoT, true, KH>>(
              error, P::fwd_smem, stream, dev)
        : dx::configure_kernel<zsplit_s1_train_fwd_mixed_kernel<P, IoT, false, KH>>(
              error, P::fwd_smem, stream, dev);
    if (error)
        return error;
    kernel<<<static_cast<unsigned>(B * C), dim3(P::TX, P::ColF::ffts_per_block),
             P::fwd_smem, stream>>>(
        x, static_cast<const float2 *>(tab), static_cast<const float2 *>(twid),
        lamv, out, static_cast<unsigned>(B), static_cast<unsigned>(C),
        static_cast<unsigned>(H0), static_cast<unsigned>(W0),
        static_cast<unsigned>(pad), pad_mode, inv_hw, zotf);
    return cudaGetLastError();
}

template <typename IoT, class P, bool DUAL_SMEM, int KH>
cudaError_t launch_bwd_kh(const IoT *x, const IoT *grad_out,
                          const void *tab, const void *twid, const float *lamv,
                          void *y_scratch, IoT *grad_x,
                          void *grad_tab_partials, double *grad_lam_partials,
                          int64_t B, int64_t C, int64_t H0, int64_t W0,
                          int64_t pad, int pad_mode, bool batch_kernels,
                          bool need_x, bool need_k, bool need_b,
                          cudaStream_t stream, int dev, DxS1TrainOtf otf) {
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    const float inv_hw =
        static_cast<float>(1.0 / (static_cast<double>(H) * static_cast<double>(W)));
    const ZSplitOtf zotf{static_cast<const float2 *>(otf.fb_exact), otf.needs_df64,
                         static_cast<unsigned>(otf.kc > 0 ? otf.kc : 0)};
    constexpr unsigned smem = DUAL_SMEM ? P::bwd_dual_smem : P::bwd_single_smem;
    cudaError_t error;
    auto kernel = batch_kernels
        ? dx::configure_kernel<zsplit_s1_train_bwd_mixed_kernel<P, IoT, true, DUAL_SMEM, KH>>(
              error, smem, stream, dev)
        : dx::configure_kernel<zsplit_s1_train_bwd_mixed_kernel<P, IoT, false, DUAL_SMEM, KH>>(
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
        static_cast<unsigned>(pad), pad_mode, inv_hw, need_x, need_k, need_b, zotf);
    return cudaGetLastError();
}

template <typename IoT>
cudaError_t launch_fwd_all(const IoT *x, const void *tab, const void *twid,
                           const float *lamv, IoT *out, int64_t B, int64_t C,
                           int64_t H0, int64_t W0, int64_t pad, int pad_mode,
                           int kh, bool batch_kernels, cudaStream_t stream, int dev,
                           DxS1TrainOtf otf = {}) {
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    return visit_train_shape(H, W, cudaErrorInvalidValue, [&](auto shape) {
        using P = decltype(shape);
        switch (kh) {
        case 3: return launch_fwd_kh<IoT, P, 3>(x, tab, twid, lamv, out, B, C, H0, W0, pad, pad_mode, batch_kernels, stream, dev, otf);
        case 5: return launch_fwd_kh<IoT, P, 5>(x, tab, twid, lamv, out, B, C, H0, W0, pad, pad_mode, batch_kernels, stream, dev, otf);
        case 7: return launch_fwd_kh<IoT, P, 7>(x, tab, twid, lamv, out, B, C, H0, W0, pad, pad_mode, batch_kernels, stream, dev, otf);
        default: return cudaErrorInvalidValue;
        }
    });
}

template <typename IoT>
cudaError_t launch_bwd_all(const IoT *x, const IoT *grad_out,
                           const void *tab, const void *twid, const float *lamv,
                           void *y_scratch, IoT *grad_x, void *grad_tab_partials,
                           double *grad_lam_partials, int64_t B, int64_t C,
                           int64_t H0, int64_t W0, int64_t pad, int pad_mode,
                           int kh, bool batch_kernels, bool dual_smem,
                           bool need_x, bool need_k, bool need_b,
                           cudaStream_t stream, int dev, DxS1TrainOtf otf = {}) {
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    return visit_train_shape(H, W, cudaErrorInvalidValue, [&](auto shape) {
        using P = decltype(shape);
        if (dual_smem) {
            switch (kh) {
            case 3: return launch_bwd_kh<IoT, P, true, 3>(x, grad_out, tab, twid, lamv, y_scratch, grad_x, grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad, pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev, otf);
            case 5: return launch_bwd_kh<IoT, P, true, 5>(x, grad_out, tab, twid, lamv, y_scratch, grad_x, grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad, pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev, otf);
            case 7: return launch_bwd_kh<IoT, P, true, 7>(x, grad_out, tab, twid, lamv, y_scratch, grad_x, grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad, pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev, otf);
            default: return cudaErrorInvalidValue;
            }
        }
        switch (kh) {
        case 3: return launch_bwd_kh<IoT, P, false, 3>(x, grad_out, tab, twid, lamv, y_scratch, grad_x, grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad, pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev, otf);
        case 5: return launch_bwd_kh<IoT, P, false, 5>(x, grad_out, tab, twid, lamv, y_scratch, grad_x, grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad, pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev, otf);
        case 7: return launch_bwd_kh<IoT, P, false, 7>(x, grad_out, tab, twid, lamv, y_scratch, grad_x, grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad, pad_mode, batch_kernels, need_x, need_k, need_b, stream, dev, otf);
        default: return cudaErrorInvalidValue;
        }
    });
}

} // namespace converse2d::half_training::mixed_detail
#endif
