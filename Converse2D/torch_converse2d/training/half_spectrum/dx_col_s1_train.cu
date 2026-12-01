#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "dx_col_s1_train.h"

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../inference/dx_s1_kernels.cuh"
#include "dx_s1_train.h"
#include "pad_ops.cuh"
#include "tap_gradient.cuh"

#include <climits>

#ifndef CONVERSE2D_DX_ARCH
#ifdef CONVERSE2D_FIXED_FILTER_SM
#define CONVERSE2D_DX_ARCH CONVERSE2D_FIXED_FILTER_SM
#else
#define CONVERSE2D_DX_ARCH 800
#endif
#endif

namespace converse2d::half_training {
namespace {
namespace dx = converse2d::dx;

template <class ColBase>
struct TrainCol : ColBase {
    using ColF = typename ColBase::ColF;
    static constexpr unsigned H = ColBase::height, F = ColF::ffts_per_block;
    static constexpr unsigned EPT = ColF::elements_per_thread;
    static constexpr unsigned turns = EPT % 4 == 0 && H % 4 == 0 ? 4
                                    : EPT % 2 == 0 && H % 2 == 0 ? 2 : 1;
    static constexpr unsigned TW_N = H / turns;
    static constexpr unsigned red_bytes = dx::round16(F * ColBase::TX * 7u * 8u) +
                                           dx::round16(ColBase::threads * 8u);
    static constexpr unsigned work_bytes = dx::umax(ColBase::smem_bytes, red_bytes);
    static constexpr unsigned tap_bytes = dx::round16(F * 7u * 8u);
    static constexpr unsigned twid_bytes = dx::round16(TW_N * 8u);
    static constexpr unsigned fwd_smem = work_bytes + tap_bytes + twid_bytes;
    static constexpr unsigned bwd_dual_smem = fwd_smem + ColBase::tile_bytes;
    static constexpr unsigned bwd_single_smem = fwd_smem;

    __host__ __device__ static constexpr unsigned min_blocks(unsigned arch, unsigned smem, unsigned base_regs) {
        if constexpr (dx::column_fft_factor(H) != 0 || EPT >= 16)
            return 1;
        return dx::column_min_blocks(arch, ColBase::threads, smem,
                                     base_regs + 4u * ColBase::storage);
    }
};

struct ColumnArgs {
    void *u, *y;
    const float2 *tab, *twid;
    const float *lam;
    float2 *grad_tab;
    double *grad_lam;
    int64_t first;
    unsigned channels, W, half, pitch;
    float inv_hw, inv_w;
    bool batch_kernels, need_x;
};

template <class P, bool Store>
__device__ __forceinline__ void tile_io(typename P::complex_type *buf,
                                       typename P::complex_type *tile,
                                       unsigned tid, unsigned v0,
                                       unsigned valid_f, unsigned pitch, float inv_w = 0.f) {
    using C = typename P::complex_type;
    constexpr unsigned F = P::F;
    if (valid_f == F && (reinterpret_cast<uintptr_t>(buf) & 15u) == 0u) {
#pragma unroll
        for (unsigned e = tid; e < P::H * (F / 2); e += P::threads) {
            const unsigned u = e / (F / 2), f = 2 * (e % (F / 2));
            auto *pair = reinterpret_cast<float4 *>(buf + static_cast<size_t>(u) * pitch + v0 + f);
            auto *values = tile + u * P::PADF + f;
            if constexpr (Store) {
                const C a = values[0], b = values[1];
                const float4 row = *pair;
                *pair = make_float4(fmaf(inv_w, row.x, a.x), fmaf(inv_w, row.y, a.y),
                                    fmaf(inv_w, row.z, b.x), fmaf(inv_w, row.w, b.y));
            } else {
                const float4 z = *pair;
                values[0] = C{z.x, z.y};
                values[1] = C{z.z, z.w};
            }
        }
    } else {
#pragma unroll
        for (unsigned e = tid; e < P::H * F; e += P::threads) {
            const unsigned u = e / F, f = e % F;
            if (f < valid_f) {
                auto &z = buf[static_cast<size_t>(u) * pitch + v0 + f];
                auto &t = tile[u * P::PADF + f];
                if constexpr (Store)
                    z = C{fmaf(inv_w, z.x, t.x), fmaf(inv_w, z.y, t.y)};
                else
                    t = z;
            }
        }
    }
}

template <class P>
__device__ __forceinline__ void load_column(typename P::complex_type *reg,
                                           typename P::complex_type *buf,
                                           typename P::complex_type *tile,
                                           unsigned tid, unsigned tx, unsigned lane,
                                           unsigned v0, unsigned valid_f, unsigned pitch) {
    using C = typename P::complex_type;
    tile_io<P, false>(buf, tile, tid, v0, valid_f, pitch);
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < P::EPT; ++i)
        reg[i] = lane < valid_f ? tile[(tx + i * P::TX) * P::PADF + lane] : C{0.f, 0.f};
    __syncthreads();
}

template <class P>
__device__ __forceinline__ void store_column(const typename P::complex_type *reg,
                                            typename P::complex_type *buf,
                                            typename P::complex_type *tile,
                                            unsigned tid, unsigned tx, unsigned lane,
                                            unsigned v0, unsigned valid_f, unsigned pitch,
                                            float inv_w) {
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < P::EPT; ++i)
        tile[(tx + i * P::TX) * P::PADF + lane] = reg[i];
    __syncthreads();
    tile_io<P, true>(buf, tile, tid, v0, valid_f, pitch, inv_w);
}

template <class P, int KH>
__device__ __forceinline__ void load_tables(const ColumnArgs &a, float2 *stab,
                                           float2 *stwid, unsigned tid, int64_t channel,
                                           int64_t plane, unsigned v0, unsigned valid_f) {
    const auto table_plane = a.batch_kernels ? plane : channel;
    const auto *tab = a.tab + (table_plane * a.half + v0) * KH;
    for (unsigned e = tid; e < valid_f * KH; e += P::threads)
        stab[e] = tab[e];
    for (unsigned e = tid; e < P::TW_N; e += P::threads)
        stwid[e] = a.twid[e];
}

template <class P>
__device__ __forceinline__ float2 twiddle(const float2 *stwid, unsigned tx, unsigned i) {
    constexpr unsigned period = P::EPT / P::turns;
    const float2 t = stwid[tx + (i % period) * P::TX];
    if constexpr (P::turns == 4) {
        switch (i / period) {
        case 1: return make_float2(t.y, -t.x);
        case 2: return make_float2(-t.x, -t.y);
        case 3: return make_float2(-t.y, t.x);
        }
    } else if constexpr (P::turns == 2) {
        if (i >= period)
            return make_float2(-t.x, -t.y);
    }
    return t;
}

template <class P, int KH>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::min_blocks(__CUDA_ARCH__, P::fwd_smem, 64))
#else
__global__ void __launch_bounds__(P::threads)
#endif
col_s1_train_fwd_kernel(ColumnArgs a) {
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    extern __shared__ __align__(16) unsigned char smem[];
    auto *tile = reinterpret_cast<C *>(smem);
    auto *stab = reinterpret_cast<float2 *>(smem + P::work_bytes);
    auto *stwid = reinterpret_cast<float2 *>(smem + P::work_bytes + P::tap_bytes);
    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
    const unsigned v0 = blockIdx.x * P::F;
    const unsigned valid_f = min(P::F, a.half - v0);
    const int64_t plane = a.first + blockIdx.y, channel = plane % a.channels;
    auto *zp = static_cast<C *>(a.u) + static_cast<size_t>(blockIdx.y) * P::H * a.pitch;
    load_tables<P, KH>(a, stab, stwid, tid, channel, plane, v0, valid_f);
    C reg[P::storage];
    load_column<P>(reg, zp, tile, tid, tx, f_lane, v0, valid_f, a.pitch);
    ColF().execute(reg, smem);
    if (f_lane < valid_f) {
        float2 ctab[KH];
#pragma unroll
        for (int k = 0; k < KH; ++k)
            ctab[k] = stab[f_lane * KH + k];
        const float lam = a.lam[channel];
#pragma unroll
        for (unsigned i = 0; i < P::EPT; ++i) {
            const float2 fb = dx::eval_taps<KH>(ctab, twiddle<P>(stwid, tx, i));
            const float r = a.inv_hw / fmaf(fb.x, fb.x, fmaf(fb.y, fb.y, lam));
            // Transform only the correction G - 1. The identity term already
            // exists in zp and can skip the column FFT round trip.
            const float real = fmaf(-fb.x, fb.x, fmaf(-fb.y, fb.y, fb.x));
            reg[i] = dx::cmul(reg[i], C{real * r, -fb.y * r});
        }
    }
    ColI().execute(reg, smem);
    // This term skips both column FFTs, so only the row C2R contributes
    // its unnormalized factor W.
    store_column<P>(reg, zp, tile, tid, tx, f_lane, v0, valid_f, a.pitch, a.inv_w);
}

template <class P, int KH>
__device__ __forceinline__ void reduce_gradients(
    const ColumnArgs &a, unsigned char *work, const float2 (&gt_acc)[KH],
    double gd_sum, unsigned tid, unsigned v0, unsigned valid_f, int64_t plane, int64_t channel) {
    auto *s_gt = reinterpret_cast<float2 *>(work);
    auto *s_gd = reinterpret_cast<double *>(work + dx::round16(P::F * P::TX * 7u * 8u));
    __syncthreads();
    if (a.grad_tab) {
#pragma unroll
        for (int m = 0; m < KH; ++m)
            s_gt[tid * KH + m] = gt_acc[m];
    }
    if (a.grad_lam)
        s_gd[tid] = gd_sum;
    __syncthreads();
    if (a.grad_tab) {
        for (unsigned e = tid; e < valid_f * KH; e += P::threads) {
            const unsigned f = e / KH, m = e % KH;
            float2 sum{0.f, 0.f};
#pragma unroll 1
            for (unsigned tx = 0; tx < P::TX; ++tx) {
                const float2 t = s_gt[(f * P::TX + tx) * KH + m];
                sum.x += t.x;
                sum.y += t.y;
            }
            a.grad_tab[(plane * a.half + v0 + f) * KH + m] = sum;
        }
    }
    if (a.grad_lam && tid < 32) {
        static_assert(P::threads >= 32);
        double sum = 0.0;
#pragma unroll
        for (unsigned i = tid; i < P::threads; i += 32)
            sum += s_gd[i];
#pragma unroll
        for (unsigned d = 16; d > 0; d /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (tid == 0)
            a.grad_lam[((plane / a.channels) * gridDim.x + blockIdx.x) * a.channels + channel] = sum;
    }
    __syncthreads();
}

template <class P, bool Dual, int KH>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(
    P::threads, P::min_blocks(__CUDA_ARCH__, Dual ? P::bwd_dual_smem : P::bwd_single_smem, 96))
#else
__global__ void __launch_bounds__(P::threads)
#endif
col_s1_train_bwd_kernel(ColumnArgs a) {
    using ColF = typename P::ColF;
    using ColI = typename P::ColI;
    using C = typename P::complex_type;
    extern __shared__ __align__(16) unsigned char smem[];
    auto *tile = reinterpret_cast<C *>(smem);
    auto *y_tile = reinterpret_cast<C *>(smem + P::work_bytes);
    auto *stab = reinterpret_cast<float2 *>(smem + P::work_bytes + (Dual ? P::tile_bytes : 0));
    auto *stwid = reinterpret_cast<float2 *>(stab + P::tap_bytes / sizeof(float2));
    const unsigned tid = dx::column_tid<ColF>();
    const unsigned tx = tid % P::TX, f_lane = tid / P::TX;
    const unsigned v0 = blockIdx.x * P::F, v = v0 + f_lane;
    const unsigned valid_f = min(P::F, a.half - v0);
    const bool active = f_lane < valid_f;
    const int64_t plane = a.first + blockIdx.y, channel = plane % a.channels;
    const size_t offset = static_cast<size_t>(blockIdx.y) * P::H * a.pitch;
    auto *up = static_cast<C *>(a.u) + offset;
    auto *yp = a.y ? static_cast<C *>(a.y) + offset : nullptr;
    load_tables<P, KH>(a, stab, stwid, tid, channel, plane, v0, valid_f);
    C reg[P::storage];
    if (yp) {
        load_column<P>(reg, yp, tile, tid, tx, f_lane, v0, valid_f, a.pitch);
        ColF().execute(reg, smem);
        __syncthreads();
        if (active) {
#pragma unroll
            for (unsigned i = 0; i < P::EPT; ++i) {
                const unsigned u = tx + i * P::TX;
                if constexpr (Dual)
                    y_tile[u * P::PADF + f_lane] = reg[i];
                else
                    yp[static_cast<size_t>(u) * a.pitch + v] = reg[i];
            }
        }
    }
    load_column<P>(reg, up, tile, tid, tx, f_lane, v0, valid_f, a.pitch);
    ColF().execute(reg, smem);
    {
        float2 gt_acc[KH]{};
        double gd_sum = 0.0;
        if (active) {
            float2 ctab[KH];
#pragma unroll
            for (int k = 0; k < KH; ++k)
                ctab[k] = stab[f_lane * KH + k];
            const float lam = a.lam[channel];
            const float mult = v == 0u || 2u * v == a.W ? 1.0f : 2.0f;
#pragma unroll
            for (unsigned i = 0; i < P::EPT; ++i) {
                const unsigned u = tx + i * P::TX;
                const float2 t = twiddle<P>(stwid, tx, i);
                const float2 kv = dx::eval_taps<KH>(ctab, t);
                const float inv_d = 1.0f / fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, lam));
                const C g{reg[i].x * a.inv_hw, reg[i].y * a.inv_hw};
                const C kg{fmaf(kv.x, g.x, -kv.y * g.y), fmaf(kv.x, g.y, kv.y * g.x)};
                const C rt{kg.x * inv_d, kg.y * inv_d};
                // The g term of rt + (g - conj(kv) * rt) bypasses the column
                // FFTs, as in forward. Carry only (1 - conj(kv)) * rt.
                const float one_minus_k = 1.0f - kv.x;
                reg[i] = C{fmaf(one_minus_k, rt.x, -kv.y * rt.y),
                           fmaf(one_minus_k, rt.y, kv.y * rt.x)};
                if (yp) {
                    const C y = Dual ? y_tile[u * P::PADF + f_lane]
                                     : yp[static_cast<size_t>(u) * a.pitch + v];
                    const C ky{fmaf(kv.x, y.x, -kv.y * y.y), fmaf(kv.x, y.y, kv.y * y.x)};
                    const C q{(y.x - ky.x) * inv_d, (y.y - ky.y) * inv_d};
                    const C r{rt.x * mult, rt.y * mult};
                    const float gd = -fmaf(r.x, q.x, r.y * q.y);
                    if (a.grad_lam)
                        gd_sum += static_cast<double>(gd);
                    if (a.grad_tab) {
                        const C gm{g.x * mult, g.y * mult};
                        const float gr = fmaf(2.0f * gd, kv.x,
                                              fmaf(gm.x, q.x, gm.y * q.y) -
                                              fmaf(y.x, r.x, y.y * r.y));
                        const float gi = fmaf(2.0f * gd, kv.y,
                                              fmaf(gm.x, q.y, -gm.y * q.x) -
                                              fmaf(y.x, r.y, -y.y * r.x));
                        accumulate_tap_gradient(gt_acc, t, gr, gi);
                    }
                }
            }
        }
        if (yp)
            reduce_gradients<P>(a, smem, gt_acc, gd_sum, tid, v0, valid_f, plane, channel);
    }
    if (!a.need_x)
        return;
    ColI().execute(reg, smem);
    store_column<P>(reg, up, tile, tid, tx, f_lane, v0, valid_f, a.pitch, a.inv_w);
}

template <unsigned H, unsigned EPT, unsigned F>
using Shape = TrainCol<dx::Column<H, EPT, F, CONVERSE2D_DX_ARCH>>;

template <class Result, class Visitor>
Result visit_height(int64_t H, Result fallback, Visitor visit) {
    switch (H) {
    case 9: return visit(Shape<9, 9, 32>{});
    case 16: return visit(Shape<16, 4, 32>{});
    case 32: return visit(Shape<32, 8, 16>{});
    case 33: return visit(Shape<33, 33, 32>{});
    case 48: return visit(Shape<48, 6, 16>{});
    case 64: return visit(Shape<64, 8, 16>{});
    case 96: return visit(Shape<96, 24, 16>{});
    case 100: return visit(Shape<100, 10, 8>{});
    case 128: return visit(Shape<128, 8, 8>{});
    case 132: return visit(Shape<132, 12, 8>{});
    case 144: return visit(Shape<144, 12, 8>{});
    case 192: return visit(Shape<192, 12, 8>{});
    case 196: return visit(Shape<196, 14, 8>{});
    case 200: return visit(Shape<200, 10, 8>{});
    case 256: return visit(Shape<256, 8, 8>{});
    case 260: return visit(Shape<260, 20, 8>{});
    case 264: return visit(Shape<264, 12, 8>{});
    case 288: return visit(Shape<288, 12, 8>{});
    case 300: return visit(Shape<300, 12, 8>{});
    case 384: return visit(Shape<384, 12, 8>{});
    case 512: return visit(Shape<512, 8, 4>{});
    case 516: return visit(Shape<516, 12, 4>{});
    case 520: return visit(Shape<520, 20, 4>{});
    case 576: return visit(Shape<576, 24, 4>{});
    case 768: return visit(Shape<768, 24, 4>{});
    case 1024: return visit(Shape<1024, 16, 4>{});
    case 1536: return visit(Shape<1536, 24, 2>{});
    case 2048: return visit(Shape<2048, 16, 2>{});
    default: return fallback;
    }
}

template <class Visitor>
cudaError_t visit_taps(int kh, Visitor visit) {
    switch (kh) {
    case 3: return visit(std::integral_constant<int, 3>{});
    case 5: return visit(std::integral_constant<int, 5>{});
    case 7: return visit(std::integral_constant<int, 7>{});
    default: return cudaErrorInvalidValue;
    }
}

// 64 KiB is the smallest opt-in limit of the supported GPU architectures.
template <class P>
constexpr bool needs_single_variant = P::bwd_dual_smem + 1024 > 64 * 1024;

template <class P, int KH>
cudaError_t configure(bool backward, bool dual, cudaStream_t stream, int dev) {
    if (!backward)
        return dx::configure_smem<col_s1_train_fwd_kernel<P, KH>>(P::fwd_smem, stream, dev);
    if constexpr (needs_single_variant<P>) {
        if (!dual)
            return dx::configure_smem<col_s1_train_bwd_kernel<P, false, KH>>(
                P::bwd_single_smem, stream, dev);
    }
    return dx::configure_smem<col_s1_train_bwd_kernel<P, true, KH>>(
        P::bwd_dual_smem, stream, dev);
}

ColumnArgs column_args(const DxColS1TrainArgs &a) {
    const auto half = static_cast<unsigned>(a.W / 2 + 1);
    return {a.u, a.y, static_cast<const float2 *>(a.tab), static_cast<const float2 *>(a.twid),
            a.lam, static_cast<float2 *>(a.grad_tab_partials), a.grad_lam_partials,
            a.first, static_cast<unsigned>(a.channels), static_cast<unsigned>(a.W),
            half, (half + 7u) / 8u * 8u,
            static_cast<float>(1.0 / (static_cast<double>(a.H) * a.W)),
            static_cast<float>(1.0 / static_cast<double>(a.W)),
            a.batch_kernels, a.need_x};
}

template <class P, bool Backward, int KH>
cudaError_t launch(const DxColS1TrainArgs &a, bool dual, cudaStream_t stream) {
    const auto args = column_args(a);
    const dim3 grid((args.half + P::F - 1) / P::F, static_cast<unsigned>(a.count));
    if constexpr (!Backward) {
        col_s1_train_fwd_kernel<P, KH><<<grid, P::block_dim, P::fwd_smem, stream>>>(args);
    } else {
        if constexpr (needs_single_variant<P>) {
            if (!dual) {
                col_s1_train_bwd_kernel<P, false, KH>
                    <<<grid, P::block_dim, P::bwd_single_smem, stream>>>(args);
                return cudaGetLastError();
            }
        }
        col_s1_train_bwd_kernel<P, true, KH>
            <<<grid, P::block_dim, P::bwd_dual_smem, stream>>>(args);
    }
    return cudaGetLastError();
}

enum class SpatialPass { Pad, Crop, Embed, Fold };

template <SpatialPass Pass>
__global__ void spatial_pass(const float *x, float *out, int64_t count, DxColPadding p) {
    constexpr bool padded_out = Pass == SpatialPass::Pad || Pass == SpatialPass::Embed;
    const unsigned H = p.H0 + 2 * p.pad, W = p.W0 + 2 * p.pad;
    const unsigned h_out = padded_out ? H : p.H0, w_out = padded_out ? W : p.W0;
    const int64_t plane_size = static_cast<int64_t>(h_out) * w_out;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count * plane_size; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t plane = i / plane_size;
        const auto r = static_cast<unsigned>((i % plane_size) / w_out);
        const auto c = static_cast<unsigned>(i % w_out);
        constexpr bool zero_pad = Pass == SpatialPass::Embed;
        if constexpr (padded_out) {
            const float *src = x + plane * p.H0 * p.W0;
            out[i] = load_padded_sample(src, r, c, p.H0, p.W0, p.pad, zero_pad ? 3 : p.mode);
        } else {
            const float *src = x + plane * H * W;
            if constexpr (Pass == SpatialPass::Crop)
                out[i] = src[static_cast<size_t>(r + p.pad) * W + c + p.pad];
            else
                out[i] = fold_padded_grad(src, r, c, p.H0, p.W0, W, p.pad, p.mode);
        }
    }
}

template <SpatialPass Pass>
cudaError_t launch_spatial(const float *x, float *out, int64_t count,
                           DxColPadding p, cudaStream_t stream) {
    constexpr bool padded_out = Pass == SpatialPass::Pad || Pass == SpatialPass::Embed;
    const unsigned h = p.H0 + (padded_out ? 2 * p.pad : 0);
    const unsigned w = p.W0 + (padded_out ? 2 * p.pad : 0);
    constexpr unsigned threads = 256;
    const int64_t blocks = (count * h * w + threads - 1) / threads;
    spatial_pass<Pass><<<static_cast<unsigned>(blocks < 65535 ? blocks : 65535),
                         threads, 0, stream>>>(x, out, count, p);
    return cudaGetLastError();
}
} // namespace

bool dx_col_s1_train_supported(int64_t H, int64_t W0, int64_t pad, int pad_mode,
                               int64_t kh, int dev) {
    if (kh != 3 && kh != 5 && kh != 7)
        return false;
    if (pad < 0 || pad >= H / 2 || W0 <= 0 || W0 > INT_MAX - 2 * pad ||
        W0 + 2 * pad < 2 || pad_mode < 0 || pad_mode > 3)
        return false;
    const auto max_smem = static_cast<unsigned>(max_optin_smem_bytes(dev));
    return visit_height(H, false, [=](auto shape) {
        return decltype(shape)::bwd_single_smem + 1024 <= max_smem;
    });
}

int64_t dx_col_s1_train_groups(int64_t H, int64_t W) {
    return visit_height(H, int64_t{0}, [=](auto shape) {
        return (W / 2 + decltype(shape)::F) / decltype(shape)::F;
    });
}

bool dx_col_s1_train_dual_smem(int64_t H, int dev) {
    const auto max_smem = static_cast<unsigned>(max_optin_smem_bytes(dev));
    return visit_height(H, false, [=](auto shape) {
        return decltype(shape)::bwd_dual_smem + 1024 <= max_smem;
    });
}

cudaError_t configure_dx_col_s1_train(int64_t H, int kh, bool backward,
                                      bool dual_smem, cudaStream_t stream, int dev) {
    return visit_height(H, cudaErrorInvalidValue, [&](auto shape) {
        return visit_taps(kh, [&](auto taps) {
            return configure<decltype(shape), decltype(taps)::value>(backward, dual_smem, stream, dev);
        });
    });
}

cudaError_t launch_dx_col_s1_train_forward(const DxColS1TrainArgs &args,
                                           int kh, cudaStream_t stream) {
    return visit_height(args.H, cudaErrorInvalidValue, [&](auto shape) {
        return visit_taps(kh, [&](auto taps) {
            return launch<decltype(shape), false, decltype(taps)::value>(args, false, stream);
        });
    });
}

cudaError_t launch_dx_col_s1_train_backward(const DxColS1TrainArgs &args,
                                            int kh, bool dual_smem, cudaStream_t stream) {
    return visit_height(args.H, cudaErrorInvalidValue, [&](auto shape) {
        return visit_taps(kh, [&](auto taps) {
            return launch<decltype(shape), true, decltype(taps)::value>(args, dual_smem, stream);
        });
    });
}

cudaError_t launch_dx_col_pad2d(const float *x, float *out, int64_t count,
                               DxColPadding p, cudaStream_t stream) {
    return launch_spatial<SpatialPass::Pad>(x, out, count, p, stream);
}

cudaError_t launch_dx_col_crop2d(const float *x, float *out, int64_t count,
                                DxColPadding p, cudaStream_t stream) {
    return launch_spatial<SpatialPass::Crop>(x, out, count, p, stream);
}

cudaError_t launch_dx_col_zero_embed2d(const float *x, float *out, int64_t count,
                                      DxColPadding p, cudaStream_t stream) {
    return launch_spatial<SpatialPass::Embed>(x, out, count, p, stream);
}

cudaError_t launch_dx_col_fold_pad2d(const float *x, float *out, int64_t count,
                                    DxColPadding p, cudaStream_t stream) {
    return launch_spatial<SpatialPass::Fold>(x, out, count, p, stream);
}

} // namespace converse2d::half_training
#else
namespace converse2d::half_training {
bool dx_col_s1_train_supported(int64_t, int64_t, int64_t, int, int64_t, int) { return false; }
int64_t dx_col_s1_train_groups(int64_t, int64_t) { return 0; }
bool dx_col_s1_train_dual_smem(int64_t, int) { return false; }
cudaError_t configure_dx_col_s1_train(int64_t, int, bool, bool, cudaStream_t, int) {
    return cudaErrorNotSupported;
}
cudaError_t launch_dx_col_s1_train_forward(const DxColS1TrainArgs &, int, cudaStream_t) {
    return cudaErrorNotSupported;
}
cudaError_t launch_dx_col_s1_train_backward(const DxColS1TrainArgs &, int, bool, cudaStream_t) {
    return cudaErrorNotSupported;
}
cudaError_t launch_dx_col_pad2d(const float *, float *, int64_t, DxColPadding, cudaStream_t) {
    return cudaErrorNotSupported;
}
cudaError_t launch_dx_col_crop2d(const float *, float *, int64_t, DxColPadding, cudaStream_t) {
    return cudaErrorNotSupported;
}
cudaError_t launch_dx_col_zero_embed2d(const float *, float *, int64_t, DxColPadding, cudaStream_t) {
    return cudaErrorNotSupported;
}
cudaError_t launch_dx_col_fold_pad2d(const float *, float *, int64_t, DxColPadding, cudaStream_t) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::half_training
#endif
