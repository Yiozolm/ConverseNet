// Single-pass SMEM-fused launches of the s=1 fixed filter (fixed_filter_launch.h),
// using standard cuFFTDx default XY transposition. Covers ZSplit packed-row-pair
// SMEM fusion (36x36, 64x64, 100x100, 32x40, 64x96, 64x128, 80x80, 96x64,
// 96x96, 96x128, 128x64, 128x96, 128x128) and generic loop fusion (128x256).
// No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_infer.h"

#include <climits>
#include <cstdint>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../core/cufftdx_s1.cuh"

#ifndef CONVERSE2D_FIXED_FILTER_SM
#define CONVERSE2D_FIXED_FILTER_SM 800
#endif

namespace converse2d::fixed_filter {
namespace {
namespace dx = converse2d::dx;
constexpr unsigned ARCH = CONVERSE2D_FIXED_FILTER_SM;

template <class FusedBase, unsigned PS, unsigned SM_CC = ARCH>
struct FusedZSplitClean : FusedBase {
    static constexpr unsigned PS_ = PS;
    static constexpr unsigned HH = cufftdx::size_of<typename FusedBase::ColF>::value;
    static constexpr unsigned WW = cufftdx::size_of<typename FusedBase::RowF>::value;
    static_assert(PS >= FusedBase::WH && 2 * PS >= WW, "Z rows must fit two pitches");
    static_assert(FusedBase::TX % 2 == 0, "row parity must be threadIdx.x parity");
    static constexpr unsigned buf_bytes =
        dx::round16(dx::umax(dx::umax(HH * PS * 8u, HH * WW * 4u), FusedBase::work_bytes));
    static constexpr unsigned tap_bytes = dx::round16(FusedBase::WH * 7u * 8u);
    static constexpr unsigned total_bytes = buf_bytes + tap_bytes;
    __host__ __device__ static constexpr unsigned min_blocks_for(unsigned sm_cc, bool taps) {
        constexpr unsigned warp_threads = ((FusedBase::threads + 31u) / 32u) * 32u;
        const unsigned fit_smem = dx::arch_optin_smem(sm_cc) / total_bytes;
        const unsigned fit_thr = dx::arch_max_threads_per_sm(sm_cc) / warp_threads;
        const unsigned est_regs = 44u + 2u * FusedBase::storage + (taps ? 0u : 8u);
        const unsigned fit_reg = 65536u / (warp_threads * ((est_regs + 7u) / 8u * 8u));
        const unsigned fit_st = fit_smem < fit_thr ? fit_smem : fit_thr;
        const unsigned fit = fit_st < fit_reg ? fit_st : fit_reg;
        return fit >= 3u ? 3u : (fit >= 2u ? 2u : 1u);
    }
    [[maybe_unused]] static constexpr unsigned sm_cc = SM_CC;
};

template <class P, bool BATCH_KERNELS, bool TAPS, int KH = 3>
#ifdef __CUDA_ARCH__
__global__ void __launch_bounds__(P::threads, P::min_blocks_for(__CUDA_ARCH__, TAPS))
#else
__global__ void __launch_bounds__(P::threads, P::min_blocks_for(P::sm_cc, TAPS))
#endif
    fused_pairs_zsplit_clean(const float *__restrict__ x, const float2 *__restrict__ gt,
                             float *__restrict__ out, unsigned channels, const dx::FusedTaps tp) {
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
    const unsigned plane = blockIdx.x;
    const unsigned gplane = BATCH_KERNELS ? plane : plane % channels;
    const float4 *xp = reinterpret_cast<const float4 *>(x + static_cast<size_t>(plane) * H * W);
    float4 *op = reinterpret_cast<float4 *>(out + static_cast<size_t>(plane) * H * W);
    const unsigned t = threadIdx.x, j = threadIdx.y, tid = t + j * TX;
    C reg[P::storage];

    if constexpr (TAPS) {
        float2 *stab = reinterpret_cast<float2 *>(smem + P::buf_bytes);
        const float2 *gtab = tp.tab + static_cast<size_t>(gplane) * WH * KH;
        for (unsigned e = tid; e < WH * KH; e += P::threads)
            stab[e] = __ldg(gtab + e);
    }
    for (unsigned e = tid; e < H * W / 4; e += P::threads)
        reinterpret_cast<float4 *>(real)[e] = xp[e];
    __syncthreads();

    const bool pair = j < P::PAIRS;
    for (unsigned i = 0; i < RowF::elements_per_thread; ++i) {
        const unsigned w = t + i * TX;
        reg[i] = pair ? C{real[2 * j * W + w], real[(2 * j + 1) * W + w]} : C{0.f, 0.f};
    }
    __syncthreads();
    RowF().execute(reg, work);
    __syncthreads();
    C *zrow = spectrum + 2 * j * PS;
    if (pair)
        for (unsigned i = 0; i < RowF::elements_per_thread; ++i)
            zrow[t + i * TX] = reg[i];
    __syncthreads();

    const bool column = j < WH;
    const unsigned mv = j == 0 ? 0 : W - j;
    const bool odd = t & 1u;
    const C *zp = spectrum + (t >> 1) * 2 * PS;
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
        if constexpr (TAPS) {
            const float2 *stab = reinterpret_cast<const float2 *>(smem + P::buf_bytes);
            const float lam = __ldg(tp.lamv + (gplane % channels));
            dx::apply_taps_column<H, ColF::elements_per_thread, TX, KH>(
                reg, stab + j * KH, tp.twid, lam, tp.inv_hw);
        } else {
            const C *g = reinterpret_cast<const C *>(gt) +
                         (static_cast<size_t>(gplane) * WH + j) * H;
            for (unsigned i = 0; i < ColF::elements_per_thread; ++i)
                reg[i] = dx::cmul(reg[i], g[t + i * TX]);
        }
    }
    ColI().execute(reg, work);
    __syncthreads();
    if (column)
        for (unsigned i = 0; i < ColI::elements_per_thread; ++i)
            spectrum[(t + i * TX) * PS + j] = reg[i];
    __syncthreads();

    for (unsigned i = 0; i < RowI::elements_per_thread; ++i) {
        const unsigned k = t + i * TX;
        C z{0.f, 0.f};
        if (pair) {
            if (k <= W / 2) {
                C a = zrow[k], b = zrow[PS + k];
                if (k == 0 || k == W / 2)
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
    if (pair)
        for (unsigned i = 0; i < RowI::elements_per_thread; ++i) {
            const unsigned w = t + i * TX;
            real[2 * j * W + w] = reg[i].x;
            real[(2 * j + 1) * W + w] = reg[i].y;
        }
    __syncthreads();
    for (unsigned e = tid; e < H * W / 4; e += P::threads)
        op[e] = reinterpret_cast<const float4 *>(real)[e];
}

using ZSplit36 = FusedZSplitClean<dx::FusedPairs<36, 36, 6, 6, 19, ARCH>, 21>;
using ZSplit64 = FusedZSplitClean<dx::FusedPairs<64, 64, 8, 8, 33, ARCH>, 35>;
using ZSplit100 = FusedZSplitClean<dx::FusedPairs<100, 100, 10, 10, 51, ARCH>, 53>;
using ZSplit32x40 = FusedZSplitClean<dx::FusedPairs<32, 40, 8, 10, 21, ARCH>, 23>;
using ZSplit64x96 = FusedZSplitClean<dx::FusedPairs<64, 96, 8, 12, 49, ARCH>, 51>;
using ZSplit64x128 = FusedZSplitClean<dx::FusedPairs<64, 128, 8, 16, 65, ARCH>, 67>;
using ZSplit80x80 = FusedZSplitClean<dx::FusedPairs<80, 80, 10, 10, 41, ARCH>, 43>;
using ZSplit96x64 = FusedZSplitClean<dx::FusedPairs<96, 64, 12, 8, 48, ARCH>, 35>;
using ZSplit96 = FusedZSplitClean<dx::FusedPairs<96, 96, 12, 12, 49, ARCH>, 51>;
using ZSplit96x128 = FusedZSplitClean<dx::FusedPairs<96, 128, 12, 16, 65, ARCH>, 67>;
using ZSplit128x64 = FusedZSplitClean<dx::FusedPairs<128, 64, 16, 8, 64, ARCH>, 35>;
using ZSplit128x96 = FusedZSplitClean<dx::FusedPairs<128, 96, 16, 12, 64, ARCH>, 51>;
using ZSplit128 = FusedZSplitClean<dx::FusedPairs<128, 128, 16, 16, 65, ARCH>, 67>;

template <class Result, class Visitor>
Result visit_zsplit(int64_t H, int64_t W, Result fallback, Visitor visit) {
    if (H == 36 && W == 36) return visit(ZSplit36{});
    if (H == 64 && W == 64) return visit(ZSplit64{});
    if (H == 100 && W == 100) return visit(ZSplit100{});
    if (H == 32 && W == 40) return visit(ZSplit32x40{});
    if (H == 64 && W == 96) return visit(ZSplit64x96{});
    if (H == 64 && W == 128) return visit(ZSplit64x128{});
    if (H == 80 && W == 80) return visit(ZSplit80x80{});
    if (H == 96 && W == 64) return visit(ZSplit96x64{});
    if (H == 96 && W == 96) return visit(ZSplit96{});
    if (H == 96 && W == 128) return visit(ZSplit96x128{});
    if (H == 128 && W == 64) return visit(ZSplit128x64{});
    if (H == 128 && W == 96) return visit(ZSplit128x96{});
    if (H == 128 && W == 128) return visit(ZSplit128{});
    return fallback;
}

dx::FusedTaps make_taps(const TapTables *taps, int64_t h, int64_t w) {
    dx::FusedTaps tp;
    if (taps) {
        tp.tab = static_cast<const float2 *>(taps->tab);
        tp.twid = static_cast<const float2 *>(taps->twid);
        tp.lamv = taps->lamv;
        tp.inv_hw = static_cast<float>(1.0 / (static_cast<double>(h) * static_cast<double>(w)));
    }
    return tp;
}

template <class P, int KH>
cudaError_t launch_zsplit_kh(const float *x, const void *gt, float *out,
                             int64_t planes, int64_t channels, int64_t h,
                             int64_t w, bool batch_kernels, cudaStream_t stream,
                             const TapTables *taps, int dev) {
    if (planes < 0 || planes > INT_MAX)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    const dx::FusedTaps tp = make_taps(taps, h, w);
    const unsigned smem = taps ? P::total_bytes : P::buf_bytes;
    cudaError_t error;
    auto kernel = taps
        ? (batch_kernels ? dx::configure_kernel<fused_pairs_zsplit_clean<P, true, true, KH>>(error, smem, stream, dev)
                         : dx::configure_kernel<fused_pairs_zsplit_clean<P, false, true, KH>>(error, smem, stream, dev))
        : (batch_kernels ? dx::configure_kernel<fused_pairs_zsplit_clean<P, true, false, 3>>(error, smem, stream, dev)
                         : dx::configure_kernel<fused_pairs_zsplit_clean<P, false, false, 3>>(error, smem, stream, dev));
    if (error)
        return error;
    kernel<<<static_cast<unsigned>(planes), dim3(P::TX, P::ColF::ffts_per_block),
             smem, stream>>>(x, static_cast<const float2 *>(gt), out,
                             static_cast<unsigned>(channels), tp);
    return cudaGetLastError();
}

template <class P>
cudaError_t launch_zsplit(const float *x, const void *gt, float *out,
                          int64_t planes, int64_t channels, int64_t h,
                          int64_t w, bool batch_kernels, cudaStream_t stream,
                          const TapTables *taps, int dev) {
    if (((reinterpret_cast<std::uintptr_t>(x) |
          reinterpret_cast<std::uintptr_t>(out)) & 15u) != 0u)
        return cudaErrorInvalidValue;
    const int kh = taps ? taps->kh : 3;
    switch (kh) {
    case 3: return launch_zsplit_kh<P, 3>(x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    case 5: return launch_zsplit_kh<P, 5>(x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    case 7: return launch_zsplit_kh<P, 7>(x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    default: return cudaErrorInvalidValue;
    }
}

template <class P, int KH>
cudaError_t launch_gen_kh(const float *x, const void *gt, float *out,
                          int64_t planes, int64_t channels, int64_t h,
                          int64_t w, bool batch_kernels, cudaStream_t stream,
                          const TapTables *taps, int dev) {
    if (planes < 0 || planes > INT_MAX)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    const dx::FusedTaps tp = make_taps(taps, h, w);
    cudaError_t error;
    auto kernel = taps
        ? (batch_kernels ? dx::configure_kernel<dx::fused_filter<P, true, true, KH>>(error, P::smem_bytes, stream, dev)
                         : dx::configure_kernel<dx::fused_filter<P, false, true, KH>>(error, P::smem_bytes, stream, dev))
        : (batch_kernels ? dx::configure_kernel<dx::fused_filter<P, true, false, 3>>(error, P::smem_bytes, stream, dev)
                         : dx::configure_kernel<dx::fused_filter<P, false, false, 3>>(error, P::smem_bytes, stream, dev));
    if (error)
        return error;
    kernel<<<static_cast<unsigned>(planes), dim3(P::TX, P::ColF::ffts_per_block),
             P::smem_bytes, stream>>>(x, static_cast<const float2 *>(gt), out,
                                      static_cast<unsigned>(channels), tp);
    return cudaGetLastError();
}

template <class P>
cudaError_t launch_gen(const float *x, const void *gt, float *out,
                       int64_t planes, int64_t channels, int64_t h, int64_t w,
                       bool batch_kernels, cudaStream_t stream,
                       const TapTables *taps, int dev) {
    const int kh = taps ? taps->kh : 3;
    switch (kh) {
    case 3: return launch_gen_kh<P, 3>(x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    case 5: return launch_gen_kh<P, 5>(x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    case 7: return launch_gen_kh<P, 7>(x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace

int64_t fused_smem(int64_t h, int64_t w, bool use_taps) {
    return visit_zsplit(h, w, int64_t{0}, [use_taps](auto shape) {
        using P = decltype(shape);
        return static_cast<int64_t>(use_taps ? P::total_bytes : P::buf_bytes);
    });
}

cudaError_t launch_fused(const float *x, const void *gt, float *out,
                         int64_t planes, int64_t channels, int64_t h,
                         int64_t w, bool batch_kernels, cudaStream_t stream,
                         const TapTables *taps, int dev) {
    return visit_zsplit(h, w, cudaErrorInvalidValue, [&](auto shape) {
        return launch_zsplit<decltype(shape)>(
            x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    });
}

int64_t fused_gen_smem(int64_t h, int64_t w) {
    return dx::visit_fused_gen<ARCH>(h, w, int64_t{0}, [](auto shape) {
        return static_cast<int64_t>(decltype(shape)::smem_bytes);
    });
}

cudaError_t launch_fused_gen(const float *x, const void *gt, float *out,
                             int64_t planes, int64_t channels, int64_t h,
                             int64_t w, bool batch_kernels, cudaStream_t stream,
                             const TapTables *taps, int dev) {
    return dx::visit_fused_gen<ARCH>(h, w, cudaErrorInvalidValue, [&](auto shape) {
        return launch_gen<decltype(shape)>(
            x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    });
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
int64_t fused_smem(int64_t, int64_t, bool) { return 0; }
cudaError_t launch_fused(const float *, const void *, float *, int64_t, int64_t,
                         int64_t, int64_t, bool, cudaStream_t,
                         const TapTables *, int) {
    return cudaErrorNotSupported;
}
int64_t fused_gen_smem(int64_t, int64_t) { return 0; }
cudaError_t launch_fused_gen(const float *, const void *, float *, int64_t,
                             int64_t, int64_t, int64_t, bool, cudaStream_t,
                             const TapTables *, int) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
