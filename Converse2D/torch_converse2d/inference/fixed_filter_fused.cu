// Single-pass SMEM-fused launches of the s=1 fixed filter (fixed_filter_launch.h),
// using standard cuFFTDx default XY transposition (no X-only internal macro).
// Covers packed row pairs (36x36, 64x64, 100x100) and generic loop fusion
// (96x96, 128x128, 128x256), each supporting separable taps (kh in {3, 5, 7})
// and cached G^T. No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "fixed_filter_launch.h"

#include <climits>
#include <cstdint>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "fixed_filter_kernels.cuh"

namespace converse2d::fixed_filter {
namespace {
constexpr unsigned ARCH = CONVERSE2D_FIXED_FILTER_SM;

FusedTaps make_taps(const TapTables *taps, int64_t h, int64_t w) {
    FusedTaps tp;
    if (taps) {
        tp.tab = static_cast<const float2 *>(taps->tab);
        tp.twid = static_cast<const float2 *>(taps->twid);
        tp.lamv = taps->lamv;
        tp.inv_hw = static_cast<float>(1.0 / (static_cast<double>(h) * static_cast<double>(w)));
    }
    return tp;
}

template <unsigned N, unsigned EPT, unsigned FPB, int KH>
cudaError_t launch_zsplit_kh(const float *x, const void *gt, float *out,
                             int64_t planes, int64_t channels,
                             bool batch_kernels, cudaStream_t stream,
                             const TapTables *taps) {
    if (planes < 0 || planes > INT_MAX)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    if (((reinterpret_cast<std::uintptr_t>(x) |
          reinterpret_cast<std::uintptr_t>(out)) &
         15u) != 0u)
        return cudaErrorInvalidValue;
    constexpr unsigned PS = N / 2 + 3;
    using S = FusedZSplitShape<N, EPT, FPB, PS>;
    const FusedTaps tp = make_taps(taps, N, N);
    auto kernel = taps ? (batch_kernels ? fused_pairs_zsplit<N, EPT, FPB, PS, ARCH, true, true, KH>
                                        : fused_pairs_zsplit<N, EPT, FPB, PS, ARCH, false, true, KH>)
                       : (batch_kernels ? fused_pairs_zsplit<N, EPT, FPB, PS, ARCH, true, false, 3>
                                        : fused_pairs_zsplit<N, EPT, FPB, PS, ARCH, false, false, 3>);
    if (const cudaError_t error =
            configure_smem_ptr(reinterpret_cast<const void *>(kernel), S::smem_bytes))
        return error;
    kernel<<<static_cast<unsigned>(planes), dim3(S::TX, FPB), S::smem_bytes, stream>>>(
        x, static_cast<const float2 *>(gt), out, static_cast<unsigned>(channels), tp);
    return cudaGetLastError();
}

template <unsigned N, unsigned EPT, unsigned FPB>
cudaError_t launch_zsplit(const float *x, const void *gt, float *out,
                          int64_t planes, int64_t channels, bool batch_kernels,
                          cudaStream_t stream, const TapTables *taps) {
    const int kh = taps ? taps->kh : 3;
    switch (kh) {
    case 3: return launch_zsplit_kh<N, EPT, FPB, 3>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    case 5: return launch_zsplit_kh<N, EPT, FPB, 5>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    case 7: return launch_zsplit_kh<N, EPT, FPB, 7>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    default: return cudaErrorInvalidValue;
    }
}

template <unsigned H, unsigned W, unsigned EPT_C, unsigned EPT_R, unsigned FPB, int KH>
cudaError_t launch_gen_kh(const float *x, const void *gt, float *out,
                          int64_t planes, int64_t channels, bool batch_kernels,
                          cudaStream_t stream, const TapTables *taps) {
    if (planes < 0 || planes > INT_MAX)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    using S = FusedGenShape<H, W, EPT_C, EPT_R, FPB>;
    const FusedTaps tp = make_taps(taps, H, W);
    auto kernel = taps ? (batch_kernels ? fused_gen_filter<H, W, EPT_C, EPT_R, FPB, ARCH, true, true, KH>
                                        : fused_gen_filter<H, W, EPT_C, EPT_R, FPB, ARCH, false, true, KH>)
                       : (batch_kernels ? fused_gen_filter<H, W, EPT_C, EPT_R, FPB, ARCH, true, false, 3>
                                        : fused_gen_filter<H, W, EPT_C, EPT_R, FPB, ARCH, false, false, 3>);
    if (const cudaError_t error =
            configure_smem_ptr(reinterpret_cast<const void *>(kernel), S::smem_bytes))
        return error;
    kernel<<<static_cast<unsigned>(planes), dim3(S::TX, FPB), S::smem_bytes, stream>>>(
        x, static_cast<const float2 *>(gt), out, static_cast<unsigned>(channels), tp);
    return cudaGetLastError();
}

template <unsigned H, unsigned W, unsigned EPT_C, unsigned EPT_R, unsigned FPB>
cudaError_t launch_gen(const float *x, const void *gt, float *out,
                       int64_t planes, int64_t channels, bool batch_kernels,
                       cudaStream_t stream, const TapTables *taps) {
    const int kh = taps ? taps->kh : 3;
    switch (kh) {
    case 3: return launch_gen_kh<H, W, EPT_C, EPT_R, FPB, 3>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    case 5: return launch_gen_kh<H, W, EPT_C, EPT_R, FPB, 5>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    case 7: return launch_gen_kh<H, W, EPT_C, EPT_R, FPB, 7>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace

int64_t fused_smem(int64_t n) {
    switch (n) {
    case 36: return static_cast<int64_t>(FusedZSplitShape<36, 6, 19, 36 / 2 + 3>::smem_bytes);
    case 64: return static_cast<int64_t>(FusedZSplitShape<64, 8, 33, 64 / 2 + 3>::smem_bytes);
    case 100: return static_cast<int64_t>(FusedZSplitShape<100, 10, 51, 100 / 2 + 3>::smem_bytes);
    default: return 0;
    }
}

cudaError_t launch_fused(const float *x, const void *gt, float *out,
                         int64_t planes, int64_t channels, int64_t n,
                         bool batch_kernels, cudaStream_t stream,
                         const TapTables *taps) {
    switch (n) {
    case 36: return launch_zsplit<36, 6, 19>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    case 64: return launch_zsplit<64, 8, 33>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    case 100: return launch_zsplit<100, 10, 51>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    default: return cudaErrorInvalidValue;
    }
}

int64_t fused_gen_smem(int64_t h, int64_t w) {
    if (h == 96 && w == 96)
        return static_cast<int64_t>(FusedGenShape<96, 96, 6, 6, 16>::smem_bytes);
    if (h == 128 && w == 128)
        return static_cast<int64_t>(FusedGenShape<128, 128, 16, 16, 16>::smem_bytes);
    if (h == 128 && w == 256)
        return static_cast<int64_t>(FusedGenShape<128, 256, 8, 16, 16>::smem_bytes);
    return 0;
}

cudaError_t launch_fused_gen(const float *x, const void *gt, float *out,
                             int64_t planes, int64_t channels, int64_t h,
                             int64_t w, bool batch_kernels, cudaStream_t stream,
                             const TapTables *taps) {
    if (h == 96 && w == 96)
        return launch_gen<96, 96, 6, 6, 16>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    if (h == 128 && w == 128)
        return launch_gen<128, 128, 16, 16, 16>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    if (h == 128 && w == 256)
        return launch_gen<128, 256, 8, 16, 16>(x, gt, out, planes, channels, batch_kernels, stream, taps);
    return cudaErrorInvalidValue;
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
int64_t fused_smem(int64_t) { return 0; }
cudaError_t launch_fused(const float *, const void *, float *, int64_t, int64_t,
                         int64_t, bool, cudaStream_t, const TapTables *) {
    return cudaErrorNotSupported;
}
int64_t fused_gen_smem(int64_t, int64_t) { return 0; }
cudaError_t launch_fused_gen(const float *, const void *, float *, int64_t,
                             int64_t, int64_t, int64_t, bool, cudaStream_t,
                             const TapTables *) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
