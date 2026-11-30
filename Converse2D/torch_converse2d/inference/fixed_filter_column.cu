// Column-pass launches and the compiled-plane table of the s=1 fixed filter
// (fixed_filter_launch.h). Supports both separable taps (kh in {3, 5, 7},
// 90-degree twid quadrant symmetry) and cached G^T, plus chunked L2 tiling via
// plane_offset. No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "fixed_filter_launch.h"

#include <algorithm>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "fixed_filter_kernels.cuh"

namespace converse2d::fixed_filter {
namespace {
constexpr unsigned ARCH = CONVERSE2D_FIXED_FILTER_SM;

template <unsigned H, unsigned EPT, unsigned F, bool PREFETCH>
cudaError_t column_gt(void *z, const void *gt, int64_t planes, int64_t channels,
                      int64_t w, bool batch_kernels, int64_t plane_offset,
                      cudaStream_t stream) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    using S = ColumnShape<H, EPT, F>;
    auto kernel = batch_kernels ? column_filter<H, EPT, F, ARCH, PREFETCH, true>
                                : column_filter<H, EPT, F, ARCH, PREFETCH, false>;
    if (const cudaError_t error =
            configure_smem_ptr(reinterpret_cast<const void *>(kernel), S::smem_bytes))
        return error;
    const int64_t p = pitch(w);
    const unsigned half = static_cast<unsigned>(w / 2 + 1);
    const unsigned gx = (half + F - 1) / F;
    auto *zp = static_cast<float2 *>(z);
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        const dim3 grid(gx, static_cast<unsigned>(step));
        kernel<<<grid, dim3(S::TX, F), S::smem_bytes, stream>>>(
            zp + done * static_cast<int64_t>(H) * p,
            static_cast<const float2 *>(gt), static_cast<unsigned>(p), half,
            static_cast<unsigned>(channels),
            static_cast<unsigned>(plane_offset + done));
        if (const cudaError_t error = cudaGetLastError())
            return error;
    }
    return cudaSuccess;
}

template <unsigned H, unsigned EPT, unsigned F, int KH>
cudaError_t column_taps_kh(void *z, int64_t planes, int64_t channels, int64_t w,
                           bool batch_kernels, int64_t plane_offset,
                           cudaStream_t stream, const TapTables &taps) {
    if (planes < 0)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    using S = ColumnShape<H, EPT, F>;
    auto kernel = batch_kernels ? column_taps<H, EPT, F, ARCH, true, KH>
                                : column_taps<H, EPT, F, ARCH, false, KH>;
    if (const cudaError_t error =
            configure_smem_ptr(reinterpret_cast<const void *>(kernel), S::smem_bytes))
        return error;
    FusedTaps tp;
    tp.tab = static_cast<const float2 *>(taps.tab);
    tp.twid = static_cast<const float2 *>(taps.twid);
    tp.lamv = taps.lamv;
    tp.inv_hw = static_cast<float>(1.0 / (static_cast<double>(H) * static_cast<double>(w)));
    const int64_t p = pitch(w);
    const unsigned half = static_cast<unsigned>(w / 2 + 1);
    const unsigned gx = (half + F - 1) / F;
    auto *zp = static_cast<float2 *>(z);
    for (int64_t done = 0; done < planes; done += kMaxGridY) {
        const int64_t step = std::min(kMaxGridY, planes - done);
        const dim3 grid(gx, static_cast<unsigned>(step));
        kernel<<<grid, dim3(S::TX, F), S::smem_bytes, stream>>>(
            zp + done * static_cast<int64_t>(H) * p, tp,
            static_cast<unsigned>(p), half, static_cast<unsigned>(channels),
            static_cast<unsigned>(plane_offset + done));
        if (const cudaError_t error = cudaGetLastError())
            return error;
    }
    return cudaSuccess;
}

template <unsigned H, unsigned EPT, unsigned F, bool PREFETCH>
cudaError_t dispatch_column(void *z, const void *gt, int64_t planes,
                            int64_t channels, int64_t w, bool batch_kernels,
                            int64_t plane_offset, cudaStream_t stream,
                            const TapTables *taps) {
    if (!taps)
        return column_gt<H, EPT, F, PREFETCH>(z, gt, planes, channels, w,
                                              batch_kernels, plane_offset, stream);
    switch (taps->kh) {
    case 3: return column_taps_kh<H, EPT, F, 3>(z, planes, channels, w, batch_kernels, plane_offset, stream, *taps);
    case 5: return column_taps_kh<H, EPT, F, 5>(z, planes, channels, w, batch_kernels, plane_offset, stream, *taps);
    case 7: return column_taps_kh<H, EPT, F, 7>(z, planes, channels, w, batch_kernels, plane_offset, stream, *taps);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace

Kind kind(int64_t h, int64_t w) {
    if (h == w && (h == 36 || h == 64 || h == 96 || h == 100 || h == 128))
        return FUSED;
    if ((h == 96 || h == 128 || h == 256 || h == 512 || h == 1024) && w >= 2)
        return COLUMN;
    return NONE;
}

int64_t column_smem(int64_t h) {
    switch (h) {
    case 96: return static_cast<int64_t>(ColumnShape<96, 6, 8>::smem_bytes);
    case 128: return static_cast<int64_t>(ColumnShape<128, 16, 8>::smem_bytes);
    case 256: return static_cast<int64_t>(ColumnShape<256, 8, 8>::smem_bytes);
    case 512: return static_cast<int64_t>(ColumnShape<512, 8, 4>::smem_bytes);
    case 1024: return static_cast<int64_t>(ColumnShape<1024, 16, 4>::smem_bytes);
    default: return 0;
    }
}

cudaError_t launch_column(void *z, const void *gt, int64_t planes,
                          int64_t channels, int64_t h, int64_t w,
                          bool batch_kernels, int64_t plane_offset,
                          cudaStream_t stream, const TapTables *taps) {
    switch (h) {
    case 96: return dispatch_column<96, 6, 8, false>(z, gt, planes, channels, w, batch_kernels, plane_offset, stream, taps);
    case 128: return dispatch_column<128, 16, 8, true>(z, gt, planes, channels, w, batch_kernels, plane_offset, stream, taps);
    case 256: return dispatch_column<256, 8, 8, true>(z, gt, planes, channels, w, batch_kernels, plane_offset, stream, taps);
    case 512: return dispatch_column<512, 8, 4, false>(z, gt, planes, channels, w, batch_kernels, plane_offset, stream, taps);
    case 1024: return dispatch_column<1024, 16, 4, false>(z, gt, planes, channels, w, batch_kernels, plane_offset, stream, taps);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
Kind kind(int64_t, int64_t) { return NONE; }
int64_t column_smem(int64_t) { return 0; }
cudaError_t launch_column(void *, const void *, int64_t, int64_t, int64_t, int64_t,
                          bool, int64_t, cudaStream_t, const TapTables *) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif

namespace converse2d::fixed_filter {
int64_t pitch(int64_t w) { return (w / 2 + 1 + 7) / 8 * 8; }
} // namespace converse2d::fixed_filter
