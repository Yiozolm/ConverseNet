// Column-pass launches and the compiled-plane table of the s=1 fixed filter
// (fixed_filter_launch.h). No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "fixed_filter_launch.h"

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "fixed_filter_kernels.cuh"

namespace converse2d::fixed_filter {
namespace {
constexpr unsigned ARCH = CONVERSE2D_FIXED_FILTER_SM;

// Height, elements per thread, columns per block, G prefetch: chosen by the
// A100 sweep (prefetch helps at H <= 256 and costs 6% at H = 1024).
template <unsigned H, unsigned EPT, unsigned F, bool PREFETCH>
cudaError_t column(void *z, const void *gt, int64_t planes, int64_t channels,
                   int64_t w, bool batch_kernels, cudaStream_t stream) {
    using S = ColumnShape<H, EPT, F>;
    auto kernel = batch_kernels ? column_filter<H, EPT, F, ARCH, PREFETCH, true>
                                : column_filter<H, EPT, F, ARCH, PREFETCH, false>;
    if (const cudaError_t error = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(S::smem_bytes)))
        return error;
    const unsigned half = static_cast<unsigned>(w / 2 + 1);
    const dim3 grid((half + F - 1) / F, static_cast<unsigned>(planes));
    kernel<<<grid, dim3(S::TX, F), S::smem_bytes, stream>>>(
        static_cast<float2 *>(z), static_cast<const float2 *>(gt),
        static_cast<unsigned>(pitch(w)), half, static_cast<unsigned>(channels));
    return cudaGetLastError();
}
} // namespace

Kind kind(int64_t h, int64_t w) {
    if (h == w && (h == 36 || h == 64 || h == 100))
        return FUSED;
    if ((h == 128 || h == 256 || h == 512 || h == 1024) && w >= 2)
        return COLUMN;
    return NONE;
}

cudaError_t launch_column(void *z, const void *gt, int64_t planes,
                          int64_t channels, int64_t h, int64_t w,
                          bool batch_kernels, cudaStream_t stream) {
    switch (h) {
    case 128: return column<128, 16, 16, true>(z, gt, planes, channels, w, batch_kernels, stream);
    case 256: return column<256, 16, 8, true>(z, gt, planes, channels, w, batch_kernels, stream);
    case 512: return column<512, 8, 4, false>(z, gt, planes, channels, w, batch_kernels, stream);
    case 1024: return column<1024, 16, 4, false>(z, gt, planes, channels, w, batch_kernels, stream);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
Kind kind(int64_t, int64_t) { return NONE; }
cudaError_t launch_column(void *, const void *, int64_t, int64_t, int64_t, int64_t,
                          bool, cudaStream_t) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif

namespace converse2d::fixed_filter {
int64_t pitch(int64_t w) { return (w / 2 + 1 + 7) / 8 * 8; }
} // namespace converse2d::fixed_filter
