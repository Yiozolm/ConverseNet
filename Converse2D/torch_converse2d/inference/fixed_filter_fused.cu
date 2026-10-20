// Fused-plane launches of the s=1 fixed filter (fixed_filter_launch.h). Own
// translation unit: the X-only cuFFTDx transposition halves the workspace
// (61 KB per 100x100 block, two blocks per A100 SM), which the column passes
// do not want. No ATen headers; see fixed_filter_launch.h.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "fixed_filter_launch.h"

#ifdef CONVERSE2D_WITH_CUFFTDX
#define CUFFTDX_DETAIL_BLOCK_FFT_ENFORCE_X_TRANSPOSITION
#include "fixed_filter_kernels.cuh"

namespace converse2d::fixed_filter {
namespace {
constexpr unsigned ARCH = CONVERSE2D_FIXED_FILTER_SM;

// N x N plane, elements per thread, FFTs per block (>= N/2+1).
template <unsigned N, unsigned EPT, unsigned FPB>
cudaError_t fused(const float *x, const void *gt, float *out, int64_t planes,
                  int64_t channels, bool batch_kernels, cudaStream_t stream) {
    using S = FusedShape<N, EPT, FPB>;
    auto kernel = batch_kernels ? fused_filter<N, EPT, FPB, ARCH, true>
                                : fused_filter<N, EPT, FPB, ARCH, false>;
    if (const cudaError_t error = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(S::smem_bytes)))
        return error;
    kernel<<<static_cast<unsigned>(planes), dim3(S::TX, FPB), S::smem_bytes, stream>>>(
        x, static_cast<const float2 *>(gt), out, static_cast<unsigned>(channels));
    return cudaGetLastError();
}
} // namespace

cudaError_t launch_fused(const float *x, const void *gt, float *out,
                         int64_t planes, int64_t channels, int64_t n,
                         bool batch_kernels, cudaStream_t stream) {
    switch (n) {
    case 36: return fused<36, 6, 19>(x, gt, out, planes, channels, batch_kernels, stream);
    case 64: return fused<64, 8, 33>(x, gt, out, planes, channels, batch_kernels, stream);
    case 100: return fused<100, 10, 51>(x, gt, out, planes, channels, batch_kernels, stream);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
cudaError_t launch_fused(const float *, const void *, float *, int64_t, int64_t,
                         int64_t, bool, cudaStream_t) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
