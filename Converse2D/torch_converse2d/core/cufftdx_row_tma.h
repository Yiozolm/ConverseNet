#pragma once
#include "mixed_io.h"
#include <cstdint>
#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

// Custom packed-row-pair cuFFTDx + 1D TMA Bulk Row R2C / C2R kernels (sm_90+).
// Native FP32 / FP16 / BF16 spatial I/O (zero cast passes) and optional PDL.
namespace converse2d::row_tma {
#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
bool supported(int dev, int64_t H, int64_t W, MixedDtype dtype,
               const void *spatial_ptr = nullptr);
bool pdl_enabled(int dev);
cudaError_t launch_r2c(const void *x, void *z, int64_t planes, int64_t H,
                       int64_t W, int64_t pitch, MixedDtype dtype,
                       bool use_pdl, cudaStream_t stream, int dev);
cudaError_t launch_c2r(const void *z, void *out, int64_t planes, int64_t H,
                       int64_t W, int64_t pitch, MixedDtype dtype,
                       bool use_pdl, cudaStream_t stream, int dev);
#endif
} // namespace converse2d::row_tma
