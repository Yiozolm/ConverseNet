#pragma once
#include "mixed_io.h"
#include <cstdint>
#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

// cuFFTDx row R2C / C2R with native spatial I/O and optional 1D TMA + PDL.
namespace converse2d::row_tma {
#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
bool supported(int dev, int64_t H, int64_t W, MixedDtype dtype,
               const void *spatial_ptr = nullptr);
bool pdl_enabled(int dev);
KernelStageAttrs stage_attrs(int dev, int64_t H, int64_t W, MixedDtype dtype,
                             bool scaled, bool inverse);
cudaError_t launch_r2c(const void *x, void *z, int64_t planes, int64_t H,
                       int64_t W, int64_t pitch, MixedDtype dtype,
                       bool use_pdl, cudaStream_t stream, int dev);
cudaError_t launch_c2r(const void *z, void *out, int64_t planes, int64_t H,
                       int64_t W, int64_t pitch, MixedDtype dtype,
                       bool use_pdl, cudaStream_t stream, int dev);
cudaError_t launch_r2c_half(const void *x, void *z_h2, float *scale_row,
    int64_t planes, int64_t H, int64_t W, int64_t pitch, MixedDtype dtype,
    bool use_pdl, cudaStream_t stream, int dev);
cudaError_t launch_c2r_half(const void *z_h2, const float *scale_col, void *out,
    int64_t planes, int64_t H, int64_t W, int64_t pitch, MixedDtype dtype,
    bool use_pdl, cudaStream_t stream, int dev);
#endif
} // namespace converse2d::row_tma
