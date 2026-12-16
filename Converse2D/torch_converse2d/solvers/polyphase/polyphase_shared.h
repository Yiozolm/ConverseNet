#pragma once
// Single-TU shared Polyphase launchers (row R2C/C2R cuFFTDx and Form 1 spatial
// reconstruction) reused by both inference/polyphase_kernels.cu and
// training/half/polyphase_train_kernels.cu (saves 17 duplicate kernel instances).
#include "../../runtime/mixed_io.h"
#include <cuda_runtime.h>

namespace converse2d::polyphase_shared {

bool dx_supported(int H, int W);

cudaError_t launch_row_r2c(
    const float *in, float2 *spec, int planes, int H, int W, cudaStream_t stream);

cudaError_t launch_row_c2r(
    const float2 *spec, float *out, int planes, int H, int W, cudaStream_t stream);

cudaError_t launch_row_c2r_add_inplace(
    const float2 *spec, float *out, int planes, int H, int W, cudaStream_t stream);

cudaError_t launch_spatial_reconstruct(
    const float *y, const float *z, const float *weight, float *out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream);

KernelStageAttrs query_row_r2c_attrs(int W);
KernelStageAttrs query_row_c2r_attrs(int W);
KernelStageAttrs query_spatial_reconstruct_attrs(int scale);

} // namespace converse2d::polyphase_shared
