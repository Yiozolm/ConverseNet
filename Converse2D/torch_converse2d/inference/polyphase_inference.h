#pragma once
// Polyphase decomposition & low-resolution inference engine for explicit
// nearest-prior Converse2D (strict FP32, integer scale in {2, 3, 4}).
//
// Three first-principles paths (zero GPU-name branches, zero model rules):
//   - Path A (FFT-free local): kh <= s && kw <= s (all offsets in {0, 1}^2;
//     compensated TwoSum/TwoProduct FP32 + power-of-2 overflow rescaling).
//   - Path B (Form 1 low-res IFFT + spatial recon): kh > s || kw > s, fixed
//     kernel with exact spatial nullspace condition factor kappa_null <= 25.
//   - Path C (Form 2b per-phase low-res IFFT): kh > s || kw > s, unconditionally
//     stable for arbitrary kernels & weak regularizers (zero kernel cache,
//     zero D2H sync, 100% CUDA Graph safe).
#include <ATen/ATen.h>
#include <cstdint>

#ifdef CONVERSE2D_WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace converse2d::inference {

// High-level entry point called from dispatch.cpp (converse2d_nearest_forward).
// Returns undefined Tensor if ineligible (caller falls back to existing path).
at::Tensor polyphase_nearest(const at::Tensor &x, const at::Tensor &weight,
                             const at::Tensor &bias, int64_t scale, double eps);

// Clear cached low-resolution Form 1 transfer entries (invoked by clear_cache()).
void clear_polyphase_cache();

#ifdef CONVERSE2D_WITH_CUDA
namespace polyphase_detail {

// Path A: Generalized FFT-free compensated FP32 local path (kh <= scale, kw <= scale).
cudaError_t launch_local(
    const float *y, const float *weight, const float *bias, float eps,
    float *out, int64_t B, int64_t C, int64_t H, int64_t W,
    int64_t kb, int64_t kc, int kh, int kw, int scale, cudaStream_t stream);

// True if cuFFTDx is enabled and (H, W) are compiled LR cuFFTDx dimensions.
bool dx_supported(int H, int W);

// Form 1 cached LR transfer builder: G[kb, C, H, W/2+1] + scalar max_null_amp.
cudaError_t launch_build_transfer(
    const float *weight, const float *bias, float eps,
    float2 *G_out, float *max_null_amp_out,
    int B, int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    cudaStream_t stream);

cudaError_t launch_row_r2c(
    const float *y, float2 *spec, int planes, int H, int W, cudaStream_t stream);

cudaError_t launch_row_c2r(
    const float2 *spec, float *z, int planes, int H, int W, cudaStream_t stream);

cudaError_t launch_col_form1_hot(
    float2 *spec, const float2 *G,
    int chunk_planes, int plane_offset, int C, int H, int W, int kb,
    cudaStream_t stream);

cudaError_t launch_col_form1_cold(
    float2 *spec, const float *weight, const float *bias, float eps,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream);

cudaError_t launch_spatial_reconstruct(
    const float *y, const float *z, const float *weight, float *out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream);

cudaError_t launch_col_form2b_cold(
    const float2 *in_spec, float2 *phase_spec,
    const float *weight, const float *bias, float eps,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream);

cudaError_t launch_row_c2r_form2b(
    const float2 *phase_spec, const float *y, float *out,
    int chunk_planes, int H, int W, int scale, cudaStream_t stream);

} // namespace polyphase_detail
#endif

} // namespace converse2d::inference
