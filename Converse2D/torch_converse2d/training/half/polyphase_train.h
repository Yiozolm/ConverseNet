#pragma once
// Native CUDA & cuFFTDx Low-Resolution Polyphase Training for Explicit Nearest Prior.
// Zero high-resolution FFTs in both forward and backward; saves only LR activations;
// supports arbitrary (H, W) via own cuFFT and fused cuFFTDx for compiled LR grids.
#include <ATen/ATen.h>
#include <cstdint>

#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
#include "../../core/mixed_io.h"
#include <cuda_runtime.h>
#endif

namespace converse2d::half_training {

#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)

// Autograd entry point called from half_training::nearest_spatial.
// Runs unified hardware-aware planning (competing Polyphase against AliasNearest,
// SpatialNearest, or AtenHalfSolve) plus two-stage post-gate fallback in Auto mode.
// Returns undefined Tensor if ineligible or a fallback is selected; when
// chosen_fallback_out is non-null, sets it to NearestTrainFallback (0/1/2) if the
// planner chose a specific fallback, or leaves it -1 for legacy default routing.
at::Tensor polyphase_nearest_train(at::Tensor x, at::Tensor weight,
                                   at::Tensor bias, int64_t scale,
                                   double eps, bool dx_train,
                                   bool alias_eligible = false,
                                   bool safe_spatial = true,
                                   int64_t alias_groups = 0,
                                   int *chosen_fallback_out = nullptr);

namespace poly_train_detail {

struct PolyTrainStageAttrs {
    KernelStageAttrs row_r2c{};
    KernelStageAttrs row_c2r{};
    KernelStageAttrs col_fwd{};
    KernelStageAttrs col_bwd{};
    KernelStageAttrs spatial_recon{};
    KernelStageAttrs spatial_bwd{};
    KernelStageAttrs build_num_den{};
};

bool dx_train_supported(int H, int W);
PolyTrainStageAttrs query_stage_attrs(int H, int W, int scale);

cudaError_t launch_build_num_den(
    const float *weight, const float *bias, double eps,
    float2 *num_out, float *dhat_out, float *max_err_est_out,
    int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    bool col_major, cudaStream_t stream, float *max_hr_err_out = nullptr);

cudaError_t launch_fwd_spectral_solve(
    const float2 *Y_spec, const float2 *num, const float *dhat,
    const float *bias, double eps, float2 *Z_spec_out,
    int B, int C, int H, int W, int kb, int kc, cudaStream_t stream);

cudaError_t launch_spatial_reconstruct(
    const float *y, const float *z, const float *weight, float *out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, cudaStream_t stream);

cudaError_t launch_spatial_backward_fused(
    const float *g, const float *z_chunk, const float *weight,
    float *dy_skip, float *dz_chunk, double *t1_buf,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale,
    bool need_y, bool need_k, cudaStream_t stream);

cudaError_t launch_spectral_backward_fused(
    const float2 *dZ, const float2 *Y, const float2 *num, const float *dhat,
    const float *bias, double eps,
    float2 *dY_out, double *dlam_buf, double2 *np_buf, double2 *qdp_buf,
    int B, int C, int H, int W, int kb, int kc, int scale,
    bool need_y, bool need_k, bool need_b, cudaStream_t stream);

cudaError_t launch_finalize_grads(
    const float *weight, const float *bias,
    const double *t1_buf, const double2 *t1_p_buf, const double *dlam_buf,
    const double2 *np_buf, const double2 *qdp_buf,
    float *dk_out, float *db_out,
    int C, int H, int W, int kb, int kc, int kh, int kw, int scale,
    bool need_k, bool need_b, cudaStream_t stream);

// Form 2b (unconditionally stable at spectral zeros / near-zeros, 53-bit double phase DFT):
cudaError_t launch_form2b_fwd_spectral(
    const float2 *Y_spec, const float *weight, const float *bias, double eps,
    float2 *phase_spec_out,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale, bool col_major, cudaStream_t stream);

cudaError_t launch_form2b_interleave_add(
    const float *y, const float *phase_sp, float *out,
    int chunk_planes, int plane_offset, int H, int W, int scale, cudaStream_t stream);

cudaError_t launch_form2b_deinterleave_g(
    const float *g, float *g_phases_out, float *dy_skip_out,
    int chunk_planes, int plane_offset, int H, int W, int scale,
    bool need_y, cudaStream_t stream);

cudaError_t launch_form2b_bwd_spectral(
    const float2 *G_spec, const float2 *Y_spec,
    const float *weight, const float *bias, double eps,
    float2 *dY_out, double2 *Z_out,
    double *dlam_buf, double2 *np_buf, double2 *qdp_buf,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int kh, int kw, int scale,
    bool col_major, bool need_y, bool need_k, bool need_b, cudaStream_t stream);

cudaError_t launch_form2b_bwd_t1(
    const float2 *G_spec, const double2 *Z_buf, double2 *t1_p_buf,
    int chunk_planes, int plane_offset, int C, int H, int W,
    int kb, int kc, int scale, bool col_major, cudaStream_t stream);

cudaError_t launch_row_r2c(
    const float *in, float2 *spec, int planes, int H, int W, cudaStream_t stream);

cudaError_t launch_row_c2r(
    const float2 *spec, float *out, int planes, int H, int W, cudaStream_t stream);

cudaError_t launch_row_c2r_add_inplace(
    const float2 *spec, float *out, int planes, int H, int W,
    cudaStream_t stream);

cudaError_t launch_col_fft_fwd(
    const float2 *in_row_major, float2 *out_col_major,
    int n_planes, int H, int W, cudaStream_t stream);

cudaError_t launch_col_fft_inv(
    const float2 *in_col_major, float2 *out_row_major,
    int n_planes, int H, int W, cudaStream_t stream);

cudaError_t launch_col_train_fwd(
    float2 *spec, float2 *Y_spec_out, const float2 *num, const float *dhat,
    const float *bias, double eps,
    int chunk_planes, int plane_offset, int C, int H, int W, int kb, int kc,
    cudaStream_t stream);

cudaError_t launch_col_train_bwd(
    float2 *spec, const float2 *Y_spec, const float2 *num, const float *dhat,
    const float *bias, double eps,
    double *dlam_buf, double2 *np_buf, double2 *qdp_buf,
    int chunk_planes, int plane_offset, int C, int H, int W, int kb, int kc, int scale,
    bool need_y, bool need_k, bool need_b, cudaStream_t stream);

} // namespace poly_train_detail
#endif

} // namespace converse2d::half_training
