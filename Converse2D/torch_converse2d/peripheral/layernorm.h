#pragma once
#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <tuple>

namespace converse2d::peripheral {

at::Tensor channel_layernorm(const at::Tensor& input, const at::Tensor& weight,
                             const at::Tensor& bias, double eps);

// Training entry points: the forward also returns the per-pixel mean and
// standard-deviation denominator so the fused backward can avoid a second
// statistics pass. The backward returns (dx, dweight, dbias); outputs that
// are not requested are undefined tensors.
std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_forward_stats(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias, double eps);
std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_backward(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    bool needs_input, bool needs_weight, bool needs_bias);

// Layout-fused NHWC-output variants for NCHW -> LayerNorm -> NHWC 1x1 GEMM.
// Forward writes [B*H*W, C] directly from the on-chip SMEM tile (zero extra DRAM).
// Backward reads [B*H*W, C] grad_nhwc and optionally adds residual_grad into dx.
std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_nhwc_forward_stats(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias, double eps,
    c10::optional<at::ScalarType> out_dtype = c10::nullopt);
std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_nhwc_backward(
    const at::Tensor& grad_nhwc, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    const c10::optional<at::Tensor>& residual_grad,
    bool needs_input, bool needs_weight, bool needs_bias);
std::tuple<at::Tensor, at::Tensor> channel_layernorm_nhwc_backward_into(
    const at::Tensor& grad_nhwc, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    const c10::optional<at::Tensor>& residual_grad,
    const c10::optional<at::Tensor>& out_dx,
    bool needs_input, bool needs_weight, bool needs_bias);

// Vectorized 32x32 SMEM tiled layout bridges for NHWC residual highway entry/exit.
at::Tensor layout_nchw_to_nhwc(const at::Tensor& x_nchw);
at::Tensor layout_nhwc_to_nchw(const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W);

// Pure contiguous NHWC [pixels, C] warp-local LayerNorm & fused AlphaRes+LayerNorm.
std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_forward_stats(
    const at::Tensor& x_nhwc, const at::Tensor& weight, const at::Tensor& bias, double eps,
    c10::optional<at::ScalarType> out_dtype = c10::nullopt, bool return_stats = true);
std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_backward(
    const at::Tensor& grad_nhwc, const at::Tensor& x_nhwc, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    const c10::optional<at::Tensor>& residual_grad_nhwc,
    bool needs_input, bool needs_weight, bool needs_bias);
std::tuple<at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_backward_into(
    const at::Tensor& grad_nhwc, const at::Tensor& x_nhwc, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    const c10::optional<at::Tensor>& residual_grad_nhwc,
    const c10::optional<at::Tensor>& out_dx_nhwc,
    bool needs_input, bool needs_weight, bool needs_bias);

// Single-pass fused: x_out = alpha * branch + residual; ln_out, mean, den = LN(x_out),
// all in contiguous [pixels, C] NHWC with zero intermediate DRAM read.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
alpha_residual_layernorm_pure_nhwc_forward(
    const at::Tensor& alpha, const at::Tensor& branch_nhwc, const at::Tensor& residual_nhwc,
    const at::Tensor& ln_weight, const at::Tensor& ln_bias, double eps,
    c10::optional<at::ScalarType> out_dtype = c10::nullopt,
    bool return_stats = false);

#ifdef CONVERSE2D_WITH_CUDA
at::Tensor channel_layernorm_cuda(const at::Tensor& input, const at::Tensor& weight,
                                  const at::Tensor& bias, double eps,
                                  at::Tensor* mean_out = nullptr,
                                  at::Tensor* denominator_out = nullptr,
                                  bool output_nhwc = false,
                                  c10::optional<at::ScalarType> out_dtype = c10::nullopt);
std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_backward_cuda(
    const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    bool needs_input, bool needs_weight, bool needs_bias,
    bool grad_nhwc = false, const at::Tensor* residual_grad = nullptr,
    at::Tensor* out_dx_opt = nullptr);
at::Tensor layout_nchw_to_nhwc_cuda(const at::Tensor& x_nchw);
at::Tensor layout_nhwc_to_nchw_cuda(const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W);
std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_forward_cuda(
    const at::Tensor& x_nhwc, const at::Tensor& weight, const at::Tensor& bias, double eps,
    at::ScalarType out_dtype, bool return_stats);
std::tuple<at::Tensor, at::Tensor, at::Tensor> channel_layernorm_pure_nhwc_backward_cuda(
    const at::Tensor& grad_nhwc, const at::Tensor& x_nhwc, const at::Tensor& mean,
    const at::Tensor& denominator, const at::Tensor& weight,
    bool needs_input, bool needs_weight, bool needs_bias,
    const at::Tensor* residual_grad_nhwc = nullptr, at::Tensor* out_dx_opt = nullptr);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
alpha_residual_layernorm_pure_nhwc_forward_cuda(
    const at::Tensor& alpha, const at::Tensor& branch_nhwc, const at::Tensor& residual_nhwc,
    const at::Tensor& ln_weight, const at::Tensor& ln_bias, double eps,
    at::ScalarType out_dtype, bool return_stats);
#endif

} // namespace converse2d::peripheral
