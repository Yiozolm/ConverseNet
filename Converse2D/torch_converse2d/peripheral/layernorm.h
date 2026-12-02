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
#endif

} // namespace converse2d::peripheral
