#pragma once
#include <ATen/ATen.h>
#include <tuple>

namespace converse2d::peripheral {

// FP32 alpha * branch + residual, with original ATen backward contract.
at::Tensor alpha_residual(const at::Tensor& alpha, const at::Tensor& branch,
                          const at::Tensor& residual);

// FP32 alpha * branch + residual with a fused single-pass first-order CUDA VJP
// (falls back to exact ATen for higher-order create_graph=True or unsupported layouts).
at::Tensor alpha_residual_fused(const at::Tensor& alpha, const at::Tensor& branch,
                                const at::Tensor& residual);

at::Tensor channel_affine(const at::Tensor& scale, const at::Tensor& input,
                          const at::Tensor& bias);

// Layout-fused NHWC-branch variants for PW2 [B*H*W, C] -> alpha * branch + residual [B, C, H, W].
// Backward simultaneously produces (d_alpha [1, C, 1, 1], d_branch_nhwc [B*H*W, C], d_bias_pw [C]).
at::Tensor alpha_residual_nhwc_forward(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                       const at::Tensor& residual);
void alpha_residual_nhwc_forward_into(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                      const at::Tensor& residual, at::Tensor out);
std::tuple<at::Tensor, at::Tensor, at::Tensor> alpha_residual_nhwc_backward(
    const at::Tensor& grad_output, const at::Tensor& alpha, const at::Tensor& branch_nhwc,
    bool needs_alpha, bool needs_branch, bool needs_bias);

// Pure contiguous NHWC [pixels, C] alpha * branch + residual (zero transpose).
at::Tensor alpha_residual_pure_nhwc_forward(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                            const at::Tensor& residual_nhwc);
void alpha_residual_pure_nhwc_forward_into(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                           const at::Tensor& residual_nhwc, at::Tensor out_nhwc);
void alpha_residual_pure_nhwc_to_nchw_into(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                           const at::Tensor& residual_nhwc, at::Tensor out_nchw);
std::tuple<at::Tensor, at::Tensor, at::Tensor> alpha_residual_pure_nhwc_backward(
    const at::Tensor& grad_nhwc, const at::Tensor& alpha, const at::Tensor& branch_nhwc,
    bool needs_alpha, bool needs_branch, bool needs_bias);

#ifdef CONVERSE2D_WITH_CUDA
at::Tensor alpha_residual_cuda(const at::Tensor& alpha, const at::Tensor& branch,
                               const at::Tensor& residual);
std::tuple<at::Tensor, at::Tensor> alpha_residual_backward_cuda(
    const at::Tensor& grad_output, const at::Tensor& alpha, const at::Tensor& branch,
    bool needs_alpha, bool needs_branch);
at::Tensor alpha_residual_nhwc_forward_cuda(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                            const at::Tensor& residual, at::Tensor* out_opt = nullptr);
std::tuple<at::Tensor, at::Tensor, at::Tensor> alpha_residual_nhwc_backward_cuda(
    const at::Tensor& grad_output, const at::Tensor& alpha, const at::Tensor& branch_nhwc,
    bool needs_alpha, bool needs_branch, bool needs_bias);
at::Tensor alpha_residual_pure_nhwc_forward_cuda(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                                 const at::Tensor& residual_nhwc,
                                                 at::Tensor* out_opt = nullptr);
void alpha_residual_pure_nhwc_to_nchw_cuda(const at::Tensor& alpha, const at::Tensor& branch_nhwc,
                                           const at::Tensor& residual_nhwc, at::Tensor& out_nchw);
std::tuple<at::Tensor, at::Tensor, at::Tensor> alpha_residual_pure_nhwc_backward_cuda(
    const at::Tensor& grad_nhwc, const at::Tensor& alpha, const at::Tensor& branch_nhwc,
    bool needs_alpha, bool needs_branch, bool needs_bias);
at::Tensor channel_affine_cuda(const at::Tensor& scale, const at::Tensor& input,
                               const at::Tensor& bias);
#endif

} // namespace converse2d::peripheral
