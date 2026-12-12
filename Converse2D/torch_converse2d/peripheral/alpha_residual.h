#pragma once
#include <ATen/ATen.h>
#include <tuple>

namespace converse2d::peripheral {

// FP32 alpha * branch + residual, with original ATen backward contract.
at::Tensor alpha_residual(const at::Tensor& alpha, const at::Tensor& branch,
                          const at::Tensor& residual);

at::Tensor channel_affine(const at::Tensor& scale, const at::Tensor& input,
                          const at::Tensor& bias);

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
