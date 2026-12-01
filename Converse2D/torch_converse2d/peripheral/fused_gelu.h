#pragma once
#include <ATen/ATen.h>
#include <tuple>

namespace converse2d::peripheral {

// Exact erf-based GELU fused with NHWC <-> NCHW tiled SMEM transposes and
// deterministic Knuth-TwoSum bias gradient reduction for adjacent 1x1 GEMMs.
std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_bwd_bias(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nhwc, bool needs_bias);
at::Tensor fused_gelu_nhwc_to_nchw_fwd(
    const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W);
void fused_gelu_nhwc_to_nchw_fwd_into(
    const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W, at::Tensor out);
std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_to_nchw_bwd(
    const at::Tensor& dy_nchw, const at::Tensor& x_nhwc, bool needs_bias);
at::Tensor fused_gelu_nchw_to_nhwc_fwd(const at::Tensor& x_nchw);
at::Tensor fused_gelu_nchw_to_nhwc_bwd(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nchw);
void fused_gelu_nchw_to_nhwc_bwd_into(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nchw, at::Tensor out);

#ifdef CONVERSE2D_WITH_CUDA
std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_bwd_bias_cuda(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nhwc, bool needs_bias);
at::Tensor fused_gelu_nhwc_to_nchw_fwd_cuda(
    const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W, at::Tensor* out_opt = nullptr);
std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_to_nchw_bwd_cuda(
    const at::Tensor& dy_nchw, const at::Tensor& x_nhwc, bool needs_bias);
at::Tensor fused_gelu_nchw_to_nhwc_fwd_cuda(const at::Tensor& x_nchw);
at::Tensor fused_gelu_nchw_to_nhwc_bwd_cuda(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nchw, at::Tensor* out_opt = nullptr);
#endif

} // namespace converse2d::peripheral
