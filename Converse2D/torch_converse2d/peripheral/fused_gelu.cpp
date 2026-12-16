#include "fused_gelu.h"
#include "../runtime/mixed_io.h"
#include "../runtime/runtime.h"
#ifdef CONVERSE2D_WITH_CUDA
#include <c10/cuda/CUDAGuard.h>
#endif

namespace converse2d::peripheral {
namespace {
#ifdef CONVERSE2D_WITH_CUDA
bool allowed_act_dtype(int dev, at::ScalarType st) {
    if (st == at::kFloat) return true;
    if (!converse2d::runtime::mixed_io()) return false;
    const int cc = converse2d::device_sm_cc(dev);
    if (st == at::kHalf) return cc >= 75;
    if (st == at::kBFloat16) return cc >= 80;
    return false;
}

bool plain_cuda(const at::Tensor& t) {
    return t.is_cuda() && t.layout() == c10::kStrided && t.is_contiguous() &&
           !t.is_neg() && !t.is_conj() && allowed_act_dtype(t.get_device(), t.scalar_type());
}
#endif
} // namespace

std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_bwd_bias(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nhwc, bool needs_bias) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(plain_cuda(dy_nhwc) && plain_cuda(x_nhwc) &&
                dy_nhwc.scalar_type() == x_nhwc.scalar_type() &&
                dy_nhwc.dim() == 2 && dy_nhwc.sizes() == x_nhwc.sizes() &&
                dy_nhwc.device() == x_nhwc.device(),
                "fused_gelu_nhwc_bwd_bias requires matching contiguous 2D CUDA tensors");
    c10::cuda::CUDAGuard guard(x_nhwc.device());
    return fused_gelu_nhwc_bwd_bias_cuda(dy_nhwc, x_nhwc, needs_bias);
#else
    TORCH_CHECK(false, "fused_gelu_nhwc_bwd_bias requires the CUDA build");
#endif
}

at::Tensor fused_gelu_nhwc_to_nchw_fwd(
    const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(plain_cuda(x_nhwc) && x_nhwc.dim() == 2 && B > 0 && H > 0 && W > 0 &&
                x_nhwc.size(0) == B * H * W,
                "fused_gelu_nhwc_to_nchw_fwd requires contiguous [B*H*W, C] CUDA tensor");
    c10::cuda::CUDAGuard guard(x_nhwc.device());
    return fused_gelu_nhwc_to_nchw_fwd_cuda(x_nhwc, B, H, W);
#else
    TORCH_CHECK(false, "fused_gelu_nhwc_to_nchw_fwd requires the CUDA build");
#endif
}

void fused_gelu_nhwc_to_nchw_fwd_into(
    const at::Tensor& x_nhwc, int64_t B, int64_t H, int64_t W, at::Tensor out) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(plain_cuda(x_nhwc) && plain_cuda(out) && x_nhwc.dim() == 2 &&
                x_nhwc.scalar_type() == out.scalar_type() &&
                B > 0 && H > 0 && W > 0 && x_nhwc.size(0) == B * H * W &&
                out.sizes() == at::IntArrayRef({B, x_nhwc.size(1), H, W}) &&
                out.device() == x_nhwc.device(),
                "fused_gelu_nhwc_to_nchw_fwd_into requires matching contiguous CUDA out buffer");
    c10::cuda::CUDAGuard guard(x_nhwc.device());
    fused_gelu_nhwc_to_nchw_fwd_cuda(x_nhwc, B, H, W, &out);
#else
    TORCH_CHECK(false, "fused_gelu_nhwc_to_nchw_fwd_into requires the CUDA build");
#endif
}

std::tuple<at::Tensor, at::Tensor> fused_gelu_nhwc_to_nchw_bwd(
    const at::Tensor& dy_nchw, const at::Tensor& x_nhwc, bool needs_bias) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t b = dy_nchw.size(0), c = dy_nchw.size(1), hw = dy_nchw.size(2) * dy_nchw.size(3);
    TORCH_CHECK(plain_cuda(dy_nchw) && plain_cuda(x_nhwc) &&
                dy_nchw.scalar_type() == x_nhwc.scalar_type() &&
                dy_nchw.dim() == 4 && x_nhwc.dim() == 2 &&
                x_nhwc.size(0) == b * hw && x_nhwc.size(1) == c &&
                dy_nchw.device() == x_nhwc.device(),
                "fused_gelu_nhwc_to_nchw_bwd requires matching NCHW dy and [B*H*W, C] x");
    c10::cuda::CUDAGuard guard(dy_nchw.device());
    return fused_gelu_nhwc_to_nchw_bwd_cuda(dy_nchw, x_nhwc, needs_bias);
#else
    TORCH_CHECK(false, "fused_gelu_nhwc_to_nchw_bwd requires the CUDA build");
#endif
}

at::Tensor fused_gelu_nchw_to_nhwc_fwd(const at::Tensor& x_nchw) {
#ifdef CONVERSE2D_WITH_CUDA
    TORCH_CHECK(plain_cuda(x_nchw) && x_nchw.dim() == 4,
                "fused_gelu_nchw_to_nhwc_fwd requires contiguous NCHW CUDA tensor");
    c10::cuda::CUDAGuard guard(x_nchw.device());
    return fused_gelu_nchw_to_nhwc_fwd_cuda(x_nchw);
#else
    TORCH_CHECK(false, "fused_gelu_nchw_to_nhwc_fwd requires the CUDA build");
#endif
}

at::Tensor fused_gelu_nchw_to_nhwc_bwd(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nchw) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t b = x_nchw.size(0), c = x_nchw.size(1), hw = x_nchw.size(2) * x_nchw.size(3);
    TORCH_CHECK(plain_cuda(dy_nhwc) && plain_cuda(x_nchw) &&
                dy_nhwc.scalar_type() == x_nchw.scalar_type() &&
                x_nchw.dim() == 4 && dy_nhwc.dim() == 2 &&
                dy_nhwc.size(0) == b * hw && dy_nhwc.size(1) == c &&
                dy_nhwc.device() == x_nchw.device(),
                "fused_gelu_nchw_to_nhwc_bwd requires matching [B*H*W, C] dy and NCHW x");
    c10::cuda::CUDAGuard guard(x_nchw.device());
    return fused_gelu_nchw_to_nhwc_bwd_cuda(dy_nhwc, x_nchw);
#else
    TORCH_CHECK(false, "fused_gelu_nchw_to_nhwc_bwd requires the CUDA build");
#endif
}

void fused_gelu_nchw_to_nhwc_bwd_into(
    const at::Tensor& dy_nhwc, const at::Tensor& x_nchw, at::Tensor out) {
#ifdef CONVERSE2D_WITH_CUDA
    const int64_t b = x_nchw.size(0), c = x_nchw.size(1), hw = x_nchw.size(2) * x_nchw.size(3);
    TORCH_CHECK(plain_cuda(dy_nhwc) && plain_cuda(x_nchw) && plain_cuda(out) &&
                dy_nhwc.scalar_type() == x_nchw.scalar_type() &&
                out.scalar_type() == x_nchw.scalar_type() &&
                x_nchw.dim() == 4 && dy_nhwc.dim() == 2 &&
                dy_nhwc.size(0) == b * hw && dy_nhwc.size(1) == c &&
                out.sizes() == x_nchw.sizes() &&
                dy_nhwc.device() == x_nchw.device() && out.device() == x_nchw.device(),
                "fused_gelu_nchw_to_nhwc_bwd_into requires matching contiguous CUDA out buffer");
    c10::cuda::CUDAGuard guard(x_nchw.device());
    fused_gelu_nchw_to_nhwc_bwd_cuda(dy_nhwc, x_nchw, &out);
#else
    TORCH_CHECK(false, "fused_gelu_nchw_to_nhwc_bwd_into requires the CUDA build");
#endif
}

} // namespace converse2d::peripheral
