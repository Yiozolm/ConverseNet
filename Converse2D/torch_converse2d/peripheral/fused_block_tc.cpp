#include "fused_block_tc.h"
#include "../core/mixed_io.h"
#include "../core/runtime.h"

#ifdef CONVERSE2D_WITH_CUDA
#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>
#include <cmath>
#endif

namespace converse2d::peripheral {
namespace {

#ifdef CONVERSE2D_WITH_CUDA
using at::Tensor;

void check_tensor(const Tensor& x, const Tensor& like, at::ScalarType dtype,
                  at::IntArrayRef shape, const char* name) {
    TORCH_CHECK(x.device() == like.device() && x.scalar_type() == dtype &&
                x.sizes() == shape && x.is_contiguous() && !x.is_neg() && !x.is_conj(),
                name, " must be contiguous on ", like.device(), " with dtype ", dtype,
                " and shape ", shape);
}

void check_parameter(const Tensor& value, const Tensor& x, int count, const char* name) {
    // Module parameters such as alpha may be [1, C, 1, 1] or [C].
    check_tensor(value, x, at::kFloat, value.sizes(), name);
    TORCH_CHECK(value.numel() == count, name, " must have ", count, " elements");
}

int check_input(const Tensor& x, int64_t b, int64_t h, int64_t w, at::ScalarType low) {
    TORCH_CHECK(converse2d::runtime::mixed_io(),
                "fused Tensor Core block ops require mixed I/O enabled (CONVERSE2D_AMP_MODE != off)");
    TORCH_CHECK(low == at::kHalf || low == at::kBFloat16, "branch_dtype must be FP16 or BF16");
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && (x.scalar_type() == low || x.scalar_type() == at::kFloat),
                "expected a CUDA [B*H*W, C] highway in FP32 or branch_dtype");
    TORCH_CHECK(b >= 0 && b <= INT_MAX && h > 0 && w > 0 && h <= INT_MAX / w &&
                b * h * w <= INT_MAX, "invalid B, H, W");
    const auto channels = x.size(1);
    TORCH_CHECK(channels == 64 || channels == 128 || channels == 192, "C must be 64, 128 or 192");
    check_tensor(x, x, x.scalar_type(), {b * h * w, channels}, "x_nhwc");
    return static_cast<int>(channels);
}

void check_epsilon(double eps) {
    TORCH_CHECK(std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0.f,
                "eps must be finite and positive in FP32");
}

void execute(tc::Operation op, const Tensor& x, at::ScalarType low, int channels, bool nchw,
             int64_t variant, tc::Arguments args, const Tensor& out) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.get_device();
    const int cc = converse2d::device_sm_cc(dev);
    const auto mixed_dt = low == at::kHalf ? converse2d::MixedDtype::Float16
                                           : converse2d::MixedDtype::BFloat16;
    TORCH_CHECK(converse2d::sm_supports_mixed_dtype(cc, mixed_dt),
                "requested Tensor Core branch_dtype is not supported on sm_", cc);
    const auto* device = at::cuda::getDeviceProperties(dev);
    TORCH_CHECK(variant >= -1 && variant <= tc::WideK64, "unknown Tensor Core variant");
    TORCH_CHECK(variant <= tc::Mma || (variant <= tc::WmmaPreload32) == (channels == 64),
                "this FFN variant does not support the requested C");
    TORCH_CHECK(variant < tc::Wide64 || cc >= 80, "wide FFN tiles require sm_80+");
    if (args.batch == 0) return;
    args.x = x.const_data_ptr();
    args.out = out.mutable_data_ptr();
    args.device = dev;
    args.turing = cc < 80;
    const auto precision = low == at::kHalf ? tc::Precision::Fp16 : tc::Precision::Bf16;
    C10_CUDA_CHECK(tc::launch(op, precision, x.scalar_type() == at::kFloat, channels, nchw,
                              static_cast<int>(variant), device->multiProcessorCount, cc, args,
                              at::cuda::getCurrentCUDAStream(dev)));
}

void post_params(tc::Arguments& args, const Tensor& y, const Tensor& x,
                 const Tensor& weight, const Tensor& bias, const Tensor& alpha,
                 int64_t b, int64_t h, int64_t w, int c, at::ScalarType low) {
    check_tensor(y, x, low, {b, 2 * c, h, w}, "y_nchw");
    check_tensor(weight, x, low, {c, 2 * c}, "w1_2");
    check_parameter(bias, x, c, "b1_2");
    check_parameter(alpha, x, c, "alpha1");
    args.y = y.const_data_ptr();
    args.pre_weight = weight.const_data_ptr();
    args.pre_bias = bias.const_data_ptr<float>();
    args.pre_alpha = alpha.const_data_ptr<float>();
}

Tensor run_ffn(const Tensor& x, const Tensor& ln_w, const Tensor& ln_b,
               const Tensor& w1, const Tensor& b1, const Tensor& w2, const Tensor& b2,
               const Tensor& alpha, double eps, at::ScalarType low,
               const c10::optional<Tensor>& out_nchw, int64_t b, int64_t h, int64_t w,
               int64_t variant, const Tensor* y = nullptr, const Tensor* pw = nullptr,
               const Tensor* pb = nullptr, const Tensor* pa = nullptr) {
    const int c = check_input(x, b, h, w, low);
    check_epsilon(eps);
    check_tensor(w1, x, low, {2 * c, c}, "w2_1");
    check_tensor(w2, x, low, {c, 2 * c}, "w2_2");
    check_parameter(b1, x, 2 * c, "b2_1");
    check_parameter(b2, x, c, "b2_2");
    check_parameter(ln_w, x, c, "ln2_w");
    check_parameter(ln_b, x, c, "ln2_b");
    check_parameter(alpha, x, c, "alpha2");
    tc::Arguments args{};
    if (y) {
        TORCH_CHECK(c == 64, "Post + FFN fusion requires C=64");
        TORCH_CHECK(variant == -1 || variant == tc::Preload32, "Post + FFN supports Preload32");
        post_params(args, *y, x, *pw, *pb, *pa, b, h, w, c, low);
    }
    args.norm_weight = ln_w.const_data_ptr<float>();
    args.norm_bias = ln_b.const_data_ptr<float>();
    args.expand_weight = w1.const_data_ptr();
    args.expand_bias = b1.const_data_ptr<float>();
    args.project_weight = w2.const_data_ptr();
    args.project_bias = b2.const_data_ptr<float>();
    args.project_alpha = alpha.const_data_ptr<float>();
    args.batch = static_cast<int>(b);
    args.spatial = static_cast<int>(h * w);
    args.eps = static_cast<float>(eps);
    auto out = out_nchw.has_value() ? *out_nchw : at::empty_like(x);
    if (out_nchw.has_value()) {
        check_tensor(out, x, x.scalar_type(), {b, c, h, w}, "out_nchw");
        for (const auto* input : {&x, &ln_w, &ln_b, &w1, &b1, &w2, &b2, &alpha, y, pw, pb, pa}) {
            if (input) at::assert_no_overlap(out, *input);
        }
    }
    execute(y ? tc::Operation::PostFfn : tc::Operation::Ffn, x, low, c,
            out_nchw.has_value(), variant, args, out);
    return out;
}
#endif

} // namespace

at::Tensor fused_conv1_pre_tc_fwd(
    const at::Tensor& x_nhwc, const at::Tensor& ln1_w, const at::Tensor& ln1_b,
    const at::Tensor& w1_1, const at::Tensor& b1_1,
    int64_t B, int64_t H, int64_t W, double eps,
    at::ScalarType branch_dtype, bool apply_ln1) {
#ifdef CONVERSE2D_WITH_CUDA
    const int c = check_input(x_nhwc, B, H, W, branch_dtype);
    if (apply_ln1) {
        check_epsilon(eps);
        check_parameter(ln1_w, x_nhwc, c, "ln1_w");
        check_parameter(ln1_b, x_nhwc, c, "ln1_b");
    } else {
        TORCH_CHECK(x_nhwc.scalar_type() == branch_dtype,
                    "pre-normalized x_nhwc must have branch_dtype");
    }
    check_tensor(w1_1, x_nhwc, branch_dtype, {2 * c, c}, "w1_1");
    check_parameter(b1_1, x_nhwc, 2 * c, "b1_1");
    auto out = at::empty({B, 2 * c, H, W}, x_nhwc.options().dtype(branch_dtype));
    tc::Arguments args{};
    args.norm_weight = apply_ln1 ? ln1_w.const_data_ptr<float>() : nullptr;
    args.norm_bias = apply_ln1 ? ln1_b.const_data_ptr<float>() : nullptr;
    args.expand_weight = w1_1.const_data_ptr();
    args.expand_bias = b1_1.const_data_ptr<float>();
    args.batch = static_cast<int>(B);
    args.spatial = static_cast<int>(H * W);
    args.eps = static_cast<float>(eps);
    args.apply_norm = apply_ln1;
    execute(tc::Operation::Pre, x_nhwc, branch_dtype, c, true, -1, args, out);
    return out;
#else
    TORCH_CHECK(false, "fused_conv1_pre_tc_fwd requires the CUDA build");
#endif
}

at::Tensor fused_conv1_post_tc_fwd(
    const at::Tensor& y_nchw, const at::Tensor& x_nhwc,
    const at::Tensor& w1_2, const at::Tensor& b1_2, const at::Tensor& alpha1,
    int64_t B, int64_t H, int64_t W) {
#ifdef CONVERSE2D_WITH_CUDA
    const auto low = y_nchw.scalar_type();
    const int c = check_input(x_nhwc, B, H, W, low);
    tc::Arguments args{};
    post_params(args, y_nchw, x_nhwc, w1_2, b1_2, alpha1, B, H, W, c, low);
    args.batch = static_cast<int>(B);
    args.spatial = static_cast<int>(H * W);
    auto out = at::empty_like(x_nhwc);
    execute(tc::Operation::Post, x_nhwc, low, c, false, -1, args, out);
    return out;
#else
    TORCH_CHECK(false, "fused_conv1_post_tc_fwd requires the CUDA build");
#endif
}

at::Tensor fused_ffn_tc_fwd(
    const at::Tensor& x_mid_nhwc, const at::Tensor& ln2_w, const at::Tensor& ln2_b,
    const at::Tensor& w2_1, const at::Tensor& b2_1,
    const at::Tensor& w2_2, const at::Tensor& b2_2,
    const at::Tensor& alpha2, double eps, at::ScalarType branch_dtype,
    const c10::optional<at::Tensor>& out_nchw_opt,
    int64_t B, int64_t H, int64_t W, int64_t variant) {
#ifdef CONVERSE2D_WITH_CUDA
    return run_ffn(x_mid_nhwc, ln2_w, ln2_b, w2_1, b2_1, w2_2, b2_2,
                   alpha2, eps, branch_dtype, out_nchw_opt, B, H, W, variant);
#else
    TORCH_CHECK(false, "fused_ffn_tc_fwd requires the CUDA build");
#endif
}

at::Tensor fused_post_ffn_tc_fwd(
    const at::Tensor& y_nchw, const at::Tensor& x_nhwc,
    const at::Tensor& w1_2, const at::Tensor& b1_2, const at::Tensor& alpha1,
    const at::Tensor& ln2_w, const at::Tensor& ln2_b,
    const at::Tensor& w2_1, const at::Tensor& b2_1,
    const at::Tensor& w2_2, const at::Tensor& b2_2,
    const at::Tensor& alpha2, double eps, at::ScalarType branch_dtype,
    const c10::optional<at::Tensor>& out_nchw_opt,
    int64_t B, int64_t H, int64_t W, int64_t variant) {
#ifdef CONVERSE2D_WITH_CUDA
    return run_ffn(x_nhwc, ln2_w, ln2_b, w2_1, b2_1, w2_2, b2_2,
                   alpha2, eps, branch_dtype, out_nchw_opt, B, H, W, variant,
                   &y_nchw, &w1_2, &b1_2, &alpha1);
#else
    TORCH_CHECK(false, "fused_post_ffn_tc_fwd requires the CUDA build");
#endif
}

} // namespace converse2d::peripheral
