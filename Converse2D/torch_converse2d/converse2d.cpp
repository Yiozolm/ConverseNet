#include "core/cache.h"
#include "core/mixed_io.h"
#include "core/runtime.h"
#include "dispatch.h"
#include "inference/cufftdx_inference.h"
#include "inference/cost_model.h"
#include "inference/polyphase_inference.h"
#ifdef CONVERSE2D_WITH_CUDA
#include "core/cufftdx_row_tma.h"
#include "inference/cufftdx_infer.h"
#endif
#include "peripheral/alpha_residual.h"
#include "peripheral/fused_block_tc.h"
#include "peripheral/fused_gelu.h"
#include "peripheral/layernorm.h"
#include "peripheral/pointwise_lt.h"
#include "peripheral/pointwise_wgrad.h"
#include "training/half/half_training.h"
#include "training/legacy_full/full_training.h"
#ifdef CONVERSE2D_WITH_CUDA
#include "training/legacy_full/fft_callbacks.h"
#endif
#include <torch/extension.h>

static void clear_all_caches() {
    clear_fb_cache();
#ifdef CONVERSE2D_WITH_CUDA
    converse2d::runtime::reset_l2_persistence();
    converse2d::runtime::clear_plan_cache();
    converse2d::inference::clear_plan_cache();
    converse2d::inference::clear_polyphase_cache();
    converse2d::half_training::clear_half_training_cache();
    converse2d::full_training::fft_callbacks::clear_plan_cache();
    converse2d::peripheral::clear_pointwise_lt_cache();
#endif
}

static std::vector<at::Tensor> end_graph_cache_op() {
    auto owned = end_graph_cache();
#ifdef CONVERSE2D_WITH_CUDA
    // Release any persisting L2 set-aside left over from eager warmup so
    // non-persisting CUDA Graph replays retain full normal L2 capacity.
    converse2d::runtime::reset_l2_persistence();
    converse2d::inference::clear_polyphase_graph_bypasses();
#endif
    return owned;
}

static std::vector<int64_t> plan_cache_sizes() {
#ifdef CONVERSE2D_WITH_CUDA
    return {converse2d::runtime::plan_cache_size(),
            converse2d::full_training::fft_callbacks::plan_cache_size()};
#else
    return {0, 0};
#endif
}

static int64_t column_half_smem(int64_t h, int64_t w, int64_t scale, bool nearest, bool padded) {
#ifdef CONVERSE2D_WITH_CUDA
    namespace ff = converse2d::fixed_filter;
    if (scale != 1)
        return ff::alias_column_half_smem(h, w, scale, nearest);
    if (padded)
        return ff::padded_column_half_smem(h, w);
    return ff::column_half_smem(h);
#else
    return 0;
#endif
}
static bool sm_supports_dtype(int64_t cc, at::ScalarType st) {
    if (st == at::kFloat) return true;
    if (st == at::kHalf) return converse2d::sm_supports_mixed_dtype(int(cc), converse2d::MixedDtype::Float16);
    if (st == at::kBFloat16) return converse2d::sm_supports_mixed_dtype(int(cc), converse2d::MixedDtype::BFloat16);
    return false;
}
#ifdef CONVERSE2D_WITH_CUDA
#include <cuda_runtime.h>
static double device_fp32_ridge_point(int64_t device_index) {
    const int dev = static_cast<int>(device_index);
    int sm = 0, major = 0, minor = 0, core_khz = 0, mem_khz = 0, bus_bits = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&core_khz, cudaDevAttrClockRate, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev) != cudaSuccess ||
        sm <= 0 || core_khz <= 0 || mem_khz <= 0 || bus_bits <= 0) {
        return 0.0;
    }
    // Official FP32 CUDA cores/SM by SM generation (Volta/Turing/GA100=64; GA10x/Ada/Hopper/Blackwell=128).
    const int cores_per_sm = (major == 7 || (major == 8 && minor == 0)) ? 64 : 128;
    const double fp32_gflops = double(sm) * double(cores_per_sm) * 2.0 * (double(core_khz) * 1e-6);
    const double bw_gbps = 2.0 * (double(mem_khz) * 1e-6) * (double(bus_bits) / 8.0);
    return fp32_gflops / bw_gbps;
}

static std::tuple<std::string, int64_t, bool, double> plan_s1_mixed_op(
    int64_t device_index, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int64_t kh, at::ScalarType dtype, bool capturing, bool safe_lambda) {
    const int dev = static_cast<int>(device_index);
    const auto mdt = dtype == at::kBFloat16 ? converse2d::MixedDtype::BFloat16
                                            : converse2d::MixedDtype::Float16;
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    converse2d::inference::S1Problem prob{};
    prob.dev = dev;
    prob.B = B;
    prob.C = C;
    prob.H0 = H0;
    prob.W0 = W0;
    prob.pad = pad;
    prob.kh = static_cast<int>(kh);
    prob.dtype = mdt;
    prob.use_taps = (kh == 3 || kh == 5 || kh == 7);
    prob.batch_kernels = false;
    prob.aligned_x8 = true;
    prob.aligned_out8 = true;
    prob.row_dx_ready = pad > 0 ? true : converse2d::row_tma::supported(dev, H, W, mdt, nullptr);
    prob.capturing = capturing;
    prob.scaled_mode = converse2d::inference::scaled_spectrum_mode();
    prob.safe_lambda = safe_lambda;
    prob.allow_fallback = true;
    const auto plan = converse2d::inference::plan_s1_mixed(prob);
    return {converse2d::inference::s1_path_name(plan.path), plan.chunk, plan.use_persist, plan.pred_us};
}

static std::tuple<std::string, int64_t, bool, double> plan_alias_mixed_op(
    int64_t device_index, int64_t B, int64_t C, int64_t H, int64_t W,
    int64_t scale, bool nearest, int64_t kh, at::ScalarType dtype,
    bool capturing, bool safe_lambda) {
    const int dev = static_cast<int>(device_index);
    const auto mdt = dtype == at::kBFloat16 ? converse2d::MixedDtype::BFloat16
                                            : converse2d::MixedDtype::Float16;
    const int64_t Hs = H * scale, Ws = W * scale;
    converse2d::inference::AliasProblem prob{};
    prob.dev = dev;
    prob.B = B;
    prob.C = C;
    prob.H = H;
    prob.W = W;
    prob.scale = scale;
    prob.kh = static_cast<int>(kh);
    prob.dtype = mdt;
    prob.nearest = nearest;
    prob.hr_row_dx = converse2d::row_tma::supported(dev, Hs, Ws, mdt);
    prob.capturing = capturing;
    prob.scaled_mode = converse2d::inference::scaled_spectrum_mode();
    prob.safe_lambda = safe_lambda;
    const auto plan = converse2d::inference::plan_alias_mixed(prob);
    return {converse2d::inference::alias_path_name(plan.path), plan.chunk, plan.use_persist, plan.pred_us};
}
#endif
TORCH_LIBRARY(converse2d, m) {
    m.def("forward(Tensor x, Tensor x0, Tensor weight, Tensor bias, int scale, "
          "float eps=1e-5, str variant='v7') -> Tensor");
    m.def("_nearest_forward(Tensor x, Tensor weight, Tensor bias, int scale, "
          "float eps=1e-5, str variant='v7') -> Tensor");
    m.def("_nearest_k2_s2(Tensor x, Tensor weight, Tensor bias, float eps=1e-5, "
          "str variant='v7') -> Tensor");
    m.def("_inference_padded_s1(Tensor x, Tensor weight, Tensor bias, int padding, "
          "str padding_mode='circular', float eps=1e-5) -> Tensor");
    m.def("_alpha_residual(Tensor alpha, Tensor branch, Tensor residual) -> "
          "Tensor");
    m.def("_alpha_residual_pure_nhwc_forward(Tensor alpha, Tensor branch_nhwc, "
          "Tensor residual_nhwc) -> Tensor");
    m.def("_alpha_residual_pure_nhwc_forward_into(Tensor alpha, Tensor branch_nhwc, "
          "Tensor residual_nhwc, Tensor(a!) out_nhwc) -> ()");
    m.def("_alpha_residual_pure_nhwc_to_nchw_into(Tensor alpha, Tensor branch_nhwc, "
          "Tensor residual_nhwc, Tensor(a!) out_nchw) -> ()");
    m.def("_alpha_residual_pure_nhwc_backward(Tensor grad_nhwc, Tensor alpha, "
          "Tensor branch_nhwc, bool needs_alpha, bool needs_branch, "
          "bool needs_bias) -> (Tensor, Tensor, Tensor)");
    m.def("_channel_affine(Tensor scale, Tensor input, Tensor bias) -> Tensor");
    m.def("_channel_layernorm(Tensor input, Tensor weight, Tensor bias, float "
          "eps=1e-5) -> Tensor");
    m.def("_channel_layernorm_forward_stats(Tensor input, Tensor weight, Tensor bias, "
          "float eps) -> (Tensor, Tensor, Tensor)");
    m.def("_channel_layernorm_backward(Tensor grad_output, Tensor input, Tensor mean, "
          "Tensor denominator, Tensor weight, bool needs_input, bool needs_weight, "
          "bool needs_bias) -> (Tensor, Tensor, Tensor)");
    m.def("_layout_nchw_to_nhwc(Tensor x_nchw) -> Tensor");
    m.def("_layout_nhwc_to_nchw(Tensor x_nhwc, int B, int H, int W) -> Tensor");
    m.def("_channel_layernorm_pure_nhwc_forward_stats(Tensor x_nhwc, Tensor weight, "
          "Tensor bias, float eps, ScalarType? out_dtype=None, bool return_stats=True) "
          "-> (Tensor, Tensor, Tensor)");
    m.def("_channel_layernorm_pure_nhwc_backward(Tensor grad_nhwc, Tensor x_nhwc, "
          "Tensor mean, Tensor denominator, Tensor weight, Tensor? residual_grad_nhwc, "
          "bool needs_input, bool needs_weight, bool needs_bias) -> "
          "(Tensor, Tensor, Tensor)");
    m.def("_channel_layernorm_pure_nhwc_backward_into(Tensor grad_nhwc, Tensor x_nhwc, "
          "Tensor mean, Tensor denominator, Tensor weight, Tensor? residual_grad_nhwc, "
          "Tensor(a!)? out_dx_nhwc, bool needs_input, bool needs_weight, "
          "bool needs_bias) -> (Tensor, Tensor)");
    m.def("_alpha_residual_layernorm_pure_nhwc_forward(Tensor alpha, Tensor branch_nhwc, "
          "Tensor residual_nhwc, Tensor ln_weight, Tensor ln_bias, float eps, "
          "ScalarType? out_dtype=None, bool return_stats=False) -> "
          "(Tensor, Tensor, Tensor, Tensor)");
    m.def("_pointwise_lt_linear(Tensor x, Tensor w, Tensor? bias=None, bool fuse_gelu=False) -> Tensor");
    m.def("_pointwise_lt_mm(Tensor a, Tensor b, Tensor? bias=None, bool fuse_gelu=False) -> Tensor");
    m.def("_pointwise_lt_wgrad(Tensor dy, Tensor x) -> Tensor");
    m.def("_pointwise_lt_wgrad_acc(Tensor dy, Tensor x, Tensor(a!) acc) -> ()");
    m.def("_fused_gelu_nhwc_bwd_bias(Tensor dy_nhwc, Tensor x_nhwc, "
          "bool needs_bias) -> (Tensor, Tensor)");
    m.def("_fused_gelu_nhwc_to_nchw_fwd(Tensor x_nhwc, int B, int H, int W) -> Tensor");
    m.def("_fused_gelu_nhwc_to_nchw_fwd_into(Tensor x_nhwc, int B, int H, int W, Tensor(a!) out) -> ()");
    m.def("_fused_gelu_nhwc_to_nchw_bwd(Tensor dy_nchw, Tensor x_nhwc, "
          "bool needs_bias) -> (Tensor, Tensor)");
    m.def("_fused_gelu_nchw_to_nhwc_fwd(Tensor x_nchw) -> Tensor");
    m.def("_fused_gelu_nchw_to_nhwc_bwd(Tensor dy_nhwc, Tensor x_nchw) -> Tensor");
    m.def("_fused_gelu_nchw_to_nhwc_bwd_into(Tensor dy_nhwc, Tensor x_nchw, Tensor(a!) out) -> ()");
    m.def("_fused_conv1_pre_tc_fwd(Tensor x_nhwc, Tensor ln1_w, Tensor ln1_b, Tensor w1_1, Tensor b1_1, int B, int H, int W, float eps, ScalarType branch_dtype, bool apply_ln1=True) -> Tensor");
    m.def("_fused_conv1_post_tc_fwd(Tensor y_nchw, Tensor x_nhwc, Tensor w1_2, Tensor b1_2, Tensor alpha1, int B, int H, int W) -> Tensor");
    m.def("_fused_ffn_tc_fwd(Tensor x_mid_nhwc, Tensor ln2_w, Tensor ln2_b, Tensor w2_1, Tensor b2_1, Tensor w2_2, Tensor b2_2, Tensor alpha2, float eps, ScalarType branch_dtype, Tensor(a!)? out_nchw_opt, int B, int H, int W, int variant=-1) -> Tensor(a!)");
    m.def("_pointwise_wgrad(Tensor grad_output, Tensor input) -> Tensor");
#ifdef CONVERSE2D_WITH_CUDA
    m.def("_training_full_spectral(Tensor y, Tensor p, Tensor k, Tensor "
          "regularizer, int scale) -> Tensor");
    m.def("_training_pad_complex(Tensor x, int padding) -> Tensor");
    m.def("_training_real_crop(Tensor(a) spectrum, int padding) -> Tensor(a)");
    m.def("_training_circular_s1(Tensor x, Tensor weight, Tensor bias, int padding, float eps=1e-5) -> Tensor");
    m.def("_training_padded_s1(Tensor x, Tensor weight, Tensor bias, int padding, str padding_mode, float eps=1e-5) -> Tensor");
    m.def("_training_half_spectral(Tensor y, Tensor p, Tensor k, Tensor regularizer, int H, int W, int scale) -> Tensor");
    m.def("_training_product_pattern() -> Tensor");
    m.def("_fixed_filter_kind(int height, int width) -> int");
    m.def("_device_fp32_ridge_point(int device) -> float");
    m.def("_plan_s1_mixed(int device, int B, int C, int H0, int W0, int pad, int kh, "
          "ScalarType dtype, bool capturing=False, bool safe_lambda=True) -> (str, int, bool, float)");
    m.def("_plan_alias_mixed(int device, int B, int C, int H, int W, int scale, bool nearest, int kh, "
          "ScalarType dtype, bool capturing=False, bool safe_lambda=True) -> (str, int, bool, float)");
#endif
    m.def("_set_inference_path(str path) -> str");
    m.def("_inference_path() -> str");
    m.def("_set_training_path(str path) -> str");
    m.def("_training_path() -> str");
    m.def("_set_mixed_io(bool? enabled) -> bool");
    m.def("_mixed_io() -> bool");
    m.def("_sm_supports_dtype(int cc, ScalarType dtype) -> bool");
    m.def("clear_cache() -> ()");
    m.def("supports_cuda_graphs() -> bool");
    m.def("begin_graph_cache() -> ()");
    m.def("end_graph_cache() -> Tensor[]");
    m.def("prewarm_min_lambda(Tensor bias, float eps) -> float");
    m.def("_column_half_smem(int h, int w, int scale=1, bool nearest=False, bool padded=False) -> int");
    m.def("_plan_cache_sizes() -> int[]");
}
TORCH_LIBRARY_IMPL(converse2d, CompositeImplicitAutograd, m) {
    m.impl("forward", TORCH_FN(converse2d_forward));
    m.impl("_nearest_forward", TORCH_FN(converse2d_nearest_forward));
    m.impl("_nearest_k2_s2", TORCH_FN(converse2d_nearest_k2_s2));
    m.impl("_inference_padded_s1", TORCH_FN(converse2d_inference_padded_s1));
    m.impl("_alpha_residual", TORCH_FN(converse2d::peripheral::alpha_residual));
    m.impl("_alpha_residual_pure_nhwc_forward",
           TORCH_FN(converse2d::peripheral::alpha_residual_pure_nhwc_forward));
    m.impl("_alpha_residual_pure_nhwc_forward_into",
           TORCH_FN(converse2d::peripheral::alpha_residual_pure_nhwc_forward_into));
    m.impl("_alpha_residual_pure_nhwc_to_nchw_into",
           TORCH_FN(converse2d::peripheral::alpha_residual_pure_nhwc_to_nchw_into));
    m.impl("_alpha_residual_pure_nhwc_backward",
           TORCH_FN(converse2d::peripheral::alpha_residual_pure_nhwc_backward));
    m.impl("_channel_affine", TORCH_FN(converse2d::peripheral::channel_affine));
    m.impl("_channel_layernorm",
           TORCH_FN(converse2d::peripheral::channel_layernorm));
    m.impl("_channel_layernorm_forward_stats",
           TORCH_FN(converse2d::peripheral::channel_layernorm_forward_stats));
    m.impl("_channel_layernorm_backward",
           TORCH_FN(converse2d::peripheral::channel_layernorm_backward));
    m.impl("_layout_nchw_to_nhwc",
           TORCH_FN(converse2d::peripheral::layout_nchw_to_nhwc));
    m.impl("_layout_nhwc_to_nchw",
           TORCH_FN(converse2d::peripheral::layout_nhwc_to_nchw));
    m.impl("_channel_layernorm_pure_nhwc_forward_stats",
           TORCH_FN(converse2d::peripheral::channel_layernorm_pure_nhwc_forward_stats));
    m.impl("_channel_layernorm_pure_nhwc_backward",
           TORCH_FN(converse2d::peripheral::channel_layernorm_pure_nhwc_backward));
    m.impl("_channel_layernorm_pure_nhwc_backward_into",
           TORCH_FN(converse2d::peripheral::channel_layernorm_pure_nhwc_backward_into));
    m.impl("_alpha_residual_layernorm_pure_nhwc_forward",
           TORCH_FN(converse2d::peripheral::alpha_residual_layernorm_pure_nhwc_forward));
    m.impl("_pointwise_lt_linear",
           TORCH_FN(converse2d::peripheral::pointwise_lt_linear));
    m.impl("_pointwise_lt_mm",
           TORCH_FN(converse2d::peripheral::pointwise_lt_mm));
    m.impl("_pointwise_lt_wgrad",
           TORCH_FN(converse2d::peripheral::pointwise_lt_wgrad));
    m.impl("_pointwise_lt_wgrad_acc",
           TORCH_FN(converse2d::peripheral::pointwise_lt_wgrad_acc));
    m.impl("_fused_gelu_nhwc_bwd_bias",
           TORCH_FN(converse2d::peripheral::fused_gelu_nhwc_bwd_bias));
    m.impl("_fused_gelu_nhwc_to_nchw_fwd",
           TORCH_FN(converse2d::peripheral::fused_gelu_nhwc_to_nchw_fwd));
    m.impl("_fused_gelu_nhwc_to_nchw_fwd_into",
           TORCH_FN(converse2d::peripheral::fused_gelu_nhwc_to_nchw_fwd_into));
    m.impl("_fused_gelu_nhwc_to_nchw_bwd",
           TORCH_FN(converse2d::peripheral::fused_gelu_nhwc_to_nchw_bwd));
    m.impl("_fused_gelu_nchw_to_nhwc_fwd",
           TORCH_FN(converse2d::peripheral::fused_gelu_nchw_to_nhwc_fwd));
    m.impl("_fused_gelu_nchw_to_nhwc_bwd",
           TORCH_FN(converse2d::peripheral::fused_gelu_nchw_to_nhwc_bwd));
    m.impl("_fused_gelu_nchw_to_nhwc_bwd_into",
           TORCH_FN(converse2d::peripheral::fused_gelu_nchw_to_nhwc_bwd_into));
    m.impl("_fused_conv1_pre_tc_fwd",
           TORCH_FN(converse2d::peripheral::fused_conv1_pre_tc_fwd));
    m.impl("_fused_conv1_post_tc_fwd",
           TORCH_FN(converse2d::peripheral::fused_conv1_post_tc_fwd));
    m.impl("_fused_ffn_tc_fwd",
           TORCH_FN(converse2d::peripheral::fused_ffn_tc_fwd));
    m.impl("_pointwise_wgrad", TORCH_FN(converse2d::peripheral::pointwise_wgrad));
#ifdef CONVERSE2D_WITH_CUDA
    m.impl("_training_full_spectral",
           TORCH_FN(converse2d::full_training::full_spectral));
m.impl("_training_pad_complex", TORCH_FN(converse2d::full_training::circular_pad_complex));
    m.impl("_training_real_crop", TORCH_FN(converse2d::full_training::real_crop));
    m.impl("_training_circular_s1", TORCH_FN(converse2d_training_circular_s1));
    m.impl("_training_padded_s1", TORCH_FN(converse2d_training_padded_s1));
    m.impl("_training_half_spectral", TORCH_FN(converse2d::half_training::spectral));
    m.impl("_training_product_pattern", TORCH_FN(converse2d::full_training::product_pattern_report));
    m.impl("_fixed_filter_kind", TORCH_FN(converse2d::inference::fixed_filter_kind));
    m.impl("_device_fp32_ridge_point", TORCH_FN(device_fp32_ridge_point));
    m.impl("_plan_s1_mixed", TORCH_FN(plan_s1_mixed_op));
    m.impl("_plan_alias_mixed", TORCH_FN(plan_alias_mixed_op));
#endif
    m.impl("_set_inference_path", TORCH_FN(converse2d::runtime::set_path));
    m.impl("_inference_path", TORCH_FN(converse2d::runtime::path_name));
    m.impl("_set_training_path", TORCH_FN(converse2d::runtime::set_training_path));
    m.impl("_training_path", TORCH_FN(converse2d::runtime::training_path_name));
    m.impl("_set_mixed_io", TORCH_FN(converse2d::runtime::set_mixed_io));
    m.impl("_mixed_io", TORCH_FN(converse2d::runtime::mixed_io));
    m.impl("_sm_supports_dtype", TORCH_FN(sm_supports_dtype));
    m.impl("clear_cache", TORCH_FN(clear_all_caches));
    m.impl("supports_cuda_graphs", TORCH_FN(supports_cuda_graphs));
    m.impl("begin_graph_cache", TORCH_FN(begin_graph_cache));
    m.impl("end_graph_cache", TORCH_FN(end_graph_cache_op));
    m.impl("prewarm_min_lambda", [](const at::Tensor &bias, double eps) -> double {
        return prewarm_min_lambda(bias, eps);
    });
    m.impl("_column_half_smem", TORCH_FN(column_half_smem));
    m.impl("_plan_cache_sizes", TORCH_FN(plan_cache_sizes));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
