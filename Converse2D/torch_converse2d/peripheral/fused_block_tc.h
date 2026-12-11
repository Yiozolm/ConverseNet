#pragma once
#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <cstdint>

#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
#include <cuda_runtime_api.h>
#endif

namespace converse2d::peripheral {

// Fused inference Tensor Core kernels for ConverseBlock pointwise 1x1 chains:
//   - Pre:     [LN1] -> pw1_1 (C->2C) -> exact GELU -> NHWC-to-NCHW
//   - Post:    NCHW-to-NHWC + exact GELU -> pw1_2 (2C->C) -> AlphaResidual
//   - FlashFFN: LN2 -> pw2_1 (C->2C) -> exact GELU -> pw2_2 (2C->C) -> AlphaResidual [+ optional NHWC->NCHW]
//   - PostFfn:  combined Post + FlashFFN (C=64)
at::Tensor fused_conv1_pre_tc_fwd(
    const at::Tensor& x_nhwc, const at::Tensor& ln1_w, const at::Tensor& ln1_b,
    const at::Tensor& w1_1, const at::Tensor& b1_1,
    int64_t B, int64_t H, int64_t W, double eps,
    at::ScalarType branch_dtype, bool apply_ln1 = true);

at::Tensor fused_conv1_post_tc_fwd(
    const at::Tensor& y_nchw, const at::Tensor& x_nhwc,
    const at::Tensor& w1_2, const at::Tensor& b1_2, const at::Tensor& alpha1,
    int64_t B, int64_t H, int64_t W);

at::Tensor fused_ffn_tc_fwd(
    const at::Tensor& x_mid_nhwc, const at::Tensor& ln2_w, const at::Tensor& ln2_b,
    const at::Tensor& w2_1, const at::Tensor& b2_1,
    const at::Tensor& w2_2, const at::Tensor& b2_2,
    const at::Tensor& alpha2, double eps, at::ScalarType branch_dtype,
    const c10::optional<at::Tensor>& out_nchw_opt,
    int64_t B, int64_t H, int64_t W, int64_t variant = -1);

at::Tensor fused_post_ffn_tc_fwd(
    const at::Tensor& y_nchw, const at::Tensor& x_nhwc,
    const at::Tensor& w1_2, const at::Tensor& b1_2, const at::Tensor& alpha1,
    const at::Tensor& ln2_w, const at::Tensor& ln2_b,
    const at::Tensor& w2_1, const at::Tensor& b2_1,
    const at::Tensor& w2_2, const at::Tensor& b2_2,
    const at::Tensor& alpha2, double eps, at::ScalarType branch_dtype,
    const c10::optional<at::Tensor>& out_nchw_opt,
    int64_t B, int64_t H, int64_t W, int64_t variant = -1);

#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
namespace tc {

enum class Operation { Pre, Post, Ffn, PostFfn };
enum class Precision { Fp16, Bf16 };
enum Variant {
    Wmma = 0,
    Mma = 1,
    Preload32 = 2,
    Persistent32 = 3,
    Persistent64 = 4,
    Preload64 = 5,
    WmmaPreload32 = 6,
    Wide64 = 7,
    WideK64 = 8,
};

struct Arguments {
    const void* x = nullptr;
    const void* y = nullptr;
    const void* pre_weight = nullptr;
    const void* expand_weight = nullptr;
    const void* project_weight = nullptr;
    const float* norm_weight = nullptr;
    const float* norm_bias = nullptr;
    const float* pre_bias = nullptr;
    const float* expand_bias = nullptr;
    const float* project_bias = nullptr;
    const float* pre_alpha = nullptr;
    const float* project_alpha = nullptr;
    void* out = nullptr;
    int batch = 0;
    int spatial = 0;
    int device = 0;
    bool turing = false;
    float eps = 0.f;
    bool apply_norm = false;
};

cudaError_t launch(Operation op, Precision low, bool float_residual, int channels,
                   bool nchw, int variant, int sm_count, int cc, const Arguments& args,
                   cudaStream_t stream);

} // namespace tc
#endif

} // namespace converse2d::peripheral
