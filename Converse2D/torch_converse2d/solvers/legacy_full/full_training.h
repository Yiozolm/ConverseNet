#pragma once
#include <ATen/ATen.h>
#include <string>

namespace converse2d::full_training {
at::Tensor full_spectral(at::Tensor y, at::Tensor p, at::Tensor k,
                         at::Tensor regularizer, int64_t scale);
at::Tensor spatial(at::Tensor x, at::Tensor prior, at::Tensor weight,
                   at::Tensor bias, int64_t scale, double eps);
at::Tensor circular_pad_complex(at::Tensor x, int64_t padding);
at::Tensor circular_s1_full(at::Tensor x, at::Tensor weight, at::Tensor bias,
                            int64_t padding, double eps);
at::Tensor padded_s1_full(at::Tensor x, at::Tensor weight, at::Tensor bias,
                          int64_t padding, int64_t pad_mode,
                          const std::string &padding_mode, double eps);
at::Tensor real_crop(at::Tensor spectrum, int64_t padding);
// Measures, once per device, which product ATen's FP32 complex multiply fuses
// and makes the fused kernels follow it; see full_kernels.cu.
void ensure_product_pattern();
at::Tensor product_pattern_report();

#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
// Per-backward state for s1 B=2/4 batch-reduction fusion (internal to legacy_full).
struct Scale1BatchAdjoint {
    at::Tensor gy, gp, gd, intermediate_gy;
    at::Tensor g, p, k, y, d;
};

Scale1BatchAdjoint full_scale1_batch_prepare_cuda(
    at::Tensor g, at::Tensor p, at::Tensor k, at::Tensor y, at::Tensor d,
    bool need_independent_y, bool need_prior);
at::Tensor full_scale1_batch_kernel_cuda(const Scale1BatchAdjoint &stage,
                                         at::Tensor power, bool shared);
#endif
} // namespace converse2d::full_training
