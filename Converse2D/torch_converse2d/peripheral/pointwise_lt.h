#pragma once
#include <ATen/ATen.h>
#include <c10/util/Optional.h>

namespace converse2d::peripheral {

// Autotuned strict-FP32 / Tensor-Core cuBLASLt 1x1 pointwise GEMM backend.
// Always uses CUBLAS_COMPUTE_32F (never TF32) and deterministic non-atomic
// reduction schemes. Falls back cleanly to ATen when disabled or unsupported.

// Row-major: y[M, N] = x[M, K] @ w[N, K]^T (+ bias[N]), optional fused GELU.
at::Tensor pointwise_lt_linear(
    const at::Tensor& x, const at::Tensor& w,
    const c10::optional<at::Tensor>& bias, bool fuse_gelu);

// Row-major: y[M, N] = a[M, K] @ b[K, N] (+ bias[N]), optional fused GELU.
at::Tensor pointwise_lt_mm(
    const at::Tensor& a, const at::Tensor& b,
    const c10::optional<at::Tensor>& bias, bool fuse_gelu);

// Row-major: dw[N, K] = dy[M, N]^T @ x[M, K], always FP32 output.
at::Tensor pointwise_lt_wgrad(const at::Tensor& dy, const at::Tensor& x);

// In-place accumulate: acc[N, K] += dy[M, N]^T @ x[M, K] (acc is FP32).
void pointwise_lt_wgrad_acc(const at::Tensor& dy, const at::Tensor& x, at::Tensor acc);

// Clear the bounded cuBLASLt autotuner cache (wired into converse2d::clear_cache).
void clear_pointwise_lt_cache();

} // namespace converse2d::peripheral
