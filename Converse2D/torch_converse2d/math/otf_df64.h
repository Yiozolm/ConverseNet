#pragma once
// Unified pure-FP32 two-component (df64) / FP64-rfft2 high-precision OTF builder
// shared by inference/otf_cache, inference/psf_tables, and training/half/half_psf_kernels.
// Zero FP64 device instructions for kh * kw <= 64 (H, W <= 2^22); falls back to
// FP64 pad+roll+rfft2 for larger kernels.
#include <ATen/ATen.h>
#include <cstdint>
#include <utility>

namespace converse2d::otf {
#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
constexpr int64_t kMaxDf64Taps = 64;
constexpr int64_t kMaxDf64Dim = int64_t{1} << 22;

// Builds separable df64 pair tables:
//   r: (kh, H, 4) float32 (packed Df64Complex, exp(-2 pi i u (a - kh/2) / H))
//   s: (kb * channels, kh, W/2 + 1, 4) float32 (horizontal DFT of rows of weight)
// Optionally fuses lam = sigmoid(bias - 9) + eps (shape {1, lam_C, 1, 1}) into column_sums.
std::pair<at::Tensor, at::Tensor> build_pair_tables_df64(
    const at::Tensor &weight, int64_t H, int64_t W, int64_t channels,
    const at::Tensor &bias = at::Tensor(), int64_t lam_C = 0, double eps = 0.0,
    at::Tensor *lam_out = nullptr, const int *pred_if_nonzero = nullptr);

// Device-predicated df64 half-spectrum OTF FB[kb, kc, H, W/2 + 1] (complex64).
// Requires kh * kw <= kMaxDf64Taps and H, W <= kMaxDf64Dim. When pred_if_nonzero
// holds 0 on-device, all three kernels exit immediately (0 D2H sync, Graph safe).
at::Tensor build_otf_df64_if(
    const at::Tensor &weight, int64_t H, int64_t W,
    const at::Tensor &pred_if_nonzero, bool transpose_uv = false);

// Builds half-spectrum OTF FB[kb, kc, H, W/2 + 1] (or [kb, kc, W/2 + 1, H] when
// transpose_uv is true for coalesced s=1 column reads) rounded once from ~48-bit
// df64 (kh * kw <= 64 and H, W <= 2^22, unless force_fp64) or FP64 rfft2,
// plus optional regularizer lam[1, C, 1, 1] when bias is defined.
std::pair<at::Tensor, at::Tensor> build_otf_and_lam(
    const at::Tensor &weight, const at::Tensor &bias,
    int64_t H, int64_t W, int64_t C, double eps, bool force_fp64 = false,
    bool transpose_uv = false);
#endif
} // namespace converse2d::otf
