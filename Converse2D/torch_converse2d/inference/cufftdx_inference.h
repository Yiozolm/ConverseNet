#pragma once
#include <ATen/ATen.h>
#include <cstdint>

// cuFFTDx inference acceleration for s=1 (fixed filter) and s in {2, 3}
// (alias-coupled three-pass column fusion and separable-tap spectral fallback):
//   - s=1 with prior == x: out = irfft2(rfft2(x) * G),
//       G = (lambda + conj FB) / (|FB|^2 + lambda) / (H W).
//     Odd kh in {3, 5, 7} evaluate G on chip from separable tap tables (zero
//     G^T DRAM stream, two-component FP32 table build, 90/180-deg twid symmetry);
//     other small kernels (kh * kw <= 64) use cached G^T in two-component FP32.
//   - s in {2, 3} with odd kh in {3, 5, 7}: alias-coupled three-pass cuFFTDx
//     column fusion with on-chip separable taps (explicit x0 or implicit
//     nearest prior via uz factor), or 1-pass separable-tap spectral fusion for
//     heights outside cuFFTDx dispatch.
//   - Hardware-parameter Roofline dispatch (M_SMEM, M_L2, SMs, max_threads_per_sm)
//     selects single-pass SMEM fusion vs three-pass and enables wave-aware
//     L2-resident tiling with safe persistence cleanup on high-L2/SM GPUs.
// Not bit-identical to the legacy path; admitted by the release FP64 budgets.
namespace converse2d::inference {
#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
// s=1 fused padded single-pass cuFFTDx inference (pad/crop in kernel across
// circular/replicate/reflect/constant, supporting FP32/FP16/BF16 spatial I/O).
at::Tensor fixed_filter_padded_s1(const at::Tensor &x, const at::Tensor &weight,
                                  const at::Tensor &bias, int64_t pad,
                                  int pad_mode, double eps);

// s=1 fixed filter. Returns an undefined tensor (caller keeps folded) unless
// eligible (compiled plane, <= 64 taps, cacheable module parameters, autocast
// off, 16-byte aligned input, and graph cache scope / pre-built plans if capturing).
at::Tensor fixed_filter(const at::Tensor &x, const at::Tensor &weight,
                        const at::Tensor &bias, double eps);

// s in {2, 3} alias-coupled inference with explicit prior x0. Returns an
// undefined tensor (caller keeps the bitwise folded s>1 path) unless eligible.
at::Tensor fixed_filter_alias(const at::Tensor &x, const at::Tensor &x0,
                              const at::Tensor &weight, const at::Tensor &bias,
                              int64_t scale, double eps);

// s in {2, 3} alias-coupled inference with implicit nearest-neighbor prior
// (no HR x0 materialization or HR row R2C). Returns an undefined tensor if
// ineligible.
at::Tensor fixed_filter_alias_nearest(const at::Tensor &x,
                                      const at::Tensor &weight,
                                      const at::Tensor &bias, int64_t scale,
                                      double eps);

// 0: no kernel, 1: fused single pass, 2: row cuFFT + cuFFTDx column pass.
int64_t fixed_filter_kind(int64_t h, int64_t w);

// Two-component FP32 transfer / tap table builders (fixed_filter_transfer.cu).
void launch_fixed_filter_transfer(const at::Tensor &weight,
                                  const at::Tensor &lambda, at::Tensor &gt,
                                  int64_t H, int64_t W);
void launch_fixed_filter_tap_tables(const at::Tensor &weight, at::Tensor &tab,
                                    at::Tensor &twid, at::Tensor &uz,
                                    int64_t H, int64_t W, int64_t channels,
                                    int64_t nearest_scale = 1,
                                    at::Tensor *tab_lo = nullptr,
                                    at::Tensor *twid_lo = nullptr);
// Pure-FP32 two-component (df64) separable direct-DFT OTF builder for small
// kernels (kh * kw <= 64, H, W <= 2^22): avoids FP32 rfft2 spectral-zero noise
// without invoking device FP64 instructions.
void launch_check_alias_taps_safe_cuda(const at::Tensor &tab, const at::Tensor &twid,
                                       const at::Tensor &lambda, at::Tensor &needs_df64,
                                       int64_t kb, int64_t channels,
                                       int64_t H_lr, int64_t W_lr,
                                       int64_t scale, int64_t kh);
at::Tensor launch_fixed_filter_otf_df64(const at::Tensor &weight,
                                        int64_t H, int64_t W);
#endif
} // namespace converse2d::inference
