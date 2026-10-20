#pragma once
#include <ATen/ATen.h>
#include <cstdint>

// s=1 inference with the prior equal to x (every Converse2D module call) is a
// fixed filter: with fx0 = fy, the correction fx0 + conj(FB) (fy - FB fx0) /
// (|FB|^2 + lambda) equals fy * G,
//   G = (lambda + conj FB) / (|FB|^2 + lambda),
// so out = irfft2(rfft2(x) * G / (H W)). fixed_filter runs it through the
// cuFFTDx kernels of fixed_filter_launch.h, with G formed in FP32 straight
// from the taps (fixed_filter_transfer.cu) and cached like the PSF spectrum
// (versioned weight and bias, graph-owned under a graph cache scope).
// Not bit-identical to the v4.0.0 correction; admitted by the FP64 budgets.
namespace converse2d::inference {
#ifdef CONVERSE2D_WITH_CUDA
// Returns an undefined tensor, and the caller keeps the folded path, unless
// the plane has a compiled kernel (a cuFFTDx build), the kernel has at most
// 64 taps, weight and bias are module parameters (trainable leaves outside
// inference mode, whose G is cached) and autocast is off. Under stream
// capture it also needs a graph cache scope and row plans made beforehand.
at::Tensor fixed_filter(const at::Tensor &x, const at::Tensor &weight,
                        const at::Tensor &bias, double eps);
// 0: no kernel, 1: fused single pass, 2: row cuFFT + cuFFTDx column pass.
int64_t fixed_filter_kind(int64_t h, int64_t w);
// G^T (KB, C, W/2+1, H) for contiguous weight (KB, KC, kh, kw) and lambda (C).
void launch_fixed_filter_transfer(const at::Tensor &weight,
                                  const at::Tensor &lambda, at::Tensor &gt,
                                  int64_t H, int64_t W);
#endif
} // namespace converse2d::inference
