#pragma once
#include <ATen/ATen.h>
#include <utility>
// power=false: the caller forms |FB|^2 itself (s=1 CUDA inference), so a
// miss prepares only FB; a later hit that needs the power spectrum adds it.
std::pair<at::Tensor, at::Tensor> spectrum(const at::Tensor &,
                                           const at::Tensor &, int64_t, int64_t,
                                           int64_t, bool, bool power = true);
#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
// output_scale (0 = none) multiplies the corrected spectrum (s=1, or fused
// s in {2, 3}); fuse_alias runs the one-pass register solve for s in {2, 3}.
// When compensated is true (CUDA half-spectrum non-Legacy with non-FP32 OTF),
// the 5th tensor is contiguous FP32 bias (1,C,1,1) and the solve runs in
// pure-FP32 double-float (df64) with inline |FB|^2 and unrounded df64 Q.
at::Tensor converse_spectral_cuda(const at::Tensor &, const at::Tensor &,
                                  const at::Tensor &, const at::Tensor &,
                                  const at::Tensor &, int64_t, int64_t, int64_t,
                                  bool, double output_scale = 0.0,
                                  bool fuse_alias = false,
                                  bool compensated = false,
                                  double eps = 0.0);
at::Tensor converse_psf_cuda(const at::Tensor &, int64_t, int64_t);
bool launch_inference_alias_fused_taps(const at::Tensor &y,
                                       const at::Tensor &prior,
                                       const at::Tensor &tab,
                                       const at::Tensor &twid,
                                       const at::Tensor &uz,
                                       const at::Tensor &lambda,
                                       at::Tensor &out, int64_t H, int64_t W,
                                       int64_t s, bool batch_kernels,
                                       int64_t kh, double output_scale,
                                       cudaStream_t stream,
                                       const at::Tensor &fb_exact = at::Tensor(),
                                       const at::Tensor &needs_df64 = at::Tensor(),
                                       int64_t kc = 0);
#endif
