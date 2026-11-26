#pragma once
#include <ATen/ATen.h>
#include <utility>
// power=false: the caller forms |FB|^2 itself (s=1 CUDA inference), so a
// miss prepares only FB; a later hit that needs the power spectrum adds it.
std::pair<at::Tensor, at::Tensor> spectrum(const at::Tensor &,
                                           const at::Tensor &, int64_t, int64_t,
                                           int64_t, bool, bool power = true);
#ifdef CONVERSE2D_WITH_CUDA
// output_scale (0 = none) multiplies the corrected spectrum (s=1, or fused
// s in {2, 3}); fuse_alias runs the one-pass register solve for s in {2, 3}.
at::Tensor converse_spectral_cuda(const at::Tensor &, const at::Tensor &,
                                  const at::Tensor &, const at::Tensor &,
                                  const at::Tensor &, int64_t, int64_t, int64_t,
                                  bool, double output_scale = 0.0,
                                  bool fuse_alias = false);
at::Tensor converse_psf_cuda(const at::Tensor &, int64_t, int64_t);
#endif
