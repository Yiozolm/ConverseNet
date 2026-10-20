#pragma once
#include <ATen/ATen.h>
#include <utility>
// power=false: the caller forms |FB|^2 itself (s=1 CUDA inference), so a
// miss prepares only FB; a later hit that needs the power spectrum adds it.
std::pair<at::Tensor, at::Tensor> spectrum(const at::Tensor &,
                                           const at::Tensor &, int64_t, int64_t,
                                           int64_t, bool, bool power = true);
#ifdef CONVERSE2D_WITH_CUDA
// output_scale (s=1 only; 0 = none) multiplies the corrected spectrum.
at::Tensor converse_spectral_cuda(const at::Tensor &, const at::Tensor &,
                                  const at::Tensor &, const at::Tensor &,
                                  const at::Tensor &, int64_t, int64_t, int64_t,
                                  bool, double output_scale = 0.0);
at::Tensor converse_psf_cuda(const at::Tensor &, int64_t, int64_t);
#endif
