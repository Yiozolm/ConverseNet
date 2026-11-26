#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <string>

// CUDA half-spectrum inference pipeline selection and its own cuFFT plans.
namespace converse2d::inference {
// CONVERSE2D_INFERENCE_PATH (read at first use; `_set_inference_path`
// overrides it for diagnosis):
//   fixed  (default) s=1 with the prior equal to x through the cuFFTDx fixed
//          filter where a kernel is compiled for the plane, otherwise folded;
//   folded s=1 forms |FB|^2 in its correction kernel, inverts through an own,
//          probe-admitted C2R plan (no ATen input copy) and, on power-of-two
//          planes, folds the inverse FFT's 1/N into the correction (exact);
//          the bytes of the v4.0.0 path;
//   legacy the v4.0.0 pipeline (cached power spectrum, ATen inverse).
// Every path applies only to CUDA calls with GradMode disabled.
enum class Path : int { Legacy = 0, Folded = 1, Fixed = 2 };
Path path();
std::string set_path(const std::string &name); // returns the previous name

#ifdef CONVERSE2D_WITH_CUDA
// Unnormalized irfft2 of this call's own contiguous complex64 half spectrum
// (B, C, h, w/2+1), consumed in place. An own plan is used only if a random
// probe reproduced ATen's irfft2(norm="forward") bit for bit on this device
// and shape; otherwise (or during capture without a cached plan) ATen runs.
at::Tensor irfft2_unnormalized(at::Tensor z, int64_t h, int64_t w);

// Batched 1D row transforms of the fixed filter's three-pass path between
// dense real rows of length w and half-spectrum rows with a pitch (complex).
// rows_ready creates both plans (never during stream capture).
bool rows_ready(int device, int64_t rows, int64_t w, int64_t pitch);
void rows_forward(const at::Tensor &x, at::Tensor &z, int64_t w, int64_t pitch);
void rows_inverse(at::Tensor &z, at::Tensor &out, int64_t w, int64_t pitch);
void rows_forward_ptr(const float *x, void *z, int device, int64_t rows,
                      int64_t w, int64_t pitch, const at::Tensor &like);
void rows_inverse_ptr(void *z, float *out, int device, int64_t rows, int64_t w,
                      int64_t pitch, const at::Tensor &like);
#endif
} // namespace converse2d::inference
