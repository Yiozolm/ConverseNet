#pragma once
#include <cstdint>
#include <cuda_runtime.h>

// Plain interface between fixed_filter.cpp and the cuFFTDx units, which
// include no ATen headers: torch's nvcc flags forbid the __half operators
// that cuFFTDx's headers use, and those units undefine them.
namespace converse2d::fixed_filter {
enum Kind : int { NONE = 0, FUSED = 1, COLUMN = 2 };
// Compiled planes (NONE when the build has no cuFFTDx):
//   FUSED  N x N for N in {36, 64, 100}: one kernel per plane;
//   COLUMN H in {128, 256, 512, 1024}, any W >= 2: cuFFT row R2C, cuFFTDx
//          column FFT * G * inverse FFT in place, cuFFT row C2R.
Kind kind(int64_t h, int64_t w);
// Row pitch (complex) of the COLUMN half spectrum: W/2+1 rounded up to 8.
int64_t pitch(int64_t w);
cudaError_t launch_fused(const float *x, const void *gt, float *out,
                         int64_t planes, int64_t channels, int64_t n,
                         bool batch_kernels, cudaStream_t stream);
cudaError_t launch_column(void *z, const void *gt, int64_t planes,
                          int64_t channels, int64_t h, int64_t w,
                          bool batch_kernels, cudaStream_t stream);
} // namespace converse2d::fixed_filter
