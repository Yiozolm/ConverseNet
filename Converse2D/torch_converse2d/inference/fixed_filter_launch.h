#pragma once
#include <cstdint>
#include <cuda_runtime.h>

// Plain interface between fixed_filter.cpp and the cuFFTDx units, which
// include no ATen headers: torch's nvcc flags forbid the __half operators
// that cuFFTDx's headers use, and those units undefine them.
namespace converse2d::fixed_filter {
enum Kind : int { NONE = 0, FUSED = 1, COLUMN = 2 };
constexpr int64_t kMaxGridY = 65535;

// Separable tap tables for on-chip H(u, v) recomputation (odd kh in {3, 5, 7},
// arbitrary kw): tab (KB*C*(W/2+1)*kh), twid (H) = exp(-2 pi i u / H), lamv (C).
struct TapTables {
    const void *tab = nullptr;
    const void *twid = nullptr;
    const float *lamv = nullptr;
    int kh = 3;
};

// Compiled s=1 planes (NONE when the build has no cuFFTDx):
//   FUSED  N x N for N in {36, 64, 96, 100, 128}: one kernel per plane;
//   COLUMN H in {96, 128, 256, 512, 1024}, any W >= 2: cuFFT row R2C, cuFFTDx
//          column FFT * G * inverse FFT in place, cuFFT row C2R.
Kind kind(int64_t h, int64_t w);
// Row pitch (complex) of the COLUMN / ALIAS half spectrum: W/2+1 rounded up to 8.
int64_t pitch(int64_t w);

// Single-pass packed-row-pair SMEM fusion for square planes N in {36, 64, 100}.
// Uses separable taps when `taps != nullptr`, else cached G^T (`gt`).
int64_t fused_smem(int64_t n);
cudaError_t launch_fused(const float *x, const void *gt, float *out,
                         int64_t planes, int64_t channels, int64_t n,
                         bool batch_kernels, cudaStream_t stream,
                         const TapTables *taps = nullptr);

// Generic loop single-pass SMEM fusion for {96x96, 128x128, 128x256}.
// Returns required dynamic SMEM bytes, or 0 if not compiled for (h, w).
int64_t fused_gen_smem(int64_t h, int64_t w);
cudaError_t launch_fused_gen(const float *x, const void *gt, float *out,
                             int64_t planes, int64_t channels, int64_t h,
                             int64_t w, bool batch_kernels, cudaStream_t stream,
                             const TapTables *taps = nullptr);

// Three-pass s=1 column filter (supports whole tensors and L2-tiled chunks via
// plane_offset). Uses separable taps + 90-degree twid symmetry when taps != nullptr.
int64_t column_smem(int64_t h);
cudaError_t launch_column(void *z, const void *gt, int64_t planes,
                          int64_t channels, int64_t h, int64_t w,
                          bool batch_kernels, int64_t plane_offset,
                          cudaStream_t stream, const TapTables *taps = nullptr);

// Alias-coupled three-pass cuFFTDx column fusion for s in {2, 3}.
bool alias_supported(int64_t hs, int64_t ws, int64_t scale);
int64_t alias_smem(int64_t hs, int64_t scale);
cudaError_t launch_alias_column(void *z, const void *fy, int64_t planes,
                                int64_t channels, int64_t h, int64_t w,
                                int64_t scale, bool batch_kernels,
                                int64_t plane_offset, cudaStream_t stream,
                                const TapTables &taps);
} // namespace converse2d::fixed_filter
