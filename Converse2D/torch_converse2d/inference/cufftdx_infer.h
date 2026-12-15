#pragma once
#include "../core/mixed_io.h"
#include <cstdint>
#include <cuda_runtime.h>

// Plain interface between fixed_filter.cpp and the cuFFTDx units, which
// include no ATen headers: torch's nvcc flags forbid the __half operators
// that cuFFTDx's headers use, and those units undefine them.
namespace converse2d::fixed_filter {
enum Kind : int { NONE = 0, FUSED = 1, COLUMN = 2, FUSED_GEN = 3 };
constexpr int64_t kMaxGridY = 65535;

// Separable tap tables for on-chip H(u, v) recomputation (odd kh in {3, 5, 7},
// arbitrary kw): tab (KB*C*(W/2+1)*kh), twid (H) = exp(-2 pi i u / H), lamv (C),
// optional uz (W/2+1) horizontal nearest-repeat factor for implicit nearest s>1.
struct TapTables {
    const void *tab = nullptr;
    const void *twid = nullptr;
    const float *lamv = nullptr;
    int kh = 3;
    const void *uz = nullptr;
    const void *tab_lo = nullptr;
    const void *twid_lo = nullptr;
};

// Compiled s=1 planes (NONE when the build has no cuFFTDx):
//   FUSED  single-pass ZSplit SMEM planes;
//   COLUMN cuFFT row R2C, cuFFTDx column FFT * G * inverse FFT, cuFFT row C2R.
Kind kind(int64_t h, int64_t w);
// Row pitch (complex) of the COLUMN / ALIAS half spectrum: W/2+1 rounded up to 8.
int64_t pitch(int64_t w);
int64_t column_groups(int64_t h, int64_t w);

// Single-pass packed-row-pair ZSplit SMEM fusion for all even-dimension planes
// fitting in SMEM (36x36, 64x64, 100x100, 32x40, 64x96, 64x128, 80x80,
// 96x64, 96x96, 96x128, 128x64, 128x96, 128x128).
int64_t fused_smem(int64_t h, int64_t w, bool use_taps = true);
cudaError_t launch_fused(const float *x, const void *gt, float *out,
                         int64_t planes, int64_t channels, int64_t h,
                         int64_t w, bool batch_kernels, cudaStream_t stream,
                         const TapTables *taps = nullptr, int dev = -1);

// Generic loop single-pass SMEM fusion for large SMEM planes (128x256).
int64_t fused_gen_smem(int64_t h, int64_t w);
cudaError_t launch_fused_gen(const float *x, const void *gt, float *out,
                             int64_t planes, int64_t channels, int64_t h,
                             int64_t w, bool batch_kernels, cudaStream_t stream,
                             const TapTables *taps = nullptr, int dev = -1);

// Mixed-precision (FP16/BF16 spatial I/O + FP32 on-chip cuFFTDx spectrum)
// and fused padded s=1 single-pass inference launches.
int64_t fused_mixed_smem(int64_t h, int64_t w, bool use_taps = true);
cudaError_t launch_fused_mixed(const void *x, const void *gt, void *out,
                               int64_t planes, int64_t channels,
                               int64_t h0, int64_t w0, int64_t pad, int pad_mode,
                               MixedDtype dtype, bool batch_kernels,
                               cudaStream_t stream, const TapTables *taps = nullptr,
                               int dev = -1);
cudaError_t launch_fused_gen_mixed(const void *x, void *out, int64_t planes,
                                   int64_t channels, int64_t h, int64_t w, MixedDtype dtype,
                                   bool batch_kernels, cudaStream_t stream,
                                   const TapTables *taps, int dev = -1);

// Power-of-2 plane-scaled __half2 SMEM spectrum 1-Pass (LoopHalf) and
// fused pad/crop 3-Pass spectra (ColumnFloat and ColumnHalf) for large mixed-IO planes.
int64_t loop_half_smem(int64_t h, int64_t w);
cudaError_t launch_padded_loop_half(const void *x, void *out, int64_t planes,
                                    int64_t channels, int64_t h0, int64_t w0,
                                    int64_t pad, int pad_mode, MixedDtype dtype,
                                    bool batch_kernels, cudaStream_t stream,
                                    const TapTables &taps, int dev = -1);
bool padded_column_float_supported(int64_t h, int64_t w);
bool padded_column_half_supported(int64_t h, int64_t w);
int64_t padded_column_half_smem(int64_t h, int64_t w);
cudaError_t launch_padded_column_float(const void *x, void *out, void *spectrum,
                                       int64_t planes, int64_t chunk,
                                       int64_t channels, int64_t h0, int64_t w0,
                                       int64_t pad, int pad_mode, MixedDtype dtype,
                                       bool batch_kernels, cudaStream_t stream,
                                       const TapTables &taps, int dev = -1);
cudaError_t launch_padded_column_half(const void *x, void *out, void *spectrum_h2,
                                      float *scale_row, float *scale_col,
                                      int64_t planes, int64_t chunk,
                                      int64_t channels, int64_t h0, int64_t w0,
                                      int64_t pad, int pad_mode, MixedDtype dtype,
                                      bool batch_kernels, cudaStream_t stream,
                                      const TapTables &taps, int dev = -1);

// Three-pass s=1 column filter (whole tensors and L2-tiled chunks via plane_offset).
int64_t column_smem(int64_t h, bool use_taps = true);
cudaError_t launch_column(void *z, const void *gt, int64_t planes,
                          int64_t channels, int64_t h, int64_t w,
                          bool batch_kernels, int64_t plane_offset,
                          cudaStream_t stream, const TapTables *taps = nullptr,
                          int dev = -1, bool use_pdl = false);

bool column_half_supported(int64_t h);
int64_t column_half_smem(int64_t h);
cudaError_t launch_column_half(void *z_h2, const float *scale_row, float *scale_col,
    int64_t planes, int64_t channels, int64_t h, int64_t w, bool batch_kernels,
    int64_t plane_offset, cudaStream_t stream, const TapTables &taps, int dev, bool use_pdl);

// Alias-coupled three-pass cuFFTDx column fusion for s in {2, 3}
// (explicit prior x0 or implicit nearest prior when taps.uz != nullptr).
bool alias_supported(int64_t hs, int64_t ws, int64_t scale, bool nearest = false);
int64_t alias_smem(int64_t hs, int64_t ws, int64_t scale, bool nearest = false);
int64_t alias_groups(int64_t hs, int64_t ws, int64_t scale, bool nearest = false);
cudaError_t launch_alias_column(void *z, const void *fy, int64_t planes,
                                int64_t channels, int64_t h, int64_t w,
                                int64_t scale, bool batch_kernels,
                                int64_t plane_offset, cudaStream_t stream,
                                const TapTables &taps, int dev = -1,
                                bool use_pdl = false);
int64_t alias_column_half_smem(int64_t hs, int64_t ws, int64_t scale, bool nearest);
bool alias_column_half_supported(int64_t hs, int64_t ws, int64_t scale, bool nearest);
cudaError_t launch_alias_column_half(void *z_h2, const float *scale_row, float *scale_col,
    const void *fy, int64_t planes, int64_t channels, int64_t h, int64_t w, int64_t scale,
    bool batch_kernels, int64_t plane_offset, cudaStream_t stream, const TapTables &taps,
    int dev, bool use_pdl);

// Read-only compiled kernel resource queries for the s=1 analytical cost model.
struct PaddedColStageAttrs {
    KernelStageAttrs row_r2c;
    KernelStageAttrs col;
    KernelStageAttrs row_c2r;
    int64_t col_groups = 0;
};

KernelStageAttrs fused_mixed_stage_attrs(int64_t h, int64_t w, MixedDtype dtype,
                                         bool use_taps, int kh, bool batch_kernels);
KernelStageAttrs fused_gen_mixed_stage_attrs(int64_t h, int64_t w, MixedDtype dtype,
                                             int kh, bool batch_kernels);
KernelStageAttrs loop_half_stage_attrs(int64_t h, int64_t w);
PaddedColStageAttrs padded_column_stage_attrs(int64_t h, int64_t w, bool scaled);
KernelStageAttrs column_stage_attrs(int dev, int64_t h, bool use_taps, int kh,
                                    bool batch_kernels, bool use_pdl);
KernelStageAttrs column_half_stage_attrs(int dev, int64_t h, int kh);
KernelStageAttrs alias_column_stage_attrs(int dev, int64_t hs, int64_t w,
                                          int64_t scale, bool nearest,
                                          int kh, bool use_pdl);
KernelStageAttrs alias_column_half_stage_attrs(int dev, int64_t hs, int64_t w,
                                               int64_t scale, bool nearest,
                                               int kh);
} // namespace converse2d::fixed_filter
