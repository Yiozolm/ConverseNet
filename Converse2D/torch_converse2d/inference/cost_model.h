#pragma once
#include "../core/mixed_io.h"
#include "../core/runtime.h"
#include <cstddef>
#include <cstdint>

namespace converse2d::inference {

enum class ScaledSpectrumMode : int {
    Off = 0,
    Auto = 1,
    Force = 2,
};

ScaledSpectrumMode scaled_spectrum_mode();

#ifdef CONVERSE2D_WITH_CUDA

enum class S1Path : int {
    Fallback = 0, // Return empty Tensor() to dispatch.cpp (folded for unpadded, pad+unpadded for padded)
    ZSplit = 1,   // Single-pass packed row-pair SMEM fusion (unpadded or fused pad)
    FusedGen = 2, // Single-pass generic loop SMEM fusion (unpadded)
    LoopHalf = 3, // Single-pass scaled __half2 SMEM fusion (unpadded or fused pad)
    ColFloat = 4, // Three-pass FP32 spectrum (unpadded or fused pad)
    ColHalf = 5,  // Three-pass scaled __half2 spectrum (unpadded or fused pad)
};

const char *s1_path_name(S1Path path);

struct S1Problem {
    int dev = 0;
    int64_t B = 1;
    int64_t C = 1;
    int64_t H0 = 0;
    int64_t W0 = 0;
    int64_t pad = 0; // 0 = unpadded fixed_filter, >0 = fixed_filter_padded_s1
    int kh = 3;
    MixedDtype dtype = MixedDtype::Float16;
    bool use_taps = true;
    bool batch_kernels = false;
    bool aligned_x8 = true;
    bool aligned_out8 = true;
    bool row_dx_ready = false;
    bool capturing = false;
    ScaledSpectrumMode scaled_mode = ScaledSpectrumMode::Auto;
    bool safe_lambda = false;
    bool allow_fallback = true;
};

struct S1Plan {
    S1Path path = S1Path::Fallback;
    int64_t chunk = 1;
    bool use_persist = false;
    size_t window_bytes = 0;
    double pred_us = 0.0;
};

enum class AliasPath : int {
    Fallback = 0, // Return to spectral_fallback (nearest) or Folded (explicit)
    ColFloat = 1, // Three-pass alias-coupled FP32 spectrum
    ColHalf = 2,  // Three-pass alias-coupled scaled __half2 spectrum
};

const char *alias_path_name(AliasPath path);

struct AliasProblem {
    int dev = 0;
    int64_t B = 1;
    int64_t C = 1;
    int64_t H = 0; // Low-resolution height (Hs = H * scale)
    int64_t W = 0; // Low-resolution width  (Ws = W * scale)
    int64_t scale = 2;
    int kh = 3;
    MixedDtype dtype = MixedDtype::Float16;
    bool nearest = false;
    bool hr_row_dx = false;
    bool capturing = false;
    ScaledSpectrumMode scaled_mode = ScaledSpectrumMode::Auto;
    bool safe_lambda = false;
};

struct AliasPlan {
    AliasPath path = AliasPath::Fallback;
    int64_t chunk = 1;
    bool use_persist = false;
    size_t window_bytes = 0;
    double pred_us = 0.0;
};

enum class NearestFp32Path : int {
    AliasNearest = 0,   // Existing HR fixed_filter_alias_nearest (TMA + L2 persist)
    PolyForm1Hot = 1,   // Low-res polyphase Form 1 Hot (cached G + spatial recon)
    PolyForm2bCold = 2, // Low-res polyphase Form 2b Cold (0-cache, 49-bit df64 refinement)
};

const char *nearest_fp32_path_name(NearestFp32Path path);

struct NearestFp32Problem {
    int dev = 0;
    int64_t B = 1;
    int64_t C = 1;
    int64_t H = 0;
    int64_t W = 0;
    int64_t scale = 2;
    int kh = 3;
    int kw = 3;
    bool alias_eligible = false;
    bool form1_eligible = false;
    bool hr_row_dx = false;
    bool capturing = false;
};

struct NearestFp32Plan {
    NearestFp32Path path = NearestFp32Path::PolyForm2bCold;
    int64_t chunk = 1;
    bool use_persist = false;
    size_t window_bytes = 0;
    double pred_us = 0.0;
};

enum class NearestTrainFallback : int {
    AliasNearest = 0,   // AliasNearestTrain (HR row cuFFT + cuFFTDx alias column)
    SpatialNearest = 1, // SpatialSelfOrNearestTrain (HR cuFFT + fused spectral kernels)
    AtenHalfSolve = 2,  // upsample_nearest2d + SeparablePSF + own_rfft2 + HalfSolve + irfft2
};

const char *nearest_train_fallback_name(NearestTrainFallback fb);

// Unified condition-aware FP32 numerical safety gates (shared by inference & training):
//   - Form 1 is admitted iff its estimated single-tone L2 error stays <= 1e-6 (strictly locked).
//   - Two-stage fallback to HR Alias/Spatial paths after a Form 1 gate rejection requires both
//     eps >= 1e-5 and err_est <= 1e-5, blocking 2D diagonal spectral zeros where FP32 vertical
//     tap synthesis (kh in {3,5,7}) amplifies DFT rounding while admitting normal random-kernel
//     tails (~1e-6..3e-6).
inline constexpr float kForm1MaxErrBound = 1.0e-6f;
inline constexpr float kHrFallbackMaxErr = 1.0e-5f;
inline constexpr double kHrFallbackMinEps = 1.0e-5;

inline bool hr_fallback_numerically_safe(float err_est, double eps) {
    return (eps >= kHrFallbackMinEps) &&
           (err_est >= 0.0f) && (err_est <= kHrFallbackMaxErr);
}

enum class PolyTrainRecompute : int {
    SaveAll = 0,      // Save {x, w, b, z, Y_spec, num, dhat}
    RecomputeYZ = 1,  // Save {x, w, b, num, dhat}; recompute (Y_spec, z) per chunk in backward
    RecomputeAll = 2, // Save {x, w, b} only (0 extra saved bytes); also recompute (num, dhat)
};

struct NearestTrainProblem {
    int dev = 0;
    int64_t B = 1;
    int64_t C = 1;
    int64_t H = 0;
    int64_t W = 0;
    int64_t scale = 2;
    int64_t kb = 1;
    int64_t kc = 1;
    int kh = 3;
    int kw = 3;
    bool use_dx = false;
    bool capturing = false;
    bool need_kb = true;
    bool alias_eligible = false;
    bool safe_spatial = true;
    bool force_alias = false;
    bool force_spatial = false;
    int64_t alias_groups = 0;
};

struct NearestTrainPlan {
    bool use_polyphase = false;
    NearestTrainFallback fallback_path = NearestTrainFallback::SpatialNearest;
    PolyTrainRecompute recompute = PolyTrainRecompute::SaveAll;
    int64_t chunk_fwd = 1;
    int64_t chunk_bwd = 1;
    int64_t chunk_fwd_by_rec[3] = {1, 1, 1};
    int64_t chunk_bwd_by_rec[3] = {1, 1, 1};
    int64_t chunk_f2b_fwd = 1;
    int64_t chunk_f2b_bwd = 1;
    bool use_persist = false;
    size_t window_bytes = 0;
    double poly_us = 0.0;
    double poly_f2b_us = 0.0;
    double alias_us = 0.0;
    double spatial_us = 0.0;
    double fallback_us = 0.0;
    double pred_us = 0.0;
};

struct NearestFp32Breakdown {
    double alias_us = 0.0;
    double form1_hot_us = 0.0;
    double form2b_cold_us = 0.0;
    int64_t alias_chunk = 1;
    int64_t form1_chunk = 1;
    int64_t form2b_chunk = 1;
    bool alias_persist = false;
};

struct NearestTrainBreakdown {
    double alias_us = 0.0;
    double spatial_us = 0.0;
    double aten_us = 0.0;
    double f1_s0_us = 0.0;
    double f1_s1_us = 0.0;
    double f1_sall_us = 0.0;
    double f2b_us = 0.0;
    int64_t f1_s0_cf = 1;
    int64_t f1_s0_cb = 1;
    int64_t f1_s1_cf = 1;
    int64_t f1_s1_cb = 1;
    int64_t f2b_cf = 1;
    int64_t f2b_cb = 1;
    int64_t alias_eligible = 0;
    int64_t safe_spatial = 0;
    int64_t prefer_alias = 0;
    int64_t best_fallback = 1;
};

const char *poly_recompute_name(PolyTrainRecompute rec);

// Exact resource-limited CTA residency per SM (no device state mutation, Graph-safe).
int compute_active_blocks_per_sm(const runtime::HardwareProfile &hw,
                                 const KernelStageAttrs &attrs);

// Hardware-aware semi-analytical planners for mixed-precision inference
// (s=1 unpadded/padded and s in {2, 3} explicit/nearest) and strict-FP32
// nearest-prior inference (comparing HR fixed_filter_alias_nearest against
// low-resolution Polyphase Form 1 Hot and Form 2b Cold on identical hardware rates).
// Select (path, chunk, use_persist) solely from queried CUDA device attributes
// and compiled kernel resources (zero GPU-name branches, zero shape overrides).
S1Plan plan_s1_mixed(const S1Problem &prob);
AliasPlan plan_alias_mixed(const AliasProblem &prob);
NearestFp32Plan plan_nearest_fp32(const NearestFp32Problem &prob);
NearestTrainPlan plan_nearest_train(const NearestTrainProblem &prob);
NearestFp32Breakdown eval_nearest_fp32_breakdown(const NearestFp32Problem &prob);
NearestTrainBreakdown eval_nearest_train_breakdown(const NearestTrainProblem &prob);

// Clear the host-side O(1) decision caches (s=1, s=2/3 mixed, and strict-FP32 nearest infer/train).
void clear_plan_cache();

#endif

} // namespace converse2d::inference
