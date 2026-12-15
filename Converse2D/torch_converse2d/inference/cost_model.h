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
    NearestTrainFallback fallback = NearestTrainFallback::SpatialNearest;
    int64_t alias_groups = 0;
};

struct NearestTrainPlan {
    bool use_polyphase = false;
    PolyTrainRecompute recompute = PolyTrainRecompute::SaveAll;
    int64_t chunk_fwd = 1;
    int64_t chunk_bwd = 1;
    bool use_persist = false;
    size_t window_bytes = 0;
    double poly_us = 0.0;
    double fallback_us = 0.0;
    double pred_us = 0.0;
};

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

// Clear the host-side O(1) decision caches (s=1, s=2/3 mixed, and strict-FP32 nearest infer/train).
void clear_plan_cache();

#endif

} // namespace converse2d::inference
