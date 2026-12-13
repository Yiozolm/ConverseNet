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

// Exact resource-limited CTA residency per SM (no device state mutation, Graph-safe).
int compute_active_blocks_per_sm(const runtime::HardwareProfile &hw,
                                 const KernelStageAttrs &attrs);

// Unified first-principles analytical planner for mixed-precision s=1 inference.
// Selects (path, chunk, use_persist) solely from queried CUDA device attributes
// and compiled kernel resources (zero GPU-name branches, zero shape overrides).
S1Plan plan_s1_mixed(const S1Problem &prob);

// Clear the host-side O(1) decision cache.
void clear_s1_plan_cache();

#endif

} // namespace converse2d::inference
