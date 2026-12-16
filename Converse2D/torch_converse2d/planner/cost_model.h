#pragma once
#include "../runtime/mixed_io.h"
#include "../runtime/runtime.h"
#include "numerical_policy.h"
#include "problem.h"

namespace converse2d::planner {

ScaledSpectrumMode scaled_spectrum_mode();

#ifdef CONVERSE2D_WITH_CUDA

const char *s1_path_name(S1Path path);
const char *alias_path_name(AliasPath path);
const char *nearest_fp32_path_name(NearestFp32Path path);
const char *nearest_train_fallback_name(NearestTrainFallback fb);
const char *poly_recompute_name(PolyTrainRecompute rec);

// Exact resource-limited CTA residency per SM (no device state mutation, Graph-safe).
int compute_active_blocks_per_sm(const runtime::HardwareProfile &hw,
                                 const KernelStageAttrs &attrs);

// Hardware-aware semi-analytical planners for mixed-precision inference
// (s=1 unpadded/padded and s in {2, 3} explicit/nearest) and strict-FP32
// nearest-prior inference/training (comparing HR alias/spatial paths against
// low-resolution Polyphase Form 1 and Form 2b on identical hardware rates).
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

#endif // CONVERSE2D_WITH_CUDA

} // namespace converse2d::planner
