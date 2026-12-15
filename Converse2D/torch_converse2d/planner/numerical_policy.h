#pragma once
// Unified condition-aware numerical safety gates shared by inference & training.

namespace converse2d::planner {

// - Form 1 is admitted iff its estimated single-tone L2 error stays <= 1e-6 (strictly locked).
// - HR Alias/Spatial paths (adaptive ~48-bit df64 vertical tap synthesis for odd kh in {3,5,7}
//   and FP64 synthesis for even kh) are admitted iff their direct analytical DFT-rounding bound
//   (l1_k * 2^-48) / (gx * (d_hat + lam)) stays <= 1e-5 (rejects NaN/Inf).
// - Scaled __half2 spectrum storage in mixed-precision s=1 / alias inference requires
//   min_lambda >= 1e-5.
inline constexpr float kForm1MaxErrBound = 1.0e-6f;
inline constexpr float kHrFallbackMaxErr = 1.0e-5f;
inline constexpr float kScaledSpectrumMinLambda = 1.0e-5f;

inline bool hr_fallback_numerically_safe(float err_hr) {
    return (err_hr >= 0.0f) && (err_hr <= kHrFallbackMaxErr);
}

} // namespace converse2d::planner
