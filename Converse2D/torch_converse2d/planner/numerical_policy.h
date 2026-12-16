#pragma once
// Unified condition-aware numerical safety gates shared by inference & training.

namespace converse2d::planner {

// - Form 1 is admitted iff its estimated single-tone L2 error stays <= 1e-6 (strictly locked).
// - HR Alias/Spatial paths are gated by hr_fallback_numerically_safe(err_hr) (0 <= err_hr <= 1e-5,
//   rejecting NaN/Inf), with the rounding unit matched to each path's active HR arithmetic:
//   * Inference (polyphase_kernels.cu): (l1_k * 2^-24) / (gx * (d_hat + lam)) for C3 pure-FP32 taps.
//   * Training (polyphase_train_kernels.cu): (l1_k * 2^-48) / (gx * (d_hat + lam)) for C4a df64 OTF
//     (kh * kw <= 64, else FP64 rfft2) and T2-OTF predicated df64 fallback; polyphase_train.cpp also
//     checks err_hr * 2^24 <= 1e-5 before setting alias_pre_verified.
// - Scaled __half2 spectrum storage in mixed-precision s=1 / alias inference requires
//   min_lambda >= 1e-5.
inline constexpr float kForm1MaxErrBound = 1.0e-6f;
inline constexpr float kHrFallbackMaxErr = 1.0e-5f;
inline constexpr float kScaledSpectrumMinLambda = 1.0e-5f;

inline bool hr_fallback_numerically_safe(float err_hr) {
    return (err_hr >= 0.0f) && (err_hr <= kHrFallbackMaxErr);
}

} // namespace converse2d::planner
