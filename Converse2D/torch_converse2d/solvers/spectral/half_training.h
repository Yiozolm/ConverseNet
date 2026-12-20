#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>
#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
#include "cufftdx_train.h"
#endif

namespace converse2d::half_training {

#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
// Shared eligibility predicate for Tier H1 SpatialSelfOrNearestTrain (s in {2, 3}).
inline bool safe_nearest_spatial_shape(int64_t B, int64_t C, int64_t H, int64_t W,
                                       int64_t scale, int64_t kb) {
    const int64_t lr_plane = H * (W / 2 + 1);
    return (scale == 2 || scale == 3) &&
           lr_plane <= INT32_MAX - 256 &&
           H <= INT32_MAX / scale && W <= INT32_MAX / scale &&
           kb * C <= 65535 && B <= INT32_MAX;
}

// Differentiable half-spectrum reference for higher-order autograd (create_graph=True).
at::Tensor spatial_half_reference(const at::Tensor &x, const at::Tensor &prior,
                                  const at::Tensor &weight, const at::Tensor &bias,
                                  int64_t scale, double eps, bool same_prior,
                                  bool nearest);

// Public spatial entry points routed when half-spectrum training is active.
at::Tensor spatial(at::Tensor x, at::Tensor prior, at::Tensor weight,
                   at::Tensor bias, int64_t scale, double eps,
                   bool dx_train = true);

at::Tensor nearest_spatial(at::Tensor x, at::Tensor weight, at::Tensor bias,
                           int64_t scale, double eps, bool dx_train = true);

// pad_mode: 0 = circular, 1 = replicate, 2 = reflect, 3 = constant(0)
at::Tensor padded_s1(at::Tensor x, at::Tensor weight, at::Tensor bias,
                     int64_t padding, int64_t pad_mode, double eps,
                     bool dx_train = true);

at::Tensor circular_s1(at::Tensor x, at::Tensor weight, at::Tensor bias,
                       int64_t padding, double eps, bool dx_train = true);

// Internal half-spectrum solver entry (supports complex64 and complex128 for gradcheck).
at::Tensor spectral(at::Tensor y, at::Tensor p, at::Tensor k,
                    at::Tensor lambda, int64_t H, int64_t W, int64_t scale);

void clear_half_training_cache();

// Cached read-only Fourier geometry tables per (device, stream, hs, ws, kh, kw, nearest_scale).
struct PsfGeometry {
    at::Tensor ew64;    // (kw, ws/2 + 1) complex128
    at::Tensor twid;    // (hs) complex64: exp(-2 pi i u / hs)
    at::Tensor r64;     // (kh, hs) complex128 (populated only for general kh fallback)
    at::Tensor uz;      // (ws/2 + 1) complex64: U_s(v, ws) for nearest_scale in {2, 3}
};

PsfGeometry get_psf_geometry(int dev, int64_t hs, int64_t ws, int64_t kh,
                             int64_t kw, int64_t nearest_scale = 1);

// Separable 1D PSF preparation & direct 1D adjoint (zero 2D PSF FFT/IFFT).
at::Tensor separable_psf_rfft2_forward(const at::Tensor &weight, int64_t hs,
                                       int64_t ws);

std::pair<at::Tensor, at::Tensor> separable_psf_and_lam_forward(
    const at::Tensor &weight, const at::Tensor &bias, int64_t hs, int64_t ws,
    int64_t C, double eps, int64_t nearest_scale = 1);

at::Tensor separable_psf_rfft2_backward(const at::Tensor &grad_k, int64_t kh,
                                        int64_t kw, int64_t hs, int64_t ws,
                                        bool full_scale_gk = false);

std::pair<at::Tensor, at::Tensor> separable_psf_and_bias_backward(
    const at::Tensor &grad_k, const at::Tensor &grad_lam_partials,
    const at::Tensor &bias, int64_t kh, int64_t kw, int64_t hs, int64_t ws,
    int64_t C, bool need_k, bool need_b, bool full_scale_gk = true);

// Standalone complex64/complex128 spectral solver (gradcheck & fallback).
std::vector<at::Tensor> half_spectral_forward_cuda(const at::Tensor &fy,
                                                   const at::Tensor &fx0,
                                                   const at::Tensor &fb,
                                                   const at::Tensor &lambda,
                                                   int64_t H, int64_t W,
                                                   int64_t s, bool shared);

std::vector<at::Tensor> half_spectral_backward_cuda(
    const at::Tensor &grad, const at::Tensor &fy, const at::Tensor &fx0,
    const at::Tensor &fb, const at::Tensor &q0, const at::Tensor &d0,
    int64_t H, int64_t W, int64_t s, bool shared,
    bool need_y, bool need_p, bool need_k, bool need_l);

// Fused FP32 spatial solver kernels (folded 1/(Hs*Ws), plane-looping s=1/2/3,
// implicit nearest-prior ZOH synthesis & adjoint, block-reduced gd_partials).
std::tuple<at::Tensor, at::Tensor, at::Tensor> spatial_spectral_forward_cuda(
    const at::Tensor &fy, const at::Tensor &fx0, const at::Tensor &fb,
    const at::Tensor &lam, const at::Tensor &twid, const at::Tensor &uz,
    int64_t H, int64_t W, int64_t s, bool shared, bool nearest);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
spatial_spectral_backward_cuda(
    const at::Tensor &u_grad, const at::Tensor &fy, const at::Tensor &fx0,
    const at::Tensor &fb, const at::Tensor &q0, const at::Tensor &d0,
    const at::Tensor &twid, const at::Tensor &uz, int64_t H, int64_t W,
    int64_t s, bool shared, bool nearest, bool need_y, bool need_p,
    bool need_k, bool need_b);

// Zero-saved-spectrum in-place Chebyshev-taps s=1 shared-prior training
// (covers H > 128 such as 256x256, 512x512, 1024x1024 and general shapes).
void s1_shared_taps_forward_inplace_cuda(
    at::Tensor &z, const at::Tensor &tab, const at::Tensor &twid,
    const at::Tensor &lam, int64_t B, int64_t C, int64_t KB,
    int64_t H, int64_t W, int kh, int64_t KC = 0,
    const at::Tensor &fb_exact = at::Tensor(),
    const at::Tensor &needs_df64 = at::Tensor());

std::pair<at::Tensor, at::Tensor> s1_shared_taps_backward_inplace_cuda(
    at::Tensor &u_spec, const at::Tensor &y_spec, const at::Tensor &tab,
    const at::Tensor &twid, const at::Tensor &lam, int64_t B, int64_t C,
    int64_t KB, int64_t H, int64_t W, int kh,
    bool need_x, bool need_k, bool need_b, int64_t KC = 0,
    const at::Tensor &fb_exact = at::Tensor(),
    const at::Tensor &needs_df64 = at::Tensor());

// Tier H2: On-chip Chebyshev tap preparation & direct tap-space VJP helpers.
struct DxTrainTapPrep {
    at::Tensor tab;        // (KB * C * WH * KH) complex64
    at::Tensor twid;       // (H) complex64 (cached read-only)
    at::Tensor lam;        // (C) float32
    at::Tensor uz;         // (W/2+1) complex64 for implicit nearest
    at::Tensor needs_df64; // (1) int32 device flag set atomically when taps fail M/64 (T2)
};

DxTrainTapPrep dx_train_prepare_taps(const at::Tensor &weight,
                                     const at::Tensor &bias,
                                     int64_t H, int64_t W, int64_t C,
                                     double eps, int64_t nearest_scale = 1,
                                     bool check_safety = false,
                                     int64_t alias_scale = 0);

std::pair<at::Tensor, at::Tensor> dx_train_finalize_taps_and_bias(
    const at::Tensor &grad_tab_partials, const at::Tensor &grad_lam_partials,
    const at::Tensor &bias, int64_t partial_batches, int64_t C, int64_t KB,
    int64_t KC, int64_t kh, int64_t kw, int64_t H, int64_t W, bool need_k,
    bool need_b);
#endif

} // namespace converse2d::half_training
