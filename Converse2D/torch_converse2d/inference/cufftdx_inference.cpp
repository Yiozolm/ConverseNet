#ifdef CONVERSE2D_WITH_CUDA
#include "cufftdx_inference.h"
#include "../core/cache.h"
#include "../core/cufftdx_row_tma.h"
#include "../core/mixed_io.h"
#include "../core/runtime.h"
#include "../planner/cost_model.h"
#include "cufftdx_infer.h"
#include "spectral_inference.h"

#include <ATen/autocast_mode.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>

using at::Tensor;
using namespace converse2d::cache;
using namespace converse2d::planner;
using namespace converse2d::runtime;
namespace ff = converse2d::fixed_filter;

namespace converse2d::inference {
namespace {
constexpr int64_t kMaxTaps = 64; // direct-sum transfer / tap tables

bool cacheable(const Tensor &weight, const Tensor &bias) {
    return fixed_parameter(weight) && fixed_parameter(bias) &&
           (graph_cache_active || c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
                                      c10::cuda::CaptureStatus::None);
}

bool taps_kernel_height(int64_t kh) { return kh == 3 || kh == 5 || kh == 7; }

float cached_min_lambda(const Tensor &bias, double eps) {
    return fixed_parameter(bias) ? prewarm_min_lambda(bias, eps) : 0.f;
}

// Shared LRU lookup/admission for cached TransferEntry (either G^T or separable taps).
template <class Builder>
const TransferEntry *lookup_or_admit_transfer(
    const Tensor &weight, const Tensor &bias, double eps, int64_t H, int64_t W,
    bool is_taps, int64_t nearest_scale, size_t bytes, TransferEntry &ephemeral_out,
    Builder &&build_entry) {
    const int64_t stream = c10::cuda::getCurrentCUDAStream(weight.get_device()).id();
    const bool inference = c10::InferenceMode::is_enabled();
    auto &entries = graph_cache_active ? graph_transfers : transfers;
    auto matches_key = [&](const TransferEntry &e) {
        const Tensor &dev_holder = is_taps ? e.tab : e.transfer;
        return e.is_taps == is_taps && e.eps == eps && e.h == H && e.w == W &&
               e.nearest_scale == nearest_scale && e.stream == stream &&
               e.inference == inference && dev_holder.device() == weight.device();
    };
    auto evict_for_budget = [&](uint64_t now, size_t needed) {
        if (needed > TRANSFER_BYTES_LIMIT)
            return false;
        while (!transfers.empty() &&
               (transfer_bytes + needed > TRANSFER_BYTES_LIMIT ||
                transfers.size() >= TRANSFER_ENTRIES_LIMIT)) {
            const uint64_t age = now >= transfers.back().last_used
                                     ? now - transfers.back().last_used
                                     : 0;
            if (age <= TRANSFER_IDLE_LOOKUPS)
                return false;
            transfer_bytes -= transfers.back().bytes;
            transfers.pop_back();
        }
        return true;
    };

    uint64_t now = 0;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (!graph_cache_active)
            now = ++transfer_clock;
        for (auto it = entries.begin(); it != entries.end();) {
            if (it->weight.is_same(weight) && it->bias.is_same(bias)) {
                if (!it->weight_state.matches(weight) || !it->bias_state.matches(bias)) {
                    if (!graph_cache_active)
                        transfer_bytes -= it->bytes;
                    it = entries.erase(it);
                    continue;
                }
                if (matches_key(*it)) {
                    it->last_used = now;
                    entries.splice(entries.begin(), entries, it);
                    return &(*entries.begin());
                }
            }
            ++it;
        }
        if (!graph_cache_active && !evict_for_budget(now, bytes))
            return nullptr;
    }

    const Snapshot weight_snap(weight), bias_snap(bias);
    ephemeral_out = build_entry(weight_snap, bias_snap, stream, inference, now);
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (!weight_snap.matches(weight) || !bias_snap.matches(bias))
        return &ephemeral_out;
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->weight.is_same(weight) && it->bias.is_same(bias) &&
            matches_key(*it) && it->weight_state.matches(weight) &&
            it->bias_state.matches(bias)) {
            it->last_used = now;
            entries.splice(entries.begin(), entries, it);
            return &(*entries.begin());
        }
    }
    if (!graph_cache_active) {
        now = transfer_clock;
        if (!evict_for_budget(now, ephemeral_out.bytes))
            return &ephemeral_out;
        ephemeral_out.last_used = now;
        transfer_bytes += ephemeral_out.bytes;
    }
    entries.push_front(std::move(ephemeral_out));
    return &(*entries.begin());
}

// Lookup/admit a cached G^T entry (for kernels whose kh is not in {3, 5, 7}).
Tensor transfer_function(const Tensor &weight, const Tensor &bias, double eps,
                         int64_t H, int64_t W, int64_t channels) {
    const size_t bytes = static_cast<size_t>(weight.size(0) * channels * (W / 2 + 1) * H) *
                             sizeof(c10::complex<float>) +
                         weight.nbytes() + bias.nbytes();
    TransferEntry ephemeral{Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor(),
                            Snapshot(weight), Snapshot(bias), eps, H, W, 0, 1, false, false, bytes, 0};
    const TransferEntry *hit = lookup_or_admit_transfer(
        weight, bias, eps, H, W, /*is_taps=*/false, /*nearest_scale=*/1, bytes, ephemeral,
        [&](const Snapshot &ws, const Snapshot &bs, int64_t stream, bool inference, uint64_t now) {
            auto source = weight.resolve_conj().resolve_neg().contiguous();
            auto lambda = (at::sigmoid(bias - 9.0) + eps).contiguous().view({-1});
            auto gt = at::empty({source.size(0), channels, W / 2 + 1, H},
                                source.options().dtype(at::kComplexFloat));
            launch_fixed_filter_transfer(source, lambda, gt, H, W);
            return TransferEntry{weight, bias, gt, Tensor(), Tensor(), Tensor(), Tensor(),
                                 ws, bs, eps, H, W, stream, 1, inference, false, bytes, now};
        });
    return hit ? hit->transfer : Tensor();
}

// Lookup/admit cached separable tap tables {tab, twid, lambda, uz} for odd kh in {3, 5, 7}.
struct CachedTaps {
    Tensor tab, twid, lambda, uz, tab_lo, twid_lo;
    int kh = 0;
    float min_lambda = 0.f;
    bool defined() const { return tab.defined() && twid.defined() && lambda.defined(); }
};

CachedTaps cached_tap_tables(const Tensor &weight, const Tensor &bias, double eps,
                             int64_t H, int64_t W, int64_t channels,
                             bool check_lambda, int64_t nearest_scale = 1) {
    const float min_lambda = check_lambda ? cached_min_lambda(bias, eps) : 0.f;
    const int64_t kh = weight.size(2), half = W / 2 + 1;
    const size_t uz_bytes =
        nearest_scale > 1 ? static_cast<size_t>(half) * sizeof(c10::complex<float>) : 0;
    const size_t lo_bytes = nearest_scale > 1
        ? (static_cast<size_t>(weight.size(0) * channels * half * kh) + static_cast<size_t>(H)) *
              sizeof(c10::complex<float>)
        : 0;
    const size_t bytes =
        (static_cast<size_t>(weight.size(0) * channels * half * kh) + static_cast<size_t>(H)) *
            sizeof(c10::complex<float>) +
        uz_bytes + lo_bytes + static_cast<size_t>(channels) * sizeof(float) +
        weight.nbytes() + bias.nbytes();
    TransferEntry ephemeral{Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor(),
                            Snapshot(weight), Snapshot(bias), eps, H, W, 0, nearest_scale, false, true, bytes, 0};
    const TransferEntry *hit = lookup_or_admit_transfer(
        weight, bias, eps, H, W, /*is_taps=*/true, nearest_scale, bytes, ephemeral,
        [&](const Snapshot &ws, const Snapshot &bs, int64_t stream, bool inference, uint64_t now) {
            auto source = weight.resolve_conj().resolve_neg().contiguous();
            auto lambda = (at::sigmoid(bias - 9.0) + eps).contiguous().view({-1});
            const auto copt = source.options().dtype(at::kComplexFloat);
            auto tab = at::empty({source.size(0), channels, half, kh}, copt);
            auto twid = at::empty({H}, copt);
            auto uz = nearest_scale > 1 ? at::empty({half}, copt) : Tensor();
            auto tab_lo = nearest_scale > 1 ? at::empty({source.size(0), channels, half, kh}, copt) : Tensor();
            auto twid_lo = nearest_scale > 1 ? at::empty({H}, copt) : Tensor();
            launch_fixed_filter_tap_tables(
                source, tab, twid, uz, H, W, channels, nearest_scale,
                nearest_scale > 1 ? &tab_lo : nullptr,
                nearest_scale > 1 ? &twid_lo : nullptr);
            if ((nearest_scale == 2 || nearest_scale == 3) &&
                H % nearest_scale == 0 && W % nearest_scale == 0) {
                const bool capturing_now =
                    c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                    c10::cuda::CaptureStatus::None;
                if (!capturing_now) {
                    auto flag = at::zeros({1}, source.options().dtype(at::kInt));
                    launch_check_alias_taps_safe_cuda(
                        tab, twid, lambda, flag, source.size(0), channels,
                        H / nearest_scale, W / nearest_scale, nearest_scale, kh);
                    if (flag.item<int>() == 0) {
                        tab_lo = Tensor();
                        twid_lo = Tensor();
                    }
                }
            }
            const size_t actual_bytes = tab_lo.defined() ? bytes : (bytes - lo_bytes);
            return TransferEntry{weight, bias, Tensor(), tab, twid, lambda, uz,
                                 ws, bs, eps, H, W, stream, nearest_scale, inference, true, actual_bytes, now,
                                 tab_lo, twid_lo};
        });
    if (!hit)
        return {};
    return {hit->tab, hit->twid, hit->lambda, hit->uz, hit->tab_lo, hit->twid_lo, static_cast<int>(kh), min_lambda};
}

bool aligned16(const void *pointer) {
    return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
}

bool to_mixed_dtype(at::ScalarType st, MixedDtype &out) {
    if (st == at::kFloat) { out = MixedDtype::Float32; return true; }
    if (st == at::kHalf) { out = MixedDtype::Float16; return true; }
    if (st == at::kBFloat16) { out = MixedDtype::BFloat16; return true; }
    return false;
}

Tensor aligned_fused_source(const Tensor &x, const Tensor &out) {
    const uintptr_t mask = x.scalar_type() == at::kFloat ? 15u : 7u;
    if ((reinterpret_cast<uintptr_t>(out.const_data_ptr()) & mask) != 0u)
        return Tensor();
    const bool x_aligned = (reinterpret_cast<uintptr_t>(x.const_data_ptr()) & mask) == 0u;
    auto x_use = x_aligned ? x : x.clone();
    if ((reinterpret_cast<uintptr_t>(x_use.const_data_ptr()) & mask) != 0u)
        return Tensor();
    return x_use;
}

// Ephemeral uncached table builders for non-parameter dynamic kernels (e.g.
// ConverseUSRNet DataNet) under mixed-precision I/O without polluting eager LRU.
CachedTaps ephemeral_tap_tables(const Tensor &weight, const Tensor &bias, double eps,
                                int64_t H, int64_t W, int64_t channels,
                                int64_t nearest_scale = 1) {
    const int64_t kh = weight.size(2), half = W / 2 + 1;
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    auto lambda = (at::sigmoid(bias - 9.0) + eps).contiguous().view({-1});
    const auto copt = source.options().dtype(at::kComplexFloat);
    auto tab = at::empty({source.size(0), channels, half, kh}, copt);
    auto twid = at::empty({H}, copt);
    auto uz = nearest_scale > 1 ? at::empty({half}, copt) : Tensor();
    launch_fixed_filter_tap_tables(source, tab, twid, uz, H, W, channels, nearest_scale);
    return {tab, twid, lambda, uz, Tensor(), Tensor(), static_cast<int>(kh)};
}

Tensor ephemeral_transfer_function(const Tensor &weight, const Tensor &bias,
                                   double eps, int64_t H, int64_t W,
                                   int64_t channels) {
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    auto lambda = (at::sigmoid(bias - 9.0) + eps).contiguous().view({-1});
    auto gt = at::empty({source.size(0), channels, W / 2 + 1, H},
                        source.options().dtype(at::kComplexFloat));
    launch_fixed_filter_transfer(source, lambda, gt, H, W);
    return gt;
}

Tensor fixed_filter_alias_impl(const Tensor &x, const Tensor &x0,
                               const Tensor &weight, const Tensor &bias,
                               int64_t scale, double eps) {
    const bool nearest = !x0.defined();
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t Hs = H * scale, Ws = W * scale;
    const int64_t kh = weight.size(2);
    MixedDtype io_dt;
    if ((scale != 2 && scale != 3) || !taps_kernel_height(kh) ||
        kh * weight.size(3) > kMaxTaps || !to_mixed_dtype(x.scalar_type(), io_dt) ||
        !x.is_contiguous() || x.is_neg() || x.is_conj() ||
        (!nearest && (!x0.is_contiguous() || x0.is_neg() || x0.is_conj() ||
                      x0.scalar_type() != x.scalar_type())) ||
        at::autocast::is_autocast_enabled(at::kCUDA))
        return Tensor();
    if (io_dt != MixedDtype::Float32 && !converse2d::runtime::mixed_io())
        return Tensor();
    const bool use_cache = cacheable(weight, bias);
    if (io_dt == MixedDtype::Float32 && !use_cache)
        return Tensor();
    c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.get_device();
    auto stream = at::cuda::getCurrentCUDAStream();
    const HardwareProfile hw = query_hardware(dev);
    const bool batch_kernels = weight.size(0) == B && B > 1;
    const int64_t planes = B * C, pitch = ff::pitch(Ws);
    const bool hr_row_dx =
        row_tma::supported(dev, Hs, Ws, io_dt) &&
        (nearest || row_tma::supported(dev, Hs, Ws, io_dt, x0.const_data_ptr()));
    const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                           c10::cuda::CaptureStatus::None;

    auto ctaps = use_cache
        ? cached_tap_tables(weight, bias, eps, Hs, Ws, C, false, nearest ? scale : 1)
        : ephemeral_tap_tables(weight, bias, eps, Hs, Ws, C, nearest ? scale : 1);
    if (!ctaps.defined())
        return Tensor();

    // Separable-tap 1-pass spectral fusion handles heights and SMEM budgets
    // outside cuFFTDx AliasColumn dispatch without materializing FB/invw/Q.
    const auto spectral_fallback = [&]() -> Tensor {
        reset_l2_persistence_dev(dev);
        auto xf = io_dt == MixedDtype::Float32 ? x : x.to(at::kFloat);
        auto fy = own_rfft2(xf).contiguous();
        Tensor fx0;
        if (!nearest) {
            auto x0f = io_dt == MixedDtype::Float32 ? x0 : x0.to(at::kFloat);
            fx0 = own_rfft2(x0f).contiguous();
        }
        auto fx = at::empty({B, C, Hs, Ws / 2 + 1}, fy.options());
        const double inv_hw = 1.0 / (static_cast<double>(Hs) * static_cast<double>(Ws));
        if (!launch_inference_alias_fused_taps(
                fy, fx0, ctaps.tab, ctaps.twid, ctaps.uz, ctaps.lambda, fx,
                H, W, scale, batch_kernels, ctaps.kh, inv_hw, stream,
                (io_dt == MixedDtype::Float32 && nearest) ? ctaps.tab_lo : Tensor(),
                (io_dt == MixedDtype::Float32 && nearest) ? ctaps.twid_lo : Tensor()))
            return Tensor();
        auto out32 = irfft2_unnormalized(fx, Hs, Ws);
        return io_dt == MixedDtype::Float32 ? out32 : out32.to(x.scalar_type());
    };

    const int64_t alias_need = ff::alias_smem(Hs, Ws, scale, nearest);
    const bool has_col_float = alias_need > 0 && (hw.max_smem <= 0 || alias_need <= hw.max_smem);
    const bool use_df64_taps = (io_dt == MixedDtype::Float32) && nearest &&
                               ctaps.tab_lo.defined() && ctaps.twid_lo.defined();
    ff::TapTables taps{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                       ctaps.lambda.const_data_ptr<float>(), ctaps.kh,
                       nearest ? ctaps.uz.const_data_ptr() : nullptr,
                       use_df64_taps ? ctaps.tab_lo.const_data_ptr() : nullptr,
                       use_df64_taps ? ctaps.twid_lo.const_data_ptr() : nullptr};

    // Strict-FP32 s in {2, 3} path: preserve existing FP32 dispatch contract verbatim.
    if (io_dt == MixedDtype::Float32) {
        if (!has_col_float)
            return nearest ? spectral_fallback() : Tensor();
        L2TilePlan l2plan{planes, false, 0};
        if (hw.l2_per_sm >= kHighL2PerSmThreshold) {
            const int64_t fp32_plane_bytes = Hs * pitch * static_cast<int64_t>(sizeof(float2));
            const int64_t lr_plane_bytes = H * (W / 2 + 1) * static_cast<int64_t>(sizeof(float2));
            l2plan = plan_l2_tiling(dev, planes, fp32_plane_bytes + lr_plane_bytes,
                                    fp32_plane_bytes, ff::alias_groups(Hs, Ws, scale, nearest));
        }
        if (capturing) {
            l2plan.use_persist = false;
            l2plan.window_bytes = 0;
        }
        l2plan.chunk = std::min<int64_t>(l2plan.chunk, ff::kMaxGridY);
        auto out = at::empty({B, C, Hs, Ws}, x.options());
        const bool ok = run_fixed_alias_row_column(
            x, x0, out, l2plan.chunk, l2plan,
            [&](void *z, const void *fy, int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
                C10_CUDA_CHECK(ff::launch_alias_column(
                    z, fy, count, C, H, W, scale, batch_kernels, first, s, taps, dev, use_pdl));
            });
        if (!ok)
            return nearest ? spectral_fallback() : Tensor();
        return out;
    }

    // Mixed-precision (FP16/BF16) s in {2, 3}: unified analytical cost model
    // selects (path, chunk, use_persist) across all legal candidates.
    const bool has_scaled_shape =
        hr_row_dx && ff::alias_column_half_smem(Hs, Ws, scale, nearest) > 0;
    const auto scaled_mode = (has_scaled_shape && fixed_parameter(bias))
        ? scaled_spectrum_mode() : ScaledSpectrumMode::Off;
    const bool safe_lambda = scaled_mode != ScaledSpectrumMode::Off &&
                             cached_min_lambda(bias, eps) >= kScaledSpectrumMinLambda;

    AliasProblem prob{};
    prob.dev = dev;
    prob.B = B;
    prob.C = C;
    prob.H = H;
    prob.W = W;
    prob.scale = scale;
    prob.kh = static_cast<int>(kh);
    prob.dtype = io_dt;
    prob.nearest = nearest;
    prob.hr_row_dx = hr_row_dx;
    prob.capturing = capturing;
    prob.scaled_mode = scaled_mode;
    prob.safe_lambda = safe_lambda;

    const AliasPlan plan = plan_alias_mixed(prob);
    if (plan.path == AliasPath::Fallback)
        return nearest ? spectral_fallback() : Tensor();

    L2TilePlan l2plan{
        std::clamp<int64_t>(plan.chunk, 1, std::min(planes, ff::kMaxGridY)),
        capturing ? false : plan.use_persist,
        capturing ? size_t{0} : plan.window_bytes,
    };
    auto out = at::empty({B, C, Hs, Ws}, x.options());
    if (plan.path == AliasPath::ColHalf && run_fixed_alias_row_column_half(x, x0, out, l2plan.chunk, l2plan,
            [&](void *z, const float *scale_row, float *scale_col, const void *fy,
                int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
                C10_CUDA_CHECK(ff::launch_alias_column_half(
                    z, scale_row, scale_col, fy, count, C, H, W, scale,
                    batch_kernels, first, s, taps, dev, use_pdl));
            }))
        return out;
    if (!has_col_float)
        return nearest ? spectral_fallback() : Tensor();
    const bool ok = run_fixed_alias_row_column(
        x, x0, out, l2plan.chunk, l2plan,
        [&](void *z, const void *fy, int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
            C10_CUDA_CHECK(ff::launch_alias_column(
                z, fy, count, C, H, W, scale, batch_kernels, first, s, taps, dev, use_pdl));
        });
    if (!ok)
        return nearest ? spectral_fallback() : Tensor();
    return out;
}
} // namespace

int64_t fixed_filter_kind(int64_t h, int64_t w) { return ff::kind(h, w); }

Tensor fixed_filter_padded_s1(const Tensor &x, const Tensor &weight,
                              const Tensor &bias, int64_t pad, int pad_mode,
                              double eps) {
    MixedDtype io_dt;
    if (!x.is_contiguous() || x.is_neg() || x.is_conj() ||
        !to_mixed_dtype(x.scalar_type(), io_dt) ||
        at::autocast::is_autocast_enabled(at::kCUDA))
        return Tensor();
    if (io_dt != MixedDtype::Float32 && !converse2d::runtime::mixed_io())
        return Tensor();
    const int64_t B = x.size(0), C = x.size(1), H0 = x.size(2), W0 = x.size(3);
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    const int64_t kh = weight.size(2);
    if (!taps_kernel_height(kh) || kh * weight.size(3) > kMaxTaps)
        return Tensor();
    c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.get_device();
    const HardwareProfile hw = query_hardware(dev);
    const int64_t planes = B * C;
    const bool use_cache = cacheable(weight, bias);
    const bool batch_kernels = weight.size(0) == B && B > 1;
    auto stream = at::cuda::getCurrentCUDAStream();

    // FP32 padded s=1 supports only single-pass ZSplit SMEM fusion.
    if (io_dt == MixedDtype::Float32) {
        const int64_t need_smem = ff::fused_mixed_smem(H, W, true);
        if (need_smem <= 0 || (hw.max_smem > 0 && need_smem > static_cast<int64_t>(hw.max_smem)))
            return Tensor();
        auto ctaps = use_cache
            ? cached_tap_tables(weight, bias, eps, H, W, C, false)
            : ephemeral_tap_tables(weight, bias, eps, H, W, C);
        if (!ctaps.defined())
            return Tensor();
        ff::TapTables taps{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                           ctaps.lambda.const_data_ptr<float>(), ctaps.kh, nullptr};
        auto out = at::empty_like(x, at::MemoryFormat::Contiguous);
        reset_l2_persistence_dev(dev);
        C10_CUDA_CHECK(ff::launch_fused_mixed(
            x.const_data_ptr(), nullptr, out.data_ptr(), planes, C, H0, W0,
            pad, pad_mode, io_dt, batch_kernels, stream, &taps, dev));
        return out;
    }

    // Mixed-precision (FP16/BF16) padded s=1: unified analytical cost model
    // selects among PadZSplit, PadLoopHalf, PadColFloat, PadColHalf, and
    // explicit pad + unpadded fallback (returning empty Tensor() to dispatch.cpp).
    const bool has_scaled_shape = ff::loop_half_smem(H, W) > 0 || ff::padded_column_half_smem(H, W) > 0;
    const auto scaled_mode = (has_scaled_shape && fixed_parameter(bias))
        ? scaled_spectrum_mode() : ScaledSpectrumMode::Off;
    const bool safe_lambda = scaled_mode != ScaledSpectrumMode::Off &&
                             cached_min_lambda(bias, eps) >= kScaledSpectrumMinLambda;
    const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                           c10::cuda::CaptureStatus::None;
    S1Problem prob{};
    prob.dev = dev;
    prob.B = B;
    prob.C = C;
    prob.H0 = H0;
    prob.W0 = W0;
    prob.pad = pad;
    prob.kh = static_cast<int>(kh);
    prob.dtype = io_dt;
    prob.use_taps = true;
    prob.batch_kernels = batch_kernels;
    prob.aligned_x8 = true;
    prob.aligned_out8 = true;
    prob.row_dx_ready = true;
    prob.capturing = capturing;
    prob.scaled_mode = scaled_mode;
    prob.safe_lambda = safe_lambda;
    prob.allow_fallback = (pad > 0);
    const S1Plan plan = plan_s1_mixed(prob);
    if (plan.path == S1Path::Fallback)
        return Tensor();

    auto ctaps = use_cache
        ? cached_tap_tables(weight, bias, eps, H, W, C, false)
        : ephemeral_tap_tables(weight, bias, eps, H, W, C);
    if (!ctaps.defined())
        return Tensor();
    ff::TapTables taps{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                       ctaps.lambda.const_data_ptr<float>(), ctaps.kh, nullptr};
    auto out = at::empty_like(x, at::MemoryFormat::Contiguous);
    reset_l2_persistence_dev(dev);

    if (plan.path == S1Path::ZSplit) {
        C10_CUDA_CHECK(ff::launch_fused_mixed(
            x.const_data_ptr(), nullptr, out.data_ptr(), planes, C, H0, W0,
            pad, pad_mode, io_dt, batch_kernels, stream, &taps, dev));
        return out;
    }
    if (plan.path == S1Path::LoopHalf) {
        C10_CUDA_CHECK(ff::launch_padded_loop_half(
            x.const_data_ptr(), out.data_ptr(), planes, C, H0, W0,
            pad, pad_mode, io_dt, batch_kernels, stream, taps, dev));
        return out;
    }
    const int64_t p = ff::pitch(W), half = W / 2 + 1;
    const int64_t chunk = std::clamp<int64_t>(plan.chunk, 1, std::min(planes, ff::kMaxGridY));
    if (plan.path == S1Path::ColHalf) {
        auto spec_h2 = at::empty({chunk * H * p}, x.options().dtype(at::kInt));
        auto scale_row = at::empty({chunk * H}, x.options().dtype(at::kFloat));
        auto scale_col = at::empty({chunk * half}, x.options().dtype(at::kFloat));
        C10_CUDA_CHECK(ff::launch_padded_column_half(
            x.const_data_ptr(), out.data_ptr(), spec_h2.data_ptr(),
            scale_row.data_ptr<float>(), scale_col.data_ptr<float>(), planes, chunk, C,
            H0, W0, pad, pad_mode, io_dt, batch_kernels, stream, taps, dev));
        return out;
    }
    if (plan.path == S1Path::ColFloat) {
        auto spec = at::empty({chunk * H * p}, x.options().dtype(at::kComplexFloat));
        C10_CUDA_CHECK(ff::launch_padded_column_float(
            x.const_data_ptr(), out.data_ptr(), spec.data_ptr(), planes, chunk, C,
            H0, W0, pad, pad_mode, io_dt, batch_kernels, stream, taps, dev));
        return out;
    }
    return Tensor();
}

Tensor fixed_filter(const Tensor &x, const Tensor &weight, const Tensor &bias,
                    double eps) {
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const auto kind = ff::kind(H, W);
    MixedDtype io_dt;
    if (kind == ff::NONE || weight.size(2) * weight.size(3) > kMaxTaps ||
        !to_mixed_dtype(x.scalar_type(), io_dt) || !x.is_contiguous() ||
        x.is_neg() || x.is_conj() ||
        at::autocast::is_autocast_enabled(at::kCUDA))
        return Tensor();
    if (io_dt != MixedDtype::Float32 && !converse2d::runtime::mixed_io())
        return Tensor();
    const bool use_cache = cacheable(weight, bias);
    if (io_dt == MixedDtype::Float32 && (!aligned16(x.const_data_ptr()) || !use_cache))
        return Tensor();
    c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.get_device();
    const HardwareProfile hw = query_hardware(dev);
    const int64_t planes = B * C, pitch = ff::pitch(W);
    const bool batch_kernels = weight.size(0) == B && B > 1;
    const bool use_taps = taps_kernel_height(weight.size(2));
    auto stream = at::cuda::getCurrentCUDAStream();

    // Strict-FP32 s=1 path: preserve existing FP32 dispatch contract verbatim.
    if (io_dt == MixedDtype::Float32) {
        const int64_t packed_smem = ff::fused_smem(H, W, use_taps);
        const bool packed_fused =
            packed_smem > 0 && (hw.max_smem <= 0 || packed_smem <= static_cast<int64_t>(hw.max_smem));
        const int64_t gen_smem = ff::fused_gen_smem(H, W);
        const int64_t col_need = ff::column_smem(H, use_taps);
        const bool has_col_path =
            col_need > 0 && (hw.max_smem <= 0 || col_need <= static_cast<int64_t>(hw.max_smem));
        const bool gen_fused = !packed_fused && gen_smem > 0 &&
            gen_smem <= static_cast<int64_t>(hw.max_smem) &&
            ((2 * gen_smem <= static_cast<int64_t>(hw.max_smem)) ||
             (hw.l2_per_sm >= kHighL2PerSmThreshold) ||
             (hw.max_threads_per_sm > 0 && hw.max_threads_per_sm <= 1024) ||
             !has_col_path);
        if (!packed_fused && !gen_fused && !has_col_path)
            return Tensor();

        Tensor gt;
        CachedTaps ctaps;
        ff::TapTables taps{};
        if (use_taps) {
            ctaps = cached_tap_tables(weight, bias, eps, H, W, C, false);
            if (!ctaps.defined())
                return Tensor();
            taps = ff::TapTables{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                                 ctaps.lambda.const_data_ptr<float>(), ctaps.kh, nullptr};
        } else {
            gt = transfer_function(weight, bias, eps, H, W, C);
            if (!gt.defined())
                return Tensor();
        }
        auto out = at::empty_like(x, at::MemoryFormat::Contiguous);
        if (packed_fused) {
            if (!aligned16(out.data_ptr()))
                return Tensor();
            reset_l2_persistence_dev(dev);
            C10_CUDA_CHECK(ff::launch_fused(x.const_data_ptr<float>(),
                                            gt.defined() ? gt.const_data_ptr() : nullptr,
                                            out.data_ptr<float>(), planes, C, H, W,
                                            batch_kernels, stream,
                                            use_taps ? &taps : nullptr, dev));
            return out;
        }
        if (gen_fused) {
            if (!aligned16(out.data_ptr()))
                return Tensor();
            reset_l2_persistence_dev(dev);
            C10_CUDA_CHECK(ff::launch_fused_gen(x.const_data_ptr<float>(),
                                                gt.defined() ? gt.const_data_ptr() : nullptr,
                                                out.data_ptr<float>(), planes, C, H, W,
                                                batch_kernels, stream,
                                                use_taps ? &taps : nullptr, dev));
            return out;
        }
        L2TilePlan l2plan{planes, false, 0};
        if (hw.l2_per_sm >= kHighL2PerSmThreshold) {
            const int64_t fp32_plane_bytes = H * pitch * static_cast<int64_t>(sizeof(float2));
            l2plan = plan_l2_tiling(dev, planes, fp32_plane_bytes,
                                    fp32_plane_bytes, ff::column_groups(H, W));
        }
        if (c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None) {
            l2plan.use_persist = false;
            l2plan.window_bytes = 0;
        }
        l2plan.chunk = std::min<int64_t>(l2plan.chunk, ff::kMaxGridY);
        const void *gptr = gt.defined() ? gt.const_data_ptr() : nullptr;
        const bool ok = run_fixed_s1_row_column(
            x, out, l2plan.chunk, l2plan,
            [&](void *z, int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
                C10_CUDA_CHECK(ff::launch_column(
                    z, gptr, count, C, H, W, batch_kernels, first, s,
                    use_taps ? &taps : nullptr, dev, use_pdl));
            });
        return ok ? out : Tensor();
    }

    // Mixed-precision (FP16/BF16) unpadded s=1: unified analytical cost model
    // selects (path, chunk, use_persist) across all legal candidates.
    const bool has_scaled_shape = use_taps && (ff::loop_half_smem(H, W) > 0 || ff::column_half_smem(H) > 0);
    const auto scaled_mode = (has_scaled_shape && fixed_parameter(bias))
        ? scaled_spectrum_mode() : ScaledSpectrumMode::Off;
    const bool safe_lambda = scaled_mode != ScaledSpectrumMode::Off &&
                             cached_min_lambda(bias, eps) >= kScaledSpectrumMinLambda;
    const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                           c10::cuda::CaptureStatus::None;
    const bool x_aligned8 = (reinterpret_cast<uintptr_t>(x.const_data_ptr()) & 7u) == 0u;
    const bool row_dx = (W >= 128) && row_tma::supported(dev, H, W, io_dt, x.const_data_ptr());

    S1Problem prob{};
    prob.dev = dev;
    prob.B = B;
    prob.C = C;
    prob.H0 = H;
    prob.W0 = W;
    prob.pad = 0;
    prob.kh = static_cast<int>(weight.size(2));
    prob.dtype = io_dt;
    prob.use_taps = use_taps;
    prob.batch_kernels = batch_kernels;
    prob.aligned_x8 = x_aligned8;
    prob.aligned_out8 = true;
    prob.row_dx_ready = row_dx;
    prob.capturing = capturing;
    prob.scaled_mode = scaled_mode;
    prob.safe_lambda = safe_lambda;
    prob.allow_fallback = true;

    const S1Plan plan = plan_s1_mixed(prob);
    if (plan.path == S1Path::Fallback)
        return Tensor();

    Tensor gt;
    CachedTaps ctaps;
    ff::TapTables taps{};
    if (use_taps) {
        ctaps = use_cache
            ? cached_tap_tables(weight, bias, eps, H, W, C, false)
            : ephemeral_tap_tables(weight, bias, eps, H, W, C);
        if (!ctaps.defined())
            return Tensor();
        taps = ff::TapTables{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                             ctaps.lambda.const_data_ptr<float>(), ctaps.kh, nullptr};
    } else {
        gt = use_cache
            ? transfer_function(weight, bias, eps, H, W, C)
            : ephemeral_transfer_function(weight, bias, eps, H, W, C);
        if (!gt.defined())
            return Tensor();
    }

    auto out = at::empty_like(x, at::MemoryFormat::Contiguous);
    if (plan.path == S1Path::ZSplit) {
        auto x_use = aligned_fused_source(x, out);
        if (!x_use.defined())
            return Tensor();
        reset_l2_persistence_dev(dev);
        C10_CUDA_CHECK(ff::launch_fused_mixed(
            x_use.const_data_ptr(), gt.defined() ? gt.const_data_ptr() : nullptr,
            out.data_ptr(), planes, C, H, W, 0, 0, io_dt, batch_kernels,
            stream, use_taps ? &taps : nullptr, dev));
        return out;
    }
    if (plan.path == S1Path::LoopHalf) {
        reset_l2_persistence_dev(dev);
        C10_CUDA_CHECK(ff::launch_padded_loop_half(
            x.const_data_ptr(), out.data_ptr(), planes, C, H, W, 0, 0, io_dt,
            batch_kernels, stream, taps, dev));
        return out;
    }
    if (plan.path == S1Path::FusedGen) {
        reset_l2_persistence_dev(dev);
        C10_CUDA_CHECK(ff::launch_fused_gen_mixed(
            x.const_data_ptr(), out.data_ptr(), planes, C, H, W, io_dt,
            batch_kernels, stream, &taps, dev));
        return out;
    }

    L2TilePlan l2plan{
        std::clamp<int64_t>(plan.chunk, 1, std::min(planes, ff::kMaxGridY)),
        capturing ? false : plan.use_persist,
        capturing ? size_t{0} : plan.window_bytes,
    };
    if (plan.path == S1Path::ColHalf) {
        if (run_fixed_s1_row_column_half(x, out, l2plan.chunk, l2plan,
                [&](void *z, const float *scale_row, float *scale_col,
                    int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
                    C10_CUDA_CHECK(ff::launch_column_half(z, scale_row, scale_col, count, C, H, W,
                        batch_kernels, first, s, taps, dev, use_pdl));
                }))
            return out;
    }
    if (plan.path == S1Path::ColFloat || plan.path == S1Path::ColHalf) {
        const int64_t col_need = ff::column_smem(H, use_taps);
        if (col_need <= 0 || (hw.max_smem > 0 && col_need > static_cast<int64_t>(hw.max_smem)))
            return Tensor();
        const void *gptr = gt.defined() ? gt.const_data_ptr() : nullptr;
        const bool ok = run_fixed_s1_row_column(
            x, out, l2plan.chunk, l2plan,
            [&](void *z, int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
                C10_CUDA_CHECK(ff::launch_column(
                    z, gptr, count, C, H, W, batch_kernels, first, s,
                    use_taps ? &taps : nullptr, dev, use_pdl));
            });
        return ok ? out : Tensor();
    }
    return Tensor();
}

Tensor fixed_filter_alias(const Tensor &x, const Tensor &x0, const Tensor &weight,
                          const Tensor &bias, int64_t scale, double eps) {
    return fixed_filter_alias_impl(x, x0, weight, bias, scale, eps);
}

Tensor fixed_filter_alias_nearest(const Tensor &x, const Tensor &weight,
                                  const Tensor &bias, int64_t scale, double eps) {
    return fixed_filter_alias_impl(x, Tensor(), weight, bias, scale, eps);
}
} // namespace converse2d::inference
#endif
