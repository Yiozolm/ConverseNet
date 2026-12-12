#ifdef CONVERSE2D_WITH_CUDA
#include "cufftdx_inference.h"
#include "../core/cache.h"
#include "../core/cufftdx_row_tma.h"
#include "../core/mixed_io.h"
#include "../core/runtime.h"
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

enum class ScaledSpectrumMode { Off, Auto, Force };

ScaledSpectrumMode scaled_spectrum_mode() {
    const char *flag = std::getenv("CONVERSE2D_SCALED_SPECTRUM");
    if (!flag || !*flag)
        return ScaledSpectrumMode::Auto;
    std::string v(flag);
    for (char &ch : v)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (v == "0" || v == "off" || v == "false" || v == "no")
        return ScaledSpectrumMode::Off;
    if (v == "force" || v == "always" || v == "2")
        return ScaledSpectrumMode::Force;
    return ScaledSpectrumMode::Auto;
}

bool loop_half_hw_eligible(int64_t loop_smem, int64_t planes, const HardwareProfile &hw,
                           ScaledSpectrumMode mode) {
    if (mode == ScaledSpectrumMode::Off || loop_smem <= 0 ||
        (hw.max_smem > 0 && loop_smem > hw.max_smem))
        return false;
    if (mode == ScaledSpectrumMode::Force)
        return true;
    // High-L2/SM GDDR GPUs (e.g. L4, RTX 5060 Ti) win across the SMEM cliff.
    if (hw.l2_per_sm >= kHighL2PerSmThreshold)
        return true;
    // Low L2/SM needs two resident CTAs and at least 93.75% of two waves.
    return 2 * loop_smem <= hw.max_smem && planes * 8 >= int64_t{hw.sm_count} * 15;
}

struct ColumnHalfRouteCtx {
    int64_t H, W, scale;
    bool is_alias, is_nearest, is_padded, force;
};

bool column_half_hw_eligible(const HardwareProfile &hw, const ColumnHalfRouteCtx &ctx) {
    const int64_t req_smem = ctx.is_alias
        ? ff::alias_column_half_smem(ctx.H, ctx.W, ctx.scale, ctx.is_nearest)
        : (ctx.is_padded ? ff::padded_column_half_smem(ctx.H, ctx.W) : ff::column_half_smem(ctx.H));
    if (req_smem <= 0 || (hw.max_smem > 0 && req_smem > hw.max_smem))
        return false;
    if (ctx.force)
        return true;

    const bool has_tma = hw.cc >= 90;
    const bool big_l2_per_sm = hw.l2_per_sm >= kHighL2PerSmThreshold;
    const bool is_high_sm_hbm = !big_l2_per_sm && hw.sm_count >= 80;
    if (!has_tma && big_l2_per_sm)
        return false;
    if (has_tma)
        return ctx.is_alias || !is_high_sm_hbm || (ctx.is_padded && ctx.H <= 256);
    if (is_high_sm_hbm)
        return ctx.is_alias && ctx.is_nearest;
    return ctx.is_alias || ctx.is_padded;
}

float cached_min_lambda(const Tensor &bias, double eps) {
    return fixed_parameter(bias) ? prewarm_min_lambda(bias, eps) : 0.f;
}

// Lookup/admit a cached G^T entry (for kernels whose kh is not in {3, 5, 7}).
Tensor transfer_function(const Tensor &weight, const Tensor &bias, double eps,
                         int64_t H, int64_t W, int64_t channels) {
    const int64_t stream = c10::cuda::getCurrentCUDAStream(weight.get_device()).id();
    const bool inference = c10::InferenceMode::is_enabled();
    const size_t bytes = static_cast<size_t>(weight.size(0) * channels * (W / 2 + 1) * H) *
                             sizeof(c10::complex<float>) +
                         weight.nbytes() + bias.nbytes();
    auto &entries = graph_cache_active ? graph_transfers : transfers;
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
                if (!it->is_taps && it->eps == eps && it->h == H && it->w == W &&
                    it->stream == stream && it->inference == inference &&
                    it->transfer.device() == weight.device()) {
                    it->last_used = now;
                    auto result = it->transfer;
                    entries.splice(entries.begin(), entries, it);
                    return result;
                }
            }
            ++it;
        }
        if (!graph_cache_active) {
            if (bytes > TRANSFER_BYTES_LIMIT)
                return Tensor();
            while (!transfers.empty() &&
                   (transfer_bytes + bytes > TRANSFER_BYTES_LIMIT ||
                    transfers.size() >= TRANSFER_ENTRIES_LIMIT)) {
                if (now - transfers.back().last_used <= TRANSFER_IDLE_LOOKUPS)
                    return Tensor();
                transfer_bytes -= transfers.back().bytes;
                transfers.pop_back();
            }
        }
    }
    const Snapshot weight_snap(weight), bias_snap(bias);
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    auto lambda = (at::sigmoid(bias - 9.0) + eps).contiguous().view({-1});
    auto gt = at::empty({source.size(0), channels, W / 2 + 1, H},
                        source.options().dtype(at::kComplexFloat));
    launch_fixed_filter_transfer(source, lambda, gt, H, W);
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (!weight_snap.matches(weight) || !bias_snap.matches(bias))
        return gt;
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->weight.is_same(weight) && it->bias.is_same(bias) &&
            !it->is_taps && it->eps == eps && it->h == H && it->w == W &&
            it->stream == stream && it->inference == inference &&
            it->transfer.device() == weight.device() &&
            it->weight_state.matches(weight) && it->bias_state.matches(bias)) {
            it->last_used = now;
            entries.splice(entries.begin(), entries, it);
            return it->transfer;
        }
    }
    if (!graph_cache_active) {
        now = transfer_clock;
        if (bytes > TRANSFER_BYTES_LIMIT)
            return gt;
        while (!transfers.empty() &&
               (transfer_bytes + bytes > TRANSFER_BYTES_LIMIT ||
                transfers.size() >= TRANSFER_ENTRIES_LIMIT)) {
            const uint64_t age = now >= transfers.back().last_used
                                     ? now - transfers.back().last_used
                                     : 0;
            if (age <= TRANSFER_IDLE_LOOKUPS)
                return gt;
            transfer_bytes -= transfers.back().bytes;
            transfers.pop_back();
        }
    }
    entries.push_front({weight, bias, gt, Tensor(), Tensor(), Tensor(), Tensor(),
                        weight_snap, bias_snap, eps, H, W, stream, 1,
                        inference, false, bytes, now});
    if (!graph_cache_active)
        transfer_bytes += bytes;
    return gt;
}

// Lookup/admit cached separable tap tables {tab, twid, lambda, uz} for odd kh in {3, 5, 7}.
struct CachedTaps {
    Tensor tab, twid, lambda, uz;
    int kh = 0;
    float min_lambda = 0.f;
    bool defined() const { return tab.defined() && twid.defined() && lambda.defined(); }
};

CachedTaps cached_tap_tables(const Tensor &weight, const Tensor &bias, double eps,
                             int64_t H, int64_t W, int64_t channels,
                             bool check_lambda, int64_t nearest_scale = 1) {
    const float min_lambda = check_lambda ? cached_min_lambda(bias, eps) : 0.f;
    const int64_t kh = weight.size(2), half = W / 2 + 1;
    const int64_t stream = c10::cuda::getCurrentCUDAStream(weight.get_device()).id();
    const bool inference = c10::InferenceMode::is_enabled();
    const size_t uz_bytes =
        nearest_scale > 1 ? static_cast<size_t>(half) * sizeof(c10::complex<float>) : 0;
    const size_t bytes =
        (static_cast<size_t>(weight.size(0) * channels * half * kh) + static_cast<size_t>(H)) *
            sizeof(c10::complex<float>) +
        uz_bytes + static_cast<size_t>(channels) * sizeof(float) +
        weight.nbytes() + bias.nbytes();
    auto &entries = graph_cache_active ? graph_transfers : transfers;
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
                if (it->is_taps && it->eps == eps && it->h == H && it->w == W &&
                    it->nearest_scale == nearest_scale &&
                    it->stream == stream && it->inference == inference &&
                    it->tab.device() == weight.device()) {
                    it->last_used = now;
                    CachedTaps result{it->tab, it->twid, it->lambda, it->uz,
                                      static_cast<int>(kh), min_lambda};
                    entries.splice(entries.begin(), entries, it);
                    return result;
                }
            }
            ++it;
        }
        if (!graph_cache_active) {
            if (bytes > TRANSFER_BYTES_LIMIT)
                return {};
            while (!transfers.empty() &&
                   (transfer_bytes + bytes > TRANSFER_BYTES_LIMIT ||
                    transfers.size() >= TRANSFER_ENTRIES_LIMIT)) {
                if (now - transfers.back().last_used <= TRANSFER_IDLE_LOOKUPS)
                    return {};
                transfer_bytes -= transfers.back().bytes;
                transfers.pop_back();
            }
        }
    }
    const Snapshot weight_snap(weight), bias_snap(bias);
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    auto lambda = (at::sigmoid(bias - 9.0) + eps).contiguous().view({-1});
    const auto copt = source.options().dtype(at::kComplexFloat);
    auto tab = at::empty({source.size(0), channels, half, kh}, copt);
    auto twid = at::empty({H}, copt);
    auto uz = nearest_scale > 1 ? at::empty({half}, copt) : Tensor();
    launch_fixed_filter_tap_tables(source, tab, twid, uz, H, W, channels, nearest_scale);
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (!weight_snap.matches(weight) || !bias_snap.matches(bias))
        return {tab, twid, lambda, uz, static_cast<int>(kh), min_lambda};
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->weight.is_same(weight) && it->bias.is_same(bias) &&
            it->is_taps && it->eps == eps && it->h == H && it->w == W &&
            it->nearest_scale == nearest_scale &&
            it->stream == stream && it->inference == inference &&
            it->tab.device() == weight.device() &&
            it->weight_state.matches(weight) && it->bias_state.matches(bias)) {
            it->last_used = now;
            entries.splice(entries.begin(), entries, it);
            return {it->tab, it->twid, it->lambda, it->uz, static_cast<int>(kh), min_lambda};
        }
    }
    if (!graph_cache_active) {
        now = transfer_clock;
        if (bytes > TRANSFER_BYTES_LIMIT)
            return {tab, twid, lambda, uz, static_cast<int>(kh), min_lambda};
        while (!transfers.empty() &&
               (transfer_bytes + bytes > TRANSFER_BYTES_LIMIT ||
                transfers.size() >= TRANSFER_ENTRIES_LIMIT)) {
            const uint64_t age = now >= transfers.back().last_used
                                     ? now - transfers.back().last_used
                                     : 0;
            if (age <= TRANSFER_IDLE_LOOKUPS)
                return {tab, twid, lambda, uz, static_cast<int>(kh), min_lambda};
            transfer_bytes -= transfers.back().bytes;
            transfers.pop_back();
        }
    }
    entries.push_front({weight, bias, Tensor(), tab, twid, lambda, uz,
                        weight_snap, bias_snap, eps, H, W, stream, nearest_scale,
                        inference, true, bytes, now});
    if (!graph_cache_active)
        transfer_bytes += bytes;
    return {tab, twid, lambda, uz, static_cast<int>(kh), min_lambda};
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
    return {tab, twid, lambda, uz, static_cast<int>(kh)};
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
    const auto scaled_mode = scaled_spectrum_mode();
    const bool force = scaled_mode == ScaledSpectrumMode::Force;
    const int64_t fp32_plane_bytes = Hs * pitch * static_cast<int64_t>(sizeof(float2));
    const int64_t budget = hw.l2_bytes > 0 ? int64_t(0.55 * hw.l2_bytes) : (4ll << 20);
    const bool can_column_half = io_dt != MixedDtype::Float32 &&
        scaled_mode != ScaledSpectrumMode::Off && fixed_parameter(bias) && hr_row_dx &&
        (force || planes * fp32_plane_bytes > budget) &&
        column_half_hw_eligible(hw, {Hs, Ws, scale, true, nearest, false, force});

    auto ctaps = use_cache
        ? cached_tap_tables(weight, bias, eps, Hs, Ws, C, can_column_half, nearest ? scale : 1)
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
                H, W, scale, batch_kernels, ctaps.kh, inv_hw, stream))
            return Tensor();
        auto out32 = irfft2_unnormalized(fx, Hs, Ws);
        return io_dt == MixedDtype::Float32 ? out32 : out32.to(x.scalar_type());
    };

    const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                           c10::cuda::CaptureStatus::None;
    const bool column_half = can_column_half &&
        (use_cache ? ctaps.min_lambda : cached_min_lambda(bias, eps)) >= 1e-5f;
    const int64_t alias_need = ff::alias_smem(Hs, Ws, scale, nearest);
    const bool has_col_float = alias_need > 0 && (hw.max_smem <= 0 || alias_need <= hw.max_smem);
    if (!column_half && !has_col_float)
        return nearest ? spectral_fallback() : Tensor();

    L2TilePlan l2plan{planes, false, 0};
    if (io_dt != MixedDtype::Float32 || hw.l2_per_sm >= kHighL2PerSmThreshold) {
        const int64_t spectrum_bytes = column_half ? Hs * pitch * 4 : fp32_plane_bytes;
        const int64_t scale_bytes = column_half ? ((nearest ? 0 : Hs) + Ws / 2 + 1) * 4 : 0;
        const int64_t lr_plane_bytes = H * (W / 2 + 1) * static_cast<int64_t>(sizeof(float2));
        const int64_t io_extra_bytes = io_dt != MixedDtype::Float32
            ? ((hr_row_dx ? 0 : Hs * Ws) + H * W) * static_cast<int64_t>(sizeof(float))
            : 0;
        l2plan = plan_l2_tiling(dev, planes, spectrum_bytes + scale_bytes + lr_plane_bytes + io_extra_bytes,
                                spectrum_bytes, ff::alias_groups(Hs, Ws, scale, nearest));
    }
    if (capturing) {
        l2plan.use_persist = false;
        l2plan.window_bytes = 0;
    }
    l2plan.chunk = std::min<int64_t>(l2plan.chunk, ff::kMaxGridY);

    ff::TapTables taps{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                       ctaps.lambda.const_data_ptr<float>(), ctaps.kh,
                       nearest ? ctaps.uz.const_data_ptr() : nullptr};
    auto out = at::empty({B, C, Hs, Ws}, x.options());
    if (column_half && run_fixed_alias_row_column_half(x, x0, out, l2plan.chunk, l2plan,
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
    const int64_t need_smem = ff::fused_mixed_smem(H, W, true);
    const bool use_zsplit =
        need_smem > 0 && (hw.max_smem <= 0 || need_smem <= static_cast<int64_t>(hw.max_smem));
    const int64_t planes = B * C;
    const bool use_cache = cacheable(weight, bias);
    const auto scaled_mode = !use_zsplit && io_dt != MixedDtype::Float32 && fixed_parameter(bias)
        ? scaled_spectrum_mode() : ScaledSpectrumMode::Off;
    const int64_t loop_smem = ff::loop_half_smem(H, W);
    const bool can_loop_half = loop_half_hw_eligible(loop_smem, planes, hw, scaled_mode);
    const bool can_col_float =
        !use_zsplit && io_dt != MixedDtype::Float32 && ff::padded_column_float_supported(H, W);
    if (!use_zsplit && !can_loop_half && !can_col_float)
        return Tensor();
    const int64_t p = ff::pitch(W), half = W / 2 + 1;
    const int64_t fp32_plane_bytes = H * p * static_cast<int64_t>(sizeof(float2));
    const int64_t budget = hw.l2_bytes > 0 ? int64_t(0.55 * hw.l2_bytes) : (4ll << 20);
    const bool force = scaled_mode == ScaledSpectrumMode::Force;
    const bool can_col_half = scaled_mode != ScaledSpectrumMode::Off &&
        (force || planes * fp32_plane_bytes > budget) &&
        column_half_hw_eligible(hw, {H, W, 1, false, false, true, force});
    const bool check_lambda = can_loop_half || can_col_half;
    const bool batch_kernels = weight.size(0) == B && B > 1;
    auto ctaps = use_cache
        ? cached_tap_tables(weight, bias, eps, H, W, C, check_lambda)
        : ephemeral_tap_tables(weight, bias, eps, H, W, C);
    if (!ctaps.defined())
        return Tensor();
    ff::TapTables taps{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                       ctaps.lambda.const_data_ptr<float>(), ctaps.kh, nullptr};
    auto stream = at::cuda::getCurrentCUDAStream();
    if (use_zsplit) {
        auto out = at::empty_like(x, at::MemoryFormat::Contiguous);
        reset_l2_persistence_dev(dev);
        C10_CUDA_CHECK(ff::launch_fused_mixed(
            x.const_data_ptr(), nullptr, out.data_ptr(), planes, C, H0, W0,
            pad, pad_mode, io_dt, batch_kernels, stream, &taps, dev));
        return out;
    }
    const bool safe_lambda = check_lambda &&
        (use_cache ? ctaps.min_lambda : cached_min_lambda(bias, eps)) >= 1e-5f;
    if (can_loop_half && safe_lambda) {
        auto out = at::empty_like(x, at::MemoryFormat::Contiguous);
        reset_l2_persistence_dev(dev);
        C10_CUDA_CHECK(ff::launch_padded_loop_half(
            x.const_data_ptr(), out.data_ptr(), planes, C, H0, W0,
            pad, pad_mode, io_dt, batch_kernels, stream, taps, dev));
        return out;
    }
    if (can_col_float) {
        const bool use_col_half = can_col_half && safe_lambda;
        // Store each half2 in one 32-bit allocation slot.
        const int64_t plane_bytes = use_col_half
            ? H * p * static_cast<int64_t>(sizeof(int32_t)) +
                (H + half) * static_cast<int64_t>(sizeof(float))
            : fp32_plane_bytes;
        const int64_t max_chunk = std::clamp<int64_t>(
            budget / plane_bytes, 1, std::min(planes, ff::kMaxGridY));
        const int64_t nchunks = (planes + max_chunk - 1) / max_chunk;
        const int64_t chunk = (planes + nchunks - 1) / nchunks;
        auto out = at::empty_like(x, at::MemoryFormat::Contiguous);
        reset_l2_persistence_dev(dev);
        if (use_col_half) {
            auto spec_h2 = at::empty({chunk * H * p}, x.options().dtype(at::kInt));
            auto scale_row = at::empty({chunk * H}, x.options().dtype(at::kFloat));
            auto scale_col = at::empty({chunk * half}, x.options().dtype(at::kFloat));
            C10_CUDA_CHECK(ff::launch_padded_column_half(
                x.const_data_ptr(), out.data_ptr(), spec_h2.data_ptr(),
                scale_row.data_ptr<float>(), scale_col.data_ptr<float>(), planes, chunk, C,
                H0, W0, pad, pad_mode, io_dt, batch_kernels, stream, taps, dev));
        } else {
            auto spec = at::empty({chunk * H * p}, x.options().dtype(at::kComplexFloat));
            C10_CUDA_CHECK(ff::launch_padded_column_float(
                x.const_data_ptr(), out.data_ptr(), spec.data_ptr(), planes, chunk, C,
                H0, W0, pad, pad_mode, io_dt, batch_kernels, stream, taps, dev));
        }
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

    // Decide whether this plane runs single-pass SMEM fusion (ZSplit packed
    // pairs or generic loop with occupancy / Turing gate) or three-pass column.
    const int64_t packed_smem = io_dt == MixedDtype::Float32
        ? ff::fused_smem(H, W, use_taps)
        : ff::fused_mixed_smem(H, W, use_taps);
    const bool packed_fused =
        packed_smem > 0 &&
        (hw.max_smem <= 0 || packed_smem <= static_cast<int64_t>(hw.max_smem)) &&
        (io_dt == MixedDtype::Float32 || kind == ff::FUSED ||
         2 * packed_smem <= static_cast<int64_t>(hw.max_smem) ||
         hw.l2_per_sm >= kHighL2PerSmThreshold ||
         (hw.max_threads_per_sm > 0 && hw.max_threads_per_sm <= 1024));
    const int64_t gen_smem = ff::fused_gen_smem(H, W);
    const int64_t col_need = ff::column_smem(H, use_taps);
    const bool has_col_path =
        col_need > 0 && (hw.max_smem <= 0 || col_need <= static_cast<int64_t>(hw.max_smem));
    const bool gen_fused = !packed_fused && gen_smem > 0 &&
        gen_smem <= static_cast<int64_t>(hw.max_smem) &&
        (io_dt == MixedDtype::Float32 || use_taps) &&
        ((2 * gen_smem <= static_cast<int64_t>(hw.max_smem)) ||
         (hw.l2_per_sm >= kHighL2PerSmThreshold) ||
         (hw.max_threads_per_sm > 0 && hw.max_threads_per_sm <= 1024) ||
         !has_col_path);
    const auto scaled_mode = !packed_fused && io_dt != MixedDtype::Float32 && use_taps && fixed_parameter(bias)
        ? scaled_spectrum_mode() : ScaledSpectrumMode::Off;
    const int64_t loop_smem = scaled_mode != ScaledSpectrumMode::Off ? ff::loop_half_smem(H, W) : 0;
    // On unpadded planes, keep the multi-CTA 3-pass cuFFTDx column path when
    // it already exists and LoopHalf would drop occupancy to 1 CTA/SM, unless
    // explicitly forced.
    const bool loop_half_gain = scaled_mode == ScaledSpectrumMode::Force
        ? (!gen_fused || (2 * gen_smem > hw.max_smem && 2 * loop_smem <= hw.max_smem))
        : ((!gen_fused && (!has_col_path || 2 * loop_smem <= hw.max_smem)) ||
           (gen_fused && 2 * gen_smem > hw.max_smem && 2 * loop_smem <= hw.max_smem));
    const bool can_loop_half =
        loop_half_gain && loop_half_hw_eligible(loop_smem, planes, hw, scaled_mode);
    const int64_t fp32_plane_bytes = H * pitch * static_cast<int64_t>(sizeof(float2));
    const int64_t fp16_plane_bytes = H * pitch * 4 + (H + W / 2 + 1) * 4;
    const int64_t budget = hw.l2_bytes > 0 ? int64_t(0.55 * hw.l2_bytes) : (4ll << 20);
    const bool force = scaled_mode == ScaledSpectrumMode::Force;
    // Keep the efficient FP32 column path when compression still leaves a
    // tiled workload and FP32 chunks already hold at least eight planes.
    const bool prefer_col_float = scaled_mode == ScaledSpectrumMode::Auto && has_col_path &&
        hw.cc >= 90 && hw.l2_per_sm >= kHighL2PerSmThreshold &&
        planes > l2_whole_budget(hw) / fp16_plane_bytes && l2_chunk_budget(hw) / fp32_plane_bytes >= 8;
    const bool can_col_half = !gen_fused && scaled_mode != ScaledSpectrumMode::Off &&
        (force || (!prefer_col_float && planes * fp32_plane_bytes > budget)) &&
        row_tma::supported(dev, H, W, io_dt, x.const_data_ptr()) &&
        column_half_hw_eligible(hw, {H, W, 1, false, false, false, force});
    if (!packed_fused && !gen_fused && !can_loop_half && !has_col_path && !can_col_half)
        return Tensor();
    const bool check_lambda = can_loop_half || can_col_half;

    Tensor gt;
    CachedTaps ctaps;
    ff::TapTables taps{};
    if (use_taps) {
        ctaps = use_cache
            ? cached_tap_tables(weight, bias, eps, H, W, C, check_lambda)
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
    if (packed_fused) {
        if (io_dt == MixedDtype::Float32) {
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
    const bool safe_lambda = check_lambda &&
        (use_cache ? ctaps.min_lambda : cached_min_lambda(bias, eps)) >= 1e-5f;
    if (can_loop_half && safe_lambda) {
        reset_l2_persistence_dev(dev);
        C10_CUDA_CHECK(ff::launch_padded_loop_half(
            x.const_data_ptr(), out.data_ptr(), planes, C, H, W, 0, 0, io_dt,
            batch_kernels, stream, taps, dev));
        return out;
    }
    if (gen_fused) {
        if (io_dt == MixedDtype::Float32) {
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
        reset_l2_persistence_dev(dev);
        C10_CUDA_CHECK(ff::launch_fused_gen_mixed(
            x.const_data_ptr(), out.data_ptr(), planes, C, H, W, io_dt,
            batch_kernels, stream, &taps, dev));
        return out;
    }

    const bool row_dx =
        row_tma::supported(dev, H, W, io_dt, x.const_data_ptr()) &&
        row_tma::supported(dev, H, W, io_dt, out.data_ptr());
    const bool column_half = can_col_half && safe_lambda && row_dx;
    if (!column_half && !has_col_path)
        return Tensor();
    L2TilePlan l2plan{planes, false, 0};
    if ((io_dt != MixedDtype::Float32 && !row_dx) || hw.l2_per_sm >= kHighL2PerSmThreshold) {
        const int64_t io_plane_bytes = (io_dt != MixedDtype::Float32 && !row_dx)
            ? H * W * static_cast<int64_t>(sizeof(float))
            : 0;
        l2plan = plan_l2_tiling(dev, planes,
                               (column_half ? fp16_plane_bytes : fp32_plane_bytes) + io_plane_bytes,
                               column_half ? H * pitch * 4 : fp32_plane_bytes, ff::column_groups(H, W));
    }
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None) {
        l2plan.use_persist = false;
        l2plan.window_bytes = 0;
    }
    l2plan.chunk = std::min<int64_t>(l2plan.chunk, ff::kMaxGridY);

    if (column_half && run_fixed_s1_row_column_half(x, out, l2plan.chunk, l2plan,
            [&](void *z, const float *scale_row, float *scale_col,
                int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
                C10_CUDA_CHECK(ff::launch_column_half(z, scale_row, scale_col, count, C, H, W,
                    batch_kernels, first, s, taps, dev, use_pdl));
            }))
        return out;

    if (!has_col_path)
        return Tensor();
    const void *gptr = gt.defined() ? gt.const_data_ptr() : nullptr;
    const bool ok = run_fixed_s1_row_column(
        x, out, l2plan.chunk, l2plan,
        [&](void *z, int64_t count, int64_t first, bool use_pdl, cudaStream_t s) {
            C10_CUDA_CHECK(ff::launch_column(
                z, gptr, count, C, H, W, batch_kernels, first, s,
                use_taps ? &taps : nullptr, dev, use_pdl));
        });
    if (!ok)
        return Tensor();
    return out;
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
