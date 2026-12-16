#ifdef CONVERSE2D_WITH_CUDA
#include "cufftdx_inference.h"
#include "../../runtime/cache.h"
#include "../../runtime/cufftdx_row_tma.h"
#include "../../runtime/mixed_io.h"
#include "../../runtime/runtime.h"
#include "../../planner/cost_model.h"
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
#include <optional>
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

struct TransferKey {
    double eps;
    int64_t h, w, stream, nearest_scale;
    int device;
    bool inference, is_taps;
};

bool matches_key(const TransferEntry &e, const TransferKey &k) {
    return e.is_taps == k.is_taps && e.eps == k.eps && e.h == k.h && e.w == k.w &&
           e.nearest_scale == k.nearest_scale && e.stream == k.stream &&
           e.inference == k.inference && e.device == k.device;
}

// Caller must hold cache_mutex. Prunes stale snapshots for (weight, bias) and
// returns the matching entry iterator (or entries.end()).
std::list<TransferEntry>::iterator find_transfer_entry(
    std::list<TransferEntry> &entries, const Tensor &weight, const Tensor &bias,
    const TransferKey &key) {
    for (auto it = entries.begin(); it != entries.end();) {
        if (it->weight.is_same(weight) && it->bias.is_same(bias)) {
            if (!it->weight_state.matches(weight) || !it->bias_state.matches(bias)) {
                if (!graph_cache_active)
                    transfer_bytes -= it->bytes;
                it = entries.erase(it);
                continue;
            }
            if (matches_key(*it, key))
                return it;
        }
        ++it;
    }
    return entries.end();
}

// Caller must hold cache_mutex (eager cache only). Keeps the front `min_keep`
// entries pinned so an in-place upgrade never evicts itself.
bool evict_transfer_budget(uint64_t now, size_t added_bytes, size_t added_entries,
                           size_t min_keep = 0) {
    if (added_bytes > TRANSFER_BYTES_LIMIT)
        return false;
    while (transfers.size() > min_keep &&
           (transfer_bytes + added_bytes > TRANSFER_BYTES_LIMIT ||
            transfers.size() + added_entries > TRANSFER_ENTRIES_LIMIT)) {
        const uint64_t age = now >= transfers.back().last_used
                                 ? now - transfers.back().last_used
                                 : 0;
        if (age <= TRANSFER_IDLE_LOOKUPS)
            return false;
        transfer_bytes -= transfers.back().bytes;
        transfers.pop_back();
    }
    return transfer_bytes + added_bytes <= TRANSFER_BYTES_LIMIT &&
           transfers.size() + added_entries <= TRANSFER_ENTRIES_LIMIT;
}

// Lookup/admit a cached G^T entry (for kernels whose kh is not in {3, 5, 7}).
// Always copies the Tensor handle under cache_mutex to avoid returning a raw
// pointer into the LRU list after unlock.
Tensor transfer_function(const Tensor &weight, const Tensor &bias, double eps,
                         int64_t H, int64_t W, int64_t channels) {
    const int dev = weight.get_device();
    const TransferKey key{
        eps, H, W, c10::cuda::getCurrentCUDAStream(dev).id(), 1, dev,
        c10::InferenceMode::is_enabled(), /*is_taps=*/false};
    const size_t bytes = static_cast<size_t>(weight.size(0) * channels * (W / 2 + 1) * H) *
                             sizeof(c10::complex<float>) +
                         weight.nbytes() + bias.nbytes();
    auto &entries = graph_cache_active ? graph_transfers : transfers;

    uint64_t now = 0;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (!graph_cache_active)
            now = ++transfer_clock;
        if (auto it = find_transfer_entry(entries, weight, bias, key); it != entries.end()) {
            it->last_used = now;
            entries.splice(entries.begin(), entries, it);
            return entries.begin()->transfer;
        }
        if (!graph_cache_active && !evict_transfer_budget(now, bytes, 1))
            return Tensor();
    }

    const Snapshot ws(weight), bs(bias);
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    auto lambda = (at::sigmoid(bias - 9.0) + eps).contiguous().view({-1});
    auto gt = at::empty({source.size(0), channels, W / 2 + 1, H},
                        source.options().dtype(at::kComplexFloat));
    launch_fixed_filter_transfer(source, lambda, gt, H, W);
    if (!gt.defined())
        return Tensor();

    std::lock_guard<std::mutex> lock(cache_mutex);
    if (!ws.matches(weight) || !bs.matches(bias))
        return gt;
    if (auto it = find_transfer_entry(entries, weight, bias, key); it != entries.end()) {
        it->last_used = now;
        entries.splice(entries.begin(), entries, it);
        return entries.begin()->transfer;
    }
    if (!graph_cache_active) {
        now = transfer_clock;
        if (!evict_transfer_budget(now, bytes, 1))
            return gt;
        transfer_bytes += bytes;
    }
    entries.push_front(TransferEntry{weight, bias, gt, Tensor(), Tensor(), Tensor(), Tensor(),
                                     ws, bs, eps, H, W, key.stream, 1, dev, key.inference,
                                     false, kTapSafetyUnverified, bytes, now});
    return entries.begin()->transfer;
}

// Lookup/admit cached separable tap tables {tab, twid, lambda, uz} for odd kh in {3, 5, 7}.
struct CachedTaps {
    Tensor tab, twid, lambda, uz;
    int kh = 0;
    float min_lambda = 0.f;
    bool defined() const { return tab.defined() && twid.defined() && lambda.defined(); }
};

bool check_taps_fp32_safe(const Tensor &tab, const Tensor &twid, const Tensor &lambda,
                          int64_t kb, int64_t channels, int64_t H, int64_t W,
                          int64_t nearest_scale, int64_t kh) {
    auto flag = at::zeros({1}, lambda.options().dtype(at::kInt));
    launch_check_alias_taps_safe_cuda(
        tab, twid, lambda, flag, kb, channels,
        H / nearest_scale, W / nearest_scale, nearest_scale, kh);
    return flag.item<int>() == 0;
}

CachedTaps cached_tap_tables(const Tensor &weight, const Tensor &bias, double eps,
                             int64_t H, int64_t W, int64_t channels,
                             bool check_lambda, int64_t nearest_scale = 1,
                             bool verify_fp32_safe = false,
                             bool reject_if_unsafe = false) {
    const float min_lambda = check_lambda ? cached_min_lambda(bias, eps) : 0.f;
    const int64_t kb = weight.size(0), kh = weight.size(2), half = W / 2 + 1;
    const int dev = weight.get_device();
    const TransferKey key{
        eps, H, W, c10::cuda::getCurrentCUDAStream(dev).id(), nearest_scale, dev,
        c10::InferenceMode::is_enabled(), /*is_taps=*/true};
    const bool check_applicable =
        (nearest_scale == 2 || nearest_scale == 3) &&
        H % nearest_scale == 0 && W % nearest_scale == 0;
    const bool do_verify = verify_fp32_safe && check_applicable;
    const bool do_reject = (verify_fp32_safe || reject_if_unsafe) && check_applicable;
    const bool capturing_now =
        c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None;
    const size_t meta_bytes = weight.nbytes() + bias.nbytes();
    const size_t uz_bytes =
        nearest_scale > 1 ? static_cast<size_t>(half) * sizeof(c10::complex<float>) : 0;
    const size_t full_bytes =
        (static_cast<size_t>(kb * channels * half * kh) + static_cast<size_t>(H)) *
            sizeof(c10::complex<float>) +
        uz_bytes + static_cast<size_t>(channels) * sizeof(float) + meta_bytes;
    auto &entries = graph_cache_active ? graph_transfers : transfers;

    uint64_t now = 0;
    Tensor tab, twid, lambda, uz;
    std::optional<Snapshot> ws, bs;
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (!graph_cache_active)
            now = ++transfer_clock;
        if (auto it = find_transfer_entry(entries, weight, bias, key); it != entries.end()) {
            it->last_used = now;
            entries.splice(entries.begin(), entries, it);
            const auto &e = *entries.begin();
            if (do_reject && e.fp32_safety == kTapSafetyUnsafe)
                return {};
            if (do_verify && e.fp32_safety == kTapSafetyUnverified) {
                if (capturing_now)
                    return {}; // cannot sync-verify during capture; leave entry unverified
                ws.emplace(e.weight_state);
                bs.emplace(e.bias_state);
                tab = e.tab;
                twid = e.twid;
                lambda = e.lambda;
                uz = e.uz;
            } else if (e.tab.defined()) {
                return {e.tab, e.twid, e.lambda, e.uz, static_cast<int>(kh), min_lambda};
            }
            // Otherwise: non-FP32 caller hit an FP32-rejected sentinel with empty tab;
            // fall through to materialize tab while preserving kTapSafetyUnsafe.
        } else {
            if (do_verify && capturing_now)
                return {}; // do not admit a rejected sentinel for an unverified cold capture
            if (!graph_cache_active && !evict_transfer_budget(now, full_bytes, 1))
                return {};
        }
    }

    if (!tab.defined()) {
        ws.emplace(weight);
        bs.emplace(bias);
        auto source = weight.resolve_conj().resolve_neg().contiguous();
        lambda = (at::sigmoid(bias - 9.0) + eps).contiguous().view({-1});
        const auto copt = source.options().dtype(at::kComplexFloat);
        tab = at::empty({kb, channels, half, kh}, copt);
        twid = at::empty({H}, copt);
        uz = nearest_scale > 1 ? at::empty({half}, copt) : Tensor();
        launch_fixed_filter_tap_tables(source, tab, twid, uz, H, W, channels, nearest_scale);
    }

    bool fp32_safe = true;
    if (do_verify) {
        fp32_safe = check_taps_fp32_safe(tab, twid, lambda, kb, channels, H, W, nearest_scale, kh);
    }

    std::lock_guard<std::mutex> lock(cache_mutex);
    if (!ws->matches(weight) || !bs->matches(bias)) {
        if (do_verify && !fp32_safe)
            return {};
        return {tab, twid, lambda, uz, static_cast<int>(kh), min_lambda};
    }

    auto it = find_transfer_entry(entries, weight, bias, key);
    if (it != entries.end()) {
        it->last_used = now;
        entries.splice(entries.begin(), entries, it);
        auto &e = *entries.begin();
        if (do_verify) {
            if (!fp32_safe)
                e.fp32_safety = kTapSafetyUnsafe;
            else if (e.fp32_safety == kTapSafetyUnverified)
                e.fp32_safety = kTapSafetySafe;
        }
        if (do_reject && e.fp32_safety == kTapSafetyUnsafe)
            return {};
        if (!e.tab.defined()) {
            const size_t add_bytes = full_bytes > e.bytes ? full_bytes - e.bytes : 0;
            bool can_upgrade = graph_cache_active;
            if (!graph_cache_active) {
                now = transfer_clock;
                can_upgrade = evict_transfer_budget(now, add_bytes, 0, /*min_keep=*/1);
                if (can_upgrade)
                    transfer_bytes += add_bytes;
            }
            if (can_upgrade) {
                e.tab = tab;
                e.twid = twid;
                e.lambda = lambda;
                e.uz = uz;
                e.bytes = full_bytes;
                e.last_used = now;
            } else {
                return {tab, twid, lambda, uz, static_cast<int>(kh), min_lambda};
            }
        }
        return {e.tab, e.twid, e.lambda, e.uz, static_cast<int>(kh), min_lambda};
    }

    if (do_verify && !fp32_safe) {
        // Cache a lightweight rejected sentinel so repeated FP32 lookups skip verification syncs.
        bool can_admit = graph_cache_active;
        if (!graph_cache_active) {
            now = transfer_clock;
            can_admit = evict_transfer_budget(now, meta_bytes, 1);
            if (can_admit)
                transfer_bytes += meta_bytes;
        }
        if (can_admit) {
            entries.push_front(TransferEntry{weight, bias, Tensor(), Tensor(), Tensor(), Tensor(),
                                             Tensor(), *ws, *bs, eps, H, W, key.stream,
                                             nearest_scale, dev, key.inference, true,
                                             kTapSafetyUnsafe, meta_bytes, now});
        }
        return {};
    }

    const int8_t safety = do_verify ? kTapSafetySafe : kTapSafetyUnverified;
    if (!graph_cache_active) {
        now = transfer_clock;
        if (!evict_transfer_budget(now, full_bytes, 1))
            return {tab, twid, lambda, uz, static_cast<int>(kh), min_lambda};
        transfer_bytes += full_bytes;
    }
    entries.push_front(TransferEntry{weight, bias, Tensor(), tab, twid, lambda, uz,
                                     *ws, *bs, eps, H, W, key.stream, nearest_scale, dev,
                                     key.inference, true, safety, full_bytes, now});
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
                               int64_t scale, double eps, bool pre_verified = false) {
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

    const bool strict_fp32_nearest = (io_dt == MixedDtype::Float32) && nearest;
    const bool need_verify = strict_fp32_nearest && !pre_verified;
    auto ctaps = use_cache
        ? cached_tap_tables(weight, bias, eps, Hs, Ws, C, false, nearest ? scale : 1,
                            need_verify, strict_fp32_nearest)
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

    const int64_t alias_need = ff::alias_smem(Hs, Ws, scale, nearest);
    const bool has_col_float = alias_need > 0 && (hw.max_smem <= 0 || alias_need <= hw.max_smem);
    ff::TapTables taps{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                       ctaps.lambda.const_data_ptr<float>(), ctaps.kh,
                       nearest ? ctaps.uz.const_data_ptr() : nullptr};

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
                                  const Tensor &bias, int64_t scale, double eps,
                                  bool pre_verified) {
    return fixed_filter_alias_impl(x, Tensor(), weight, bias, scale, eps, pre_verified);
}
} // namespace converse2d::inference
#endif
