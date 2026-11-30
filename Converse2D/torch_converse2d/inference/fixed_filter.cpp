#ifdef CONVERSE2D_WITH_CUDA
#include "fixed_filter.h"
#include "cache_state.h"
#include "fixed_filter_launch.h"
#include "inference_pipeline.h"

#include <ATen/autocast_mode.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <tuple>

using at::Tensor;
using namespace converse2d::inference_state;
namespace ff = converse2d::fixed_filter;

namespace converse2d::inference {
namespace {
constexpr int64_t kMaxTaps = 64;     // direct-sum transfer / tap tables

// Analytical hardware-parameter Roofline dispatch (no GPU-name hardcoding):
//   L2_per_SM >= 512 KiB/SM identifies high-L2/SM bandwidth-bound GPUs
//   (e.g., RTX 5060 Ti 0.89 MiB/SM, RTX 4090 0.56 MiB/SM) where L2-resident
//   tiling keeps intermediate spectra in L2 with full SM wave saturation and
//   1-block/SM single-pass SMEM fusion still beats 3-pass. On HBM datacenter
//   GPUs (e.g., A100 0.37 MiB/SM), whole-tensor 3-pass beats multi-chunking
//   and generic SMEM fusion requires >= 2 blocks/SM occupancy.
constexpr int64_t kHighL2PerSmThreshold = 512ll << 10;
constexpr int kMaxL2Devices = 64;
std::atomic<size_t> g_l2_set_aside[kMaxL2Devices];
std::mutex g_l2_mutex;

struct HardwareProfile {
    int max_smem = 0;
    int l2_bytes = 0;
    int sm_count = 1;
    int win_max = 0;
    int persist_max = 0;
    int64_t l2_per_sm = 0;
};

std::mutex g_hw_mutex;
std::atomic<bool> g_hw_ready[kMaxL2Devices];
HardwareProfile g_hw_cache[kMaxL2Devices];

HardwareProfile query_hardware(int dev) {
    if (dev >= 0 && dev < kMaxL2Devices &&
        g_hw_ready[dev].load(std::memory_order_acquire))
        return g_hw_cache[dev];
    HardwareProfile hw;
    cudaDeviceGetAttribute(&hw.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&hw.l2_bytes, cudaDevAttrL2CacheSize, dev);
    cudaDeviceGetAttribute(&hw.sm_count, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&hw.win_max, cudaDevAttrMaxAccessPolicyWindowSize, dev);
    cudaDeviceGetAttribute(&hw.persist_max, cudaDevAttrMaxPersistingL2CacheSize, dev);
    hw.l2_per_sm = hw.sm_count > 0 ? static_cast<int64_t>(hw.l2_bytes) / hw.sm_count : 0;
    if (dev >= 0 && dev < kMaxL2Devices) {
        std::lock_guard<std::mutex> lock(g_hw_mutex);
        if (!g_hw_ready[dev].load(std::memory_order_relaxed)) {
            g_hw_cache[dev] = hw;
            g_hw_ready[dev].store(true, std::memory_order_release);
        }
        return g_hw_cache[dev];
    }
    return hw;
}

void reset_l2_persistence_dev(int dev) {
    if (dev < 0 || dev >= kMaxL2Devices)
        return;
    if (g_l2_set_aside[dev].load(std::memory_order_acquire) == 0)
        return;
    std::lock_guard<std::mutex> lock(g_l2_mutex);
    if (g_l2_set_aside[dev].load(std::memory_order_relaxed) == 0)
        return;
    c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, dev));
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
        c10::cuda::CaptureStatus::None)
        return;
    cudaCtxResetPersistingL2Cache();
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
    cudaGetLastError();
    g_l2_set_aside[dev].store(0, std::memory_order_release);
}

struct L2TilePlan {
    int64_t chunk = 1;
    bool use_persist = false;
    size_t window_bytes = 0;
};

L2TilePlan plan_l2_tiling(const HardwareProfile &hw, int64_t planes,
                          int64_t plane_bytes) {
    L2TilePlan p{planes, false, 0};
    const int l2_bytes = hw.l2_bytes, win_max = hw.win_max,
              persist_max = hw.persist_max;
    if (l2_bytes <= 0 || plane_bytes <= 0)
        return p;
    int64_t budget = static_cast<int64_t>(0.55 * static_cast<double>(l2_bytes));
    if (persist_max > 0 && budget > persist_max)
        budget = persist_max;
    if (win_max > 0 && budget > win_max)
        budget = win_max;
    if (planes * plane_bytes <= budget)
        return p;
    const int64_t max_chunk = budget / plane_bytes;
    if (max_chunk < 1)
        return p;
    const int64_t nchunks = (planes + max_chunk - 1) / max_chunk;
    p.chunk = (planes + nchunks - 1) / nchunks;
    const size_t z_bytes = static_cast<size_t>(p.chunk) * static_cast<size_t>(plane_bytes);
    if (persist_max > 0 && win_max > 0 && z_bytes > 0) {
        p.use_persist = true;
        p.window_bytes = std::min(z_bytes, static_cast<size_t>(win_max));
    }
    return p;
}

struct L2PersistGuard {
    cudaStream_t stream = nullptr;
    bool active = false;
    L2PersistGuard(int dev, cudaStream_t s, void *ptr, const L2TilePlan &plan,
                   const HardwareProfile &hw)
        : stream(s) {
        if (!plan.use_persist || !ptr || plan.window_bytes == 0)
            return;
        if (c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
            c10::cuda::CaptureStatus::None)
            return;
        if (dev >= 0 && dev < kMaxL2Devices && hw.persist_max > 0) {
            std::lock_guard<std::mutex> lock(g_l2_mutex);
            const size_t cur = g_l2_set_aside[dev].load(std::memory_order_relaxed);
            if (cur < plan.window_bytes) {
                size_t want = std::min<size_t>(
                    static_cast<size_t>(hw.persist_max),
                    static_cast<size_t>(0.60 * static_cast<double>(hw.l2_bytes)));
                want = std::max(want, plan.window_bytes);
                want = std::min(want, static_cast<size_t>(hw.persist_max));
                if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want) == cudaSuccess) {
                    g_l2_set_aside[dev].store(want, std::memory_order_release);
                } else {
                    cudaGetLastError();
                }
            }
        }
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = ptr;
        attr.accessPolicyWindow.num_bytes = plan.window_bytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) ==
            cudaSuccess) {
            active = true;
        } else {
            cudaGetLastError();
        }
    }
    ~L2PersistGuard() {
        if (!active)
            return;
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        cudaGetLastError();
    }
};

// Module parameters only (trainable leaves outside inference mode) so dynamic
// per-call kernels keep the folded path and captures without a graph cache
// scope never read evictable eager entries.
bool fixed_parameter(const Tensor &t) {
    return t.is_leaf() && t.requires_grad() && !t.is_inference();
}

bool cacheable(const Tensor &weight, const Tensor &bias) {
    return fixed_parameter(weight) && fixed_parameter(bias) &&
           (graph_cache_active || c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
                                      c10::cuda::CaptureStatus::None);
}

bool taps_kernel_height(int64_t kh) { return kh == 3 || kh == 5 || kh == 7; }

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
    entries.push_front({weight, bias, gt, Tensor(), Tensor(), Tensor(),
                        weight_snap, bias_snap, eps, H, W, stream,
                        inference, false, bytes, now});
    if (!graph_cache_active)
        transfer_bytes += bytes;
    return gt;
}

// Lookup/admit cached separable tap tables {tab, twid, lambda} for odd kh in {3, 5, 7}.
struct CachedTaps {
    Tensor tab, twid, lambda;
    int kh = 0;
    bool defined() const { return tab.defined() && twid.defined() && lambda.defined(); }
};

CachedTaps cached_tap_tables(const Tensor &weight, const Tensor &bias, double eps,
                             int64_t H, int64_t W, int64_t channels) {
    const int64_t kh = weight.size(2), half = W / 2 + 1;
    const int64_t stream = c10::cuda::getCurrentCUDAStream(weight.get_device()).id();
    const bool inference = c10::InferenceMode::is_enabled();
    const size_t bytes =
        (static_cast<size_t>(weight.size(0) * channels * half * kh) + static_cast<size_t>(H)) *
            sizeof(c10::complex<float>) +
        static_cast<size_t>(channels) * sizeof(float) + weight.nbytes() + bias.nbytes();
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
                    it->stream == stream && it->inference == inference &&
                    it->tab.device() == weight.device()) {
                    it->last_used = now;
                    CachedTaps result{it->tab, it->twid, it->lambda, static_cast<int>(kh)};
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
    launch_fixed_filter_tap_tables(source, tab, twid, H, W, channels);
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (!weight_snap.matches(weight) || !bias_snap.matches(bias))
        return {tab, twid, lambda, static_cast<int>(kh)};
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->weight.is_same(weight) && it->bias.is_same(bias) &&
            it->is_taps && it->eps == eps && it->h == H && it->w == W &&
            it->stream == stream && it->inference == inference &&
            it->tab.device() == weight.device() &&
            it->weight_state.matches(weight) && it->bias_state.matches(bias)) {
            it->last_used = now;
            entries.splice(entries.begin(), entries, it);
            return {it->tab, it->twid, it->lambda, static_cast<int>(kh)};
        }
    }
    if (!graph_cache_active) {
        now = transfer_clock;
        if (bytes > TRANSFER_BYTES_LIMIT)
            return {tab, twid, lambda, static_cast<int>(kh)};
        while (!transfers.empty() &&
               (transfer_bytes + bytes > TRANSFER_BYTES_LIMIT ||
                transfers.size() >= TRANSFER_ENTRIES_LIMIT)) {
            const uint64_t age = now >= transfers.back().last_used
                                     ? now - transfers.back().last_used
                                     : 0;
            if (age <= TRANSFER_IDLE_LOOKUPS)
                return {tab, twid, lambda, static_cast<int>(kh)};
            transfer_bytes -= transfers.back().bytes;
            transfers.pop_back();
        }
    }
    entries.push_front({weight, bias, Tensor(), tab, twid, lambda,
                        weight_snap, bias_snap, eps, H, W, stream,
                        inference, true, bytes, now});
    if (!graph_cache_active)
        transfer_bytes += bytes;
    return {tab, twid, lambda, static_cast<int>(kh)};
}

bool aligned16(const void *pointer) {
    return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
}

bool chunk_plans_ready(int dev, int64_t planes, int64_t chunk, int64_t h,
                       int64_t w, int64_t pitch) {
    if (chunk > ff::kMaxGridY)
        return false;
    const int64_t first = std::min(chunk, planes);
    if (!rows_ready(dev, first * h, w, pitch))
        return false;
    const int64_t rem = planes % chunk;
    if (rem > 0 && rem != first && !rows_ready(dev, rem * h, w, pitch))
        return false;
    return true;
}
} // namespace

void reset_l2_persistence() {
    for (int dev = 0; dev < kMaxL2Devices; ++dev) {
        if (g_l2_set_aside[dev].load(std::memory_order_acquire) != 0)
            reset_l2_persistence_dev(dev);
    }
}

int64_t fixed_filter_kind(int64_t h, int64_t w) { return ff::kind(h, w); }

Tensor fixed_filter(const Tensor &x, const Tensor &weight, const Tensor &bias,
                    double eps) {
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const auto kind = ff::kind(H, W);
    if (kind == ff::NONE || weight.size(2) * weight.size(3) > kMaxTaps ||
        x.scalar_type() != at::kFloat || !x.is_contiguous() ||
        x.is_neg() || x.is_conj() || !aligned16(x.const_data_ptr()) ||
        at::autocast::is_autocast_enabled(at::kCUDA) ||
        !cacheable(weight, bias))
        return Tensor();
    c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.get_device();
    const HardwareProfile hw = query_hardware(dev);
    const int64_t planes = B * C, pitch = ff::pitch(W);
    const bool batch_kernels = weight.size(0) == B && B > 1;
    const bool use_taps = taps_kernel_height(weight.size(2));
    auto stream = at::cuda::getCurrentCUDAStream();

    // Decide whether this plane runs single-pass SMEM fusion (packed pairs or
    // generic loop with occupancy gate) or three-pass column fusion.
    const int64_t packed_smem =
        (H == W && (H == 36 || H == 64 || H == 100)) ? ff::fused_smem(H) : 0;
    const bool packed_fused =
        packed_smem > 0 &&
        (hw.max_smem <= 0 || packed_smem <= static_cast<int64_t>(hw.max_smem));
    bool gen_fused = false;
    if (!packed_fused) {
        const int64_t need_smem = ff::fused_gen_smem(H, W);
        if (need_smem > 0 && need_smem <= static_cast<int64_t>(hw.max_smem)) {
            gen_fused = (2 * need_smem <= static_cast<int64_t>(hw.max_smem)) ||
                        (hw.l2_per_sm >= kHighL2PerSmThreshold);
        }
    }
    const bool single_pass = packed_fused || gen_fused;

    // For three-pass column fusion, verify SMEM capacity and plan L2-resident
    // tiling on high-L2/SM GPUs (never during stream capture, so graph capture
    // stays single-chunk unless planes > kMaxGridY).
    const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                           c10::cuda::CaptureStatus::None;
    L2TilePlan l2plan{planes, false, 0};
    if (!single_pass) {
        const int64_t col_smem = ff::column_smem(H);
        if (col_smem <= 0 ||
            (hw.max_smem > 0 && col_smem > static_cast<int64_t>(hw.max_smem)))
            return Tensor();
        if (!capturing && hw.l2_per_sm >= kHighL2PerSmThreshold) {
            const int64_t plane_bytes = H * pitch * static_cast<int64_t>(sizeof(float2));
            l2plan = plan_l2_tiling(hw, planes, plane_bytes);
        } else {
            reset_l2_persistence_dev(dev);
        }
        l2plan.chunk = std::min<int64_t>(l2plan.chunk, ff::kMaxGridY);
        if (!chunk_plans_ready(dev, planes, l2plan.chunk, H, W, pitch))
            return Tensor();
    }

    Tensor gt;
    CachedTaps ctaps;
    ff::TapTables taps{};
    if (use_taps) {
        ctaps = cached_tap_tables(weight, bias, eps, H, W, C);
        if (!ctaps.defined())
            return Tensor();
        taps = ff::TapTables{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                             ctaps.lambda.const_data_ptr<float>(), ctaps.kh};
    } else {
        gt = transfer_function(weight, bias, eps, H, W, C);
        if (!gt.defined())
            return Tensor();
    }

    auto out = at::empty_like(x, at::MemoryFormat::Contiguous);
    if (packed_fused) {
        if (!aligned16(out.data_ptr()))
            return Tensor();
        C10_CUDA_CHECK(ff::launch_fused(x.const_data_ptr<float>(),
                                        gt.defined() ? gt.const_data_ptr() : nullptr,
                                        out.data_ptr<float>(), planes, C, H,
                                        batch_kernels, stream, use_taps ? &taps : nullptr));
        return out;
    }
    if (gen_fused) {
        C10_CUDA_CHECK(ff::launch_fused_gen(x.const_data_ptr<float>(),
                                            gt.defined() ? gt.const_data_ptr() : nullptr,
                                            out.data_ptr<float>(), planes, C, H, W,
                                            batch_kernels, stream, use_taps ? &taps : nullptr));
        return out;
    }

    const int64_t chunk = l2plan.chunk;
    auto z = at::empty({chunk, H, pitch}, x.options().dtype(at::kComplexFloat));
    L2PersistGuard persist_guard(dev, stream, z.data_ptr(), l2plan, hw);
    const float *source = x.const_data_ptr<float>();
    float *target = out.data_ptr<float>();
    const void *gptr = gt.defined() ? gt.const_data_ptr() : nullptr;
    for (int64_t first = 0; first < planes; first += chunk) {
        const int64_t count = std::min(chunk, planes - first);
        rows_forward_ptr(source + first * H * W, z.data_ptr(), dev, count * H, W,
                         pitch, x);
        C10_CUDA_CHECK(ff::launch_column(z.data_ptr(), gptr, count, C, H, W,
                                         batch_kernels, first, stream,
                                         use_taps ? &taps : nullptr));
        rows_inverse_ptr(z.data_ptr(), target + first * H * W, dev, count * H, W,
                         pitch, z);
    }
    return out;
}

Tensor fixed_filter_alias(const Tensor &x, const Tensor &x0, const Tensor &weight,
                          const Tensor &bias, int64_t scale, double eps) {
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t Hs = H * scale, Ws = W * scale;
    const int64_t kh = weight.size(2);
    if (!ff::alias_supported(Hs, Ws, scale) || !taps_kernel_height(kh) ||
        kh * weight.size(3) > kMaxTaps || x.scalar_type() != at::kFloat ||
        !x.is_contiguous() || !x0.is_contiguous() ||
        x.is_neg() || x.is_conj() || x0.is_neg() || x0.is_conj() ||
        at::autocast::is_autocast_enabled(at::kCUDA) || !cacheable(weight, bias))
        return Tensor();
    c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.get_device();
    const HardwareProfile hw = query_hardware(dev);
    const int64_t alias_need = ff::alias_smem(Hs, scale);
    if (alias_need <= 0 ||
        (hw.max_smem > 0 && alias_need > static_cast<int64_t>(hw.max_smem)))
        return Tensor();
    const int64_t planes = B * C, pitch = ff::pitch(Ws);
    const bool capturing = c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
                           c10::cuda::CaptureStatus::None;
    L2TilePlan l2plan{planes, false, 0};
    if (!capturing && hw.l2_per_sm >= kHighL2PerSmThreshold) {
        const int64_t plane_bytes = Hs * pitch * static_cast<int64_t>(sizeof(float2));
        l2plan = plan_l2_tiling(hw, planes, plane_bytes);
    } else {
        reset_l2_persistence_dev(dev);
    }
    l2plan.chunk = std::min<int64_t>(l2plan.chunk, ff::kMaxGridY);
    if (!chunk_plans_ready(dev, planes, l2plan.chunk, Hs, Ws, pitch))
        return Tensor();

    auto ctaps = cached_tap_tables(weight, bias, eps, Hs, Ws, C);
    if (!ctaps.defined())
        return Tensor();
    ff::TapTables taps{ctaps.tab.const_data_ptr(), ctaps.twid.const_data_ptr(),
                       ctaps.lambda.const_data_ptr<float>(), ctaps.kh};

    // LR observation spectrum (1/s^2 of HR size).
    auto fy = at::fft_rfft2(x).contiguous();
    const bool batch_kernels = weight.size(0) == B && B > 1;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t chunk = l2plan.chunk;
    auto z = at::empty({chunk, Hs, pitch}, x0.options().dtype(at::kComplexFloat));
    L2PersistGuard persist_guard(dev, stream, z.data_ptr(), l2plan, hw);
    auto out = at::empty_like(x0, at::MemoryFormat::Contiguous);
    const float *source = x0.const_data_ptr<float>();
    float *target = out.data_ptr<float>();
    for (int64_t first = 0; first < planes; first += chunk) {
        const int64_t count = std::min(chunk, planes - first);
        rows_forward_ptr(source + first * Hs * Ws, z.data_ptr(), dev, count * Hs,
                         Ws, pitch, x0);
        C10_CUDA_CHECK(ff::launch_alias_column(z.data_ptr(), fy.const_data_ptr(),
                                               count, C, H, W, scale, batch_kernels,
                                               first, stream, taps));
        rows_inverse_ptr(z.data_ptr(), target + first * Hs * Ws, dev, count * Hs,
                         Ws, pitch, z);
    }
    return out;
}
} // namespace converse2d::inference
#endif
