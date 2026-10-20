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

#include <cstdint>

using at::Tensor;
using namespace converse2d::inference_state;
namespace ff = converse2d::fixed_filter;

namespace converse2d::inference {
namespace {
constexpr int64_t kMaxTaps = 64;   // direct-sum transfer function
constexpr int64_t kMaxGridY = 65535; // column pass: one grid row per plane

// The two-component transfer function costs more than an FFT of the PSF, so
// the fixed filter serves only kernels whose G stays cached: trainable leaves
// outside inference mode, i.e. module parameters. Kernels computed per call
// (USRNet's data module) are leaves too under no_grad, but never trainable.
// Captures without a graph scope must not read an evictable eager entry.
bool fixed_parameter(const Tensor &t) {
    return t.is_leaf() && t.requires_grad() && !t.is_inference();
}

bool cacheable(const Tensor &weight, const Tensor &bias) {
    return fixed_parameter(weight) && fixed_parameter(bias) &&
           (graph_cache_active || c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
                                      c10::cuda::CaptureStatus::None);
}

// The cached G, or on a miss a new one if it can be cached; otherwise an
// undefined tensor and the caller keeps the folded path. A miss costs more
// than the folded call it replaces, so the eager cache never thrashes: it
// admits an entry only within its own budget after evicting entries idle
// for TRANSFER_IDLE_LOOKUPS lookups. A model whose fixed kernels exceed the
// budget keeps a stable cached subset; entries of kernels no longer used
// age out. Graph cache scopes own their entries.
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
                if (it->eps == eps && it->h == H && it->w == W && it->stream == stream &&
                    it->inference == inference &&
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
    // Raw device loads must see the logical values, including lazy neg/conj.
    auto source = weight.resolve_conj().resolve_neg().contiguous();
    auto lambda = (at::sigmoid(bias - 9.0) + eps).contiguous().view({-1});
    auto gt = at::empty({source.size(0), channels, W / 2 + 1, H},
                        source.options().dtype(at::kComplexFloat));
    launch_fixed_filter_transfer(source, lambda, gt, H, W);
    std::lock_guard<std::mutex> lock(cache_mutex);
    entries.push_front({weight, bias, gt, Snapshot(weight), Snapshot(bias), eps, H, W,
                        stream, inference, bytes, now});
    if (!graph_cache_active)
        transfer_bytes += bytes;
    return gt;
}

bool aligned16(const void *pointer) {
    return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
}
} // namespace

int64_t fixed_filter_kind(int64_t h, int64_t w) { return ff::kind(h, w); }

Tensor fixed_filter(const Tensor &x, const Tensor &weight, const Tensor &bias,
                    double eps) {
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const auto kind = ff::kind(H, W);
    if (kind == ff::NONE || weight.size(2) * weight.size(3) > kMaxTaps ||
        x.scalar_type() != at::kFloat || !x.is_contiguous() ||
        !aligned16(x.const_data_ptr()) || at::autocast::is_autocast_enabled(at::kCUDA) ||
        !cacheable(weight, bias))
        return Tensor();
    c10::cuda::CUDAGuard guard(x.device());
    const int64_t planes = B * C, pitch = ff::pitch(W);
    if (kind == ff::COLUMN &&
        (planes > kMaxGridY || !rows_ready(x.get_device(), planes * H, W, pitch)))
        return Tensor();
    auto gt = transfer_function(weight, bias, eps, H, W, C);
    if (!gt.defined())
        return Tensor();
    const bool batch_kernels = weight.size(0) == B && B > 1;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto out = at::empty_like(x, at::MemoryFormat::Contiguous);
    if (kind == ff::FUSED) {
        C10_CUDA_CHECK(ff::launch_fused(x.const_data_ptr<float>(), gt.const_data_ptr(),
                                        out.data_ptr<float>(), planes, C, H,
                                        batch_kernels, stream));
        return out;
    }
    auto z = at::empty({B, C, H, pitch}, x.options().dtype(at::kComplexFloat));
    rows_forward(x, z, W, pitch);
    C10_CUDA_CHECK(ff::launch_column(z.data_ptr(), gt.const_data_ptr(), planes, C, H,
                                     W, batch_kernels, stream));
    rows_inverse(z, out, W, pitch);
    return out;
}
} // namespace converse2d::inference
#endif
