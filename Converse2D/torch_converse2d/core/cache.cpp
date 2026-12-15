#include "cache.h"
#include <ATen/core/grad_mode.h>
#include <optional>
#ifdef CONVERSE2D_WITH_CUDA
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#endif

namespace converse2d::cache {
std::list<CacheEntry> cache;
std::list<TransferEntry> transfers;
std::mutex cache_mutex;
size_t cache_bytes = 0, transfer_bytes = 0;
uint64_t transfer_clock = 0;
// A graph runner can own a separate warmup cache. End returns all tensors to
// the caller, which retains them until pending replays finish. This scope never
// shares entries with the evictable eager cache or with another runner/thread.
thread_local bool graph_cache_active = false;
thread_local std::list<CacheEntry> graph_cache;
thread_local std::list<TransferEntry> graph_transfers;
thread_local std::vector<at::Tensor> graph_resources;
thread_local uint64_t graph_scope_counter = 0;

uint64_t current_graph_cache_scope() {
    return graph_cache_active ? graph_scope_counter : 0;
}

void retain_graph_resource(at::Tensor token) {
    if (graph_cache_active && token.defined())
        graph_resources.push_back(std::move(token));
}

} // namespace converse2d::cache
using at::Tensor;
using namespace converse2d::cache;

namespace {
struct MinLambdaEntry {
    Tensor bias;
    Snapshot state;
    double eps;
    float value;
};

std::list<MinLambdaEntry> min_lambdas;
thread_local std::list<MinLambdaEntry> graph_min_lambdas;

auto find_min_lambda(std::list<MinLambdaEntry> &entries, const Tensor &bias, double eps) {
    for (auto it = entries.begin(); it != entries.end();) {
        if (it->bias.is_same(bias)) {
            if (!it->state.matches(bias)) {
                it = entries.erase(it);
                continue;
            }
            if (it->eps == eps) {
                entries.splice(entries.begin(), entries, it);
                return it;
            }
        }
        ++it;
    }
    return entries.end();
}
} // namespace

float prewarm_min_lambda(const Tensor &bias, double eps) {
    TORCH_CHECK(bias.scalar_type() == at::kFloat, "Converse2D requires FP32 bias");
    const bool cacheable = fixed_parameter(bias);
    auto &entries = graph_cache_active ? graph_min_lambdas : min_lambdas;
    if (cacheable) {
        std::lock_guard<std::mutex> lock(cache_mutex);
        if (const auto it = find_min_lambda(entries, bias, eps); it != entries.end())
            return it->value;
    }
#ifdef CONVERSE2D_WITH_CUDA
    c10::cuda::OptionalCUDAGuard guard;
    if (bias.is_cuda()) {
        guard.set_device(bias.device());
        if (c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None)
            return 0.f;
    }
#endif
    at::NoGradGuard no_grad;
    const auto state = cacheable ? std::optional<Snapshot>(bias) : std::nullopt;
    const float value = (at::sigmoid(bias - 9.0) + eps).min().item<float>();
    if (!state)
        return value;
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (!state->matches(bias))
        return 0.f;
    if (const auto it = find_min_lambda(entries, bias, eps); it != entries.end())
        return it->value;
    if (!graph_cache_active && entries.size() >= CACHE_ENTRIES_LIMIT)
        entries.pop_back();
    entries.push_front({bias, *state, eps, value});
    return value;
}

void clear_fb_cache() {
    std::lock_guard<std::mutex> lock(cache_mutex);
    cache.clear();
    transfers.clear();
    min_lambdas.clear();
    cache_bytes = 0;
    transfer_bytes = 0;
}

bool supports_cuda_graphs() { return true; }

void begin_graph_cache() {
    TORCH_CHECK(!graph_cache_active, "graph cache scopes cannot be nested");
    graph_cache.clear();
    graph_transfers.clear();
    graph_min_lambdas.clear();
    graph_resources.clear();
    ++graph_scope_counter;
    graph_cache_active = true;
}

std::vector<Tensor> end_graph_cache() {
    TORCH_CHECK(graph_cache_active, "no graph cache scope is active");
    std::vector<Tensor> owned;
    for (const auto &entry : graph_cache) {
        owned.push_back(entry.source);
        owned.push_back(entry.fb);
        if (entry.invw.defined()) // s=1 CUDA inference forms |FB|^2 itself
            owned.push_back(entry.invw);
    }
    for (const auto &entry : graph_transfers) {
        owned.push_back(entry.weight);
        owned.push_back(entry.bias);
        if (entry.transfer.defined())
            owned.push_back(entry.transfer);
        if (entry.tab.defined())
            owned.push_back(entry.tab);
        if (entry.twid.defined())
            owned.push_back(entry.twid);
        if (entry.lambda.defined())
            owned.push_back(entry.lambda);
        if (entry.uz.defined())
            owned.push_back(entry.uz);
        if (entry.tab_lo.defined())
            owned.push_back(entry.tab_lo);
        if (entry.twid_lo.defined())
            owned.push_back(entry.twid_lo);
    }
    for (auto &token : graph_resources)
        owned.push_back(std::move(token));
    graph_cache.clear();
    graph_transfers.clear();
    graph_min_lambdas.clear();
    graph_resources.clear();
    graph_cache_active = false;
    return owned;
}
