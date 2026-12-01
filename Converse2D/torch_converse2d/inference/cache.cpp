#include "cache.h"
#include "cache_state.h"
#include "fixed_filter.h"
#include "inference_pipeline.h"
#ifdef CONVERSE2D_WITH_CUDA
#include "../training/half_spectrum/half_training.h"
#endif
namespace converse2d::inference_state {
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

} // namespace converse2d::inference_state
using at::Tensor;
using namespace converse2d::inference_state;
void clear_fb_cache() {
    {
        std::lock_guard<std::mutex> lock(cache_mutex);
        cache.clear();
        transfers.clear();
        cache_bytes = 0;
        transfer_bytes = 0;
    }
#ifdef CONVERSE2D_WITH_CUDA
    converse2d::inference::reset_l2_persistence();
    converse2d::half_training::clear_half_training_cache();
#endif
}

bool supports_cuda_graphs() { return true; }

void begin_graph_cache() {
    TORCH_CHECK(!graph_cache_active, "graph cache scopes cannot be nested");
    graph_cache.clear();
    graph_transfers.clear();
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
    }
    graph_cache.clear();
    graph_transfers.clear();
    graph_cache_active = false;
    return owned;
}
