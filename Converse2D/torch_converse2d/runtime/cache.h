#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <list>
#include <mutex>
#include <vector>

void clear_fb_cache();
bool supports_cuda_graphs();
void begin_graph_cache();
std::vector<at::Tensor> end_graph_cache();
float prewarm_min_lambda(const at::Tensor &bias, double eps);

namespace converse2d::cache {
using at::Tensor;

// Value snapshot of a cached source tensor: identity alone cannot detect
// in-place updates, .data replacement or lazy neg/conj flips.
struct Snapshot {
    const void *data;
    uint32_t version;
    std::vector<int64_t> sizes, strides;
    int64_t storage_offset;
    bool negative, conjugate;
    explicit Snapshot(const Tensor &t)
        : data(t.const_data_ptr()), version(t._version()),
          sizes(t.sizes().vec()), strides(t.strides().vec()),
          storage_offset(t.storage_offset()), negative(t.is_neg()),
          conjugate(t.is_conj()) {}
    bool matches(const Tensor &t) const {
        return data == t.const_data_ptr() && version == t._version() &&
               t.sizes() == at::IntArrayRef(sizes) &&
               t.strides() == at::IntArrayRef(strides) &&
               storage_offset == t.storage_offset() &&
               negative == t.is_neg() && conjugate == t.is_conj();
    }
};

struct CacheEntry {
    // Holding the source prevents TensorImpl address reuse by a new weight.
    Tensor source, fb, invw;
    Snapshot source_state;
    int64_t h, w, scale, stream;
    bool real_fft, inference;
    size_t bytes;
    int8_t otf_mode = 0; // 0 = FP32 rfft2, 1 = df64 separable (FP64 rfft2 if >64 taps), 2 = FP64 rfft2
};

// Trainable leaves retain a version counter even during inference mode.
inline bool fixed_parameter(const Tensor &t) {
    return t.is_leaf() && t.requires_grad() && !t.is_inference();
}

// Fixed-filter cached representations (fixed_filter.cpp), keyed on weight and
// bias; they share the mutex and graph scope of the spectra but have their
// own budget and admission (fixed_filter.cpp). Either `transfer` (G^T for
// general small kernels) or separable tap tables (`tab`, `twid`, `lambda` for
// odd kh in {3, 5, 7}) is populated.
inline constexpr int8_t kTapSafetyUnverified = 0;
inline constexpr int8_t kTapSafetySafe = 1;
inline constexpr int8_t kTapSafetyUnsafe = -1;

struct TransferEntry {
    // Holding the sources prevents TensorImpl address reuse.
    Tensor weight, bias, transfer, tab, twid, lambda, uz, fb_exact;
    Snapshot weight_state, bias_state;
    double eps;
    int64_t h, w, stream, alias_scale;
    int device;
    bool inference, is_taps, has_uz;
    int8_t fp32_safety; // kTapSafety{Unverified,Safe,Unsafe}; rejected sentinel may omit tab
    int8_t fb_mode;     // 0 = none, 1 = df64, 2 = fp64
    size_t table_bytes;    // Tier-1 lightweight metadata + separable tables
    size_t payload_bytes;  // Tier-2 heavy dense payload (fb_exact or transfer)
    uint64_t last_used;         // transfer_clock of the latest Tier-1 lookup
    uint64_t payload_last_used; // transfer_clock of the latest Tier-2 payload hit
};

extern std::list<CacheEntry> cache;
extern std::list<TransferEntry> transfers;
extern std::mutex cache_mutex;
extern size_t cache_bytes, transfer_bytes;
extern uint64_t transfer_clock; // eager fixed-filter lookups
extern thread_local bool graph_cache_active;
extern thread_local std::list<CacheEntry> graph_cache;
extern thread_local std::list<TransferEntry> graph_transfers;
uint64_t current_graph_cache_scope();
void retain_graph_resource(at::Tensor token);
constexpr size_t CACHE_BYTES_LIMIT = 256 * 1024 * 1024;
constexpr size_t CACHE_ENTRIES_LIMIT = 64;
constexpr size_t TRANSFER_BYTES_LIMIT = 256 * 1024 * 1024;
constexpr size_t TRANSFER_ENTRIES_LIMIT = 64;
// Upper ceiling for hardware-proportional Tier-2 dense OTF/transfer payloads
// (1/16 of device total global memory, floored at TRANSFER_BYTES_LIMIT).
constexpr size_t TRANSFER_PAYLOAD_MAX_BYTES = size_t{2} * 1024 * 1024 * 1024;
// An eager Tier-1 entry used within this many lookups is never evicted.
constexpr uint64_t TRANSFER_IDLE_LOOKUPS = 256;
// Anti-thrash window for Tier-2 heavy payloads: protects active multi-block
// working sets while allowing smooth turnover across resolution switches.
constexpr uint64_t TRANSFER_PAYLOAD_IDLE_LOOKUPS = 64;
} // namespace converse2d::cache
