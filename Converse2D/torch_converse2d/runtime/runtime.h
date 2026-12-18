#pragma once
#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <cstdint>
#include <functional>
#include <string>

#ifdef CONVERSE2D_WITH_CUDA
#include <cuda_runtime.h>
#endif

// CUDA half-spectrum inference pipeline selection, hardware Roofline / L2
// persistence helpers, and own cuFFT plans.
namespace converse2d::runtime {
// CONVERSE2D_INFERENCE_PATH (read at first use; `_set_inference_path`
// overrides it for diagnosis):
//   fixed  (default) s=1 with the prior equal to x and s in {2,3} alias-coupled
//          through cuFFTDx kernels / separable-tap fusion where eligible,
//          otherwise folded;
//   folded s=1 forms |FB|^2 in its correction kernel, inverts through an own,
//          probe-admitted C2R plan (no ATen input copy) and, on power-of-two
//          planes, folds the inverse FFT's 1/N into the correction (exact);
//          the bytes of the v4.0.0 path;
//   legacy the v4.0.0 pipeline (cached power spectrum, ATen inverse).
// Every path applies only to CUDA calls with GradMode disabled.
enum class Path : int { Legacy = 0, Folded = 1, Fixed = 2 };
Path path();
std::string set_path(const std::string &name); // returns the previous name
std::string path_name();

// CONVERSE2D_TRAINING_PATH (read at first use; `_set_training_path` overrides):
//   half    (default) half-spectrum training with Tier H1 + Tier H2 cuFFTDx
//           1-pass / column-fused / alias-column kernels;
//   half_h1 half-spectrum training using Tier H1 general CUDA kernels only;
//   full    legacy full-spectrum training path (exact v4.0.0 baseline).
enum class TrainingPath : int { Full = 0, HalfH1 = 1, Half = 2 };
TrainingPath training_path();
std::string set_training_path(const std::string &name); // returns previous name
std::string training_path_name();

// CONVERSE2D_AMP_MODE (off|io|branch|full, default off) or explicit
// `_set_mixed_io(bool?)` controls whether FP16/BF16 spatial activations are
// admitted into Converse2D and peripheral CUDA ops (weights/bias stay FP32).
bool mixed_io();
bool set_mixed_io(c10::optional<bool> enabled); // nullopt restores env-driven mode

#ifdef CONVERSE2D_WITH_CUDA
// Analytical hardware-parameter Roofline dispatch (no GPU-name hardcoding):
// L2_per_SM >= 512 KiB/SM separates high-L2/SM GDDR GPUs (e.g. RTX 5060 Ti,
// RTX 4090) where L2-resident chunking cuts DRAM traffic with full SM wave
// saturation, from HBM datacenter GPUs (e.g. A100, H100) where whole-tensor
// 3-pass avoids multi-chunk wave starvation.
constexpr int64_t kHighL2PerSmThreshold = 512ll << 10;

struct HardwareProfile {
    int cc = 0;
    int max_smem = 0;
    int max_smem_per_sm = 0;
    int reserved_smem_per_block = 0;
    int l2_bytes = 0;
    int sm_count = 1;
    int max_threads_per_sm = 0;
    int max_blocks_per_sm = 16;
    int max_threads_per_block = 1024;
    int regs_per_sm = 65536;
    int regs_per_block = 65536;
    int warp_size = 32;
    int core_clock_khz = 0;
    int mem_clock_khz = 0;
    int mem_bus_width = 0;
    int cores_per_sm = 128;
    int fp64_perf_ratio = 2;
    int win_max = 0;
    int persist_max = 0;
    int64_t l2_per_sm = 0;
    size_t total_global_mem = 0;
};

struct L2TilePlan {
    int64_t chunk = 1;
    bool use_persist = false;
    size_t window_bytes = 0;
};

HardwareProfile query_hardware(int dev);
int64_t l2_whole_budget(const HardwareProfile &hw);
int64_t l2_chunk_budget(const HardwareProfile &hw);

// Wave-aware L2-resident chunking: bypasses chunking if the whole working set
// fits in 0.80 * M_L2; otherwise searches chunk sizes <= 0.55 * M_L2 to minimize
// total SM waves across full + tail chunks without adding launches.
L2TilePlan plan_l2_tiling(int dev, int64_t planes, int64_t plane_bytes,
                          int64_t persist_plane_bytes = 0,
                          int64_t groups_per_plane = 0);

// Release persisting L2 set-aside so non-persisting kernels are never slowed.
void reset_l2_persistence();
void reset_l2_persistence_dev(int dev);

// Bounded LRU cuFFT plan cache management (live CUDA Graphs retain plans via
// graph_cache_active tokens so eviction/clear never invalidates active replays).
constexpr size_t kMaxRuntimePlans = 256;
void clear_plan_cache();
int64_t plan_cache_size();

struct L2PersistGuard {
    cudaStream_t stream = nullptr;
    bool active = false;
    L2PersistGuard(int dev, cudaStream_t s, void *ptr, const L2TilePlan &plan);
    ~L2PersistGuard();
    L2PersistGuard(const L2PersistGuard &) = delete;
    L2PersistGuard &operator=(const L2PersistGuard &) = delete;
};

// Own 2D R2C forward FFT (falls back to ATen rfft2 if plan unavailable).
at::Tensor own_rfft2(const at::Tensor &x);

// Unnormalized irfft2 of this call's own contiguous complex64 half spectrum
// (B, C, h, w/2+1), consumed in place. An own plan is used only if a random
// probe reproduced ATen's irfft2(norm="forward") bit for bit on this device
// and shape; otherwise (or during capture without a cached plan) ATen runs.
at::Tensor irfft2_unnormalized(at::Tensor z, int64_t h, int64_t w);

// Direct unprobed unnormalized 2D C2R inverse FFT (used by non-bitwise paths).
at::Tensor direct_irfft2_unscaled(at::Tensor z, int64_t w);

// Batched 1D row transforms of the fixed filter's three-pass path between
// dense real rows of length w and half-spectrum rows with a pitch (complex).
bool rows_ready(int device, int64_t rows, int64_t w, int64_t pitch);
void rows_forward(const at::Tensor &x, at::Tensor &z, int64_t w, int64_t pitch);
void rows_inverse(at::Tensor &z, at::Tensor &out, int64_t w, int64_t pitch);
void rows_forward_ptr(const float *x, void *z, int device, int64_t rows,
                      int64_t w, int64_t pitch, const at::Tensor &like);
void rows_inverse_ptr(void *z, float *out, int device, int64_t rows, int64_t w,
                      int64_t pitch, const at::Tensor &like);

// Chunked three-pass s=1 and s in {2,3} inference runners: pre-bind main/tail
// cuFFT plans and a single shared workspace outside the chunk loop, and pin
// the intermediate HR spectrum `z` in L2 via L2PersistGuard.
using FixedColumnPass = std::function<void(void *z, int64_t count, int64_t first,
                                           bool use_pdl, cudaStream_t stream)>;
using FixedAliasColumnPass = std::function<void(void *z, const void *fy,
                                                int64_t count, int64_t first,
                                                bool use_pdl, cudaStream_t stream)>;

bool run_fixed_s1_row_column(const at::Tensor &x, at::Tensor &out,
                             int64_t chunk, const L2TilePlan &l2plan,
                             const FixedColumnPass &col_cb);

bool run_fixed_alias_row_column(const at::Tensor &x, const at::Tensor &x0,
                                at::Tensor &out, int64_t chunk,
                                const L2TilePlan &l2plan,
                                const FixedAliasColumnPass &col_cb);

using FixedColumnHalfPass = std::function<void(void *z, const float *scale_row, float *scale_col,
    int64_t count, int64_t first, bool use_pdl, cudaStream_t stream)>;
using FixedAliasColumnHalfPass = std::function<void(void *z, const float *scale_row, float *scale_col,
    const void *fy, int64_t count, int64_t first, bool use_pdl, cudaStream_t stream)>;

bool run_fixed_s1_row_column_half(const at::Tensor &x, at::Tensor &out,
    int64_t chunk, const L2TilePlan &l2plan, const FixedColumnHalfPass &col_cb);
bool run_fixed_alias_row_column_half(const at::Tensor &x, const at::Tensor &x0, at::Tensor &out,
    int64_t chunk, const L2TilePlan &l2plan, const FixedAliasColumnHalfPass &col_cb);

// Tier H2 row-column chunked training runners (shared with half_training.cpp).
using TrainSpatialPass =
    std::function<void(const float *, float *, int64_t, cudaStream_t)>;
using TrainColumnForward =
    std::function<void(void *, int64_t, int64_t, bool, cudaStream_t)>;
using TrainColumnBackward =
    std::function<void(void *, void *, int64_t, int64_t, bool, cudaStream_t)>;
using TrainAliasForward =
    std::function<void(void *, const void *, int64_t, int64_t, cudaStream_t)>;
using TrainAliasBackward =
    std::function<void(void *, const void *, const void *, void *, int64_t,
                       int64_t, cudaStream_t)>;

bool run_s1_row_column_forward(const at::Tensor &x, at::Tensor &out,
                               int64_t pad, int64_t groups,
                               const TrainSpatialPass &pad_cb,
                               const TrainSpatialPass &crop_cb,
                               const TrainColumnForward &col_fwd_cb);

bool run_s1_row_column_backward(const at::Tensor &x, const at::Tensor &grad_out,
                                at::Tensor &grad_x, int64_t pad, int64_t groups,
                                bool need_kb, const TrainSpatialPass &pad_cb,
                                const TrainSpatialPass &zero_embed_cb,
                                const TrainSpatialPass &fold_cb,
                                const TrainColumnBackward &col_bwd_cb);

bool run_alias_row_column_forward(const at::Tensor &x, const at::Tensor &prior,
                                  at::Tensor &out, int64_t groups,
                                  const TrainAliasForward &column);

bool run_alias_row_column_backward(const at::Tensor &x, const at::Tensor &prior,
                                   const at::Tensor &grad_out,
                                   at::Tensor &grad_x, at::Tensor &grad_prior,
                                   int64_t groups, bool need_kb,
                                   const TrainAliasBackward &column);
#endif
} // namespace converse2d::runtime
