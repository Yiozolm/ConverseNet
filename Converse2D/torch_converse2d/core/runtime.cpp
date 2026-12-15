#include "runtime.h"
#include "cache.h"
#include "cufftdx_row_tma.h"
#include "fp32_math.cuh"
#include "mixed_io.h"

#include <atomic>
#include <cctype>
#include <cstdlib>
#ifdef CONVERSE2D_WITH_CUDA
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/record_function.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cufftXt.h>

#include <algorithm>
#include <array>
#include <exception>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <utility>
#include <vector>
#endif

namespace converse2d::runtime {
namespace {
constexpr const char *kPathNames[] = {"legacy", "folded", "fixed"};
std::atomic<int> selected{-1};
constexpr const char *kTrainingPathNames[] = {"full", "half_h1", "half"};
std::atomic<int> selected_training{-1};
std::atomic<int> mixed_io_override{-1};

bool env_mixed_io() {
    const char *amp = std::getenv("CONVERSE2D_AMP_MODE");
    if (!amp || !*amp)
        return false;
    std::string v(amp);
    for (char &ch : v)
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return v == "io" || v == "branch" || v == "full";
}

int parse(const std::string &name) {
    for (int p = 0; p < 3; ++p)
        if (name == kPathNames[p])
            return p;
    TORCH_CHECK(false, "inference path must be fixed, folded or legacy, got '", name, "'");
    return -1;
}

int parse_training(const std::string &name) {
    for (int p = 0; p < 3; ++p)
        if (name == kTrainingPathNames[p])
            return p;
    TORCH_CHECK(false, "training path must be half, half_h1 or full, got '", name, "'");
    return -1;
}
} // namespace

Path path() {
    int value = selected.load(std::memory_order_relaxed);
    if (value < 0) {
        const char *flag = std::getenv("CONVERSE2D_INFERENCE_PATH");
        int parsed = parse(flag && *flag ? flag : "fixed");
        selected.compare_exchange_strong(value, parsed);
        value = selected.load();
    }
    return static_cast<Path>(value);
}

std::string set_path(const std::string &name) {
    const int previous = static_cast<int>(path());
    selected.store(parse(name));
#ifdef CONVERSE2D_WITH_CUDA
    reset_l2_persistence();
#endif
    return kPathNames[previous];
}

std::string path_name() {
    return kPathNames[static_cast<int>(path())];
}

TrainingPath training_path() {
    int value = selected_training.load(std::memory_order_relaxed);
    if (value < 0) {
        const char *flag = std::getenv("CONVERSE2D_TRAINING_PATH");
        int parsed = parse_training(flag && *flag ? flag : "half");
        selected_training.compare_exchange_strong(value, parsed);
        value = selected_training.load();
    }
    return static_cast<TrainingPath>(value);
}

std::string set_training_path(const std::string &name) {
    const int previous = static_cast<int>(training_path());
    selected_training.store(parse_training(name));
#ifdef CONVERSE2D_WITH_CUDA
    reset_l2_persistence();
#endif
    return kTrainingPathNames[previous];
}

std::string training_path_name() {
    return kTrainingPathNames[static_cast<int>(training_path())];
}

bool mixed_io() {
    const int ov = mixed_io_override.load(std::memory_order_relaxed);
    return ov >= 0 ? (ov != 0) : env_mixed_io();
}

bool set_mixed_io(c10::optional<bool> enabled) {
    const bool previous = mixed_io();
    if (enabled.has_value()) {
        mixed_io_override.store(*enabled ? 1 : 0, std::memory_order_relaxed);
    } else {
        mixed_io_override.store(-1, std::memory_order_relaxed);
    }
    return previous;
}

#ifdef CONVERSE2D_WITH_CUDA
namespace {
constexpr int kMaxL2Devices = 64;
std::mutex g_hw_mutex;
std::mutex g_l2_mutex;
HardwareProfile g_hw_cache[kMaxL2Devices];
std::atomic<bool> g_hw_ready[kMaxL2Devices];
std::atomic<size_t> g_l2_set_aside[kMaxL2Devices];

enum Kind : int64_t {
    InverseHalf = 1,
    RowsForward = 2,
    RowsInverse = 3,
    R2C = 4,
    C2RPlain = 5,
};

struct Plan {
    bool ok = false;
    int device = -1;
    cufftHandle handle = 0;
    size_t workspace = 0;

    ~Plan() {
        if (!handle)
            return;
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
            return; // CUDA runtime already unloading at process shutdown
        c10::cuda::OptionalCUDAGuard guard;
        if (device >= 0 && device < count)
            guard.set_device(at::Device(at::kCUDA, device));
        if (c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
            c10::cuda::CaptureStatus::None) {
            cudaDeviceSynchronize();
            cudaGetLastError();
        }
        cufftDestroy(handle);
        cudaGetLastError();
    }
};

using PlanKey = std::vector<int64_t>;
using PlanPtr = std::shared_ptr<Plan>;

struct PlanCache {
    using Entry = std::pair<PlanKey, PlanPtr>;
    std::list<Entry> lru;
    std::map<PlanKey, std::list<Entry>::iterator> index;
    // Plans captured inside unmanaged raw torch.cuda.CUDAGraph() scopes
    // (outside begin_graph_cache/end_graph_cache) have unknown caller lifetime
    // and must never have cufftDestroy called while those graphs might replay.
    std::unordered_set<const Plan *> raw_pinned_ptrs;
    std::vector<PlanPtr> raw_pinned;
};

// Heap-allocated so process exit never calls CUDA APIs during static teardown.
PlanCache &plan_cache() {
    static auto *cache = new PlanCache();
    return *cache;
}

std::mutex mutex;

void retain_plan_for_graph(const PlanPtr &plan) {
    if (!plan || !plan->ok || !plan->handle)
        return;
    const uint64_t scope = converse2d::cache::current_graph_cache_scope();
    if (!scope) {
        if (c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
            c10::cuda::CaptureStatus::None) {
            auto &pc = plan_cache();
            if (pc.raw_pinned_ptrs.insert(plan.get()).second)
                pc.raw_pinned.push_back(plan);
        }
        return;
    }
    thread_local uint64_t tls_scope = 0;
    thread_local std::unordered_set<const Plan *> tls_retained;
    if (tls_scope != scope) {
        tls_retained.clear();
        tls_scope = scope;
    }
    if (!tls_retained.insert(plan.get()).second)
        return;
    auto *holder = new PlanPtr(plan);
    auto token = at::from_blob(
        holder, {0},
        [holder](void *) { delete holder; },
        at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    converse2d::cache::retain_graph_resource(std::move(token));
}

void bind_plan(Plan &plan, cudaStream_t stream, void *ws_ptr) {
    TORCH_CHECK(cufftSetStream(plan.handle, stream) == CUFFT_SUCCESS &&
                    (!plan.workspace ||
                     cufftSetWorkArea(plan.handle, ws_ptr) == CUFFT_SUCCESS),
                "Converse2D inference cuFFT plan bind failed");
}

void execute_bound(Plan &plan, const void *in, void *out, int direction) {
    TORCH_CHECK(cufftXtExec(plan.handle, const_cast<void *>(in), out,
                            direction) == CUFFT_SUCCESS,
                "Converse2D inference cuFFT transform failed");
}

void execute(Plan &plan, const void *in, void *out, int direction,
             const at::Tensor &like) {
    auto workspace = plan.workspace
                         ? at::empty({static_cast<int64_t>(plan.workspace)},
                                     like.options().dtype(at::kByte))
                         : at::Tensor();
    bind_plan(plan, at::cuda::getCurrentCUDAStream(),
              plan.workspace ? workspace.data_ptr() : nullptr);
    execute_bound(plan, in, out, direction);
}

// An own plan may pick a different FFT algorithm from ATen's. Admit it only
// if one random probe reproduces ATen's irfft2(norm="forward") bit for bit;
// differing algorithms disagree on random data.
bool reproduces_irfft2(Plan &plan, int device, int64_t batch, int64_t h,
                       int64_t w) {
    try {
        c10::AutoGradMode no_grad(false);
        auto generator = at::make_generator<at::CPUGeneratorImpl>(
            0x5eed + static_cast<uint64_t>(h * 131 + w));
        auto probe = at::randn({batch, 1, h, w / 2 + 1}, generator,
                               at::TensorOptions().dtype(at::kComplexFloat))
                         .to(at::Device(at::kCUDA, device));
        auto expected = at::fft_irfft2(probe, at::IntArrayRef({h, w}),
                                       at::IntArrayRef({-2, -1}), "forward");
        auto actual = at::empty({batch, 1, h, w}, expected.options());
        // C2R overwrites its input; probe is not needed after ATen's reference call.
        execute(plan, probe.data_ptr(), actual.data_ptr(), CUFFT_INVERSE, probe);
        return at::equal(actual.view(at::kInt), expected.view(at::kInt));
    } catch (const std::exception &) {
        cudaGetLastError();
        return false;
    }
}

// Must hold `mutex`. Returns the cached plan, creating it on first use.
// Keyed by current CUDA stream so concurrent streams / CUDA Graphs never
// contend on the same cufftHandle via cufftSetStream/cufftSetWorkArea.
PlanPtr plan_for(Kind kind, int device, int64_t batch, int64_t h, int64_t w,
                 int64_t pitch) {
    const int64_t stream_id = c10::cuda::getCurrentCUDAStream(device).id();
    const PlanKey key{kind, device, stream_id, batch, h, w, pitch};
    auto &pc = plan_cache();
    auto found = pc.index.find(key);
    if (found != pc.index.end()) {
        pc.lru.splice(pc.lru.begin(), pc.lru, found->second);
        const PlanPtr &hit = found->second->second;
        retain_plan_for_graph(hit);
        return hit;
    }
    // No allocation is legal during stream capture; leave it to the caller's
    // fallback without caching, so the plan can still be created later.
    static const PlanPtr unavailable = std::make_shared<Plan>();
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
        c10::cuda::CaptureStatus::None)
        return unavailable;
    auto plan = std::make_shared<Plan>();
    plan->device = device;
    bool ok = cufftCreate(&plan->handle) == CUFFT_SUCCESS &&
              cufftSetAutoAllocation(plan->handle, 0) == CUFFT_SUCCESS;
    if (ok && (kind == InverseHalf || kind == C2RPlain)) {
        // ATen's simple-layout plan: null embeds, unit stride, dense batch.
        long long n[2] = {h, w};
        ok = cufftXtMakePlanMany(plan->handle, 2, n, nullptr, 1, h * (w / 2 + 1),
                                 CUDA_C_32F, nullptr, 1, h * w, CUDA_R_32F, batch,
                                 &plan->workspace, CUDA_C_32F) == CUFFT_SUCCESS;
        if (ok && kind == InverseHalf)
            ok = reproduces_irfft2(*plan, device, batch, h, w);
    } else if (ok && kind == R2C) {
        long long n[2] = {h, w};
        ok = cufftXtMakePlanMany(plan->handle, 2, n, nullptr, 1, h * w,
                                 CUDA_R_32F, nullptr, 1, h * (w / 2 + 1),
                                 CUDA_C_32F, batch, &plan->workspace,
                                 CUDA_C_32F) == CUFFT_SUCCESS;
    } else if (ok) {
        long long n[1] = {w}, real[1] = {w}, complex[1] = {pitch};
        ok = kind == RowsForward
                 ? cufftXtMakePlanMany(plan->handle, 1, n, real, 1, w, CUDA_R_32F,
                                       complex, 1, pitch, CUDA_C_32F, batch,
                                       &plan->workspace, CUDA_C_32F) == CUFFT_SUCCESS
                 : cufftXtMakePlanMany(plan->handle, 1, n, complex, 1, pitch,
                                       CUDA_C_32F, real, 1, w, CUDA_R_32F, batch,
                                       &plan->workspace, CUDA_C_32F) == CUFFT_SUCCESS;
    }
    if (!ok) {
        cudaGetLastError();
        if (plan->handle) {
            cufftDestroy(plan->handle);
            plan->handle = 0;
        }
        plan->workspace = 0;
    }
    plan->ok = ok;
    pc.lru.emplace_front(key, plan);
    pc.index.emplace(key, pc.lru.begin());
    while (pc.lru.size() > kMaxRuntimePlans) {
        pc.index.erase(pc.lru.back().first);
        pc.lru.pop_back();
    }
    retain_plan_for_graph(plan);
    return plan;
}
} // namespace

HardwareProfile query_hardware(int dev) {
    const bool cacheable = dev >= 0 && dev < kMaxL2Devices;
    if (cacheable && g_hw_ready[dev].load(std::memory_order_acquire))
        return g_hw_cache[dev];
    std::lock_guard<std::mutex> lock(g_hw_mutex);
    if (cacheable && g_hw_ready[dev].load(std::memory_order_relaxed))
        return g_hw_cache[dev];
    HardwareProfile hw;
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    hw.cc = major * 10 + minor;
    cudaDeviceGetAttribute(&hw.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&hw.max_smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
    if (cudaDeviceGetAttribute(&hw.reserved_smem_per_block,
                               cudaDevAttrReservedSharedMemoryPerBlock, dev) != cudaSuccess) {
        cudaGetLastError();
        hw.reserved_smem_per_block = 0;
    }
    cudaDeviceGetAttribute(&hw.l2_bytes, cudaDevAttrL2CacheSize, dev);
    cudaDeviceGetAttribute(&hw.sm_count, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&hw.max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
    cudaDeviceGetAttribute(&hw.max_blocks_per_sm, cudaDevAttrMaxBlocksPerMultiprocessor, dev);
    cudaDeviceGetAttribute(&hw.max_threads_per_block, cudaDevAttrMaxThreadsPerBlock, dev);
    cudaDeviceGetAttribute(&hw.regs_per_sm, cudaDevAttrMaxRegistersPerMultiprocessor, dev);
    cudaDeviceGetAttribute(&hw.regs_per_block, cudaDevAttrMaxRegistersPerBlock, dev);
    cudaDeviceGetAttribute(&hw.warp_size, cudaDevAttrWarpSize, dev);
    cudaDeviceGetAttribute(&hw.core_clock_khz, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&hw.mem_clock_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&hw.mem_bus_width, cudaDevAttrGlobalMemoryBusWidth, dev);
    hw.cores_per_sm = (major == 7 || (major == 8 && minor == 0)) ? 64 : 128;
    if (cudaDeviceGetAttribute(&hw.fp64_perf_ratio,
                               cudaDevAttrSingleToDoublePrecisionPerfRatio,
                               dev) != cudaSuccess ||
        hw.fp64_perf_ratio <= 0) {
        cudaGetLastError();
        hw.fp64_perf_ratio = (major == 7 && minor == 5)
            ? 32
            : (((major == 8 && minor == 0) || major == 9) ? 2 : 64);
    }
    cudaDeviceGetAttribute(&hw.win_max, cudaDevAttrMaxAccessPolicyWindowSize, dev);
    cudaDeviceGetAttribute(&hw.persist_max, cudaDevAttrMaxPersistingL2CacheSize, dev);
    hw.l2_per_sm = hw.sm_count > 0 ? static_cast<int64_t>(hw.l2_bytes) / hw.sm_count : 0;
    if (cacheable) {
        g_hw_cache[dev] = hw;
        g_hw_ready[dev].store(true, std::memory_order_release);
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
    // Release any persisting L2 set-aside: on A100, leaving a persisting
    // set-aside active slows subsequent non-persisting kernels even after
    // clearing the stream accessPolicyWindow.
    cudaCtxResetPersistingL2Cache();
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
    cudaGetLastError();
    g_l2_set_aside[dev].store(0, std::memory_order_release);
}

void reset_l2_persistence() {
    for (int dev = 0; dev < kMaxL2Devices; ++dev) {
        if (g_l2_set_aside[dev].load(std::memory_order_acquire) != 0)
            reset_l2_persistence_dev(dev);
    }
}

void clear_plan_cache() {
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
        c10::cuda::CaptureStatus::None)
        return;
    std::vector<PlanPtr> doomed;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto &pc = plan_cache();
        doomed.reserve(pc.lru.size());
        for (auto &entry : pc.lru)
            doomed.push_back(std::move(entry.second));
        pc.index.clear();
        pc.lru.clear();
    }
    // Destroy evicted plans outside the mutex; any live CUDA Graph retains its
    // own PlanPtr until graph reset.
    doomed.clear();
}

int64_t plan_cache_size() {
    std::lock_guard<std::mutex> lock(mutex);
    return static_cast<int64_t>(plan_cache().lru.size());
}

int64_t l2_whole_budget(const HardwareProfile &hw) {
    return static_cast<int64_t>(0.80 * hw.l2_bytes);
}

int64_t l2_chunk_budget(const HardwareProfile &hw) {
    int64_t budget = static_cast<int64_t>(0.55 * hw.l2_bytes);
    if (hw.persist_max > 0)
        budget = std::min<int64_t>(budget, hw.persist_max);
    if (hw.win_max > 0)
        budget = std::min<int64_t>(budget, hw.win_max);
    return budget;
}

L2TilePlan plan_l2_tiling(int dev, int64_t planes, int64_t plane_bytes,
                          int64_t persist_plane_bytes, int64_t groups_per_plane) {
    L2TilePlan p{planes, false, 0};
    if (persist_plane_bytes <= 0)
        persist_plane_bytes = plane_bytes;
    const HardwareProfile hw = query_hardware(dev);
    // The whole intermediate fits in normal L2 without extra chunk launches or
    // a persistence window.
    if (hw.l2_bytes <= 0 || plane_bytes <= 0 || planes <= l2_whole_budget(hw) / plane_bytes)
        return p;
    const int64_t max_chunk =
        std::min(converse2d::kMaxGridY, l2_chunk_budget(hw) / plane_bytes);
    if (max_chunk < 1)
        return p;
    const int64_t nchunks = (planes + max_chunk - 1) / max_chunk;
    const int64_t balanced = (planes + nchunks - 1) / nchunks;
    p.chunk = balanced;
    if (max_chunk >= 2 && groups_per_plane > 0 && hw.sm_count > 0) {
        const auto waves = [&](int64_t count) {
            return (count * groups_per_plane + hw.sm_count - 1) / hw.sm_count;
        };
        // Compare wave counts only among chunks that keep the minimum
        // launch count. A small wave saving cannot justify an extra tail.
        const auto score = [&](int64_t chunk) {
            const int64_t full = planes / chunk, tail = planes % chunk;
            return full * waves(chunk) + waves(tail);
        };
        auto best = score(balanced);
        for (int64_t chunk = balanced + 1; chunk <= max_chunk; ++chunk) {
            const auto candidate = score(chunk);
            if (candidate < best) {
                p.chunk = chunk;
                best = candidate;
            }
        }
    }
    const size_t z_bytes =
        static_cast<size_t>(p.chunk) * static_cast<size_t>(persist_plane_bytes);
    if (hw.persist_max > 0 && hw.win_max > 0 && z_bytes > 0) {
        p.use_persist = true;
        p.window_bytes = std::min(z_bytes, static_cast<size_t>(hw.win_max));
    }
    return p;
}

L2PersistGuard::L2PersistGuard(int dev, cudaStream_t s, void *ptr,
                               const L2TilePlan &plan)
    : stream(s) {
    if (!plan.use_persist || !ptr || plan.window_bytes == 0)
        return;
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
        c10::cuda::CaptureStatus::None)
        return;
    if (dev >= 0 && dev < kMaxL2Devices) {
        const HardwareProfile hw = query_hardware(dev);
        std::lock_guard<std::mutex> lock(g_l2_mutex);
        size_t cur = g_l2_set_aside[dev].load(std::memory_order_relaxed);
        const size_t cap =
            static_cast<size_t>(0.56 * static_cast<double>(hw.l2_bytes));
        if (cur > cap) {
            cudaCtxResetPersistingL2Cache();
            cudaGetLastError();
            g_l2_set_aside[dev].store(0, std::memory_order_release);
            cur = 0;
        }
        if (cur < plan.window_bytes && hw.persist_max > 0) {
            const size_t want = std::min<size_t>(
                static_cast<size_t>(hw.persist_max),
                std::max(cur, plan.window_bytes));
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want) == cudaSuccess)
                g_l2_set_aside[dev].store(want, std::memory_order_release);
            else
                cudaGetLastError();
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

L2PersistGuard::~L2PersistGuard() {
    if (!active)
        return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    cudaGetLastError();
}

at::Tensor own_rfft2(const at::Tensor &x) {
    c10::cuda::CUDAGuard guard(x.device());
    auto source = x.resolve_neg().contiguous();
    const int64_t h = source.size(2), w = source.size(3);
    auto out = at::empty({source.size(0), source.size(1), h, w / 2 + 1},
                         source.options().dtype(at::kComplexFloat));
    std::lock_guard<std::mutex> lock(mutex);
    auto plan = plan_for(R2C, source.get_device(),
                         source.size(0) * source.size(1), h, w, 0);
    if (!plan->ok)
        return at::fft_rfft2(x).contiguous();
    execute(*plan, source.data_ptr(), out.data_ptr(), CUFFT_FORWARD, source);
    return out;
}

at::Tensor irfft2_unnormalized(at::Tensor z, int64_t h, int64_t w) {
    if (z.is_contiguous() && z.scalar_type() == at::kComplexFloat && z.dim() == 4 &&
        z.size(2) == h && z.size(3) == w / 2 + 1) {
        c10::cuda::CUDAGuard guard(z.device());
        std::lock_guard<std::mutex> lock(mutex);
        auto plan = plan_for(InverseHalf, z.get_device(), z.size(0) * z.size(1), h, w, 0);
        if (plan->ok) {
            RECORD_FUNCTION("converse2d::irfft2_unnormalized", std::vector<c10::IValue>());
            auto out = at::empty({z.size(0), z.size(1), h, w}, z.options().dtype(at::kFloat));
            execute(*plan, z.data_ptr(), out.data_ptr(), CUFFT_INVERSE, z);
            return out;
        }
    }
    return at::fft_irfft2(z, at::IntArrayRef({h, w}), at::IntArrayRef({-2, -1}),
                          "forward");
}

at::Tensor direct_irfft2_unscaled(at::Tensor z, int64_t w) {
    c10::cuda::CUDAGuard guard(z.device());
    auto zc = z.is_contiguous() ? z : z.contiguous();
    const int64_t h = zc.size(2);
    if (zc.scalar_type() == at::kComplexFloat && zc.dim() == 4 &&
        zc.size(3) == w / 2 + 1) {
        std::lock_guard<std::mutex> lock(mutex);
        auto plan = plan_for(C2RPlain, zc.get_device(),
                             zc.size(0) * zc.size(1), h, w, 0);
        if (plan->ok) {
            auto out = at::empty({zc.size(0), zc.size(1), h, w},
                                 zc.options().dtype(at::kFloat));
            execute(*plan, zc.data_ptr(), out.data_ptr(), CUFFT_INVERSE, zc);
            return out;
        }
    }
    return at::fft_irfft2(zc, at::IntArrayRef({h, w}), at::IntArrayRef({-2, -1}),
                          "forward");
}

bool rows_ready(int device, int64_t rows, int64_t w, int64_t pitch) {
    std::lock_guard<std::mutex> lock(mutex);
    return plan_for(RowsForward, device, rows, 1, w, pitch)->ok &&
           plan_for(RowsInverse, device, rows, 1, w, pitch)->ok;
}

void rows_forward(const at::Tensor &x, at::Tensor &z, int64_t w, int64_t pitch) {
    std::lock_guard<std::mutex> lock(mutex);
    auto plan = plan_for(RowsForward, x.get_device(), x.numel() / w, 1, w, pitch);
    TORCH_CHECK(plan->ok, "fixed filter row plan unavailable");
    execute(*plan, x.const_data_ptr(), z.data_ptr(), CUFFT_FORWARD, x);
}

void rows_inverse(at::Tensor &z, at::Tensor &out, int64_t w, int64_t pitch) {
    std::lock_guard<std::mutex> lock(mutex);
    auto plan = plan_for(RowsInverse, out.get_device(), out.numel() / w, 1, w, pitch);
    TORCH_CHECK(plan->ok, "fixed filter row plan unavailable");
    // C2R overwrites z, the caller's own temporary.
    execute(*plan, z.data_ptr(), out.data_ptr(), CUFFT_INVERSE, z);
}

void rows_forward_ptr(const float *x, void *z, int device, int64_t rows,
                      int64_t w, int64_t pitch, const at::Tensor &like) {
    std::lock_guard<std::mutex> lock(mutex);
    auto plan = plan_for(RowsForward, device, rows, 1, w, pitch);
    TORCH_CHECK(plan->ok, "fixed filter row plan unavailable");
    execute(*plan, x, z, CUFFT_FORWARD, like);
}

void rows_inverse_ptr(void *z, float *out, int device, int64_t rows, int64_t w,
                      int64_t pitch, const at::Tensor &like) {
    std::lock_guard<std::mutex> lock(mutex);
    auto plan = plan_for(RowsInverse, device, rows, 1, w, pitch);
    TORCH_CHECK(plan->ok, "fixed filter row plan unavailable");
    execute(*plan, z, out, CUFFT_INVERSE, like);
}

bool run_fixed_s1_row_column(const at::Tensor &x, at::Tensor &out,
                             int64_t chunk, const L2TilePlan &l2plan,
                             const FixedColumnPass &col_cb) {
    const int dev = x.get_device();
    const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t planes = x.size(0) * x.size(1), H = x.size(2), W = x.size(3);
    const int64_t pitch = converse2d::row_pitch(W);
    const MixedDtype io_dt = x.scalar_type() == at::kHalf
                                 ? MixedDtype::Float16
                                 : (x.scalar_type() == at::kBFloat16
                                        ? MixedDtype::BFloat16
                                        : MixedDtype::Float32);

    const bool use_row_dx =
        row_tma::supported(dev, H, W, io_dt, x.const_data_ptr()) &&
        row_tma::supported(dev, H, W, io_dt, out.data_ptr());
    if (use_row_dx) {
        auto z = at::empty({chunk, H, pitch}, x.options().dtype(at::kComplexFloat));
        L2TilePlan clamped = l2plan;
        clamped.window_bytes = std::min(clamped.window_bytes, static_cast<size_t>(z.nbytes()));
        if (!clamped.use_persist)
            reset_l2_persistence_dev(dev);
        L2PersistGuard persist_guard(dev, stream, z.data_ptr(), clamped);
        const bool use_pdl = row_tma::pdl_enabled(dev);
        const char *src_bytes = static_cast<const char *>(x.const_data_ptr());
        char *dst_bytes = static_cast<char *>(out.data_ptr());
        const int64_t eb = mixed_elem_bytes(io_dt);
        for (int64_t first = 0; first < planes; first += chunk) {
            const int64_t count = std::min(chunk, planes - first);
            C10_CUDA_CHECK(row_tma::launch_r2c(
                src_bytes + first * H * W * eb, z.data_ptr(), count, H, W, pitch,
                io_dt, use_pdl, stream, dev));
            col_cb(z.data_ptr(), count, first, use_pdl, stream);
            C10_CUDA_CHECK(row_tma::launch_c2r(
                z.data_ptr(), dst_bytes + first * H * W * eb, count, H, W, pitch,
                io_dt, use_pdl, stream, dev));
        }
        return true;
    }

    const int64_t count_main = std::min(chunk, planes);
    const int64_t count_tail = (planes - 1) % chunk + 1;

    std::lock_guard<std::mutex> lock(mutex);
    PlanPtr fwd_main = plan_for(RowsForward, dev, count_main * H, 1, W, pitch);
    PlanPtr inv_main = plan_for(RowsInverse, dev, count_main * H, 1, W, pitch);
    if (!fwd_main->ok || !inv_main->ok)
        return false;
    PlanPtr fwd_tail = fwd_main, inv_tail = inv_main;
    size_t max_ws = std::max(fwd_main->workspace, inv_main->workspace);
    if (count_tail != count_main) {
        fwd_tail = plan_for(RowsForward, dev, count_tail * H, 1, W, pitch);
        inv_tail = plan_for(RowsInverse, dev, count_tail * H, 1, W, pitch);
        if (!fwd_tail->ok || !inv_tail->ok)
            return false;
        max_ws = std::max(max_ws, std::max(fwd_tail->workspace, inv_tail->workspace));
    }
    auto ws = max_ws ? at::empty({static_cast<int64_t>(max_ws)},
                                 x.options().dtype(at::kByte))
                     : at::Tensor();
    void *ws_ptr = max_ws ? ws.data_ptr() : nullptr;
    bind_plan(*fwd_main, stream, ws_ptr);
    bind_plan(*inv_main, stream, ws_ptr);
    if (count_tail != count_main) {
        bind_plan(*fwd_tail, stream, ws_ptr);
        bind_plan(*inv_tail, stream, ws_ptr);
    }

    auto z = at::empty({chunk, H, pitch}, x.options().dtype(at::kComplexFloat));
    L2TilePlan clamped = l2plan;
    clamped.window_bytes = std::min(clamped.window_bytes, static_cast<size_t>(z.nbytes()));
    if (!clamped.use_persist)
        reset_l2_persistence_dev(dev);
    L2PersistGuard persist_guard(dev, stream, z.data_ptr(), clamped);
    if (io_dt == MixedDtype::Float32) {
        const float *source = x.const_data_ptr<float>();
        float *target = out.data_ptr<float>();
        for (int64_t first = 0; first < planes; first += chunk) {
            const int64_t count = std::min(chunk, planes - first);
            Plan &forward = (count == count_main) ? *fwd_main : *fwd_tail;
            Plan &inverse = (count == count_main) ? *inv_main : *inv_tail;
            execute_bound(forward, source + first * H * W, z.data_ptr(), CUFFT_FORWARD);
            col_cb(z.data_ptr(), count, first, false, stream);
            // C2R overwrites z, this call's own temporary.
            execute_bound(inverse, z.data_ptr(), target + first * H * W, CUFFT_INVERSE);
        }
    } else {
        auto io_chunk = at::empty({chunk, H, W}, x.options().dtype(at::kFloat));
        const char *src_bytes = static_cast<const char *>(x.const_data_ptr());
        char *dst_bytes = static_cast<char *>(out.data_ptr());
        float *io_ptr = io_chunk.data_ptr<float>();
        const int64_t eb = mixed_elem_bytes(io_dt);
        for (int64_t first = 0; first < planes; first += chunk) {
            const int64_t count = std::min(chunk, planes - first);
            const int64_t elems = count * H * W;
            Plan &forward = (count == count_main) ? *fwd_main : *fwd_tail;
            Plan &inverse = (count == count_main) ? *inv_main : *inv_tail;
            C10_CUDA_CHECK(launch_cast_to_fp32(
                src_bytes + first * H * W * eb, io_ptr, elems, io_dt, stream));
            execute_bound(forward, io_ptr, z.data_ptr(), CUFFT_FORWARD);
            col_cb(z.data_ptr(), count, first, false, stream);
            execute_bound(inverse, z.data_ptr(), io_ptr, CUFFT_INVERSE);
            C10_CUDA_CHECK(launch_cast_from_fp32(
                io_ptr, dst_bytes + first * H * W * eb, elems, io_dt, stream));
        }
    }
    return true;
}

bool run_fixed_s1_row_column_half(const at::Tensor &x, at::Tensor &out,
    int64_t chunk, const L2TilePlan &l2plan, const FixedColumnHalfPass &col_cb) {
    const int dev = x.get_device();
    const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t planes = x.size(0) * x.size(1), H = x.size(2), W = x.size(3);
    const int64_t pitch = converse2d::row_pitch(W);
    const auto dtype = x.scalar_type() == at::kHalf ? MixedDtype::Float16 :
        x.scalar_type() == at::kBFloat16 ? MixedDtype::BFloat16 : MixedDtype::Float32;
    if (dtype == MixedDtype::Float32 ||
        !row_tma::supported(dev, H, W, dtype, x.const_data_ptr()) ||
        !row_tma::supported(dev, H, W, dtype, out.data_ptr()))
        return false;

    auto z = at::empty({chunk, H, pitch}, x.options().dtype(at::kInt));
    auto scale_row = at::empty({chunk, H}, x.options().dtype(at::kFloat));
    auto scale_col = at::empty({chunk, W / 2 + 1}, x.options().dtype(at::kFloat));
    L2TilePlan clamped = l2plan;
    clamped.window_bytes = std::min(clamped.window_bytes, static_cast<size_t>(z.nbytes()));
    if (!clamped.use_persist)
        reset_l2_persistence_dev(dev);
    L2PersistGuard persist_guard(dev, stream, z.data_ptr(), clamped);

    const bool pdl = row_tma::pdl_enabled(dev);
    const int64_t stride = H * W * mixed_elem_bytes(dtype);
    const auto *src = static_cast<const char *>(x.const_data_ptr());
    auto *dst = static_cast<char *>(out.data_ptr());
    void *zp = z.data_ptr();
    float *sr = scale_row.data_ptr<float>(), *sc = scale_col.data_ptr<float>();
    for (int64_t first = 0; first < planes; first += chunk) {
        const int64_t count = std::min(chunk, planes - first);
        C10_CUDA_CHECK(row_tma::launch_r2c_half(src + first * stride, zp, sr, count,
            H, W, pitch, dtype, pdl, stream, dev));
        col_cb(zp, sr, sc, count, first, pdl, stream);
        C10_CUDA_CHECK(row_tma::launch_c2r_half(zp, sc, dst + first * stride, count,
            H, W, pitch, dtype, pdl, stream, dev));
    }
    return true;
}

static bool run_fixed_alias_row_column_impl(const at::Tensor &x, const at::Tensor &x0,
                                at::Tensor &out, int64_t chunk,
                                const L2TilePlan &l2plan,
                                const FixedAliasColumnPass *col_cb,
                                const FixedAliasColumnHalfPass *half_cb) {
    const bool scaled = half_cb != nullptr;
    const bool nearest = !x0.defined();
    const int dev = x.get_device();
    const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t planes = x.size(0) * x.size(1);
    const int64_t H = x.size(2), W = x.size(3);
    const int64_t Hs = out.size(2), Ws = out.size(3);
    const int64_t pitch = converse2d::row_pitch(Ws);
    const int64_t lr_half = W / 2 + 1;
    const int64_t count_main = std::min(chunk, planes);
    const int64_t count_tail = (planes - 1) % chunk + 1;
    const MixedDtype io_dt = x.scalar_type() == at::kHalf
                                 ? MixedDtype::Float16
                                 : (x.scalar_type() == at::kBFloat16
                                        ? MixedDtype::BFloat16
                                        : MixedDtype::Float32);
    const bool use_hr_row_dx =
        row_tma::supported(dev, Hs, Ws, io_dt, out.data_ptr()) &&
        (nearest || row_tma::supported(dev, Hs, Ws, io_dt, x0.const_data_ptr()));
    if (scaled && (io_dt == MixedDtype::Float32 || !use_hr_row_dx))
        return false;
    const bool use_pdl = (scaled || !nearest) && use_hr_row_dx && row_tma::pdl_enabled(dev);
    const bool chunked_lr = (chunk < planes) || (io_dt != MixedDtype::Float32);
    // A graph with no warmup forwards has no stream-local low-resolution
    // plan yet. ATen can record the dense R2C in that graph while the column
    // and high-resolution row passes keep their selected spectrum format.
    const bool capture_lr_fft = io_dt != MixedDtype::Float32 && use_hr_row_dx &&
        c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None;

    at::Tensor fy_whole;
    at::Tensor fy_chunk;
    if (!chunked_lr) {
        fy_whole = own_rfft2(x);
        if (!fy_whole.is_contiguous())
            fy_whole = fy_whole.contiguous();
    }

    std::lock_guard<std::mutex> lock(mutex);
    PlanPtr fwd_main = (nearest || use_hr_row_dx)
                           ? PlanPtr()
                           : plan_for(RowsForward, dev, count_main * Hs, 1, Ws, pitch);
    PlanPtr inv_main = use_hr_row_dx
                           ? PlanPtr()
                           : plan_for(RowsInverse, dev, count_main * Hs, 1, Ws, pitch);
    if ((fwd_main && !fwd_main->ok) || (inv_main && !inv_main->ok))
        return false;
    PlanPtr r2c_main, r2c_tail;
    if (chunked_lr) {
        r2c_main = plan_for(R2C, dev, count_main, H, W, 0);
        if (!r2c_main->ok) {
            if (!capture_lr_fft)
                return false;
            r2c_main.reset();
        }
        r2c_tail = r2c_main;
    }
    PlanPtr fwd_tail = fwd_main, inv_tail = inv_main;
    size_t max_ws = inv_main ? inv_main->workspace : 0;
    if (fwd_main)
        max_ws = std::max(max_ws, fwd_main->workspace);
    if (r2c_main)
        max_ws = std::max(max_ws, r2c_main->workspace);
    if (count_tail != count_main) {
        if (!nearest && !use_hr_row_dx)
            fwd_tail = plan_for(RowsForward, dev, count_tail * Hs, 1, Ws, pitch);
        if (!use_hr_row_dx)
            inv_tail = plan_for(RowsInverse, dev, count_tail * Hs, 1, Ws, pitch);
        if ((fwd_tail && !fwd_tail->ok) || (inv_tail && !inv_tail->ok))
            return false;
        if (inv_tail)
            max_ws = std::max(max_ws, inv_tail->workspace);
        if (fwd_tail)
            max_ws = std::max(max_ws, fwd_tail->workspace);
        if (chunked_lr) {
            r2c_tail = plan_for(R2C, dev, count_tail, H, W, 0);
            if (r2c_tail->ok) {
                max_ws = std::max(max_ws, r2c_tail->workspace);
            } else {
                if (!capture_lr_fft)
                    return false;
                r2c_tail.reset();
            }
        }
    }

    auto ws = max_ws ? at::empty({static_cast<int64_t>(max_ws)},
                                 x.options().dtype(at::kByte))
                     : at::Tensor();
    void *ws_ptr = max_ws ? ws.data_ptr() : nullptr;
    if (fwd_main)
        bind_plan(*fwd_main, stream, ws_ptr);
    if (inv_main)
        bind_plan(*inv_main, stream, ws_ptr);
    if (r2c_main)
        bind_plan(*r2c_main, stream, ws_ptr);
    if (count_tail != count_main) {
        if (fwd_tail)
            bind_plan(*fwd_tail, stream, ws_ptr);
        if (inv_tail)
            bind_plan(*inv_tail, stream, ws_ptr);
        if (r2c_tail)
            bind_plan(*r2c_tail, stream, ws_ptr);
    }

    if (r2c_main || r2c_tail)
        fy_chunk = at::empty({chunk, H, lr_half}, x.options().dtype(at::kComplexFloat));
    auto z = at::empty({chunk, Hs, pitch}, x.options().dtype(scaled ? at::kInt : at::kComplexFloat));
    auto scale_row = scaled && !nearest
        ? at::empty({chunk, Hs}, x.options().dtype(at::kFloat)) : at::Tensor();
    auto scale_col = scaled
        ? at::empty({chunk, Ws / 2 + 1}, x.options().dtype(at::kFloat)) : at::Tensor();
    L2TilePlan clamped = l2plan;
    clamped.window_bytes = std::min(clamped.window_bytes, static_cast<size_t>(z.nbytes()));
    if (!clamped.use_persist)
        reset_l2_persistence_dev(dev);
    L2PersistGuard persist_guard(dev, stream, z.data_ptr(), clamped);

    if (io_dt == MixedDtype::Float32) {
        const float *x_ptr = x.const_data_ptr<float>();
        const float *source = nearest ? nullptr : x0.const_data_ptr<float>();
        float *target = out.data_ptr<float>();
        for (int64_t first = 0; first < planes; first += chunk) {
            const int64_t count = std::min(chunk, planes - first);
            const void *fy_ptr = nullptr;
            if (chunk < planes) {
                Plan &r2c = (count == count_main) ? *r2c_main : *r2c_tail;
                execute_bound(r2c, x_ptr + first * H * W, fy_chunk.data_ptr(), CUFFT_FORWARD);
                fy_ptr = fy_chunk.const_data_ptr();
            } else {
                fy_ptr = static_cast<const float2 *>(fy_whole.const_data_ptr()) +
                         first * H * lr_half;
            }
            if (!nearest) {
                if (use_hr_row_dx) {
                    C10_CUDA_CHECK(row_tma::launch_r2c(
                        source + first * Hs * Ws, z.data_ptr(), count, Hs, Ws, pitch,
                        MixedDtype::Float32, use_pdl, stream, dev));
                } else {
                    Plan &forward = (count == count_main) ? *fwd_main : *fwd_tail;
                    execute_bound(forward, source + first * Hs * Ws, z.data_ptr(), CUFFT_FORWARD);
                }
            }
            (*col_cb)(z.data_ptr(), fy_ptr, count, first, use_pdl, stream);
            if (use_hr_row_dx) {
                C10_CUDA_CHECK(row_tma::launch_c2r(
                    z.data_ptr(), target + first * Hs * Ws, count, Hs, Ws, pitch,
                    MixedDtype::Float32, use_pdl, stream, dev));
            } else {
                Plan &inverse = (count == count_main) ? *inv_main : *inv_tail;
                execute_bound(inverse, z.data_ptr(), target + first * Hs * Ws, CUFFT_INVERSE);
            }
        }
    } else {
        auto io_lr = at::empty({chunk, H, W}, x.options().dtype(at::kFloat));
        auto io_hr = use_hr_row_dx
                         ? at::Tensor()
                         : at::empty({chunk, Hs, Ws}, x.options().dtype(at::kFloat));
        const char *x_bytes = static_cast<const char *>(x.const_data_ptr());
        const char *x0_bytes = nearest ? nullptr : static_cast<const char *>(x0.const_data_ptr());
        char *out_bytes = static_cast<char *>(out.data_ptr());
        float *lr_ptr = io_lr.data_ptr<float>();
        float *hr_ptr = use_hr_row_dx ? nullptr : io_hr.data_ptr<float>();
        const int64_t eb = mixed_elem_bytes(io_dt);
        for (int64_t first = 0; first < planes; first += chunk) {
            const int64_t count = std::min(chunk, planes - first);
            C10_CUDA_CHECK(launch_cast_to_fp32(
                x_bytes + first * H * W * eb, lr_ptr, count * H * W, io_dt, stream));
            Plan *r2c = (count == count_main) ? r2c_main.get() : r2c_tail.get();
            at::Tensor fy_capture;
            const void *fy_ptr = nullptr;
            if (r2c) {
                execute_bound(*r2c, lr_ptr, fy_chunk.data_ptr(), CUFFT_FORWARD);
                fy_ptr = fy_chunk.const_data_ptr();
            } else {
                fy_capture = at::fft_rfft2(io_lr.narrow(0, 0, count)).contiguous();
                fy_ptr = fy_capture.const_data_ptr();
            }
            if (scaled) {
                float *sr = nearest ? nullptr : scale_row.data_ptr<float>();
                float *sc = scale_col.data_ptr<float>();
                if (!nearest)
                    C10_CUDA_CHECK(row_tma::launch_r2c_half(
                        x0_bytes + first * Hs * Ws * eb, z.data_ptr(), sr, count, Hs, Ws,
                        pitch, io_dt, use_pdl, stream, dev));
                (*half_cb)(z.data_ptr(), sr, sc, fy_ptr, count, first, use_pdl, stream);
                C10_CUDA_CHECK(row_tma::launch_c2r_half(
                    z.data_ptr(), sc, out_bytes + first * Hs * Ws * eb, count, Hs, Ws,
                    pitch, io_dt, use_pdl, stream, dev));
                continue;
            }
            if (!nearest) {
                if (use_hr_row_dx) {
                    C10_CUDA_CHECK(row_tma::launch_r2c(
                        x0_bytes + first * Hs * Ws * eb, z.data_ptr(), count, Hs, Ws, pitch,
                        io_dt, use_pdl, stream, dev));
                } else {
                    Plan &forward = (count == count_main) ? *fwd_main : *fwd_tail;
                    C10_CUDA_CHECK(launch_cast_to_fp32(
                        x0_bytes + first * Hs * Ws * eb, hr_ptr, count * Hs * Ws, io_dt, stream));
                    execute_bound(forward, hr_ptr, z.data_ptr(), CUFFT_FORWARD);
                }
            }
            (*col_cb)(z.data_ptr(), fy_ptr, count, first, use_pdl, stream);
            if (use_hr_row_dx) {
                C10_CUDA_CHECK(row_tma::launch_c2r(
                    z.data_ptr(), out_bytes + first * Hs * Ws * eb, count, Hs, Ws, pitch,
                    io_dt, use_pdl, stream, dev));
            } else {
                Plan &inverse = (count == count_main) ? *inv_main : *inv_tail;
                execute_bound(inverse, z.data_ptr(), hr_ptr, CUFFT_INVERSE);
                C10_CUDA_CHECK(launch_cast_from_fp32(
                    hr_ptr, out_bytes + first * Hs * Ws * eb, count * Hs * Ws, io_dt, stream));
            }
        }
    }
    return true;
}

bool run_fixed_alias_row_column(const at::Tensor &x, const at::Tensor &x0,
    at::Tensor &out, int64_t chunk, const L2TilePlan &l2plan, const FixedAliasColumnPass &col_cb) {
    return run_fixed_alias_row_column_impl(x, x0, out, chunk, l2plan, &col_cb, nullptr);
}

bool run_fixed_alias_row_column_half(const at::Tensor &x, const at::Tensor &x0,
    at::Tensor &out, int64_t chunk, const L2TilePlan &l2plan, const FixedAliasColumnHalfPass &col_cb) {
    return run_fixed_alias_row_column_impl(x, x0, out, chunk, l2plan, nullptr, &col_cb);
}

namespace {
L2TilePlan plan_train_l2_chunk(int dev, int64_t planes,
                               int64_t working_plane_bytes,
                               int64_t persist_plane_bytes,
                               int64_t groups_per_plane) {
    if (planes <= 0 || working_plane_bytes <= 0)
        return {};
    const HardwareProfile hw = query_hardware(dev);
    const int64_t max_grid_y = converse2d::kMaxGridY;
    if (hw.l2_per_sm >= kHighL2PerSmThreshold) {
        const auto plan = plan_l2_tiling(dev, planes, working_plane_bytes,
                                         persist_plane_bytes, groups_per_plane);
        return {std::min(plan.chunk, max_grid_y), plan.use_persist, plan.window_bytes};
    }
    if (planes <= max_grid_y &&
        planes <= static_cast<int64_t>(0.75 * hw.l2_bytes) / working_plane_bytes)
        return {planes, false, 0};
    const auto budget = static_cast<int64_t>(0.65 * hw.l2_bytes);
    const auto l2_chunk = std::max<int64_t>(1, budget / working_plane_bytes);
    const int64_t wave_floor = groups_per_plane > 0
        ? (2LL * hw.sm_count + groups_per_plane - 1) / groups_per_plane
        : 1;
    const auto scratch_cap = std::max<int64_t>(1, (64LL << 20) / working_plane_bytes);
    const auto cap = std::clamp<int64_t>(std::min(scratch_cap, std::max(l2_chunk, wave_floor)),
                                         1, std::min(planes, max_grid_y));
    const int64_t nchunks = (planes - 1) / cap + 1;
    return {(planes - 1) / nchunks + 1, false, 0};
}

// cuFFT requires complex-sized alignment for real and complex row pointers.
// If an unpadded real plane has odd length, advance by even plane counts.
int64_t train_chunk_size(int64_t chunk, int64_t planes, int64_t H, int64_t W,
                         int64_t pad) {
    if (!pad && (H * W) % 2 != 0 && chunk < planes)
        return std::max<int64_t>(2, chunk & ~1LL);
    return chunk;
}

struct TrainRowPlans {
    PlanPtr fwd[2]{}, inv[2]{};
    at::Tensor workspace;

    // The caller holds `mutex` until the last execution using these bindings.
    bool bind(const at::Tensor &x, int64_t H, int64_t W, int64_t pitch,
              int64_t chunk, int64_t tail, bool need_inverse, cudaStream_t stream) {
        const int64_t counts[] = {chunk, tail};
        size_t bytes = 0;
        for (int i = 0; i < (chunk == tail ? 1 : 2); ++i) {
            fwd[i] = plan_for(RowsForward, x.get_device(), counts[i] * H, 1, W, pitch);
            if (!fwd[i]->ok)
                return false;
            bytes = std::max(bytes, fwd[i]->workspace);
            if (need_inverse) {
                inv[i] = plan_for(RowsInverse, x.get_device(), counts[i] * H, 1, W, pitch);
                if (!inv[i]->ok)
                    return false;
                bytes = std::max(bytes, inv[i]->workspace);
            }
        }
        if (bytes)
            workspace = at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte));
        void *ptr = bytes ? workspace.data_ptr() : nullptr;
        for (int i = 0; i < (chunk == tail ? 1 : 2); ++i) {
            bind_plan(*fwd[i], stream, ptr);
            if (need_inverse)
                bind_plan(*inv[i], stream, ptr);
        }
        return true;
    }
};

struct AliasTrainPlans {
    enum Pass { HrForward, HrInverse, LrForward, LrInverse, Count };
    PlanPtr plans[2][Count]{};
    at::Tensor workspace;

    bool bind(const at::Tensor &x, int64_t Hs, int64_t Ws, int64_t pitch,
              int64_t chunk, int64_t tail, const std::array<bool, Count> &required,
              cudaStream_t stream) {
        const int dev = x.get_device();
        const int64_t H = x.size(2), W = x.size(3);
        const Kind kinds[] = {RowsForward, RowsInverse, R2C, C2RPlain};
        const int64_t counts[] = {chunk, tail};
        const int variants = chunk == tail ? 1 : 2;
        size_t bytes = 0;
        for (int i = 0; i < variants; ++i) {
            for (int pass = 0; pass < Count; ++pass) {
                if (!required[pass])
                    continue;
                const bool rows = pass < LrForward;
                auto plan = plan_for(kinds[pass], dev,
                                     rows ? counts[i] * Hs : counts[i],
                                     rows ? 1 : H, rows ? Ws : W,
                                     rows ? pitch : 0);
                if (!plan->ok)
                    return false;
                bytes = std::max(bytes, plan->workspace);
                plans[i][pass] = std::move(plan);
            }
        }
        if (bytes)
            workspace = at::empty({static_cast<int64_t>(bytes)}, x.options().dtype(at::kByte));
        for (int i = 0; i < variants; ++i)
            for (const auto &plan : plans[i])
                if (plan)
                    bind_plan(*plan, stream, bytes ? workspace.data_ptr() : nullptr);
        return true;
    }
};
} // namespace

bool run_s1_row_column_forward(const at::Tensor &x, at::Tensor &out,
                               int64_t pad, int64_t groups,
                               const TrainSpatialPass &pad_cb,
                               const TrainSpatialPass &crop_cb,
                               const TrainColumnForward &col_fwd_cb) {
    const int dev = x.get_device();
    const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t H0 = x.size(2), W0 = x.size(3);
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    const int64_t pitch = converse2d::row_pitch(W);
    const int64_t planes = x.size(0) * x.size(1);
    const int64_t spectrum_bytes = H * pitch * static_cast<int64_t>(sizeof(float2));
    const int64_t pad_bytes = pad ? H * W * static_cast<int64_t>(sizeof(float)) : 0;
    const auto plan = plan_train_l2_chunk(dev, planes, spectrum_bytes + pad_bytes,
                                          spectrum_bytes + pad_bytes, groups);
    const int64_t chunk = train_chunk_size(plan.chunk, planes, H, W, pad);
    const bool use_row_dx =
        row_tma::supported(dev, H, W, MixedDtype::Float32, pad ? nullptr : x.const_data_ptr()) &&
        row_tma::supported(dev, H, W, MixedDtype::Float32, pad ? nullptr : out.data_ptr());
    if (use_row_dx) {
        auto arena = at::empty({chunk * (spectrum_bytes + pad_bytes)}, x.options().dtype(at::kByte));
        auto *z = static_cast<char *>(arena.data_ptr());
        auto *pad_ptr = pad ? reinterpret_cast<float *>(z + chunk * spectrum_bytes) : nullptr;
        const auto *source = x.const_data_ptr<float>();
        auto *target = out.data_ptr<float>();
        if (!plan.use_persist)
            reset_l2_persistence_dev(dev);
        L2PersistGuard persist(
            dev, stream, z,
            {chunk, plan.use_persist,
             std::min<size_t>(plan.window_bytes, static_cast<size_t>(arena.nbytes()))});
        const bool use_pdl = row_tma::pdl_enabled(dev);
        for (int64_t first = 0; first < planes; first += chunk) {
            const int64_t count = std::min(chunk, planes - first);
            const auto *in = source + first * H0 * W0;
            auto *out_chunk = target + first * H0 * W0;
            if (pad)
                pad_cb(in, pad_ptr, count, stream);
            C10_CUDA_CHECK(row_tma::launch_r2c(
                pad ? pad_ptr : in, z, count, H, W, pitch,
                MixedDtype::Float32, use_pdl, stream, dev));
            col_fwd_cb(z, count, first, use_pdl, stream);
            C10_CUDA_CHECK(row_tma::launch_c2r(
                z, pad ? pad_ptr : out_chunk, count, H, W, pitch,
                MixedDtype::Float32, use_pdl, stream, dev));
            if (pad)
                crop_cb(pad_ptr, out_chunk, count, stream);
        }
        return true;
    }

    std::lock_guard<std::mutex> lock(mutex);
    TrainRowPlans rows;
    if (!rows.bind(x, H, W, pitch, chunk, (planes - 1) % chunk + 1, true, stream))
        return false;

    auto arena = at::empty({chunk * (spectrum_bytes + pad_bytes)}, x.options().dtype(at::kByte));
    auto *z = static_cast<char *>(arena.data_ptr());
    auto *pad_ptr = pad ? reinterpret_cast<float *>(z + chunk * spectrum_bytes) : nullptr;
    const auto *source = x.const_data_ptr<float>();
    auto *target = out.data_ptr<float>();
    if (!plan.use_persist)
        reset_l2_persistence_dev(dev);
    L2PersistGuard persist(
        dev, stream, z,
        {chunk, plan.use_persist,
         std::min<size_t>(plan.window_bytes, static_cast<size_t>(arena.nbytes()))});
    for (int64_t first = 0; first < planes; first += chunk) {
        const int64_t count = std::min(chunk, planes - first);
        const int i = count != chunk;
        const auto *in = source + first * H0 * W0;
        auto *out_chunk = target + first * H0 * W0;
        if (pad)
            pad_cb(in, pad_ptr, count, stream);
        execute_bound(*rows.fwd[i], pad ? pad_ptr : in, z, CUFFT_FORWARD);
        col_fwd_cb(z, count, first, false, stream);
        execute_bound(*rows.inv[i], z, pad ? pad_ptr : out_chunk, CUFFT_INVERSE);
        if (pad)
            crop_cb(pad_ptr, out_chunk, count, stream);
    }
    return true;
}

bool run_s1_row_column_backward(const at::Tensor &x, const at::Tensor &grad_out,
                                at::Tensor &grad_x, int64_t pad, int64_t groups,
                                bool need_kb, const TrainSpatialPass &pad_cb,
                                const TrainSpatialPass &zero_embed_cb,
                                const TrainSpatialPass &fold_cb,
                                const TrainColumnBackward &col_bwd_cb) {
    const int dev = x.get_device();
    const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t H0 = x.size(2), W0 = x.size(3);
    const int64_t H = H0 + 2 * pad, W = W0 + 2 * pad;
    const int64_t pitch = converse2d::row_pitch(W);
    const int64_t planes = x.size(0) * x.size(1);
    const int spectra = need_kb ? 2 : 1;
    const int64_t spectrum_bytes = spectra * H * pitch * static_cast<int64_t>(sizeof(float2));
    const int64_t pad_bytes = pad ? H * W * static_cast<int64_t>(sizeof(float)) : 0;
    const auto plan = plan_train_l2_chunk(dev, planes, spectrum_bytes + pad_bytes,
                                          spectrum_bytes + pad_bytes, groups);
    const int64_t chunk = train_chunk_size(plan.chunk, planes, H, W, pad);
    const bool need_x = grad_x.defined();
    const bool use_row_dx =
        row_tma::supported(dev, H, W, MixedDtype::Float32, pad ? nullptr : grad_out.const_data_ptr()) &&
        (!need_kb || row_tma::supported(dev, H, W, MixedDtype::Float32, pad ? nullptr : x.const_data_ptr())) &&
        (!need_x || row_tma::supported(dev, H, W, MixedDtype::Float32, pad ? nullptr : grad_x.data_ptr()));
    if (use_row_dx) {
        auto arena = at::empty({chunk * (spectrum_bytes + pad_bytes)}, x.options().dtype(at::kByte));
        auto *u = static_cast<char *>(arena.data_ptr());
        auto *y = need_kb ? u + chunk * H * pitch * static_cast<int64_t>(sizeof(float2)) : nullptr;
        auto *pad_ptr = pad ? reinterpret_cast<float *>(u + chunk * spectrum_bytes) : nullptr;
        const auto *source = need_kb ? x.const_data_ptr<float>() : nullptr;
        const auto *grad = grad_out.const_data_ptr<float>();
        auto *target = need_x ? grad_x.data_ptr<float>() : nullptr;
        if (!plan.use_persist)
            reset_l2_persistence_dev(dev);
        L2PersistGuard persist(
            dev, stream, u,
            {chunk, plan.use_persist,
             std::min<size_t>(plan.window_bytes, static_cast<size_t>(arena.nbytes()))});
        const bool use_pdl = row_tma::pdl_enabled(dev);
        for (int64_t first = 0; first < planes; first += chunk) {
            const int64_t count = std::min(chunk, planes - first);
            const int64_t offset = first * H0 * W0;
            if (need_kb) {
                if (pad)
                    pad_cb(source + offset, pad_ptr, count, stream);
                // Keep non-PDL when pad > 0 so zero_embed_cb never overlaps pad_ptr reads.
                C10_CUDA_CHECK(row_tma::launch_r2c(
                    pad ? pad_ptr : source + offset, y, count, H, W, pitch,
                    MixedDtype::Float32, false, stream, dev));
            }
            if (pad)
                zero_embed_cb(grad + offset, pad_ptr, count, stream);
            C10_CUDA_CHECK(row_tma::launch_r2c(
                pad ? pad_ptr : grad + offset, u, count, H, W, pitch,
                MixedDtype::Float32, use_pdl, stream, dev));
            col_bwd_cb(u, y, count, first, use_pdl, stream);
            if (need_x) {
                C10_CUDA_CHECK(row_tma::launch_c2r(
                    u, pad ? pad_ptr : target + offset, count, H, W, pitch,
                    MixedDtype::Float32, use_pdl, stream, dev));
                if (pad)
                    fold_cb(pad_ptr, target + offset, count, stream);
            }
        }
        return true;
    }

    std::lock_guard<std::mutex> lock(mutex);
    TrainRowPlans rows;
    if (!rows.bind(x, H, W, pitch, chunk, (planes - 1) % chunk + 1, need_x, stream))
        return false;

    auto arena = at::empty({chunk * (spectrum_bytes + pad_bytes)}, x.options().dtype(at::kByte));
    auto *u = static_cast<char *>(arena.data_ptr());
    auto *y = need_kb ? u + chunk * H * pitch * static_cast<int64_t>(sizeof(float2)) : nullptr;
    auto *pad_ptr = pad ? reinterpret_cast<float *>(u + chunk * spectrum_bytes) : nullptr;
    const auto *source = need_kb ? x.const_data_ptr<float>() : nullptr;
    const auto *grad = grad_out.const_data_ptr<float>();
    auto *target = need_x ? grad_x.data_ptr<float>() : nullptr;
    if (!plan.use_persist)
        reset_l2_persistence_dev(dev);
    L2PersistGuard persist(
        dev, stream, u,
        {chunk, plan.use_persist,
         std::min<size_t>(plan.window_bytes, static_cast<size_t>(arena.nbytes()))});
    for (int64_t first = 0; first < planes; first += chunk) {
        const int64_t count = std::min(chunk, planes - first);
        const int i = count != chunk;
        const int64_t offset = first * H0 * W0;
        auto &forward = *rows.fwd[i];
        if (need_kb) {
            if (pad)
                pad_cb(source + offset, pad_ptr, count, stream);
            execute_bound(forward, pad ? pad_ptr : source + offset, y, CUFFT_FORWARD);
        }
        if (pad)
            zero_embed_cb(grad + offset, pad_ptr, count, stream);
        execute_bound(forward, pad ? pad_ptr : grad + offset, u, CUFFT_FORWARD);
        col_bwd_cb(u, y, count, first, false, stream);
        if (need_x) {
            execute_bound(*rows.inv[i], u, pad ? pad_ptr : target + offset, CUFFT_INVERSE);
            if (pad)
                fold_cb(pad_ptr, target + offset, count, stream);
        }
    }
    return true;
}

bool run_alias_row_column_forward(const at::Tensor &x, const at::Tensor &prior,
                                  at::Tensor &out, int64_t groups,
                                  const TrainAliasForward &column) {
    const int dev = x.get_device();
    const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t H = x.size(2), W = x.size(3), planes = x.size(0) * x.size(1);
    const int64_t Hs = out.size(2), Ws = out.size(3);
    const int64_t pitch = converse2d::row_pitch(Ws);
    const int64_t hr_bytes = Hs * pitch * static_cast<int64_t>(sizeof(float2));
    const int64_t lr_bytes = H * (W / 2 + 1) * static_cast<int64_t>(sizeof(float2));
    const auto plan = plan_train_l2_chunk(dev, planes, hr_bytes + lr_bytes, hr_bytes, groups);
    const int64_t chunk = train_chunk_size(plan.chunk, planes, H, W, 0);
    std::lock_guard<std::mutex> lock(mutex);
    AliasTrainPlans fft;
    if (!fft.bind(x, Hs, Ws, pitch, chunk, (planes - 1) % chunk + 1,
                  {prior.defined(), true, true, false}, stream))
        return false;

    auto arena = at::empty({chunk * hr_bytes}, x.options().dtype(at::kByte));
    auto fy = at::empty({chunk, H, W / 2 + 1}, x.options().dtype(at::kComplexFloat));
    auto *z = arena.data_ptr();
    const auto *src = x.const_data_ptr<float>();
    const auto *p = prior.defined() ? prior.const_data_ptr<float>() : nullptr;
    auto *dst = out.data_ptr<float>();
    if (!plan.use_persist)
        reset_l2_persistence_dev(dev);
    L2PersistGuard persist(
        dev, stream, z,
        {chunk, plan.use_persist,
         std::min<size_t>(plan.window_bytes, static_cast<size_t>(arena.nbytes()))});
    for (int64_t first = 0; first < planes; first += chunk) {
        const int64_t count = std::min(chunk, planes - first);
        auto &row_plans = fft.plans[count != chunk];
        execute_bound(*row_plans[AliasTrainPlans::LrForward], src + first * H * W,
                      fy.data_ptr(), CUFFT_FORWARD);
        if (p)
            execute_bound(*row_plans[AliasTrainPlans::HrForward], p + first * Hs * Ws,
                          z, CUFFT_FORWARD);
        column(z, fy.const_data_ptr(), count, first, stream);
        execute_bound(*row_plans[AliasTrainPlans::HrInverse], z, dst + first * Hs * Ws,
                      CUFFT_INVERSE);
    }
    return true;
}

bool run_alias_row_column_backward(const at::Tensor &x, const at::Tensor &prior,
                                   const at::Tensor &grad_out,
                                   at::Tensor &grad_x, at::Tensor &grad_prior,
                                   int64_t groups, bool need_kb,
                                   const TrainAliasBackward &column) {
    const int dev = x.get_device();
    const auto stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const int64_t H = x.size(2), W = x.size(3), planes = x.size(0) * x.size(1);
    const int64_t Hs = grad_out.size(2), Ws = grad_out.size(3);
    const int64_t pitch = converse2d::row_pitch(Ws);
    const int64_t hr_bytes = Hs * pitch * static_cast<int64_t>(sizeof(float2));
    const int64_t lr_bytes = H * (W / 2 + 1) * static_cast<int64_t>(sizeof(float2));
    const bool need_x = grad_x.defined(), need_p = grad_prior.defined();
    const bool load_prior = need_kb && prior.defined();
    const int64_t persist_bytes = (1 + static_cast<int>(load_prior)) * hr_bytes;
    const auto plan = plan_train_l2_chunk(dev, planes,
                                          persist_bytes + (need_kb + need_x) * lr_bytes,
                                          persist_bytes, groups);
    const int64_t chunk = train_chunk_size(plan.chunk, planes, H, W, 0);
    std::lock_guard<std::mutex> lock(mutex);
    AliasTrainPlans fft;
    if (!fft.bind(x, Hs, Ws, pitch, chunk, (planes - 1) % chunk + 1,
                  {true, need_p, need_kb, need_x}, stream))
        return false;

    auto arena = at::empty({chunk * persist_bytes}, x.options().dtype(at::kByte));
    auto *u = static_cast<char *>(arena.data_ptr());
    auto *p = load_prior ? u + chunk * hr_bytes : nullptr;
    const auto complex = x.options().dtype(at::kComplexFloat);
    auto fy = need_kb ? at::empty({chunk, H, W / 2 + 1}, complex) : at::Tensor();
    auto gy = need_x ? at::empty({chunk, H, W / 2 + 1}, complex) : at::Tensor();
    const auto *src = need_kb ? x.const_data_ptr<float>() : nullptr;
    const auto *psrc = load_prior ? prior.const_data_ptr<float>() : nullptr;
    const auto *g = grad_out.const_data_ptr<float>();
    auto *gx = need_x ? grad_x.data_ptr<float>() : nullptr;
    auto *gp = need_p ? grad_prior.data_ptr<float>() : nullptr;
    if (!plan.use_persist)
        reset_l2_persistence_dev(dev);
    L2PersistGuard persist(
        dev, stream, u,
        {chunk, plan.use_persist,
         std::min<size_t>(plan.window_bytes, static_cast<size_t>(arena.nbytes()))});
    for (int64_t first = 0; first < planes; first += chunk) {
        const int64_t count = std::min(chunk, planes - first);
        auto &row_plans = fft.plans[count != chunk];
        const int64_t lr_offset = first * H * W, hr_offset = first * Hs * Ws;
        if (need_kb)
            execute_bound(*row_plans[AliasTrainPlans::LrForward], src + lr_offset,
                          fy.data_ptr(), CUFFT_FORWARD);
        if (load_prior)
            execute_bound(*row_plans[AliasTrainPlans::HrForward], psrc + hr_offset,
                          p, CUFFT_FORWARD);
        execute_bound(*row_plans[AliasTrainPlans::HrForward], g + hr_offset,
                      u, CUFFT_FORWARD);
        column(u, p, need_kb ? fy.const_data_ptr() : nullptr,
               need_x ? gy.data_ptr() : nullptr, count, first, stream);
        if (need_p)
            execute_bound(*row_plans[AliasTrainPlans::HrInverse], u,
                          gp + hr_offset, CUFFT_INVERSE);
        if (need_x)
            execute_bound(*row_plans[AliasTrainPlans::LrInverse], gy.data_ptr(),
                          gx + lr_offset, CUFFT_INVERSE);
    }
    return true;
}
#endif
} // namespace converse2d::runtime
