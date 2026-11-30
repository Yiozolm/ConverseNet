#include "inference_pipeline.h"
#include "fixed_filter.h"

#include <atomic>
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

#include <exception>
#include <map>
#include <mutex>
#include <vector>
#endif

namespace converse2d::inference {
namespace {
constexpr const char *kPathNames[] = {"legacy", "folded", "fixed"};
std::atomic<int> selected{-1};

int parse(const std::string &name) {
    for (int path = 0; path < 3; ++path)
        if (name == kPathNames[path])
            return path;
    TORCH_CHECK(false, "inference path must be fixed, folded or legacy, got '", name, "'");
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

#ifdef CONVERSE2D_WITH_CUDA
namespace {
enum Kind : int64_t { InverseHalf = 1, RowsForward = 2, RowsInverse = 3 };

struct Plan {
    bool ok = false;
    cufftHandle handle = 0;
    size_t workspace = 0;
};

std::mutex mutex;
std::map<std::vector<int64_t>, Plan> plans;

void execute(Plan &plan, const void *in, void *out, int direction,
             const at::Tensor &like) {
    auto workspace = plan.workspace
                         ? at::empty({static_cast<int64_t>(plan.workspace)},
                                     like.options().dtype(at::kByte))
                         : at::Tensor();
    TORCH_CHECK(cufftSetStream(plan.handle, at::cuda::getCurrentCUDAStream()) ==
                        CUFFT_SUCCESS &&
                    (!plan.workspace ||
                     cufftSetWorkArea(plan.handle, workspace.data_ptr()) ==
                         CUFFT_SUCCESS) &&
                    cufftXtExec(plan.handle, const_cast<void *>(in), out,
                                direction) == CUFFT_SUCCESS,
                "Converse2D inference cuFFT transform failed");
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
Plan &plan_for(Kind kind, int device, int64_t batch, int64_t h, int64_t w,
               int64_t pitch) {
    const int64_t stream_id = c10::cuda::getCurrentCUDAStream(device).id();
    const std::vector<int64_t> key{kind, device, stream_id, batch, h, w, pitch};
    auto found = plans.find(key);
    if (found != plans.end())
        return found->second;
    // No allocation is legal during stream capture; leave it to the caller's
    // fallback without caching, so the plan can still be created later.
    static Plan unavailable;
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
        c10::cuda::CaptureStatus::None)
        return unavailable;
    Plan plan;
    bool ok = cufftCreate(&plan.handle) == CUFFT_SUCCESS &&
              cufftSetAutoAllocation(plan.handle, 0) == CUFFT_SUCCESS;
    if (ok && kind == InverseHalf) {
        // ATen's simple-layout plan: null embeds, unit stride, dense batch.
        long long n[2] = {h, w};
        ok = cufftXtMakePlanMany(plan.handle, 2, n, nullptr, 1, h * (w / 2 + 1),
                                 CUDA_C_32F, nullptr, 1, h * w, CUDA_R_32F, batch,
                                 &plan.workspace, CUDA_C_32F) == CUFFT_SUCCESS &&
             reproduces_irfft2(plan, device, batch, h, w);
    } else if (ok) {
        long long n[1] = {w}, real[1] = {w}, complex[1] = {pitch};
        ok = kind == RowsForward
                 ? cufftXtMakePlanMany(plan.handle, 1, n, real, 1, w, CUDA_R_32F,
                                       complex, 1, pitch, CUDA_C_32F, batch,
                                       &plan.workspace, CUDA_C_32F) == CUFFT_SUCCESS
                 : cufftXtMakePlanMany(plan.handle, 1, n, complex, 1, pitch,
                                       CUDA_C_32F, real, 1, w, CUDA_R_32F, batch,
                                       &plan.workspace, CUDA_C_32F) == CUFFT_SUCCESS;
    }
    if (!ok) {
        cudaGetLastError();
        if (plan.handle)
            cufftDestroy(plan.handle);
        plan = Plan();
    }
    plan.ok = ok;
    return plans.emplace(key, plan).first->second;
}
} // namespace

at::Tensor irfft2_unnormalized(at::Tensor z, int64_t h, int64_t w) {
    if (z.is_contiguous() && z.scalar_type() == at::kComplexFloat && z.dim() == 4 &&
        z.size(2) == h && z.size(3) == w / 2 + 1) {
        c10::cuda::CUDAGuard guard(z.device());
        std::lock_guard<std::mutex> lock(mutex);
        auto &plan = plan_for(InverseHalf, z.get_device(), z.size(0) * z.size(1), h, w, 0);
        if (plan.ok) {
            RECORD_FUNCTION("converse2d::irfft2_unnormalized", std::vector<c10::IValue>());
            auto out = at::empty({z.size(0), z.size(1), h, w}, z.options().dtype(at::kFloat));
            execute(plan, z.data_ptr(), out.data_ptr(), CUFFT_INVERSE, z);
            return out;
        }
    }
    return at::fft_irfft2(z, at::IntArrayRef({h, w}), at::IntArrayRef({-2, -1}),
                          "forward");
}

bool rows_ready(int device, int64_t rows, int64_t w, int64_t pitch) {
    std::lock_guard<std::mutex> lock(mutex);
    return plan_for(RowsForward, device, rows, 1, w, pitch).ok &&
           plan_for(RowsInverse, device, rows, 1, w, pitch).ok;
}

void rows_forward(const at::Tensor &x, at::Tensor &z, int64_t w, int64_t pitch) {
    std::lock_guard<std::mutex> lock(mutex);
    auto &plan = plan_for(RowsForward, x.get_device(), x.numel() / w, 1, w, pitch);
    TORCH_CHECK(plan.ok, "fixed filter row plan unavailable");
    execute(plan, x.const_data_ptr(), z.data_ptr(), CUFFT_FORWARD, x);
}

void rows_inverse(at::Tensor &z, at::Tensor &out, int64_t w, int64_t pitch) {
    std::lock_guard<std::mutex> lock(mutex);
    auto &plan = plan_for(RowsInverse, out.get_device(), out.numel() / w, 1, w, pitch);
    TORCH_CHECK(plan.ok, "fixed filter row plan unavailable");
    // C2R overwrites z, the caller's own temporary.
    execute(plan, z.data_ptr(), out.data_ptr(), CUFFT_INVERSE, z);
}

void rows_forward_ptr(const float *x, void *z, int device, int64_t rows,
                      int64_t w, int64_t pitch, const at::Tensor &like) {
    std::lock_guard<std::mutex> lock(mutex);
    auto &plan = plan_for(RowsForward, device, rows, 1, w, pitch);
    TORCH_CHECK(plan.ok, "fixed filter row plan unavailable");
    execute(plan, x, z, CUFFT_FORWARD, like);
}

void rows_inverse_ptr(void *z, float *out, int device, int64_t rows, int64_t w,
                      int64_t pitch, const at::Tensor &like) {
    std::lock_guard<std::mutex> lock(mutex);
    auto &plan = plan_for(RowsInverse, device, rows, 1, w, pitch);
    TORCH_CHECK(plan.ok, "fixed filter row plan unavailable");
    execute(plan, z, out, CUFFT_INVERSE, like);
}
#endif
} // namespace converse2d::inference
