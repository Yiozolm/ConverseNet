#pragma once
#include <cstdint>
#ifdef CONVERSE2D_WITH_CUDA
#include <cuda_runtime_api.h>
#endif

namespace converse2d {

enum class MixedDtype : int {
    Float32 = 0,
    Float16 = 1,
    BFloat16 = 2,
};

inline constexpr int64_t mixed_elem_bytes(MixedDtype dt) {
    return dt == MixedDtype::Float32 ? 4 : 2;
}

inline constexpr bool sm_supports_mixed_dtype(int cc, MixedDtype dt) {
    if (dt == MixedDtype::Float32) return true;
    if (dt == MixedDtype::Float16) return cc >= 75;
    if (dt == MixedDtype::BFloat16) return cc >= 80;
    return false;
}

// Read-only compiled kernel resource metadata (zero state mutation, Graph-safe).
struct KernelStageAttrs {
    int threads = 0;         // blockDim.x * blockDim.y * blockDim.z (0 = unavailable)
    int num_regs = 0;        // cudaFuncAttributes::numRegs
    int static_smem = 0;     // cudaFuncAttributes::sharedSizeBytes
    int dynamic_smem = 0;    // launch dynamic shared memory (bytes)
    int rows_or_cols = 0;    // row stage: rows_per_blk; col stage: ffts_per_block
    bool uses_tma = false;   // true only for actual hardware TMA specializations
    bool can_pipe2 = false;  // true if TMA 2-buffer persistent pipe fits & enabled
    bool force_pipe2 = false;// true if CONVERSE2D_TMA_PIPE2=force
};

#ifdef CONVERSE2D_WITH_CUDA
int device_sm_cc(int dev);
bool device_supports_mixed_dtype(int dev, MixedDtype dt);

cudaError_t launch_cast_to_fp32(const void *src, float *dst, int64_t n,
                                MixedDtype dtype, cudaStream_t stream);

cudaError_t launch_cast_from_fp32(const float *src, void *dst, int64_t n,
                                  MixedDtype dtype, cudaStream_t stream);
#endif

} // namespace converse2d
