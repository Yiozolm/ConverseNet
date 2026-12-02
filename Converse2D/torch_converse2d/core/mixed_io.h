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

#ifdef CONVERSE2D_WITH_CUDA
int device_sm_cc(int dev);
bool device_supports_mixed_dtype(int dev, MixedDtype dt);

cudaError_t launch_cast_to_fp32(const void *src, float *dst, int64_t n,
                                MixedDtype dtype, cudaStream_t stream);

cudaError_t launch_cast_from_fp32(const float *src, void *dst, int64_t n,
                                  MixedDtype dtype, cudaStream_t stream);
#endif

} // namespace converse2d
