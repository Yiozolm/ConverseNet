#include "../common/fp32_dispatch.h"
#include "detail/alias_fused.cuh"
#include "launchers.cuh"

#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>
using namespace converse2d::inference_detail;

namespace {
template <int SCALE, int KH>
void dispatch_taps_index(const at::Tensor &y, const at::Tensor &prior,
                         const at::Tensor &tab, const at::Tensor &twid,
                         const at::Tensor &uz, const at::Tensor &lambda,
                         at::Tensor &out, int64_t H, int64_t W,
                         bool batch_kernels, float output_scale,
                         cudaStream_t stream) {
    constexpr int threads = 256;
    const bool small = out.numel() <= INT_MAX - threads &&
                       H * SCALE <= INT_MAX && W * SCALE <= INT_MAX;
    if (small)
        launch_alias_fused_taps_typed<SCALE, KH, int>(
            y, prior, tab, twid, uz, lambda, out, H, W, batch_kernels,
            output_scale, stream);
    else
        launch_alias_fused_taps_typed<SCALE, KH, int64_t>(
            y, prior, tab, twid, uz, lambda, out, H, W, batch_kernels,
            output_scale, stream);
}

template <int SCALE>
void dispatch_taps_kh(const at::Tensor &y, const at::Tensor &prior,
                      const at::Tensor &tab, const at::Tensor &twid,
                      const at::Tensor &uz, const at::Tensor &lambda,
                      at::Tensor &out, int64_t H, int64_t W,
                      bool batch_kernels, int64_t kh, float output_scale,
                      cudaStream_t stream) {
    switch (kh) {
    case 3:
        dispatch_taps_index<SCALE, 3>(y, prior, tab, twid, uz, lambda, out, H, W,
                                      batch_kernels, output_scale, stream);
        break;
    case 5:
        dispatch_taps_index<SCALE, 5>(y, prior, tab, twid, uz, lambda, out, H, W,
                                      batch_kernels, output_scale, stream);
        break;
    case 7:
        dispatch_taps_index<SCALE, 7>(y, prior, tab, twid, uz, lambda, out, H, W,
                                      batch_kernels, output_scale, stream);
        break;
    default:
        TORCH_CHECK(false, "unsupported kh for alias_fused_taps");
    }
}
} // namespace

bool launch_inference_alias_fused_taps(const at::Tensor &y,
                                       const at::Tensor &prior,
                                       const at::Tensor &tab,
                                       const at::Tensor &twid,
                                       const at::Tensor &uz,
                                       const at::Tensor &lambda,
                                       at::Tensor &out, int64_t H, int64_t W,
                                       int64_t s, bool batch_kernels,
                                       int64_t kh, double output_scale,
                                       cudaStream_t stream) {
    if ((s != 2 && s != 3) || (kh != 3 && kh != 5 && kh != 7))
        return false;
    TORCH_CHECK(std::isfinite(output_scale) && output_scale >= 0.0,
                "output_scale must be finite and non-negative");
    const float scale_f =
        output_scale == 0.0 ? 1.0f : static_cast<float>(output_scale);
    if (s == 2)
        dispatch_taps_kh<2>(y, prior, tab, twid, uz, lambda, out, H, W,
                            batch_kernels, kh, scale_f, stream);
    else
        dispatch_taps_kh<3>(y, prior, tab, twid, uz, lambda, out, H, W,
                            batch_kernels, kh, scale_f, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}
