// Single-pass SMEM-fused launches of the s=1 fixed filter (cufftdx_infer.h).
// ZSplit FP32 shares the unified template in cufftdx_infer_s1_fused_mixed.cu;
// this TU compiles only the generic loop FP32 kernels (128x256..200x200).
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#include "cufftdx_infer.h"

#include <climits>
#include <cstdint>

#ifdef CONVERSE2D_WITH_CUFFTDX
#include "../../runtime/cufftdx_s1.cuh"

#ifndef CONVERSE2D_DX_ARCH
#define CONVERSE2D_DX_ARCH 800
#endif

namespace converse2d::fixed_filter {
namespace {
namespace dx = converse2d::dx;
constexpr unsigned ARCH = CONVERSE2D_DX_ARCH;

dx::FusedTaps make_taps(const TapTables *taps, int64_t h, int64_t w) {
    dx::FusedTaps tp;
    if (taps) {
        tp.tab = static_cast<const float2 *>(taps->tab);
        tp.twid = static_cast<const float2 *>(taps->twid);
        tp.lamv = taps->lamv;
        tp.fb_exact = static_cast<const float2 *>(taps->fb_exact);
        tp.needs_df64 = taps->needs_df64;
        tp.kc = static_cast<unsigned>(taps->kc > 0 ? taps->kc : 0);
        tp.inv_hw = static_cast<float>(1.0 / (static_cast<double>(h) * static_cast<double>(w)));
    }
    return tp;
}

template <class P, int KH>
cudaError_t launch_gen_kh(const float *x, const void *gt, float *out,
                          int64_t planes, int64_t channels, int64_t h,
                          int64_t w, bool batch_kernels, cudaStream_t stream,
                          const TapTables *taps, int dev) {
    if (planes < 0 || planes > INT_MAX)
        return cudaErrorInvalidValue;
    if (planes == 0)
        return cudaSuccess;
    const dx::FusedTaps tp = make_taps(taps, h, w);
    cudaError_t error;
    auto kernel = taps
        ? (batch_kernels ? dx::configure_kernel<dx::fused_filter<P, true, true, KH>>(error, P::smem_bytes, stream, dev)
                         : dx::configure_kernel<dx::fused_filter<P, false, true, KH>>(error, P::smem_bytes, stream, dev))
        : (batch_kernels ? dx::configure_kernel<dx::fused_filter<P, true, false, 3>>(error, P::smem_bytes, stream, dev)
                         : dx::configure_kernel<dx::fused_filter<P, false, false, 3>>(error, P::smem_bytes, stream, dev));
    if (error)
        return error;
    kernel<<<static_cast<unsigned>(planes), dim3(P::TX, P::ColF::ffts_per_block),
             P::smem_bytes, stream>>>(x, static_cast<const float2 *>(gt), out,
                                      static_cast<unsigned>(channels), tp);
    return cudaGetLastError();
}

template <class P>
cudaError_t launch_gen(const float *x, const void *gt, float *out,
                       int64_t planes, int64_t channels, int64_t h, int64_t w,
                       bool batch_kernels, cudaStream_t stream,
                       const TapTables *taps, int dev) {
    const int kh = taps ? taps->kh : 3;
    switch (kh) {
    case 3: return launch_gen_kh<P, 3>(x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    case 5: return launch_gen_kh<P, 5>(x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    case 7: return launch_gen_kh<P, 7>(x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    default: return cudaErrorInvalidValue;
    }
}
} // namespace

int64_t fused_smem(int64_t h, int64_t w, bool use_taps) {
    return fused_mixed_smem(h, w, use_taps);
}

cudaError_t launch_fused(const float *x, const void *gt, float *out,
                         int64_t planes, int64_t channels, int64_t h,
                         int64_t w, bool batch_kernels, cudaStream_t stream,
                         const TapTables *taps, int dev) {
    if (((reinterpret_cast<std::uintptr_t>(x) |
          reinterpret_cast<std::uintptr_t>(out)) & 15u) != 0u)
        return cudaErrorInvalidValue;
    return launch_fused_mixed(x, gt, out, planes, channels, h, w, 0, 0,
                              MixedDtype::Float32, batch_kernels, stream, taps, dev);
}

int64_t fused_gen_smem(int64_t h, int64_t w) {
    return dx::visit_fused_gen<ARCH>(h, w, int64_t{0}, [](auto shape) {
        return static_cast<int64_t>(decltype(shape)::smem_bytes);
    });
}

cudaError_t launch_fused_gen(const float *x, const void *gt, float *out,
                             int64_t planes, int64_t channels, int64_t h,
                             int64_t w, bool batch_kernels, cudaStream_t stream,
                             const TapTables *taps, int dev) {
    return dx::visit_fused_gen<ARCH>(h, w, cudaErrorInvalidValue, [&](auto shape) {
        return launch_gen<decltype(shape)>(
            x, gt, out, planes, channels, h, w, batch_kernels, stream, taps, dev);
    });
}
} // namespace converse2d::fixed_filter
#else
namespace converse2d::fixed_filter {
int64_t fused_smem(int64_t, int64_t, bool) { return 0; }
cudaError_t launch_fused(const float *, const void *, float *, int64_t, int64_t,
                         int64_t, int64_t, bool, cudaStream_t,
                         const TapTables *, int) {
    return cudaErrorNotSupported;
}
int64_t fused_gen_smem(int64_t, int64_t) { return 0; }
cudaError_t launch_fused_gen(const float *, const void *, float *, int64_t,
                             int64_t, int64_t, int64_t, bool, cudaStream_t,
                             const TapTables *, int) {
    return cudaErrorNotSupported;
}
} // namespace converse2d::fixed_filter
#endif
