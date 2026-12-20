// Clean, theory-driven cuFFTDx 1-pass SMEM forward & recomputing VJP backward
// for s=1 shared-prior Converse2D FP32 training (including fused padding).
// Shares the unified kernel implementation in cufftdx_train_s1_fused_mixed.cuh
// while staying in its own TU for parallel CUDA compilation.
#include "cufftdx_train_s1_fused_mixed.cuh"
#include <atomic>

namespace converse2d::half_training {

#ifdef CONVERSE2D_WITH_CUFFTDX
int64_t dx_s1_train_bwd_smem(int64_t H, int64_t W, bool dual_smem) {
    return mixed_detail::visit_train_shape(H, W, int64_t{0}, [dual_smem](auto shape) {
        using P = decltype(shape);
        return static_cast<int64_t>(dual_smem ? P::bwd_dual_smem : P::bwd_single_smem);
    });
}

bool dx_s1_train_supported(int64_t H, int64_t W, int64_t kh, int dev) {
    if (kh != 3 && kh != 5 && kh != 7)
        return false;
    const int max_smem = max_optin_smem_bytes(dev);
    return mixed_detail::visit_train_shape(H, W, false, [max_smem](auto shape) {
        using P = decltype(shape);
        return static_cast<int>(P::fwd_smem + 1024u) <= max_smem &&
               static_cast<int>(P::bwd_single_smem + 1024u) <= max_smem;
    });
}

cudaError_t launch_dx_s1_train_forward(
    const float *x, const void *tab, const void *twid, const float *lamv,
    float *out, int64_t B, int64_t C, int64_t H0, int64_t W0, int64_t pad,
    int pad_mode, int kh, bool batch_kernels, cudaStream_t stream, int dev,
    DxS1TrainOtf otf) {
    return mixed_detail::launch_fwd_all<float>(
        x, tab, twid, lamv, out, B, C, H0, W0, pad, pad_mode, kh,
        batch_kernels, stream, dev, otf);
}

cudaError_t launch_dx_s1_train_backward(
    const float *x, const float *grad_out, const void *tab, const void *twid,
    const float *lamv, void *y_scratch, float *grad_x, void *grad_tab_partials,
    double *grad_lam_partials, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int pad_mode, int kh, bool batch_kernels, bool dual_smem,
    bool need_x, bool need_k, bool need_b, cudaStream_t stream, int dev,
    DxS1TrainOtf otf) {
    return mixed_detail::launch_bwd_all<float>(
        x, grad_out, tab, twid, lamv, y_scratch, grad_x, grad_tab_partials,
        grad_lam_partials, B, C, H0, W0, pad, pad_mode, kh, batch_kernels,
        dual_smem, need_x, need_k, need_b, stream, dev, otf);
}
#else
int64_t dx_s1_train_bwd_smem(int64_t, int64_t, bool) { return 0; }
bool dx_s1_train_supported(int64_t, int64_t, int64_t, int) { return false; }
cudaError_t launch_dx_s1_train_forward(
    const float *, const void *, const void *, const float *, float *,
    int64_t, int64_t, int64_t, int64_t, int64_t, int, int, bool,
    cudaStream_t, int, DxS1TrainOtf) {
    return cudaErrorNotSupported;
}
cudaError_t launch_dx_s1_train_backward(
    const float *, const float *, const void *, const void *, const float *,
    void *, float *, void *, double *, int64_t, int64_t, int64_t, int64_t,
    int64_t, int, int, bool, bool, bool, bool, bool, cudaStream_t, int,
    DxS1TrainOtf) {
    return cudaErrorNotSupported;
}
#endif

int max_optin_smem_bytes(int dev) {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess)
            return 48 * 1024;
    }
    static std::atomic<int> cached[64]{};
    if (dev >= 0 && dev < 64) {
        const int v = cached[dev].load(std::memory_order_acquire);
        if (v > 0)
            return v;
    }
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
            cudaSuccess ||
        optin <= 0)
        optin = 48 * 1024;
    if (dev >= 0 && dev < 64)
        cached[dev].store(optin, std::memory_order_release);
    return optin;
}

} // namespace converse2d::half_training
