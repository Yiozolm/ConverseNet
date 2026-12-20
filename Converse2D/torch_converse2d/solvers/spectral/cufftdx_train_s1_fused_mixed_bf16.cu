#include "cufftdx_train_s1_fused_mixed.cuh"

namespace converse2d::half_training {

#ifdef CONVERSE2D_WITH_CUFFTDX
cudaError_t launch_dx_s1_train_forward_bf16(
    const void *x, const void *tab, const void *twid, const float *lamv,
    void *out, int64_t B, int64_t C, int64_t H0, int64_t W0, int64_t pad,
    int pad_mode, int kh, bool batch_kernels, cudaStream_t stream, int dev,
    DxS1TrainOtf otf) {
    return mixed_detail::launch_fwd_all<__nv_bfloat16>(
        static_cast<const __nv_bfloat16 *>(x), tab, twid, lamv,
        static_cast<__nv_bfloat16 *>(out), B, C, H0, W0, pad, pad_mode, kh,
        batch_kernels, stream, dev, otf);
}

cudaError_t launch_dx_s1_train_backward_bf16(
    const void *x, const void *grad_out, const void *tab, const void *twid,
    const float *lamv, void *y_scratch, void *grad_x, void *grad_tab_partials,
    double *grad_lam_partials, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int pad_mode, int kh, bool batch_kernels, bool dual_smem,
    bool need_x, bool need_k, bool need_b, cudaStream_t stream, int dev,
    DxS1TrainOtf otf) {
    return mixed_detail::launch_bwd_all<__nv_bfloat16>(
        static_cast<const __nv_bfloat16 *>(x),
        static_cast<const __nv_bfloat16 *>(grad_out), tab, twid, lamv,
        y_scratch, static_cast<__nv_bfloat16 *>(grad_x), grad_tab_partials,
        grad_lam_partials, B, C, H0, W0, pad, pad_mode, kh, batch_kernels,
        dual_smem, need_x, need_k, need_b, stream, dev, otf);
}
#else
cudaError_t launch_dx_s1_train_forward_bf16(
    const void *, const void *, const void *, const float *, void *, int64_t,
    int64_t, int64_t, int64_t, int64_t, int, int, bool, cudaStream_t, int,
    DxS1TrainOtf) {
    return cudaErrorNotSupported;
}

cudaError_t launch_dx_s1_train_backward_bf16(
    const void *, const void *, const void *, const void *, const float *,
    void *, void *, void *, double *, int64_t, int64_t, int64_t, int64_t,
    int64_t, int, int, bool, bool, bool, bool, bool, cudaStream_t, int,
    DxS1TrainOtf) {
    return cudaErrorNotSupported;
}
#endif

cudaError_t launch_dx_s1_train_forward_mixed(
    const void *x, const void *tab, const void *twid, const float *lamv,
    void *out, int64_t B, int64_t C, int64_t H0, int64_t W0, int64_t pad,
    int pad_mode, int kh, MixedDtype dtype, bool batch_kernels,
    cudaStream_t stream, int dev, DxS1TrainOtf otf) {
    switch (dtype) {
    case MixedDtype::Float32:
        return launch_dx_s1_train_forward(
            static_cast<const float *>(x), tab, twid, lamv,
            static_cast<float *>(out), B, C, H0, W0, pad, pad_mode, kh,
            batch_kernels, stream, dev, otf);
    case MixedDtype::Float16:
        return launch_dx_s1_train_forward_fp16(
            x, tab, twid, lamv, out, B, C, H0, W0, pad, pad_mode, kh,
            batch_kernels, stream, dev, otf);
    case MixedDtype::BFloat16:
        return launch_dx_s1_train_forward_bf16(
            x, tab, twid, lamv, out, B, C, H0, W0, pad, pad_mode, kh,
            batch_kernels, stream, dev, otf);
    default:
        return cudaErrorInvalidValue;
    }
}

cudaError_t launch_dx_s1_train_backward_mixed(
    const void *x, const void *grad_out, const void *tab, const void *twid,
    const float *lamv, void *y_scratch, void *grad_x, void *grad_tab_partials,
    double *grad_lam_partials, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int pad_mode, int kh, MixedDtype dtype, bool batch_kernels,
    bool dual_smem, bool need_x, bool need_k, bool need_b,
    cudaStream_t stream, int dev, DxS1TrainOtf otf) {
    switch (dtype) {
    case MixedDtype::Float32:
        return launch_dx_s1_train_backward(
            static_cast<const float *>(x), static_cast<const float *>(grad_out),
            tab, twid, lamv, y_scratch, static_cast<float *>(grad_x),
            grad_tab_partials, grad_lam_partials, B, C, H0, W0, pad, pad_mode,
            kh, batch_kernels, dual_smem, need_x, need_k, need_b, stream, dev, otf);
    case MixedDtype::Float16:
        return launch_dx_s1_train_backward_fp16(
            x, grad_out, tab, twid, lamv, y_scratch, grad_x, grad_tab_partials,
            grad_lam_partials, B, C, H0, W0, pad, pad_mode, kh, batch_kernels,
            dual_smem, need_x, need_k, need_b, stream, dev, otf);
    case MixedDtype::BFloat16:
        return launch_dx_s1_train_backward_bf16(
            x, grad_out, tab, twid, lamv, y_scratch, grad_x, grad_tab_partials,
            grad_lam_partials, B, C, H0, W0, pad, pad_mode, kh, batch_kernels,
            dual_smem, need_x, need_k, need_b, stream, dev, otf);
    default:
        return cudaErrorInvalidValue;
    }
}

} // namespace converse2d::half_training
