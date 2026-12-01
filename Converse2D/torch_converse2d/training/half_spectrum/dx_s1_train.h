#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace converse2d::half_training {

int max_optin_smem_bytes(int dev);
bool dx_s1_train_supported(int64_t H, int64_t W, int64_t kh, int dev);
int64_t dx_s1_train_bwd_smem(int64_t H, int64_t W, bool dual_smem);

// pad_mode: 0 = circular, 1 = replicate, 2 = reflect, 3 = constant(0)
cudaError_t launch_dx_s1_train_forward(
    const float *x, const void *tab, const void *twid, const float *lamv,
    float *out, int64_t B, int64_t C, int64_t H0, int64_t W0, int64_t pad,
    int pad_mode, int kh, bool batch_kernels, cudaStream_t stream, int dev);

cudaError_t launch_dx_s1_train_backward(
    const float *x, const float *grad_out, const void *tab, const void *twid,
    const float *lamv, void *y_scratch, float *grad_x, void *grad_tab_partials,
    double *grad_lam_partials, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int pad_mode, int kh, bool batch_kernels, bool dual_smem,
    bool need_x, bool need_k, bool need_b, cudaStream_t stream, int dev);

} // namespace converse2d::half_training
