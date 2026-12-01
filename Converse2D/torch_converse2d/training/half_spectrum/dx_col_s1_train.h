#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace converse2d::half_training {

bool dx_col_s1_train_supported(int64_t H, int64_t W0, int64_t pad, int pad_mode,
                               int64_t kh, int dev);
int64_t dx_col_s1_train_groups(int64_t H, int64_t W);
bool dx_col_s1_train_dual_smem(int64_t H, int dev);
cudaError_t configure_dx_col_s1_train(int64_t H, int kh, bool backward,
                                      bool dual_smem, cudaStream_t stream, int dev);

struct DxColS1TrainArgs {
    void *u;
    void *y;
    const void *tab;
    const void *twid;
    const float *lam;
    void *grad_tab_partials;
    double *grad_lam_partials;
    int64_t count, first, channels, H, W;
    bool batch_kernels, need_x;
};

cudaError_t launch_dx_col_s1_train_forward(const DxColS1TrainArgs &args,
                                           int kh, cudaStream_t stream);
cudaError_t launch_dx_col_s1_train_backward(const DxColS1TrainArgs &args,
                                            int kh, bool dual_smem, cudaStream_t stream);

struct DxColPadding {
    unsigned H0, W0, pad;
    int mode;
};

cudaError_t launch_dx_col_pad2d(const float *x, float *out, int64_t count,
                               DxColPadding p, cudaStream_t stream);
cudaError_t launch_dx_col_crop2d(const float *x, float *out, int64_t count,
                                DxColPadding p, cudaStream_t stream);
cudaError_t launch_dx_col_zero_embed2d(const float *x, float *out, int64_t count,
                                      DxColPadding p, cudaStream_t stream);
cudaError_t launch_dx_col_fold_pad2d(const float *x, float *out, int64_t count,
                                    DxColPadding p, cudaStream_t stream);

} // namespace converse2d::half_training
