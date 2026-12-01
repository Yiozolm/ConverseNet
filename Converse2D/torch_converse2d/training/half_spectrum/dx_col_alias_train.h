#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace converse2d::half_training {

struct DxColAliasTrainArgs {
    void *u;
    const void *p, *fy;
    void *gy;
    const void *tab, *twid, *uz;
    const float *lam;
    void *grad_tab_partials;
    double *grad_lam_partials;
    int64_t count, first, channels, H, W, scale;
    bool batch_kernels, need_p;
};

bool dx_col_alias_train_supported(int64_t Hs, int64_t Ws, int64_t scale,
                                  int64_t kh, bool nearest, int dev);
int64_t dx_col_alias_train_groups(int64_t Hs, int64_t W, int64_t scale);
cudaError_t configure_dx_col_alias_train(int64_t Hs, int64_t scale, int kh,
                                       bool nearest, bool backward,
                                       cudaStream_t stream, int dev);
cudaError_t launch_dx_col_alias_train(const DxColAliasTrainArgs &args, int kh,
                                    bool backward, cudaStream_t stream);

} // namespace converse2d::half_training
