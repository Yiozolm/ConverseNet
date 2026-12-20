#pragma once
#include "../../runtime/kernel_catalog.h"
#include "../../runtime/mixed_io.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace converse2d::half_training {

// --- Single-pass SMEM s=1 cuFFTDx training (dx_s1_train.cu) ---
int max_optin_smem_bytes(int dev);
bool dx_s1_train_supported(int64_t H, int64_t W, int64_t kh, int dev);
int64_t dx_s1_train_bwd_smem(int64_t H, int64_t W, bool dual_smem);

struct DxS1TrainOtf {
    const void *fb_exact = nullptr;
    const int *needs_df64 = nullptr;
    int64_t kc = 0;
};

// pad_mode: 0 = circular, 1 = replicate, 2 = reflect, 3 = constant(0)
cudaError_t launch_dx_s1_train_forward(
    const float *x, const void *tab, const void *twid, const float *lamv,
    float *out, int64_t B, int64_t C, int64_t H0, int64_t W0, int64_t pad,
    int pad_mode, int kh, bool batch_kernels, cudaStream_t stream, int dev,
    DxS1TrainOtf otf = {});

cudaError_t launch_dx_s1_train_backward(
    const float *x, const float *grad_out, const void *tab, const void *twid,
    const float *lamv, void *y_scratch, float *grad_x, void *grad_tab_partials,
    double *grad_lam_partials, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int pad_mode, int kh, bool batch_kernels, bool dual_smem,
    bool need_x, bool need_k, bool need_b, cudaStream_t stream, int dev,
    DxS1TrainOtf otf = {});

cudaError_t launch_dx_s1_train_forward_fp16(
    const void *x, const void *tab, const void *twid, const float *lamv,
    void *out, int64_t B, int64_t C, int64_t H0, int64_t W0, int64_t pad,
    int pad_mode, int kh, bool batch_kernels, cudaStream_t stream, int dev,
    DxS1TrainOtf otf = {});
cudaError_t launch_dx_s1_train_backward_fp16(
    const void *x, const void *grad_out, const void *tab, const void *twid,
    const float *lamv, void *y_scratch, void *grad_x, void *grad_tab_partials,
    double *grad_lam_partials, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int pad_mode, int kh, bool batch_kernels, bool dual_smem,
    bool need_x, bool need_k, bool need_b, cudaStream_t stream, int dev,
    DxS1TrainOtf otf = {});
cudaError_t launch_dx_s1_train_forward_bf16(
    const void *x, const void *tab, const void *twid, const float *lamv,
    void *out, int64_t B, int64_t C, int64_t H0, int64_t W0, int64_t pad,
    int pad_mode, int kh, bool batch_kernels, cudaStream_t stream, int dev,
    DxS1TrainOtf otf = {});
cudaError_t launch_dx_s1_train_backward_bf16(
    const void *x, const void *grad_out, const void *tab, const void *twid,
    const float *lamv, void *y_scratch, void *grad_x, void *grad_tab_partials,
    double *grad_lam_partials, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int pad_mode, int kh, bool batch_kernels, bool dual_smem,
    bool need_x, bool need_k, bool need_b, cudaStream_t stream, int dev,
    DxS1TrainOtf otf = {});

cudaError_t launch_dx_s1_train_forward_mixed(
    const void *x, const void *tab, const void *twid, const float *lamv,
    void *out, int64_t B, int64_t C, int64_t H0, int64_t W0, int64_t pad,
    int pad_mode, int kh, MixedDtype dtype, bool batch_kernels,
    cudaStream_t stream, int dev, DxS1TrainOtf otf = {});
cudaError_t launch_dx_s1_train_backward_mixed(
    const void *x, const void *grad_out, const void *tab, const void *twid,
    const float *lamv, void *y_scratch, void *grad_x, void *grad_tab_partials,
    double *grad_lam_partials, int64_t B, int64_t C, int64_t H0, int64_t W0,
    int64_t pad, int pad_mode, int kh, MixedDtype dtype, bool batch_kernels,
    bool dual_smem, bool need_x, bool need_k, bool need_b,
    cudaStream_t stream, int dev, DxS1TrainOtf otf = {});

// --- Three-pass column s=1 cuFFTDx training (dx_col_s1_train.cu) ---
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
    int64_t kc = 0;
    const void *fb_exact = nullptr;
    const int *needs_df64 = nullptr;
};

cudaError_t launch_dx_col_s1_train_forward(const DxColS1TrainArgs &args,
                                           int kh, cudaStream_t stream,
                                           int dev = -1, bool use_pdl = false);
cudaError_t launch_dx_col_s1_train_backward(const DxColS1TrainArgs &args,
                                            int kh, bool dual_smem, cudaStream_t stream,
                                            int dev = -1, bool use_pdl = false);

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

// --- Three-pass alias column s in {2,3} cuFFTDx training (dx_col_alias_train.cu) ---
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
    int64_t kc = 0;
    const void *fb_exact = nullptr;
    const int *needs_df64 = nullptr;
};

// AliasTrainStageAttrs and dx_col_alias_train_stage_attrs live in core/kernel_catalog.h.
bool dx_col_alias_train_supported(int64_t Hs, int64_t Ws, int64_t scale,
                                  int64_t kh, bool nearest, int dev);
int64_t dx_col_alias_train_groups(int64_t Hs, int64_t W, int64_t scale);
cudaError_t configure_dx_col_alias_train(int64_t Hs, int64_t scale, int kh,
                                       bool nearest, bool backward,
                                       cudaStream_t stream, int dev);
cudaError_t launch_dx_col_alias_train(const DxColAliasTrainArgs &args, int kh,
                                    bool backward, cudaStream_t stream);

} // namespace converse2d::half_training
