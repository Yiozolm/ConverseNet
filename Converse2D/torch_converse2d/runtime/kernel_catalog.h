#pragma once
// Read-only compiled kernel resource metadata catalog shared by planner/ and
// execution headers. Plain header (no ATen dependency) so both host planners
// and cuFFTDx .cu translation units include it without introducing #include
// cycles between planner/, inference/, and training/half/.
//
// At link time, the .cu translation units under inference/ and training/half/
// provide the definitions of these read-only query functions (lazy
// cudaFuncGetAttributes on plan-cache miss; 0 overhead on cache hit).
#include "mixed_io.h"
#include <cstdint>

#if defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>

namespace converse2d::fixed_filter {

constexpr int64_t kMaxGridY = 65535;

// Row pitch (complex) of the COLUMN / ALIAS half spectrum: W/2+1 rounded up to 8.
int64_t pitch(int64_t w);
int64_t column_groups(int64_t h, int64_t w);

int64_t fused_smem(int64_t h, int64_t w, bool use_taps = true);
int64_t fused_gen_smem(int64_t h, int64_t w);
int64_t fused_mixed_smem(int64_t h, int64_t w, bool use_taps = true);
int64_t loop_half_smem(int64_t h, int64_t w);

bool padded_column_float_supported(int64_t h, int64_t w);
bool padded_column_half_supported(int64_t h, int64_t w);
int64_t padded_column_half_smem(int64_t h, int64_t w);

int64_t column_smem(int64_t h, bool use_taps = true);
bool column_half_supported(int64_t h);
int64_t column_half_smem(int64_t h);

bool alias_supported(int64_t hs, int64_t ws, int64_t scale, bool nearest = false);
int64_t alias_smem(int64_t hs, int64_t ws, int64_t scale, bool nearest = false);
int64_t alias_groups(int64_t hs, int64_t ws, int64_t scale, bool nearest = false);
int64_t alias_column_half_smem(int64_t hs, int64_t ws, int64_t scale, bool nearest);
bool alias_column_half_supported(int64_t hs, int64_t ws, int64_t scale, bool nearest);

struct PaddedColStageAttrs {
    KernelStageAttrs row_r2c;
    KernelStageAttrs col;
    KernelStageAttrs row_c2r;
    int64_t col_groups = 0;
};

KernelStageAttrs fused_mixed_stage_attrs(int64_t h, int64_t w, MixedDtype dtype,
                                         bool use_taps, int kh, bool batch_kernels);
KernelStageAttrs fused_gen_mixed_stage_attrs(int64_t h, int64_t w, MixedDtype dtype,
                                             int kh, bool batch_kernels);
KernelStageAttrs loop_half_stage_attrs(int64_t h, int64_t w);
PaddedColStageAttrs padded_column_stage_attrs(int64_t h, int64_t w, bool scaled);
KernelStageAttrs column_stage_attrs(int dev, int64_t h, bool use_taps, int kh,
                                    bool batch_kernels, bool use_pdl);
KernelStageAttrs column_half_stage_attrs(int dev, int64_t h, int kh);
KernelStageAttrs alias_column_stage_attrs(int dev, int64_t hs, int64_t w,
                                          int64_t scale, bool nearest,
                                          int kh, bool use_pdl);
KernelStageAttrs alias_column_half_stage_attrs(int dev, int64_t hs, int64_t w,
                                               int64_t scale, bool nearest,
                                               int kh);

} // namespace converse2d::fixed_filter

namespace converse2d::inference::polyphase_detail {

struct PolyStageAttrs {
    KernelStageAttrs row_r2c{};
    KernelStageAttrs col_f1{};
    KernelStageAttrs row_c2r{};
    KernelStageAttrs spatial_recon{};
    KernelStageAttrs col_f2b{};
    KernelStageAttrs row_c2r_f2b{};
};

PolyStageAttrs query_stage_attrs(int H, int W, int scale);

} // namespace converse2d::inference::polyphase_detail

namespace converse2d::half_training {

struct AliasTrainStageAttrs {
    KernelStageAttrs col_fwd{};
    KernelStageAttrs col_bwd{};
};

AliasTrainStageAttrs dx_col_alias_train_stage_attrs(int64_t Hs, int64_t scale,
                                                    int kh, bool nearest);

namespace poly_train_detail {

struct PolyTrainStageAttrs {
    KernelStageAttrs row_r2c{};
    KernelStageAttrs row_c2r{};
    KernelStageAttrs col_fwd{};
    KernelStageAttrs col_bwd{};
    KernelStageAttrs spatial_recon{};
    KernelStageAttrs spatial_bwd{};
    KernelStageAttrs build_num_den{};
};

PolyTrainStageAttrs query_stage_attrs(int H, int W, int scale);

} // namespace poly_train_detail

} // namespace converse2d::half_training

#endif // defined(CONVERSE2D_WITH_CUDA) || defined(__CUDACC__)
