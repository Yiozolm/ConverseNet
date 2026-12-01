#pragma once
#include <ATen/ATen.h>
#include <cuda_runtime.h>
// output_scale != 0 multiplies the corrected spectrum by it (folded 1/N).
void launch_inference_scale1(const at::Tensor &y, const at::Tensor &prior,
                             const at::Tensor &kernel, const at::Tensor &denom,
                             const at::Tensor &lambda, at::Tensor &q,
                             at::Tensor &out, int64_t H, int64_t W, int64_t s,
                             bool half, double output_scale,
                             cudaStream_t stream);
void launch_inference_scale2(const at::Tensor &y, const at::Tensor &prior,
                             const at::Tensor &kernel, const at::Tensor &denom,
                             const at::Tensor &lambda, at::Tensor &q,
                             at::Tensor &out, int64_t H, int64_t W, int64_t s,
                             bool half, double output_scale, bool fuse_alias,
                             cudaStream_t stream);
void launch_inference_scale3(const at::Tensor &y, const at::Tensor &prior,
                             const at::Tensor &kernel, const at::Tensor &denom,
                             const at::Tensor &lambda, at::Tensor &q,
                             at::Tensor &out, int64_t H, int64_t W, int64_t s,
                             bool half, double output_scale, bool fuse_alias,
                             cudaStream_t stream);
void launch_inference_generic(const at::Tensor &y, const at::Tensor &prior,
                              const at::Tensor &kernel, const at::Tensor &denom,
                              const at::Tensor &lambda, at::Tensor &q,
                              at::Tensor &out, int64_t H, int64_t W, int64_t s,
                              bool half, cudaStream_t stream);
bool launch_inference_alias_fused_taps(const at::Tensor &y,
                                       const at::Tensor &prior,
                                       const at::Tensor &tab,
                                       const at::Tensor &twid,
                                       const at::Tensor &uz,
                                       const at::Tensor &lambda,
                                       at::Tensor &out, int64_t H, int64_t W,
                                       int64_t s, bool batch_kernels,
                                       int64_t kh, double output_scale,
                                       cudaStream_t stream);
