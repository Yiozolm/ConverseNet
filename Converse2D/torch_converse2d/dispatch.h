#pragma once
#include <ATen/ATen.h>
#include <string>
at::Tensor converse2d_forward(at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                              int64_t, double, const std::string &);

at::Tensor converse2d_nearest_forward(at::Tensor, at::Tensor, at::Tensor,
                                      int64_t, double, const std::string &);

at::Tensor converse2d_nearest_k2_s2(at::Tensor, at::Tensor, at::Tensor,
                                    double, const std::string&);
at::Tensor converse2d_inference_padded_s1(at::Tensor x, at::Tensor weight,
                                          at::Tensor bias, int64_t padding,
                                          const std::string &padding_mode,
                                          double eps);
#ifdef CONVERSE2D_WITH_CUDA
at::Tensor converse2d_training_circular_s1(at::Tensor x, at::Tensor weight,
                                           at::Tensor bias, int64_t padding,
                                           double eps);
at::Tensor converse2d_training_padded_s1(at::Tensor x, at::Tensor weight,
                                         at::Tensor bias, int64_t padding,
                                         const std::string &padding_mode,
                                         double eps);
#endif
