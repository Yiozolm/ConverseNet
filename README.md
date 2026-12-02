# ConverseNet — v1.0.0 (CUDA Operator & Model Release)

This repository provides a production C++/CUDA extension (`torch_converse2d`) and optimized PyTorch model integration for **ConverseNet**, preserving checkpoint compatibility with the original upstream models (`Converse-DnCNN`, `Converse-SRResNet`, `Converse-USRNet`). Full build instructions, operator details, and environment controls are documented in [Converse2D/README.md](Converse2D/README.md); numerical budgets and the regression suite are documented in [test/README.md](test/README.md).

## Key Capabilities

- **Half-spectrum CUDA inference (`s = 1, 2, 3` & general scales)**:
  - **cuFFTDx fixed-filter kernels** (`CONVERSE2D_INFERENCE_PATH=fixed`, default): single-pass SMEM fusion for `s = 1` planes (`36²`, `64²`, `100²`, plus occupancy-gated `96²`, `128²`, `128×256`), three-pass column fusion for `s = 1` and alias-coupled `s ∈ {2, 3}` heights, separable 1D PSF taps (`kh ∈ {3, 5, 7}`) with 90° quadrant twiddle symmetry, and wave-aware L2-resident chunk tiling.
  - **Folded spectral pipeline & caches**: bit-exact custom 2D C2R plans, fused `s ∈ {2, 3}` register alias solves, versioned fixed-kernel spectrum caches, compensated pixel-local FP32 nearest-prior `k=2, s=2` inference, and optional `USRNetCUDAGraph` replay.
- **Half-spectrum CUDA training (`CONVERSE2D_TRAINING_PATH=half|half_h1|full`)**:
  - Defaults to the half-spectrum solver (`half`), combining Tier H1 general CUDA kernels with Tier H2 cuFFTDx single-pass SMEM (`ZSplitS1Train`), three-pass column (`ColumnS1Train`), and alias-coupled column (`AliasIndepTrain` / `AliasNearestTrain`) kernels, separable 1D PSF synthesis/adjoints, and in-kernel spatial padding/folding across all four padding modes.
  - Retains the legacy `v0.4.0` full-spectrum fused solver (`full`) with NVRTC cuFFT LTO callbacks and per-device ATen complex-product FMA matching; higher-order derivatives use differentiable ATen fallbacks.
- **Peripheral block fusion (`ConverseBlockAlphaVariant`)**:
  - Zero-transpose NHWC channels-first LayerNorm, 1×1 GEMM + deterministic split-K FP32 pointwise weight gradients (`models/pointwise.py`), exact `erff` GELU layout bridges, fused alpha-residual forward/VJP, Roofline-gated L2 batch slabbing, and optional selective peripheral recomputation (`CONVERSE2D_PERIPHERAL_FUSION`, `CONVERSE2D_PERIPHERAL_RECOMPUTE`, `CONVERSE2D_L2_SLAB_BUDGET`).
- **Strict FP32 contract by default + opt-in FP16/BF16 mixed precision (`CONVERSE2D_AMP_MODE`)**:
  - Default `CONVERSE2D_AMP_MODE=off` enforces strict FP32 public tensors (`complex64` spectra) gated against the frozen FP32 baseline and independent Python FP64 reference (`test/numerical_policy.py`), with fast-math and TF32 disabled.
  - Opt-in `io`, `branch` (recommended: keeps the residual highway and 2D FFT spectral core in FP32 while fusing 16-bit spatial I/O and Tensor Core 1×1 GEMMs with FP32 `wgrad`), and `full` modes enable SM-gated FP16 (`sm_75+`) and BF16 (`sm_80+`) acceleration with `USRNetCUDAGraph` support.
- **Modular layout & verification**:
  - Clean layered C++/CUDA structure (`core/`, `inference/`, `training/half/`, `training/legacy_full/`, `peripheral/`, `reference/`) with checked source/header/binary fingerprints, CPU-only build support (`CONVERSE2D_CPU_ONLY=1`), and 276/276 CUDA regression tests passing with 0 register spills across `sm_75`/`sm_80`/`sm_89`/`sm_120`.

The project description and published results below are from the original upstream work; they are not new performance or convergence measurements for this release.

# [Reverse Convolution and Its Application to Image Restoration](https://www.arxiv.org/abs/2508.09824)

[Xuhong Huang<sup>*</sup>](https://csgeekhuang.github.io/), [Shiqi Liu<sup>*</sup>](https://github.com/Stella-67), [Kai Zhang<sup>†</sup>](https://cszn.github.io/), Ying Tai, Jian Yang, Hui Zeng, [Lei Zhang](http://www4.comp.polyu.edu.hk/~cslzhang/)

Nanjing University, China


___________

* [Motivation](#motivation)
* [Method](#method)
* [Models](#models)
* [Codes](#codes)
* [PSNR results](#psnr-results)
* [Visual results of Converse-DnCNN](#visual-results-of-converse-dncnn)
* [Visual results of Converse-SRResNet](#visual-results-of-converse-srresnet)
* [Visual results of ConverseNet](#visual-results-of-conversenet)
* [Visual results of Converse-USRNet](#visual-results-of-converse-usrnet)



Motivation
----------
Convolution and transposed convolution (often referred to as deconvolution) are fundamental operations in deep neural networks. Convolution is commonly used for feature extraction and spatial downsampling. In contrast, transposed convolution is used to upsample spatial dimensions. Due to this functional relationship, transposed convolution is sometimes described in the literature as a reverse convolution operator. However, it is not the mathematical inverse of convolution. Instead, it performs upsampling by inserting zeros between input elements, followed by a standard convolution. While this interpretation is widely accepted, implementing a reverse convolution operator has received little attention. Notably, popular deep learning frameworks such as PyTorch do not provide native support for such an operator.

<img src="figs/image.png" width="500px"/> 

Method
----------
- We propose a novel depthwise reverse convolution operator as a first-step exploration to effectively reverse the depthwise convolution by formulating and solving a regularized least-squares optimization problem. We thoroughly investigate its kernel initialization, padding strategies, and other critical aspects to ensure its effective implementation.

<img src="figs/algorithm.png" width="400px"/> 


<!-- $$
\mathbf{Y} = (\mathbf{X} \otimes \mathbf{K})\downarrow_{s}.
$$

$$
\mathbf{X} = \mathcal{F}(\mathbf{Y}, \mathbf{K}, s).
$$

$$
\mathbf{X}^\ast = \arg\min_{\mathbf{X}} \left\| \mathbf{Y} - \left( \mathbf{X} \otimes \mathbf{K} \right) \downarrow_{s} \right\|_F^2 + \lambda \left\| \mathbf{X} - \mathbf{X}_0 \right\|_F^2,
$$

$$
\mathbf{X}^\ast = \arg\min_{\mathbf{X}} \left\| \mathbf{Y} - \left( \mathbf{X} \otimes \mathbf{K} \right) \downarrow_{s} \right\|_F^2
$$

$$
\mathbf{X}^{*} = \mathbf{F}^{-1}\!\left(\frac{1}{\lambda}\Big(\mathbf{L} - \overline{\mathbf{F}_K} \odot_{s}\frac{(\mathbf{F}_K\mathbf{L})\Downarrow_{{s}} }{|\mathbf{F}_K|^2\Downarrow_{{s}} +\lambda}\Big)\right)
$$ -->
- Building upon this reverse convolution operator, we integrate it with layer normalization, 1x1 convolution, and GELU activation to form a reverse convolution block, similar to a Transformer block.

<img src="figs/block.png" width="400px"/> 

Models
----------

|Model|# params|
|---|:---:|
|[Converse-DnCNN](model_zoo/converse_dncnn.pth)     | 734,913 |
|[Converse-SRResNet](model_zoo/converse_srresnet.pth)     | 694,208 |
|[ConverseNet](model_zoo/conversenet.pth)     | 243,267 |
|[Converse-USRNet](model_zoo/converse_usrnet.pth)     | 307,091 |


Codes
----------

* [Converse2D](Converse2D/README.md): _Current C++/CUDA operator, installation and API_
* [Release tests](test/README.md): _Numerical regressions, routing and pretrained-model preservation_

* [main_test_converse_dncnn.py](main_test_converse_dncnn.py):  _Code to denoise images by Converse-DnCNN_
* [main_test_converse_srresnet.py](main_test_converse_srresnet.py):  _Code to super-resolve LR images by Converse-SRResNet_
* [main_test_converse_usrnet.py](main_test_converse_usrnet.py):  _Code to super-resolve LR images by Converse-USRNet_


PSNR results
----------

Run [main_test_converse_dncnn.py](main_test_converse_dncnn.py) to produce the following results.

<img src="figs/psnr_dncnn.png" width="500px"/>  
The table shows the number of parameters and average PSNR(dB) results of different models for Gaussian denoising with noise level 25 on Set12 and BSD68 datasets.

Run [main_test_converse_srresnet.py](main_test_converse_srresnet.py) to produce the following results.

<img src="figs/psnr_srresnet.png" width="500px"/>  
The table shows the average PSNR(dB) results of different variants of SRResNet for super-resolution with scale factor 4.

Run [main_test_converse_usrnet.py](main_test_converse_usrnet.py) to produce the following results.

<img src="figs/psnr_usrnet.png" width="500px"/>  
The table shows the average PSNR(dB) results of different methods on Set5, Set14, BSD100 and Urban100 datasets.


Visual results of Converse-DnCNN
----------


|<img src="figs/noisy.png" width="430x"/> |<img src="figs/reverse_23.53.png" width="430x"/>|
|:---:|:---:|
|<i>Image with noise level uniformly ranging from 0 to 50</i>|<i>Denoising result by Converse-DnCNN</i>|

Visual results of Converse-SRResNet
----------

|<img src="figs/downsample.png" width="430x"/> |<img src="figs/SR_reverse.png" width="430x"/>|
|:---:|:---:|
|<i>LR image</i>|<i>Super-resolution result by Converse-SRResNet</i>|

Visual results of ConverseNet
----------

|<img src="figs/img_088_LR_12_output.png" width="430x"/> |<img src="figs/img_088_denoiseconverse_12_output.png" width="430x"/>|
|:---:|:---:|
|<i>Blurred image</i>|<i>Deblurring results by ConverseNet</i>|

Visual results of Converse-USRNet
----------

|<img src="figs/img_022_LR_12_output.png" width="430x"/> |<img src="figs/img_022_standard_12_output.png" width="430x"/>|
|:---:|:---:|
|<i>Blurred image</i>|<i>Deblurring results by Converse-USRNet</i>|



Citation
----------
```
@inproceedings{huang2025reverse,
    title={Reverse Convolution and Its Applications to Image Restoration},
    author={Huang, Xuhong and Liu, Shiqi and Zhang, Kai and Tai, Ying and Yang, Jian and Zeng, Hui and Zhang, Lei},
    booktitle={International Conference on Computer Vision},
    pages={1--10},
    year={2025}
}
```

