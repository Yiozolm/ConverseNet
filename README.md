# ConverseNet — v2.1.0 (CUDA Operator & Model Release)

This repository provides a production C++/CUDA extension (`torch_converse2d`) and optimized PyTorch model integration for **ConverseNet**, preserving checkpoint compatibility with the original upstream models (`Converse-DnCNN`, `Converse-SRResNet`, `Converse-USRNet`). Full build instructions, operator details, and environment controls are documented in [Converse2D/README.md](Converse2D/README.md); architecture, math derivations, numerical safety policy, and the live debugging playbook are in [Converse2D/ARCHITECTURE.md](Converse2D/ARCHITECTURE.md); numerical budgets and the regression suite are documented in [test/README.md](test/README.md).

## Key Capabilities

- **Half-spectrum CUDA inference (`s = 1, 2, 3` & general scales)**:
  - **cuFFTDx fixed-filter kernels** (`CONVERSE2D_INFERENCE_PATH=fixed`, default) fuse `s = 1` into one SMEM pass where supported. The three-pass path covers larger `s = 1` shapes—including Stage 2 general padded/unpadded multi-length `s = 1` across 17 factorized lengths (such as `260, 508, 516`) and all four padding modes—and alias-coupled `s = 2, 3`, with separable PSF taps, I/O-dtype-decoupled `df64` spectral safety, and wave-aware L2 tiling under CUDA Graph capture.
  - **Scaled spectra** (`CONVERSE2D_SCALED_SPECTRUM=1|0|force`) apply to mixed-I/O inference with cached `min_lambda >= 1e-5` (prewarmed automatically via `prewarm_min_lambda` in `USRNetCUDAGraph` and supporting fixed `bias/alpha` with dynamic weights). `LoopHalf` stages row- and column-scaled `__half2` in one pass for padded and unpadded `s = 1`, and `ColumnHalf` stages three-pass spectra for `s = 1, 2, 3` (with `sm_90+` 3D TMA and PDL), selected against FP32 spectra by the unified hardware-aware cost model (`planner/cost_model.cpp`) while keeping all FFT butterflies and deconvolution solves in FP32. [Details and measurements](Converse2D/README.md#scaled-spectrum-inference)
  - **Cross-SM zero-cast row FFT & `sm_90+` TMA / PDL**: portable zero-cast 1D cuFFTDx row R2C/C2R (`sm_75`/`sm_80`/`sm_89`, `CONVERSE2D_ROW_CUFFTDX`), Hopper/Blackwell (`sm_90`/`sm_120`) zero-`-lcuda` 3D hardware-swizzled TMA G2S/S2G + 1D TMA Bulk row transforms (`CONVERSE2D_TMA`), occupancy-gated 2-stage `pipe2_postColF` (`CONVERSE2D_TMA_PIPE2`, auto-enabled only when `blk/SM == 1`), Programmatic Dependent Launch (`CONVERSE2D_PDL`), fatbinary TMA decoupling, and direct-store skip for write-only `s ∈ {2, 3}` nearest-prior columns.
  - **Polyphase nearest-prior engine (`s ∈ {2, 3, 4}`)**: low-resolution polyphase solvers (`solvers/polyphase/`) covering FFT-free pixel-local Path A1 (`kh, kw <= 2`, generalized from `k=2, s=2` with valid small-pad elision), SMEM-tiled local Path A2 (`kh, kw <= s`), LR scalar transfer Form 1, and always-safe LR spectral-phase Form 2b (with pure-FP32 `df64` phase refinement), competing against HR alias/spatial solvers under the unified planner (`CONVERSE2D_POLYPHASE=auto|0|form1_hot|form2b`).
  - **Folded M1 compensated pipeline & two-tier decoupled caches**: pure-FP32 `df64` compensated Folded spectral solves (`M1`, inline `df64 |FB|^2`, `df64 lambda`, unrounded `df64 Q`, passing `1760/1760` on `sm_90` and `sm_120` under frozen FP32/FP64 budgets; `CONVERSE2D_INFERENCE_PATH=legacy` and `CONVERSE2D_OTF_PRECISION=0` retain historical `v0.4.0` byte-parity), unified frozen-`GradMode`/`no_grad`/`inference_mode` semantics, snapshot-versioned two-tier decoupled transfer cache (Tier-1 lightweight safety certification metadata + separable tables bounded to `256 MiB`, decoupled from Tier-2 VRAM-proportional `clamp(totalGlobalMem / 16, 256 MiB, 2 GiB)` dense `fb_exact`/$G^T$ payloads), bounded LRU cuFFT plan caches (`256` runtime / `128` callback, cleaned by `clear_cache()` with CUDA Graph lifetime retention), bounded cost-model plan caches (`512` per plan type), and optional `USRNetCUDAGraph` replay (`warmup >= 1` cold-start contract).
- **Half-spectrum & polyphase CUDA training (`CONVERSE2D_TRAINING_PATH=half|half_h1|full`)**:
  - Defaults to the half-spectrum solver (`half`), combining Tier H1 general CUDA kernels (`TapsS1SharedTrain`, `Spatial*Train`) with Tier H2 cuFFTDx single-pass SMEM (`ZSplitS1Train`), three-pass column (`ColumnS1Train` with `sm_90+` 3D TMA), alias-coupled column (`AliasIndepTrain` / `AliasNearestTrain` with zero-sync device-predicated `df64` OTF fallback), and native CUDA/cuFFTDx low-resolution `PolyphaseNearestTrain` (`s ∈ {2, 3, 4}`, Form 1 with chunked backward / activation recomputation or Form 2b, `CONVERSE2D_POLYPHASE_TRAIN`), plus warp-coalesced `df64` OTF synthesis (`math/otf_df64.cu`) with RC3b single-step `forward→backward` `fb_exact` reuse on `s = 1` (`8·kb·kc·H·(W/2+1)` bytes in `AutogradContext`, freed on backward exit, strictly zero cross-step caching of differentiable spectra), separable 1D PSF adjoints, vectorized pure-SMEM halo padding/folding across all four padding modes, BF16x2 packed I/O, 90°/180° vertical twiddle symmetry, and strict IEEE-754 FP32 Knuth TwoSum warp reductions.
  - Retains the legacy `v0.4.0` full-spectrum fused solver (`full`) with NVRTC cuFFT LTO callbacks and per-device ATen complex-product FMA matching; higher-order derivatives use differentiable ATen fallbacks.
- **Pure-NHWC peripheral highway, fused Tensor Core blocks & `cuBLASLt` fusion (`ConverseBlockAlphaVariant` / `MultiConverseBlockAlphaVariant`)**:
  - Stacked-block pure contiguous `[pixels, C]` NHWC residual highway (single entry/exit 32×32 SMEM transpose, outer-loop L2 batch slabbing in inference, fused `AlphaRes + LayerNorm` and exit `AlphaRes + NHWC→NCHW`), Roofline-gated fused Tensor Core inference ops (`Pre`, `Post`, back-to-back `FlashFFN`, `CONVERSE2D_FUSED_TC_BLOCK=auto|on|off`, `mma.sync.aligned.m16n8k16` + `ldmatrix` + `cp.async` on `sm_80+` and `nvcuda::wmma` on `sm_75`, exact `erff` GELU and FP32 accumulators), 128-bit `vec8` (`uint4`) 16-bit NHWC streaming ops, `vec4` exact `erff` GELU layout bridges, per-shape autotuned `cuBLASLt` 1×1 GEMM (`CUBLAS_COMPUTE_32F`, no TF32, empirical ATen fallback across all zero-cast ops, Turing `GELU_BIAS` guard), zero-inline-PTX `<cuda_pipeline_primitives.h>` split-K `pointwise_wgrad`, and optional selective peripheral recomputation (`CONVERSE2D_PERIPHERAL_FUSION`, `CONVERSE2D_CUBLASLT`, `CONVERSE2D_PERIPHERAL_RECOMPUTE`, `CONVERSE2D_L2_SLAB_BUDGET`).
- **Strict FP32 contract by default + opt-in FP16/BF16 mixed precision (`CONVERSE2D_AMP_MODE`)**:
  - Default `CONVERSE2D_AMP_MODE=off` enforces strict FP32 public tensors (`complex64` spectra) gated against the frozen FP32 baseline and independent Python FP64 reference (`test/numerical_policy.py`), with fast-math and TF32 disabled.
  - Opt-in `io`, `branch` (recommended: keeps the residual highway and 2D FFT spectral core in FP32 while fusing 16-bit spatial I/O and Tensor Core 1×1 GEMMs with FP32 `wgrad`), and `full` modes enable SM-gated FP16 (`sm_75+`) and BF16 (`sm_80+`) acceleration with `USRNetCUDAGraph` support.
- **Unified planner & numerical safety (`Route B + Stage 2 + M1 + T2-GS + C3 + C4a + RC3b`)**:
  - Semi-analytical hardware-aware planner (`planner/cost_model.cpp`, zero GPU-name lookup tables) selects solver path, chunking, L2 persistence, and training recomputation from queried CUDA device attributes and link-time kernel resource metadata (`runtime/kernel_catalog.h`), with read-only introspection ops (`_hardware_profile`, `_plan_s1_mixed`, `_plan_alias_mixed`, `_plan_nearest_fp32`, `_nearest_fp32_breakdown`, `_plan_nearest_train`, `_nearest_train_breakdown`, `_nearest_stage_occ`).
  - Condition-aware numerical safety combines `Route B + C4a` (unified pure-FP32 `df64` / FP64 OTF builder and I/O-dtype-decoupled tap safety across fixed, frozen, and dynamic kernels), `M1` (`df64` compensated Folded spectral solve), `C3` (tri-state Tier-1 safety metadata decoupled from VRAM-proportional Tier-2 OTF payload eviction), `T2-GS` (zero-sync predicated `df64` OTF fallback capped to one resident `N_SM × occ` grid-stride wave), and `RC3b` (single-step `s = 1` training `fb_exact` reuse freed at backward exit).
- **Modular layout & verification**:
  - Compact 6-layer acyclic C++/CUDA structure (`math/`, `runtime/`, `planner/`, `solvers/{polyphase,spectral,legacy_full}/`, `peripheral/`, `reference/` — 87 files / 47 translation units, 0 layer/file cycles; see [Converse2D/ARCHITECTURE.md](Converse2D/ARCHITECTURE.md)), checked source/header/binary fingerprints, CPU-only build support (`CONVERSE2D_CPU_ONLY=1`), and primary-target verification on RTX 5060 Ti (`sm_120`, full suite + `1760/1760`) and H200 (`sm_90`, `353` run / `0` fail / `0` error / `1` expected L2-per-SM skip + `1760/1760` + `204/204` Stage 2 matrix at `rc3-full`). Stage 3 (`16-bit SIMT FFT`) remains archived outside production.

## Performance Highlights (`v1.1.0` vs `v1.0.0` & Upstream PyTorch)

End-to-end `ConverseUSRNet` (`5` iterations, `C=64`, `7` blocks, `HR=96×96, s=3`, TF32 disabled):

| GPU (Arch) | Workload | Upstream PyTorch | `v1.0.0` | **`v1.1.0`** | vs `v1.0.0` | vs Upstream |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **RTX 5060 Ti** (`sm_120`) | `B=4` FP32 Infer (Eager / Graph) | `253.7 ms` | `43.34 / 49.22 ms` | **`19.91 / 18.46 ms`** | **`2.18× / 2.67×`** | **`13.7×`** |
| **RTX 5060 Ti** (`sm_120`) | `B=4` FP16 `branch` Infer (Eager / Graph) | `253.7 ms` | `25.60 / 23.56 ms` | **`12.87 / 11.20 ms`** | **`1.99× / 2.10×`** | **`22.6×`** |
| **RTX 5060 Ti** (`sm_120`) | `B=4` FP32 / BF16 `branch` Train (Eager) | OOM (`668.1 ms` ref) | `129.55 / 91.42 ms` | **`75.33 / 58.47 ms`** | **`1.72× / 1.56×`** | **`8.9× / 11.4×`** |
| **NVIDIA H200** (`sm_90`) | `B=4` FP32 / FP16 `full` Infer (Graph) | `39.75 ms` | `9.52 / 5.87 ms` | **`6.93 / 4.01 ms`** | **`1.37× / 1.46×`** | **`5.7× / 9.9×`** |
| **NVIDIA H200** (`sm_90`) | `B=16` FP32 / BF16 `full` Train (Eager) | `764.4 ms` | `95.88 / 77.83 ms` | **`77.96 / 49.43 ms`** | **`1.23× / 1.57×`** | **`9.8× / 15.5×`** |
| **Tesla T4** (`sm_75`) | `B=4` FP32 / FP16 `branch` Infer (Graph) | `457.7 ms` | `127.03 / 62.19 ms` | **`94.04 / 49.81 ms`** | **`1.35× / 1.25×`** | **`4.9× / 9.2×`** |
| **Tesla T4** (`sm_75`) | `B=4` FP32 / FP16 `branch` Train (Eager) | OOM (`1171.1 ms` ref) | `287.31 / 206.30 ms` | **`236.49 / 144.18 ms`** | **`1.21× / 1.43×`** | **`5.0× / 8.1×`** |
| **A100-80GB** (`sm_80`) | `B=4` FP32 / FP16 `branch` Infer (Graph) | `72.98 ms` | `20.92 / 10.50 ms`* | **`15.77 / 7.76 ms`** | — | **`4.6× / 9.4×`** |
| **A100-80GB** (`sm_80`) | `B=16` FP32 / BF16 `branch` Train (Eager) | `900.6 ms` | `198.75 / 145.68 ms`* | **`162.29 / 98.23 ms`** | — | **`5.6× / 9.2×`** |

*\*A100 `v1.0.0` reference was recorded on A100-40GB (`PyTorch 2.11`), while `v1.1.0` and upstream baselines were recorded on A100-80GB (`PyTorch 2.14`). On standalone 16-bit 3-pass `Converse2D` (`512²`/`1024²`/`384²`), `v1.1.0` zero-cast row FFT + TMA accelerates the same hardware by **`1.20–1.86×`** (T4), **`1.38–1.76×`** (A100), **`1.27–1.83×`** (H200), and **`1.32–1.63×`** (5060 Ti).*

### `v1.2.0` Cross-Architecture Scaled-Spectrum & Fused Tensor Core Highlights

Alternating 5-round CUDA-event medians (`CONVERSE2D_SCALED_SPECTRUM=1` auto vs `0` off, FP16 spatial I/O, FP32 FFT/solve, TF32 disabled) plus end-to-end `ConverseUSRNet` CUDA Graph gains (`CONVERSE2D_FUSED_TC_BLOCK=auto` + `CONVERSE2D_SCALED_SPECTRUM=1` vs unfused FP16 `off`):

| GPU (Arch) | `LoopHalf` `s=1` (`196²`) | `ColumnHalf` `s=1` / `alias` (`s=2, 3`) | End-to-End `ConverseUSRNet` Graph | Spills (`STACK/LOCAL`) |
| :--- | :---: | :---: | :---: | :---: |
| **Tesla T4** (`sm_75`) | gated (64 KiB SMEM) | `pad 1024²` **1.06×** · `s2/s3` **1.03–1.29×** | `96² s=3` **1.20×** · `192² s=1` **1.06×** | 1,245 kernels **0 / 0** |
| **A100** (`sm_80`) | gated (`2 CTA/SM`) | `s2/s3 nearest` **1.02–1.07×** (`min 1.00×`) | `96² s=3` **1.16×** · `192² s=1` **1.08×** | 1,245 kernels **0 / 0** |
| **NVIDIA L4** (`sm_89`) | **1.52–1.72×** | gated (`~1.00×`, zero regression) | `192² s=1` **1.65×** (`1.53–1.57×` scaled) | 1,245 kernels **0 / 0** |
| **NVIDIA H200** (`sm_90`) | `USRNet 192²` **1.03×** | `pad 256²` **1.02×** · `s2/s3` **1.00–1.16×** | `96² s=3` **1.05×** · `192² s=1` **1.05×** | 1,197 kernels **0 / 0** |
| **RTX 5060 Ti** (`sm_120`) | **1.28–1.97×** | `1024²` **1.04–1.18×** · `s2/s3` **1.02–1.13×** | `192² s=1` **1.30×** (`1.13–1.18×` scaled) | 1,245 kernels **0 / 0** |

### `v2.0.0` Release Summary (Architecture, Planner & Polyphase)

Major architectural release over `v1.2.0` (`60` commits, `118` files changed):
- **Internal layout & source reorganization (breaking for internal C++ includes)**: flattened `core/`, `inference/`, and `training/` into the 6-layer acyclic tree under `Converse2D/torch_converse2d/` (`87` files / `47` TUs) and added [Converse2D/ARCHITECTURE.md](Converse2D/ARCHITECTURE.md).
- **Unified analytical planner**: replaced heuristic mixed-I/O gating and added constrained strict-FP32 nearest-prior inference/training planners in `planner/` backed by `runtime/kernel_catalog.h`, centralized runtime config (`runtime/config.{h,cpp}`), and 9 read-only diagnostic/introspection ops.
- **Polyphase nearest-prior engine (`s ∈ {2, 3, 4}`)**: added low-resolution inference (Path A1/A2, Form 1, Form 2b) and native CUDA/cuFFTDx training (`PolyphaseNearestTrain` with chunked backward and activation recomputation), including `Converse2D` `s = 4` and `ConvReverseDataNet` dispatch.
- **Numerical safety (`T2-GS + C3 + C4a`)**: removed the legacy `Refine=true` cuFFTDx template set in favor of the unified `df64`/FP64 OTF builder, tri-state FP32 tap-cache safety, and zero-sync occupancy-capped predicated `df64` OTF fallback in `AliasNearestTrain`.
- **Compatibility notes**: public `torch.ops.converse2d` entry points (`forward`, `_nearest_forward`, `_nearest_k2_s2`, `_inference_padded_s1`, cache/graph APIs) and pretrained checkpoints (`Converse-DnCNN`, `Converse-SRResNet`, `Converse-USRNet`) remain compatible. Eight superseded internal `_` peripheral ops (`_alpha_residual_fused`, `_alpha_residual_nhwc_{forward,forward_into,backward}`, `_channel_layernorm_nhwc_{forward_stats,backward,backward_into}`, `_fused_post_ffn_tc_fwd`) were removed as single-block NHWC unified onto `pure_nhwc`.

### `v2.1.0` Release Summary (Stability, Zero-Spill & Function-Level Math Simplifications)

Production release over `v2.0.0` (`20` commits across `afa96d8..98d15da`, preserving the 6-layer 47-TU layout, public APIs, pretrained checkpoints, and strict IEEE-754 FP32 defaults):
- **Numerical safety, Stage 2 padded `s = 1`, two-tier cache & `RC3b` (`acc6185..51b3158`)**: unified `Route B` I/O-dtype-decoupled OTF/tap-safety policy, Stage 2 general padded/unpadded `s = 1` across 17 factorized lengths (`260, 508, 516`, etc.), `M1` pure-FP32 `df64` compensated Folded solve (`1760/1760` on `sm_90` and `sm_120`), two-tier decoupled transfer cache (Tier-1 safety metadata decoupled from VRAM-proportional Tier-2 OTF payloads), `RC3b` intra-step `s = 1` training `fb_exact` reuse (0 B cross-step cache), and non-clean TMA tile fence fix.
- **Five-architecture zero-spill CUDA builds (`d773257..2318703` & `4bc7dbe`)**: removed unused solver helpers and eliminated all remaining register/stack spills (`tap_tables_kernel` `112 B` + `Col1536` `column_filter` `24 B`), achieving **`0` spills (`STACK:0 LOCAL:0 STL:0 LDL:0`)** across all 27 CUDA TUs on all 5 architectures (`3,592/3,592` kernels on `sm_75`/`sm_80`/`sm_89`, `3,544/3,544` on `sm_90`/`sm_120`).
- **10 function-level mathematical simplifications (`24b973c..98d15da`)**: division-free single-modulus coprime `FactorizedColumnFFT` indexing (`S1`), quarter-period twiddle symmetry in `half_c2c_padded_rows` (`S8`), antipodal polyphase `R_den` lag halving (`S6.2`), hoisted column twiddle `tw1` & `S >= 3` dead-branch pruning (`S6.3a/b`), zero-low-word `Df64` elimination & mirror-conjugate reuse (`S4a`), shared `2^±64`-rescaled single `Df64` reciprocal across complex quotients (`S4b`), Sterbenz-stable closed-form `s = 1` shared-prior backward `kx(1 - kx) - ky²` improving `db` accuracy by **`56×–2,845×`** near $K \approx 1$ (`S2`), quarter-turn Chebyshev harmonic forward/transpose butterflies (`S5`), horizontal conjugate pair folding in `tap_tables_kernel` (`S3.1`), and decoupled $S \le 3$ polyphase backward harmonic products (`S6.1`). On `sm_90`, these cut **`>100,984`** static SASS instructions and drop `padded_columns<516>` from `254 → 168` registers (`-86`), doubling SM occupancy to `2 CTAs/SM`.

Cross-architecture verified highlights (`CUDA 13.0`, TF32 & fast-math disabled, default dispatch):

| GPU (Arch) | Spills (`v2.0 → v2.1`) | Math-Simp ABBA (`2318703 → v2.1`) | `ConverseUSRNet s=2 256→512` (`p=516`, Graph) | Standout `s = 1` / Operator Gains (`2318703 → v2.1`) |
| :--- | :---: | :---: | :--- | :--- |
| **Tesla T4** (`sm_75`) | `3 → 0` (`3,592` kernels) | Op **1.012×** · E2E **1.114×** | FP32 **1.76×** (`1761→1003 ms`) · FP16 **2.40×** (`1390→579 ms`, `-519 MiB`) vs `v2.0` | `Padded 300/520/516` **1.32× / 1.18× / 1.14×** · `Cold taps 128` **1.09×** · `ColS1Bwd 516` **1.05×** |
| **A100-40GB** (`sm_80`) | `3 → 0` (`3,592` kernels) | Op **1.137×** · E2E **1.245×** | FP32 **1.38×** (`250→181 ms`, `-454 MiB`) · FP16 **1.60×** (`188→118 ms`, `-519 MiB`) vs `v2.0` | `Padded 516/300` **2.10× / 1.62×** · `Cold taps 128` **1.27×** · `Folded M1` **1.13×** · `105/105` core tests OK |
| **NVIDIA L4** (`sm_89`) | `3 → 0` (`3,592` kernels) | Op **1.075×** · E2E **1.116×** | FP32 **2.25×** (`1134→505 ms`, `-571 MiB`) · FP16 **3.40×** (`882→260 ms`, `-587 MiB`) vs `v2.0` | `Padded 516/300` **1.96× / 1.41×** · `Cold taps 128` **1.15×** · `AliasIndep 256 k=7` **1.09×** |
| **NVIDIA H200** (`sm_90`) | `1 → 0` (`3,544` kernels) | Op **1.089×** · E2E **1.197×** | FP32 **1.44×** (`116.5→80.9 ms`, `-454 MiB`, **1.49×** Eager) vs `2318703` | `Padded 516` **1.73× / 1.81× (`k=7`)** · `300` **1.41×** · `Cold taps 128` **1.25×** · `ColS1Bwd 516` TMA **1.065×** |
| **RTX 5060 Ti** (`sm_120`) | `1 → 0` (`3,544` kernels) | Per-commit ABBA + `354/354` OK | FP32 **2.03×** (`756→372 ms`) · FP16 **2.64×** (`599→227 ms`) (`v2.0 → 2318703`) | `Form 2b cold s=3` **1.20×** · `Cold taps 128` **1.15×** · `ZSplitBwd 64` **1.11×** · `Form 2b bwd s=3` **1.07×** |

The project description and published PSNR results below are from the original upstream work; they are not new convergence measurements for this release.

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
* [Architecture & 15-min debugging guide](Converse2D/ARCHITECTURE.md): _Mathematical derivations, 6-layer layout, `T2-GS + C3 + C4a` safety policy, cost model, cache lifecycle, and debugging playbook_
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

