# Converse2D Architecture & Live Debugging Guide

**Frozen baseline:** `T2-GS + C3 + C4a` (algorithm frozen at `frozen/t2-gs-16e914d`, commit `16e914d`; compact 6-layer layout merged into `main` without behavioral edits).
**Target architectures:** primary `sm_90` (H200) and `sm_120` (RTX 5060 Ti); optional compatibility targets `sm_75` (T4), `sm_80` (A100, follow-up post-merge measurement pending capacity), and `sm_89` (L4), plus CPU-only builds (`CONVERSE2D_CPU_ONLY=1`).

`torch_converse2d` solves regularized 2D depthwise reverse convolution strictly in IEEE-754 FP32 (`complex64` spectra, no `--use_fast_math`, no TF32), with opt-in FP16/BF16 spatial I/O (`CONVERSE2D_AMP_MODE`). All solver kernels are general, theory-driven, and contain no architecture-specific lookup hacks or inline PTX.

---

## 1. Compact Six-Layer Directory Layout

`Converse2D/torch_converse2d/` holds **87 files** (`__init__.py` + 86 C++/CUDA files: 20 host `.cpp` + 27 CUDA `.cu` = 47 translation units with unique basenames, enforced by `test/test_build_layout.py`). Fused CUDA kernels, forward drivers, and backward/autograd definitions remain co-located by **mathematical algorithm family** under `solvers/` instead of splitting `backend/` and `autograd/` across separate trees.

```text
Converse2D/torch_converse2d/
├── __init__.py                         # Python package loader (exports torch.ops.converse2d)
├── converse2d.cpp                      # TORCH_LIBRARY bindings & diagnostic ops
├── dispatch.{h,cpp}                    # Input validation & top-level routing
│
├── math/                               # (7) Pure cross-solver math primitives & OTF synthesis
│   ├── common.h                        # CONVERSE_DISPATCH_FP32, alias_mean, full_spectrum
│   ├── compensated_math.cuh            # IEEE-754 pure-FP32 df64 (~48-bit) arithmetic & twiddles
│   ├── fp32_math.{cuh,cu}              # TwoSum warp reductions, eval_taps, single-TU safety check (6 inst.)
│   ├── otf_df64.{h,cu}                 # Unified C4a df64/FP64 OTF builder + T2-GS predicated grid-stride
│   └── spectrum_storage.cuh            # Row/column-scaled __half2 spectrum encoding
│
├── runtime/                            # (15) Hardware, cuFFT/L2, caches, config, shared cuFFTDx/TMA
│   ├── config.{h,cpp}                  # Centralized env-var parser (incl. internal_diagnostic)
│   ├── runtime.{h,cpp}                 # HardwareProfile, L2 tiling/persistence, bounded cuFFT LRU cache
│   ├── cache.{h,cpp}                   # Snapshot-keyed spectra/transfer/min_lambda & graph-owned scopes
│   ├── mixed_io.{h,cuh,cu}             # SM-gated FP16/BF16 I/O traits & layout helpers
│   ├── kernel_catalog.h                # Plain read-only resource metadata (breaks planner->solvers cycle)
│   ├── cufftdx_tma.cuh                 # Cached device attrs, occupancy, zero-(-lcuda) 3D TMA helpers
│   ├── cufftdx_row_tma.{h,cu}          # Shared zero-cast 1D row R2C/C2R (portable & TMA Bulk)
│   ├── cufftdx_s1.cuh                  # Shared cuFFTDx block FFT templates & query_stage_attrs
│   └── cufftdx_alias.cuh               # Shared s in {2,3} alias-coupled column block traits
│
├── planner/                            # (4) Unified problem descriptors, numerical policy & cost model
│   ├── problem.h                       # S1/Alias/NearestFp32/NearestTrain problem & plan structs
│   ├── numerical_policy.h              # Unified condition-aware error thresholds
│   └── cost_model.{h,cpp}              # Hardware-aware semi-analytical planner & plan cache (512 LRU)
│
├── solvers/                            # (38) Algorithm families (kernels + forward + backward together)
│   ├── polyphase/                      # (9) s in {2,3,4} nearest-prior FFT-free & low-res LR solvers
│   │   ├── polyphase_common.cuh        # Shared horizontal phase & stage-attr helpers
│   │   ├── polyphase_shared.{h,cu}     # Shared polyphase row/recon kernels (infer + train)
│   │   ├── polyphase_inference.{h,cpp} # Path A1/A2, Form 1 Hot, Form 2b Cold dispatch & cache
│   │   ├── polyphase_kernels.cu        # Inference Path A1/A2 & Form 1/2b CUDA kernels
│   │   ├── polyphase_train.{h,cpp}     # PolyphaseNearestTrain autograd & Form 1/2b selector
│   │   └── polyphase_train_kernels.cu  # Training Form 1/2b forward/backward CUDA kernels
│   ├── spectral/                       # (24) Half-spectrum s=1 & s in {2,3} alias/folded/spatial
│   │   ├── cufftdx_infer.h             # Internal declarations for inference cuFFTDx kernels
│   │   ├── cufftdx_inference.{h,cpp}   # Fixed-filter driver & C3 tri-state tap cache
│   │   ├── cufftdx_infer_s1_{fused,fused_mixed,padded_large,column}.cu
│   │   ├── cufftdx_infer_alias_column.cu
│   │   ├── otf_cache.cpp               # Cached/ephemeral full/half-spectrum OTF (calls C4a)
│   │   ├── psf_tables.cu               # Separable tap & transfer-table synthesis
│   │   ├── spectral_inference.{h,cu}   # General folded/legacy half-spectrum CUDA kernels
│   │   ├── cufftdx_train.h             # Internal declarations for training cuFFTDx kernels
│   │   ├── train_ops.cuh               # Shared training spectral/padding device helpers
│   │   ├── cufftdx_train_s1_{fused,column}.cu
│   │   ├── cufftdx_train_s1_fused_mixed{.cuh,_fp16.cu,_bf16.cu}
│   │   ├── cufftdx_train_alias_column.cu  # AliasIndepTrain & T2-OTF AliasNearestTrain kernels
│   │   ├── half_psf_kernels.cu         # Training PSF prep & separable tap/bias adjoints
│   │   ├── half_spectral_kernels.cu    # General Tier-H1 half-spectrum forward/backward kernels
│   │   └── half_training.{h,cpp}       # Autograd Functions & training entry dispatch
│   └── legacy_full/                    # (5) Isolated v0.4.0 full-spectrum training baseline
│       ├── fft_callbacks.{h,cpp}       # NVRTC cuFFT LTO callbacks (128-entry LRU cache)
│       ├── full_kernels.cu             # ATen-matched complex FMA-pairing kernels
│       └── full_training.{h,cpp}       # Full-spectrum training fallback (`CONVERSE2D_TRAINING_PATH=full`)
│
├── peripheral/                         # (17) Isolated NHWC highway, LayerNorm, GELU, cuBLASLt, TC FFN
└── reference/                          # (2)  CPU reference (`cpu_reference.{h,cpp}`)
```

### Verified Acyclic Dependency Graph (0 Layer Cycles, 0 File Cycles)

```text
(root: converse2d.cpp, dispatch.{h,cpp})
  ├──► solvers/     (polyphase, spectral, legacy_full)
  │      ├──► planner/
  │      │      └──► runtime/ ──► math/
  │      ├──► runtime/ ─────────► math/
  │      └──► math/
  ├──► planner/ ───► runtime/ ──► math/
  ├──► runtime/ ───► math/
  ├──► peripheral/ ► runtime/            [isolated]
  └──► reference/ ─► math/                 [isolated]
```

- `math/` is a strict leaf layer (**0** outgoing `#include` edges).
- `planner/` never includes `solvers/`; it reads compiled kernel resource metadata (threads, registers, static/dynamic SMEM) through link-time functions declared in `runtime/kernel_catalog.h` and defined by each `.cu` TU.
- Inside `solvers/`, `polyphase/` and `spectral/` keep 3 cross-family fallback header edges (`polyphase_inference.cpp -> cufftdx_infer*.h`, `polyphase_train.cpp -> half_training.h`, `half_training.cpp -> polyphase_train.h`) with **0 file-level cycles**.
- Build integration: `Converse2D/build_config.py` enumerates `HOST_SOURCES` (20) and `CUDA_SOURCES` (27) explicitly and computes the transitive quoted-include closure (`dependency_names()`, 86 CUDA / 50 CPU files). `Converse2D/setup.py` and `test/extension_loader.py` both consume `build_config.py`; `Converse2D/MANIFEST.in` recursively includes `*.h *.cuh *.cpp *.cu`.

---

## 2. Mathematical Derivations

### 2.1 Regularized Reverse Convolution Objective

Given a low-resolution (LR) observation $Y \in \mathbb{R}^{B \times C \times H \times W}$, depthwise kernel $K \in \mathbb{R}^{K_b \times K_c \times k_h \times k_w}$ ($K_b \in \{1, B\}$, $K_c \in \{1, C\}$), stride/scale $s \ge 1$ ($H_s = sH$, $W_s = sW$), prior $X_0 \in \mathbb{R}^{B \times C \times H_s \times W_s}$, and regularization parameter $\lambda_c = \sigma(\text{bias}_c - 9) + \varepsilon$ ($\varepsilon > 0$):

$$X^* = \arg\min_{X \in \mathbb{R}^{H_s \times W_s}} \left\| Y - (X \otimes K)\downarrow_s \right\|_F^2 + \lambda \left\| X - X_0 \right\|_F^2,$$

where $\otimes$ denotes circular convolution with $K$ centered at $(\lfloor k_h/2 \rfloor, \lfloor k_w/2 \rfloor)$ (rolled to origin) and $\downarrow_s$ denotes decimation by $s$ starting at $(0, 0)$.

### 2.2 Spectral Normal Equations & Block-Alias Decoupling

Let $\mathbf{F}$ be the unnormalized 2D DFT on $H_s \times W_s$, $F_B = \mathbf{F}(K)$, $F_Y = \mathbf{F}_{\text{LR}}(Y)$, and $F_{X_0} = \mathbf{F}(X_0)$. By the decimation theorem, downsampling aliases each LR frequency $(h, w) \in [0, H) \times [0, W)$ with the $s^2$ HR frequencies $\Omega(h, w) = \{(h + d_i H,\; w + d_j W) : 0 \le d_i, d_j < s\}$. Because $X \in \mathbb{R}^{H_s \times W_s}$, all spectra obey Hermitian symmetry $F[-u, -v] = \overline{F[u, v]}$, so only the half-spectrum $v \in [0, W_s/2]$ is stored.

Define the alias-average operator $(A \Downarrow_s)(h, w) = \frac{1}{s^2} \sum_{(u, v) \in \Omega(h, w)} A(u, v)$, and let $\odot_s$ denote $s \times s$ periodic tiling from $H \times W$ to $H_s \times W_s$. Applying the Sherman–Morrison / Woodbury identity on each independent $s^2$-element alias group yields:

$$L = \overline{F_B} \odot_s F_Y + \lambda F_{X_0}, \qquad D = \left(|F_B|^2 \Downarrow_s\right) + \lambda,$$

$$F_{X^*} = \frac{1}{\lambda}\left(L - \overline{F_B} \odot_s \frac{(F_B L) \Downarrow_s}{D}\right) = F_{X_0} + \overline{F_B} \odot_s \frac{F_Y - (F_B F_{X_0}) \Downarrow_s}{D}.$$

- The **second (residual/correction) form** cancels $1/\lambda$ analytically, avoiding overflow as $\lambda \to \varepsilon \approx 10^{-8}$.
- For **`s = 1`**: $\Omega(h, w) = \{(h, w)\}$ is a singleton, so $F_{X^*} = F_{X_0} + \overline{F_B} (F_Y - F_B F_{X_0}) / (|F_B|^2 + \lambda)$.

### 2.3 Explicit Nearest-Prior & Polyphase Decomposition ($s \in \{2, 3, 4\}$)

When $X_0 = \text{upsample\_nearest}(Y, s)$, write the HR grid in $s^2$ polyphase sub-bands $p = (r_0, c_0) \in \{0, \dots, s-1\}^2$, with $X_p[m, n] = X[sm + r_0, sn + c_0]$ and prior $(X_0)_p[m, n] = Y[m, n]$. Circular convolution + decimation reduces strictly to an **LR** $H \times W$ system:

$$(X \otimes K)\downarrow_s = \sum_{p} X_p \otimes_{\text{LR}} K_p,$$

so the HR residual reduces to a single LR complex scalar $Q(\omega)$ per LR frequency $\omega = (h, w)$:

$$Q(\omega) = \frac{1 - \hat{S}(\omega)}{\hat{D}(\omega) + \lambda}\, F_Y(\omega), \qquad \hat{S}(\omega) = \sum_p \hat{K}_p(\omega), \qquad \hat{D}(\omega) = \sum_p |\hat{K}_p(\omega)|^2,$$

$$F_{X_p^*}(\omega) = F_Y(\omega) + \overline{\hat{K}_p(\omega)}\, Q(\omega),$$

cutting FFT grid size by $s^2$ ($4\times$ for $s=2$, $9\times$ for $s=3$). This gives four specialized regimes:

| Regime | Condition | Mathematical Mechanism |
| :--- | :--- | :--- |
| **Path A1** (FFT-free) | $s \in \{2,3,4\}$, $k_h \le 2,\; k_w \le 2$, normal-range FP32 $\varepsilon$ | Every active polyphase tap has offset $(0, 0)$ (no spatial shift). $K_p$ are scalars; $X^*[sm+r_0, sn+c_0] = (1 + c_{r_0, c_0}) Y[m, n]$ computed with per-block 49-bit `df64` coefficients and 0 FFTs. Valid small padding is elided. |
| **Path A2** (local) | $s \in \{2,3,4\}$ (effectively $s \in \{3,4\}$), $k_h \le s,\; k_w \le s$ with $k_h > 2$ or $k_w > 2$, normal-range FP32 $\varepsilon$, $BC \le 65535$ | All active polyphase tap offsets lie in $\{0, 1\}^2$. General 2D SMEM-tiled neighborhood-dependent FFT-free kernel (`polyphase_kernels.cu`); retains explicit padding. |
| **Form 1** (LR scalar $G$) | `err_f1 <= 1e-6` | Caches single LR complex transfer $G(\omega) = \frac{1 - \hat{S}(\omega)}{\hat{D}(\omega) + \lambda}$ (or `num, dhat` in training), runs **1** LR R2C + **1** LR C2R, then reconstructs $X^* = X_0 + q \otimes^T K$ spatially in `polyphase_shared.cu`. |
| **Form 2b** (LR phase) | Always safe fallback | Never multiplies $Q$ back through spatial FP32 reconstruction when $\|q\|$ cancels against $Y$; instead evaluates all $s^2$ phases spectrally with 49-bit `df64` refinement, then performs LR C2R per phase chunk. |

On the **HR alias-coupled** path (`AliasNearestTrain` / `fixed_filter_alias_nearest`), nearest-upsampling satisfies $F_{X_0}(u, v) = U_z(u) U_z(v) F_Y(h, w)$ where $U_z(\xi) = \sum_{r=0}^{s-1} e^{-2\pi i r \xi / N_s}$, eliminating the HR prior buffer and its row R2C transform.

### 2.4 Separable `df64` OTF Synthesis (`math/otf_df64.cu`)

For $k_h k_w \le 64$ and $H_s, W_s \le 2^{22}$, the 2D OTF factors into two 1D steps:

$$R[a, u] = e^{-2\pi i u (a - \lfloor k_h/2 \rfloor) / H_s}, \quad S[k_{bc}, a, v] = \sum_{b=0}^{k_w - 1} K[k_{bc}, a, b]\, e^{-2\pi i v (b - \lfloor k_w/2 \rfloor) / W_s},$$

$$F_B[k_{bc}, u, v] = \operatorname{fl}_{32}\!\left(\sum_{a=0}^{k_h - 1} R[a, u]\, S[k_{bc}, a, v]\right).$$

Both $R$, $S$, and the accumulation run in pure-FP32 double-float (`Df64`, ~48-bit mantissa via Knuth `TwoSum` + FMA `TwoProd`), avoiding 1/64-rate FP64 pipelines on consumer GPUs (`sm_75`, `sm_89`, `sm_120`). For $k_h k_w > 64$, `build_otf_and_lam` falls back to FP64 `pad + roll + rfft2` rounded once to `complex64`.

### 2.5 First-Order Adjoints (VJP)

Because $L(X) = (X \otimes K)\downarrow_s$ and the regularizer are linear-quadratic in $X$, implicit differentiation of the normal equations $H X^* = r$ (where $H = L^T L + \lambda I$ is symmetric positive definite) gives the adjoint state $Z$ solving the **same** spectral operator on incoming gradient $G = \partial \mathcal{L} / \partial X^*$:

$$H Z = G \implies F_Z = \frac{1}{\lambda}\left(F_G - \overline{F_B} \odot_s \frac{(F_B F_G) \Downarrow_s}{D}\right),$$

followed by residual accumulation for $\partial \mathcal{L}/\partial Y$ (projection of $F_B F_Z$), $\partial \mathcal{L}/\partial X_0$ ($\lambda Z$), $\partial \mathcal{L}/\partial K$ (separable vertical tap adjoint + inverse horizontal DFT), and $\partial \mathcal{L}/\partial \text{bias}_c = \sigma'(b_c - 9) \langle X_0 - X^*, Z \rangle_c$. Accumulation precision for $\partial \mathcal{L}/\partial \text{bias}_c$ differs by solver family:

- **Tier H2 cuFFTDx (`ZSplitS1Train`, `ColumnS1Train`, `AliasIndepTrain`, `AliasNearestTrain`):** inner-loop per-thread and block reductions use strict IEEE-754 compensated FP32 Knuth `TwoSum` (`two_sum_f32` / `warp_reduce_two_sum_f32` in `math/fp32_math.cuh`), writing `double` per-block `grad_lam_partials` at `tid == 0` (`warp0_finalize_two_sum_f32`); cross-block reduction and $\sigma'(b_c - 9)$ scaling run in `double` inside `solvers/spectral/half_psf_kernels.cu::dx_train_finalize_both_kernel`, rounding once to FP32.
- **Tier H1 half-spectrum (`TapsS1SharedTrain`, `SpatialSelfOrNearestTrain`, `SpatialIndepTrain`, `HalfSolve`):** per-thread accumulation and block reduction run directly in `double` (`half_spectral_kernels.cu::block_reduce_gd256` with `__shared__ double s_gd[256]`, or `gd64.sum` in `HalfSolve`), followed by `double` finalization and $\sigma'(b_c - 9)$ scaling (`dx_train_finalize_both_kernel`, `psf_adjoint_v_and_bias_kernel`, or ATen `bias.to(at::kDouble)` for `HalfSolve`).
- **Polyphase training (`PolyphaseNearestTrain`, Form 1 & Form 2b):** per-thread `dlam_acc` and column reductions run in `double` with `double` `atomicAdd` into `dlam_buf`, finalized in `double` by `poly_train_finalize_db_kernel` (`solvers/polyphase/polyphase_train_kernels.cu`).
- **Isolated legacy full-spectrum (`CONVERSE2D_TRAINING_PATH=full`):** reduces `at::real(gd)` via `at::sum_to` in the input dtype (FP32) through ATen autograd (`solvers/legacy_full/full_training.cpp`).

Higher-order derivatives (`at::GradMode::is_enabled()` inside `backward`) delegate to differentiable ATen `spatial_half_reference`.

---

## 3. Unified Execution Flow

Every call follows one conceptual chain:

```text
PyTorch API (converse2d.cpp)
  ──► Problem Validation & Mode Split (dispatch.cpp)
  ──► Problem Description (planner/problem.h)
  ──► Numerical Eligibility Gate (planner/numerical_policy.h)
  ──► Hardware-Aware Cost Model (planner/cost_model.cpp)
  ──► Execution Plan (path, chunk, L2 persistence, recompute)
  ──► CUDA Execution (solvers/{polyphase,spectral,legacy_full})
```

### 3.1 Public Entry Points & Dispatch (`dispatch.cpp`)

| Op (`torch.ops.converse2d.*`) | CUDA Differentiable (`GradMode` on & any `requires_grad`) | CUDA Non-Differentiable | CPU / Higher-Order |
| :--- | :--- | :--- | :--- |
| `forward(x, x0, w, b, s, eps, "v7")` | `half_training::spatial` (default) or `full_training::spatial` (`full`) | `fixed_filter` (`s=1, x==x0`) / `fixed_filter_alias` (`s=2,3`) → Folded pipeline (frozen `GradMode` stays `Legacy`) | `reference::spectral` (CPU train uses full FFT) |
| `_nearest_forward(x, w, b, s, eps, "v7")` | `half_training::nearest_spatial` (`s in {2,3,4}`) | **D1 rule:** all-frozen `GradMode` with `s >= 2` is upgraded to safe `no_grad` inference semantics → `polyphase_nearest` → `fixed_filter_alias_nearest` → Folded with `precise_otf=true` | `upsample_nearest2d` + `forward` |
| `_nearest_k2_s2(x, w, b, eps, "v7")` | `upsample_nearest2d` + `forward` | Unified Polyphase Path A1 `<2,2,2>` (normal-range FP32 `eps`) | `upsample_nearest2d` + `forward` |
| `_inference_padded_s1(x, w, b, pad, mode, eps)` | `pad` + `forward` | `fixed_filter_padded_s1` → `pad` + `forward` + `slice` | `pad` + `forward` + `slice` |
| `_training_{circular,padded}_s1(...)` | `ZSplitS1Train` → `ColumnS1Train` → `TapsS1SharedTrain` → `spatial` (or `full`) | Rejected (`TORCH_CHECK`) | CUDA only |

### 3.2 `s in {2, 3, 4}` Nearest-Prior Training (`half_training::nearest_spatial`)

1. `polyphase_nearest_train` queries `planner::plan_nearest_train` and compares:
   - `PolyphaseNearestTrain` (`Form 1` with `SaveAll`/`RecomputeYZ`/`RecomputeAll`, or `Form 2b`),
   - `AliasNearestTrain` (HR row cuFFT + cuFFTDx alias-coupled column, `s in {2, 3}`, `kh in {3, 5, 7}`, `kh*kw <= 64`),
   - `SpatialSelfOrNearestTrain` (HR cuFFT + Tier-H1 fused half-spectrum + C4a OTF),
   - `AtenHalfSolve` fallback (when shape is outside `safe_nearest_spatial_shape`).
2. In eager `Auto` mode when `Form 1` is candidate, Stage-1/2 checks `(err_est, err_hr)` via a single 2-float kernel:
   - `err_est <= 1e-6` → `PolyphaseNearestTrain` (Form 1, reusing prebuilt `num, dhat`).
   - Otherwise if `AliasNearest` wins and `err_hr <= 1e-5` → returns to `nearest_spatial` with `alias_pre_verified = (err_hr * 2^24 <= 1e-5)`.
   - Otherwise `SpatialNearest` or `Polyphase Form 2b`.
3. Under **CUDA Graph capture**, `AliasNearestTrain` remains eligible (0 sync via `T2-OTF`); `Polyphase` skips the blocking gate and picks the safe Form 2b path if Polyphase wins.

### 3.3 Runtime Environment Switches (`runtime/config.h`)

All production switches are centralized in `runtime/config.{h,cpp}` (16 total `std::getenv` calls across the repo, including 3 in isolated `peripheral/` and `solvers/legacy_full/`):

- **Cached on first use:** `CONVERSE2D_INFERENCE_PATH` (`fixed|folded|legacy`), `CONVERSE2D_TRAINING_PATH` (`half|half_h1|full`), `CONVERSE2D_PDL` (`1|0`).
- **Dynamic per call:** `CONVERSE2D_AMP_MODE` (`off|io|branch|full`), `CONVERSE2D_SCALED_SPECTRUM` (`1|0|force`), `CONVERSE2D_TMA` (`1|0`), `CONVERSE2D_TMA_PIPE2` (`auto|0|force`), `CONVERSE2D_ROW_CUFFTDX` (`auto|0|portable|force`), `CONVERSE2D_POLYPHASE` (`auto|0|form1_hot|form2b`), `CONVERSE2D_POLYPHASE_TRAIN` (`auto|0|1|form1|form2b`), `CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE` (`auto|0|1|2`, where `2 = RecomputeAll` is explicit low-VRAM and excluded from auto), `CONVERSE2D_ALIAS_COLUMN_TRAIN` (`1|0`).
- **Internal diagnostic (`config::internal_diagnostic`, non-API):** `CONVERSE2D_POLYPHASE_CHUNK`, `CONVERSE2D_POLYPHASE_TRAIN_CHUNK_FWD`, `CONVERSE2D_POLYPHASE_TRAIN_CHUNK_BWD`, `CONVERSE2D_OTF_PRECISION` (`0=fp32, 1=df64, 2=fp64`).
- **Isolated subsystems:** `CONVERSE2D_CUBLASLT` (`peripheral/pointwise_lt.cpp`), `CONVERSE2D_FFT_CALLBACKS` (`solvers/legacy_full/fft_callbacks.cpp`), `CONVERSE2D_PRODUCT_PATTERN` (`solvers/legacy_full/full_kernels.cu`).

---

## 4. Numerical Safety Policy (`T2-GS + C3 + C4a`)

Track B eliminated the legacy 150 `Refine=true` cuFFTDx templates, `tab_lo/twid_lo` tables, `eval_taps_df64_stream`, the redundant `M/4` guard, and the `M/16` empirical switch, converging on **three unified mechanisms**:

### 4.1 `C4a`: Unified High-Precision OTF Builder (`math/otf_df64.{h,cu}`)

- `build_otf_and_lam` provides one shared OTF + `lam` implementation for inference (`otf_cache.cpp`, `psf_tables.cu`) and training (`half_psf_kernels.cu`): `df64` separable for `kh * kw <= 64`, FP64 `rfft2` for larger kernels.

### 4.2 `C3`: Tri-State FP32 Tap-Cache Safety (Inference)

In `runtime/cache.h` and `solvers/spectral/cufftdx_inference.cpp`:
- `check_alias_taps_safe_kernel<SCALE, KH>` (instantiated once in `math/fp32_math.cu` for `SCALE in {2,3}, KH in {3,5,7}` = 6 kernels) flags an alias group as unsafe iff any `M_max`, `lam`, or `den` is non-finite, or:
  $$D + \sqrt{P} < \frac{M_{\max}}{64} \qquad (\text{\texttt{kTapsCheckRatio}} = 2^{-6}),$$
  writing `needs_df64` via warp-leader `atomicOr` (`VOTEU.ANY + REDUX.OR + REDG.E.OR.STRONG.GPU`, 0 non-atomic `STG`). The former `M/4` check is mathematically redundant for `s <= 16` (`FN = 0` in IEEE-754 binary32 RNE, conservative-only FP for `M_max <= 0x1.bb67aep-73`).
- `TransferEntry::fp32_safety` stores a tri-state flag (`kTapSafetyUnverified = 0`, `Safe = 1`, `Unsafe = -1`), and `TransferKey` includes `device` so entries from different dtypes/devices cannot cross-contaminate:
  - FP16/BF16 calls admit `Unverified` entries without triggering FP32 gating; a subsequent FP32 call verifies outside capture (or returns empty during capture) before using it.
  - Failed FP32 checks admit a lightweight rejected sentinel (`Unsafe`, omitting `tab`) outside capture so repeated calls skip re-verification; FP16/BF16 may upgrade the sentinel in-place while preserving `Unsafe`.
  - `pre_verified = true` (from `polyphase_inference.cpp`) sets `reject_if_unsafe = true` and **never** forges `Safe`.
  - All lookups return `Tensor` handles **by value** under `cache_mutex` (no raw pointer escapes).

### 4.3 `T2-OTF` + `T2-GS`: Zero-Sync Predicated Training Fallback & Grid-Stride Cap

In `solvers/spectral/half_training.cpp` and `cufftdx_train_alias_column.cu`:
1. In `AliasNearestTrain::forward`, unless `pre_verified == true`, `dx_train_prepare_taps` runs `check_alias_taps_safe_kernel` and writes a 4-byte device tensor `needs_df64` (saved in `ctx->save_for_backward`). **No D2H `.item<int>()` sync occurs.**
2. `build_otf_df64_if(weight, Hs, Ws, needs_df64)` launches the three `otf_df64.cu` kernels with `pred = needs_df64.const_data_ptr<int>()`; each kernel returns immediately when `pred && __ldg(pred) == 0`.
3. `col_alias_train_{fwd,bwd}_kernel` reads one warp-uniform boolean `use_fb = Nearest && needs_df64 && __ldg(needs_df64) != 0`. When `use_fb` is true, it skips `tab` SMEM loads and reads `fb_exact` directly using Hermitian conjugate symmetry (`u_m = (Hs - u) % Hs`, conjugating mirrored columns).
4. **`T2-GS` occupancy cap (`predicated_otf_grid`):** To eliminate GigaThread empty-CTA retire latency when `flag == 0` on large grids (e.g., 32,896–65,792 CTAs), `build_otf_df64_if` caps `otf_from_pair_kernel` to **one resident wave** when `pred != nullptr`:
   $$G_{\text{cap}}(\text{dev}) = N_{\text{SM}} \times \text{cudaOccupancyMaxActiveBlocksPerMultiprocessor}(\text{otf\_from\_pair\_kernel}, 256, 0),$$
   launching `min(ceil(numel / 256), G_cap)` CTAs with a 64-bit `stride = gridDim.x * blockDim.x` loop. `G_cap` is cached per device in `std::atomic<int>[64]` and is safe during cold CUDA Graph capture. Unconditional `build_otf_and_lam` (`pred == nullptr`, `Spatial` path) retains the full `grid_256(numel)` launch unchanged.
   - Verified `otf_from_pair_kernel` registers: `32` (`STACK:0 LOCAL:0`) on both `sm_120` (`G_cap = 216 = 36×6`, `flag=0` flat `0.78–0.82 µs`) and `sm_90` (`G_cap = 1,056 = 132×8`, `flag=0` flat `1.70–1.78 µs`).

### 4.4 Condition-Aware Polyphase & Mixed-I/O Gates (`planner/numerical_policy.h`)

- `kForm1MaxErrBound = 1.0e-6f` (Form 1 single-tone $L_2$ error bound).
- `kHrFallbackMaxErr = 1.0e-5f` (`hr_fallback_numerically_safe(err_hr)` requires `0 <= err_hr <= 1e-5`, rejecting NaN/Inf). Inference and training evaluate `err_hr` with different rounding units matching their active HR arithmetic:
  - **Inference (`solvers/polyphase/polyphase_kernels.cu`):** $\hat{\varepsilon}_{\text{HR, infer}} = \frac{\|K\|_1 \cdot 2^{-24}}{g_x (\hat{D} + \lambda)}$ (`kU32 = 2^-24`, computed in `double` with $g_x = \sqrt{\max(g_x^2, 10^{-24})}$; invalid/non-finite entries clamp to `1e30f`), because `C3` `AliasNearest` evaluates taps in pure FP32 without `df64` refinement.
  - **Training (`solvers/polyphase/polyphase_train_kernels.cu`):** $\hat{\varepsilon}_{\text{HR, train}} = \frac{\|K\|_1 \cdot 2^{-48}}{g_x (\hat{D} + \lambda)}$ (`kUdf48 = 2^-48`, computed in FP32 with $g_x = \sqrt{\max(g_x^2, 10^{-18})}$; invalid/non-finite/overflowing entries clamp to `1e30f`), because `SpatialNearest` uses `C4a` `df64` OTF and `AliasNearestTrain` falls back to `T2-OTF` `df64`. Before skipping `check_alias_taps_safe_kernel`, `polyphase_train.cpp` also checks `err_hr_32 = err_hr * 2^24` (`16777216.0f = u32 / u48`) against `kHrFallbackMaxErr` to set `alias_pre_verified`.
- `kScaledSpectrumMinLambda = 1.0e-5f` (required `min_lambda` for `__half2` spectrum staging).

### 4.5 Known Limitations & Retained Disclosures

No special-case branches are added for these items; they remain explicitly tracked:
- **`D2` mixed precision (`R5`):** `s2_72_diag_k7_fp16` (`no_grad` / `frozen_grad`) relative $L_2 = 0.6716$ (FP16 boundary quantization on ill-conditioned spectral-zero kernels).
- **`s = 1` spectral zeros (`R5`):** `s1_48_kb3v_no_grad = 3.011` and `s1_48_diag_k7_no_grad = 1.166` under default FP32 taps (`6.00e-8` and `4.81e-7` with `df64`).
- **H200 non-dx `80²`:** `s2_k7_80_B1_ndx` routes `Spatial → PolyphaseNearestTrain` on H200 (`1.2701×` Auto / `1.1781×` Oracle vs `post_m4` in Track B `T2-GS`).
- **Standalone `T2` transient peak VRAM:** `fb_exact` adds `p50 +4.3 / max +65.4 MB` on `alias_elig` (`auto`) and up to `+145.8 MB` on forced `s3 256²` when called standalone; in full `ConverseUSRNet` training, `Δpeak = 0.0 MB` because `fb_exact` is freed before `MultiConverseBlock`s reach peak memory. Saved activations increase by only 4 bytes (`needs_df64`).
- **Rare `flag = 1` kernel overhead on `sm_120`:** The 64-bit grid-stride loop adds `~4%–5%` inside `otf_from_pair_kernel` vs full-grid at 32 regs. On H200 (`sm_90`), `REG: 36→32` lifts occupancy `6→8` blocks/SM and offsets it (`0.972×–1.014×`); on RTX 5060 Ti (`sm_120`, already capped at `6` blocks/SM by 1,536 thr/SM), `otf_from_pair_kernel` is `1.013×–1.066×` (`~+1.9%–2.1%` full fwd+bwd on spectral-zero inputs).
- **Pre-existing single spill:** `solvers/spectral/psf_tables.cu::tap_tables_kernel` (`REG:42 STACK:112`); all other compiled CUDA functions (`3,484` of `3,485` on `sm_120`; `3,436` of `3,437` on `sm_90`) have `STACK:0 LOCAL:0`.
- **Local Windows WDDM variance:** RTX 5060 Ti benchmarks can observe desktop GPU jitter (`0–17%`) and intermittent Graph-pool paging near 16 GB (e.g., `ConverseUSRNet 5×7 128 B1` at `10.3 GB` Eager).
- **H200 expected skipped test:** `test_fixed_filter_capture_preserves_eager_chunks` skips on H200 (`50 MB / 132 SM ≈ 388 KiB/SM < 512 KiB/SM`).
- **A100 (`sm_80`) coverage pending:** `T2-GS + C3 + C4a` and the compact 6-layer layout are verified on `sm_120` (RTX 5060 Ti, `351/351`) and `sm_90` (H200, `351` run / `0` fail / `0` err / `1` skip at `16e914d`); `sm_80` follow-up measurement is deferred until Colab A100 capacity returns (prior `503 Service Unavailable` across 284 consecutive probes).

---

## 5. Hardware-Aware Cost Model (`planner/cost_model.cpp`)

The planner solves the constrained optimization problem $p^* = \arg\min_p T(p)$ subject to $E(p) \le \varepsilon_{\text{tol}}$, using `runtime::query_hardware(dev)` (cached once per device) and occupancy computed by `compute_active_blocks_per_sm(hw, attrs)` (4 warp partitions/SM, exact 128/256-B SMEM & 256-reg/warp alignment).

### Key Global Scalars (No Per-GPU Lookup Tables)

| Constant | Value | Meaning |
| :--- | ---: | :--- |
| `kDramEff` / `kFftEff` | `0.80` / `0.20` | Effective DRAM bandwidth & FFT FP32 pipe efficiency |
| `kL2EffFrac` / `kPersistCapFrac` | `0.72` / `0.56` | Effective L2 working-set & persisting window fractions |
| `kLaunchUs` / `kLaunchGraphUs` | `3.50` / `0.80` µs | Eager vs CUDA Graph kernel launch latency |
| `kGateSyncUs` | `50.0` µs | Polyphase Form 1 blocking D2H error-gate + drain latency |
| `kFp64DensePipeMult` | `2.0` | Dense FP64 loop pipe utilization multiplier (over `kFftEff`) |
| `kDf64DensePipeMult` | `2.25` | Dense straight-line `df64` loop multiplier (~0.45 FMA peak, ~90% 1-op/cycle) |
| `kRecompL2HitThresh` / `kRecompTol` | `0.65` / `1.05` | Switch Form 1 to `RecomputeYZ` when L2 hit drops & overhead $\le 5\%$ |
| `kHighL2PerSmThreshold` | `512 KiB/SM` | Separates high-L2/SM GDDR (chunked $\le 0.55 M_{L2}$) from HBM (whole-tensor) |
| `kMaxPlanCacheEntries` | `512` | Per-plan-type bounded cache inside `cost_model.cpp` |

### Key Routing Contracts

- **`s = 1` unpadded mixed-I/O `force` (`solve_unpadded`):** When `CONVERSE2D_SCALED_SPECTRUM=force` and `safe_lambda`, selects `LoopHalf` iff `!has_fused_gen || compute_active_blocks_per_sm(hw, la) > compute_active_blocks_per_sm(hw, ga)`, otherwise falls through to `ColHalf` if eligible. On H200 (`sm_90`), `128×256` `LoopHalf` uses 149 registers (1 block/SM, equal to `FusedGen`), so `force` lawfully dispatches `ColHalf` (TMA 3-pass); the other 5 `_LOOP_PLANS` shapes dispatch `LoopHalf`.
- **`s = 2, 3` training (`solve_nearest_train`):** `AliasNearestTrain` cost is `eval_alias_train_us + 7.0 * lu` (1 `check_alias` + 3 fwd + 3 bwd predicated `otf_df64` launches), competing directly against `SpatialNearest` (3-stage `df64` OTF model using `kDf64DensePipeMult = 2.25`), `Polyphase` Form 1 (`SaveAll` / `RecomputeYZ`), and Form 2b. `RecomputeAll` (0 extra saved tensors) is explicit-only and excluded from `auto`.

---

## 6. Cache Lifecycle & Synchronization Inventory

### 6.1 Caches & Ownership (`runtime/cache.{h,cpp}`, `runtime/runtime.{h,cpp}`)

| Cache | Location | Limit | Key / Validation | Cleared By |
| :--- | :--- | :--- | :--- | :--- |
| `cache` (`CacheEntry`) | `runtime/cache.cpp` | 256 MB / 64 entries | `source.is_same` + `Snapshot`, `h, w, scale, stream, real_fft, inference, otf_mode` | `clear_cache()` |
| `transfers` (`TransferEntry`) | `runtime/cache.cpp` | 256 MB / 64 entries | `weight/bias` + `Snapshot`, `eps, h, w, stream, nearest_scale, device, inference, is_taps`; carries tri-state `fp32_safety` | `clear_cache()` |
| `min_lambdas` | `runtime/cache.cpp` | 64 entries | `bias.is_same` + `Snapshot`, `eps` | `clear_cache()` |
| `PlanCache` (cuFFT) | `runtime/runtime.cpp` | 256 runtime / 128 callback | `(device, dims, type, batch, ...)` LRU | `clear_cache()` |
| `plan_cache<T>` (cost model) | `planner/cost_model.cpp` | 512 per plan type | `PlanCacheKey` (shape, flags, env sig) | `clear_cache()` |

- **`Snapshot` validation:** records `(data_ptr, _version(), sizes, strides, storage_offset, is_neg(), is_conj())`. Holding `source`/`weight`/`bias` `Tensor` references prevents `TensorImpl` pointer reuse; only trainable leaves (`fixed_parameter`: `is_leaf() && requires_grad() && !is_inference()`) enter persistent caches.
- **Anti-thrash eviction:** eager `TransferEntry` entries used within the last `TRANSFER_IDLE_LOOKUPS = 256` lookups are protected from eviction.
- **CUDA Graph scopes:** `begin_graph_cache()` activates non-nested `thread_local` lists (`graph_cache`, `graph_transfers`, `graph_min_lambdas`, `graph_resources`) completely isolated from the evictable eager cache. `end_graph_cache()` clears the TLS lists and returns `std::vector<Tensor>` ownership tokens (including `retain_graph_resource` plan handles) that the caller (e.g., `USRNetCUDAGraph`) must retain until all pending replays complete.
- **L2 persistence hygiene:** `L2PersistGuard` sets `cudaStreamAttributeAccessPolicyWindow` outside capture only; `reset_l2_persistence_dev` resets persisting set-aside (`cudaCtxResetPersistingL2Cache` + `cudaDeviceSetLimit(..., 0)`) on cache clear or path switch (never during capture).

### 6.2 Synchronization Inventory (Complete Static Audit)

> **Important scope:** The **zero-sync** guarantee applies **specifically to the `Alias` training path (`AliasNearestTrain`)** (0 blocking D2H or stream/device syncs in both forward and backward). Other paths retain their pre-existing synchronization sites listed below:

| File & Site | Call | When It Runs |
| :--- | :--- | :--- |
| `solvers/polyphase/polyphase_train.cpp` (`err_t.cpu()`, `err_t.item<float>()`) | Blocking D2H | Eager `Auto` Stage-1/2 gate (`!capturing`) and `PolyTrainMode::Force` without prebuilt `num/dhat` |
| `solvers/polyphase/polyphase_inference.cpp` (`err_t.cpu()`, 2 sites) | Blocking D2H | Cold cache / uncached Polyphase inference error-gate evaluation (`!capturing`) |
| `solvers/spectral/cufftdx_inference.cpp` (`flag.item<int>()`) | Blocking D2H | Cold `C3` FP32 tap-cache admission (`hot_zero_sync = True` on cache hit) |
| `runtime/cache.cpp` (`prewarm_min_lambda`, `.item<float>()`) | Blocking D2H | Cold admission of `cached_min_lambda` (`!capturing`; returns `0.f` on cold capture) |
| `runtime/runtime.cpp` (`Plan::~Plan`, `cudaDeviceSynchronize()`) | Device sync | cuFFT plan destruction/eviction (skipped during stream capture) |
| `solvers/legacy_full/fft_callbacks.cpp` & `full_kernels.cu` | Device sync / `cudaMemcpy` | Isolated legacy `v0.4.0` full-spectrum path only |
| `peripheral/pointwise_lt.cpp` (`cudaEventSynchronize`) | Event sync | Isolated cuBLASLt first-time shape autotuning only |

---

## 7. 15-Minute Live Debugging & Path-Tracing Playbook

Designed for live code inspection and debugging of a single inference or training path within 15 minutes.

### Step-by-Step Timeline

| Window | Goal | Exact Action |
| :--- | :--- | :--- |
| **0–2 min** | Confirm environment & extension fingerprint | Check `torch.__version__`, GPU SM, `CONVERSE2D_AMP_MODE=off`, load via `test/extension_loader.py` (never set `CONVERSE2D_SKIP_BUILD=1` after editing C++/CUDA; restart Python after rebuild). |
| **2–5 min** | Identify actual dispatched path & planner decision | Inspect `out.grad_fn.name()` (training) and call `ops._plan_nearest_train(...)`, `ops._nearest_train_breakdown(...)`, `ops._plan_nearest_fp32(...)`, `ops._plan_s1_mixed(...)`, or `ops._plan_alias_mixed(...)`. |
| **5–8 min** | Force-isolate one solver & inspect CUDA kernels | Toggle `CONVERSE2D_POLYPHASE_TRAIN=0\|form1\|form2b`, `CONVERSE2D_ALIAS_COLUMN_TRAIN=1\|0`, `CONVERSE2D_POLYPHASE=0\|form1_hot\|form2b`, or `ops._set_inference_path("fixed"\|"folded")`. Capture kernel names, launch grids, blocks, and registers with `torch.profiler` Chrome trace. |
| **8–11 min** | Check numerical accuracy & `flag=0/1` / cache | Compare `out, dy, dw, db` against FP64 `models.converse_core.converse2d_reference`. Call `ops.clear_cache()` between dtype/mode switches to separate cache bugs from kernel math bugs. |
| **11–13 min** | Check syncs & CUDA Graph safety | Wrap steady-state step in `torch.cuda.set_sync_debug_mode(2)` (expect pass on `AliasNearestTrain`). Capture on a side stream `st`, swap `weight`/`bias` inside `with torch.no_grad(), torch.cuda.stream(st):`, call `st.wait_stream(torch.cuda.current_stream())` after cloning baseline output, then replay. |
| **13–15 min** | Audit resources & run targeted test | Run `cuobjdump -res-usage .build/cuda/<tu>.cuda.o` (verify `REG` and `STACK:0 LOCAL:0`), run `test/test_build_layout.py` and the single relevant `test/test_*.py` module. |

### Copy-Paste Diagnostic Snippet (Worked Example: `s=2, k=7, 128×128` Training)

```python
import os, sys, json, tempfile, torch
sys.path[:0] = ["test", ".", "Converse2D"]
import extension_loader
extension_loader.load_extension(cpu_only=False)
from models.converse_core import converse2d_reference

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
os.environ["CONVERSE2D_AMP_MODE"] = "off"
ops = torch.ops.converse2d

torch.manual_seed(0)
B, C, H, W, s, k, eps = 1, 8, 128, 128, 2, 7, 1e-8
y = torch.randn(B, C, H, W, device="cuda", requires_grad=True)
w = torch.zeros(1, C, k, k, device="cuda"); w[:, :, 0:2, 0:2] = 0.25; w[:, :, 4:6, 4:6] = -0.25
w.requires_grad_(True)  # diag_k7 spectral zero -> triggers flag=1
b = torch.full((1, C, 1, 1), -40.0, device="cuda", requires_grad=True)
g = torch.randn(B, C, H * s, W * s, device="cuda")

# 1. Planner decision (use_polyphase, recompute_name, chunk_fwd, chunk_bwd, poly_us, fallback_us, pred_us)
print("HW:", ops._hardware_profile(0))
print("Plan:", ops._plan_nearest_train(0, B, C, H, W, s, 1, C, k, k, True, False, True))

# 2. Force AliasNearestTrain (T2-GS) and inspect grad_fn + kernel grids
os.environ["CONVERSE2D_POLYPHASE_TRAIN"] = "0"
os.environ["CONVERSE2D_ALIAS_COLUMN_TRAIN"] = "1"
out = ops._nearest_forward(y, w, b, s, eps, "v7")
dy, dw, db = torch.autograd.grad(out, (y, w, b), g)
print("grad_fn:", out.grad_fn.name())

# 3. Verify zero blocking sync on AliasNearestTrain (after 1 warmup)
torch.cuda.synchronize()
torch.cuda.set_sync_debug_mode(2)
try:
    o2 = ops._nearest_forward(y, w, b, s, eps, "v7")
    torch.autograd.grad(o2, (y, w, b), g)
    print("Alias zero_sync: True")
finally:
    torch.cuda.set_sync_debug_mode(0)

# 4. Inspect kernel duration, grid, block, and registers via Chrome trace
#    (prof.key_averages() only reports counts/durations; Chrome trace carries
#    CUPTI launch grid, block, and registers per thread).
with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
    trace_path = tf.name
try:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        o3 = ops._nearest_forward(y, w, b, s, eps, "v7")
        torch.autograd.grad(o3, (y, w, b), g)
        torch.cuda.synchronize()
    prof.export_chrome_trace(trace_path)
    with open(trace_path, encoding="utf-8") as f:
        trace = json.load(f)
finally:
    os.unlink(trace_path)

targets = ("check_alias", "otf_from_pair", "col_alias_train")
stats = {}
for ev in trace.get("traceEvents", []):
    if ev.get("ph") != "X" or str(ev.get("cat", "")).lower() != "kernel":
        continue
    name = ev.get("name", "")
    tag = next((t for t in targets if t in name), None)
    if tag is None:
        continue
    a = ev.get("args", {})
    st = stats.setdefault(name, [tag, 0, 0.0, set(), set(), a.get("registers per thread")])
    st[1] += 1
    st[2] += float(ev.get("dur", 0.0))
    if "grid" in a:
        st[3].add(tuple(a["grid"]))
    if "block" in a:
        st[4].add(tuple(a["block"]))
for name, (tag, cnt, dur_us, grids, blocks, regs) in stats.items():
    label = name[name.find(tag):name.find(tag) + 40]
    print(f"  {cnt}x {dur_us:6.1f} us  grid={sorted(grids)} block={sorted(blocks)} regs={regs}  {label}")

# 5. Independent FP64 accuracy check (print rel_l2, max_abs, and ref_l2 together;
#    at b=-40, sigma'(b-9) ~= 5.2e-22 so db ref_l2 is ~1e-16 and rel_l2 alone misleads)
y64, w64, b64, g64 = [t.detach().double().requires_grad_(True) for t in (y, w, b, g)]
o64 = converse2d_reference(y64, y64.repeat_interleave(s, -2).repeat_interleave(s, -1), w64, b64, s, eps)
dy64, dw64, db64 = torch.autograd.grad(o64, (y64, w64, b64), g64)
print("vs FP64:")
for tag, a, r in (("out", out, o64), ("dy", dy, dy64), ("dw", dw, dw64), ("db", db, db64)):
    diff = a.detach().double() - r.detach()
    ref_l2 = float(r.detach().norm())
    max_abs = float(diff.abs().max())
    rel_l2 = float(diff.norm()) / max(ref_l2, 1e-30)
    print(f"  {tag:3s}: rel_l2={rel_l2:.2e}  max_abs={max_abs:.2e}  ref_l2={ref_l2:.2e}")
```

For an authoritative static register and spill (`STACK`/`LOCAL`) audit (also useful if CUPTI omits register counts), run `cuobjdump` on the compiled object (or on `.build/cuda/converse2d_checked_ext*.{so,pyd}` when intermediate `.o` files were pruned):

```sh
cuobjdump -res-usage .build/cuda/otf_df64.cuda.o
```

**Source trace for the example above (6 files total):**
1. `dispatch.cpp::converse2d_nearest_forward` → sees `differentiable && s == 2` → calls `half_training::nearest_spatial`.
2. `solvers/spectral/half_training.cpp::nearest_spatial` → checks `polyphase_nearest_train` → invokes `AliasNearestTrain::apply`.
3. `solvers/spectral/half_psf_kernels.cu::dx_train_prepare_taps` → allocates `needs_df64 = zeros({1})` → calls `launch_check_alias_taps_safe` (`math/fp32_math.cu`).
4. `math/otf_df64.cu::build_otf_df64_if` → launches predicated `row_twiddles`, `column_sums`, and occupancy-capped `otf_from_pair_kernel` (`predicated_otf_grid`).
5. `solvers/spectral/cufftdx_train_alias_column.cu::col_alias_train_{fwd,bwd}_kernel` → reads `use_fb = __ldg(needs_df64) != 0`, switches from `eval_taps(tab, twid)` to Hermitian-indexed `fb_exact`.
6. `solvers/spectral/half_psf_kernels.cu::dx_train_finalize_taps_and_bias` → reduces `gt`, `gd` into `dw`, `db`.

### Quick Symptom → File / Check Lookup

| Symptom | First Place to Check |
| :--- | :--- |
| `Missing or stale Converse2D build` | `CONVERSE2D_SKIP_BUILD=1` with stale `.build/cuda/source_manifest.json` (also check `CONVERSE2D_MATHDX_INCLUDE` path changes `cuda_flags` hash). |
| FP32 error jumps only after FP16/BF16 call | `solvers/spectral/cufftdx_inference.cpp::cached_tap_tables` (`fp32_safety` tri-state, `TransferKey.device`); verify with `ops.clear_cache()`. |
| `s=1` `force` picked `col_half` instead of `loop_half` | Expected when `has_fused_gen` and `occ(loop_half) <= occ(fused_gen)` (`planner/cost_model.cpp::solve_unpadded`, e.g., `128×256` on `sm_90` at 149 regs). |
| Unexpected `flag=0` latency on large `Alias` shapes | Check `otf_from_pair_kernel` grid in Chrome trace (`G_cap = N_SM * occ_max`) vs `check_alias_taps_safe_kernel` time. |
| CUDA Graph capture error | Ensure `begin_graph_cache()` / `prewarm_min_lambda()` ran before capture (inference), `warmup >= 1` ran on the capture stream (training), and no `requires_grad` clone ran on the default stream. |
| Graph round-trip `torch.equal` mismatch | Confirm `ws.copy_(wt)` and `cg.replay()` share the same stream `st`, and `st.wait_stream(torch.cuda.current_stream())` follows `first_out = oc.detach().clone()`. |
| Unexpected sync in `set_sync_debug_mode(2)` | Check Section 6.2 table — only `AliasNearestTrain` is guaranteed zero-sync; `Polyphase` auto gates, cold cache admission, and `Plan::~Plan` intentionally sync. |
