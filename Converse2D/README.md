# Converse2D FP32

> For mathematical derivations, the compact 6-layer directory layout (`math/`, `runtime/`, `planner/`, `solvers/`, `peripheral/`, `reference/`), the unified `v2.1.0` (`Route B + Stage 2 + M1 + Two-Tier Cache + RC3b + Zero-Spill + Math Simplifications`) numerical safety and caching policy, the hardware-aware cost model, sync inventory, and the 15-minute live debugging playbook, see [ARCHITECTURE.md](ARCHITECTURE.md).

By default, production inputs, weights, regularization parameters and outputs are
`torch.float32`, and FFT spectra are `complex64`. Other tensor dtypes and historical v2–v6 variants
are rejected; `variant="v7"` remains for checkpoint/configuration compatibility.

With gradients enabled and at least one differentiable input, CUDA defaults to
the half-spectrum training solver (`CONVERSE2D_TRAINING_PATH=half`), combining
Tier H1 general half-spectrum CUDA kernels with Tier H2 cuFFTDx single-pass SMEM
(`ZSplitS1Train`), three-pass column (`ColumnS1Train`), and alias-coupled column
(`AliasNearestTrain`, selected against `SpatialSelfOrNearestTrain` and
`PolyphaseNearestTrain` by the unified hardware-aware cost model in default
`CONVERSE2D_POLYPHASE_TRAIN=auto`, and `AliasIndepTrain`, which—along with
`AliasNearestTrain` when Polyphase routing is disabled or ineligible—uses the
`> 96 KiB` HR half-spectrum plane heuristic) training kernels, plus separable 1D PSF synthesis/adjoints and
in-kernel spatial padding/folding across all four padding modes. Higher
derivatives use differentiable ATen reference fallbacks, and CPU training uses
the full-spectrum ATen fallback.

`CONVERSE2D_TRAINING_PATH=half|half_h1|full` (default `half`, read at first use)
selects the CUDA training path, and `torch.ops.converse2d._set_training_path(name)`
/ `torch.ops.converse2d._training_path()` switch or inspect it at run time:
- `half` (default): Tier H1 + Tier H2 cuFFTDx half-spectrum training (`CONVERSE2D_ALIAS_COLUMN_TRAIN=1|0` overrides `s in {2,3}` alias-column selection for diagnosis, bypassing `Polyphase` auto routing in `nearest_spatial` and the 96 KiB heuristic in `AliasIndepTrain`). On `s = 1` (`ZSplitS1Train`, `ColumnS1Train`, `TapsS1SharedTrain`), `RC3b` saves the single-step predicated `df64` OTF buffer (`8·kb·kc·H·(W/2+1)` bytes, independent of `B` only when `kb = 1` and linear in `B` when `kb = B`) in `AutogradContext` for intra-step `forward→backward` reuse and frees it on `backward()` exit (**0 B persistent cross-step cache; differentiable kernel spectra are never cached across steps**);
- `half_h1`: Tier H1 general half-spectrum CUDA kernels only;
- `full`: legacy v0.4.0 full-spectrum fused first-order solver (`solvers/legacy_full/`).

In `ConverseBlockAlphaVariant` and `MultiConverseBlockAlphaVariant`, NHWC peripheral
fusion, multi-block pure-NHWC residual highway execution, autotuned strict-FP32/TC
`cuBLASLt` 1×1 pointwise GEMMs, and Roofline-gated L2 batch slabbing are controlled by:
- `CONVERSE2D_PERIPHERAL_FUSION=1|0` (default `1`): pure contiguous `[pixels, C]` NHWC residual highway across stacked blocks (single entry/exit vectorized 32×32 SMEM transpose, outer-loop L2-resident batch slabbing in inference, fused `AlphaRes + LayerNorm` and exit `AlphaRes + NHWC→NCHW`, 128-bit `vec8` (`uint4`) 16-bit NHWC streaming kernels, vectorized `vec4` exact `erff` GELU layout bridges, fused `Conv1` residual gradient accumulation in `LN1` backward, and zero-inline-PTX `<cuda_pipeline_primitives.h>` split-K `pointwise_wgrad`);
- `CONVERSE2D_CUBLASLT=1|0` (default `1`): per-shape autotuned `cuBLASLt` 1×1 pointwise GEMM backend (`CUBLAS_COMPUTE_32F`, never TF32, deterministic non-atomic reduction schemes, CUDA Graph safe; compares each zero-cast `linear`/`mm`/`wgrad` shape empirically against ATen with `NoTF32Guard` to avoid architecture regressions, and fuses `GELU_BIAS` epilogue on `sm_80+` 16-bit inference FFN while guarding `sm_75` Turing);
- `CONVERSE2D_PERIPHERAL_RECOMPUTE=none|ffn|full` (default `none`, or per-module `block.recompute_peripheral`): selective peripheral activation recomputation;
- `CONVERSE2D_L2_SLAB_BUDGET` (default `0.85`, `<= 0` disables): L2-resident batch-slab working-set fraction on bandwidth-bound high-L2/SM GPUs (`L2/SM >= 512 KiB/SM`, with single-sample overflow guard);
- `CONVERSE2D_FUSED_TC_BLOCK=auto|on|off` (default `auto`): fused inference Tensor Core pointwise 1×1 chains (`Pre`, `Post`, back-to-back `FlashFFN`) with exact `erff` GELU and FP32 accumulators (`mma.sync.aligned.m16n8k16` + `ldmatrix` + `cp.async` on `sm_80+`; `nvcuda::wmma` on `sm_75`). `auto` applies an analytical Roofline gate (`C == 64` and `2C/3 < 0.60 * R_TC`) and architecture-specific `FlashFFN` tile dispatch (`Persistent32` on `sm_75`/`sm_89`, `Preload32` on `sm_80`/`sm_90` HBM, row-gated `Persistent32`/`Mma` on `sm_120`);

### Scaled-spectrum inference

`CONVERSE2D_SCALED_SPECTRUM=1|0|force` controls `__half2` spectrum staging for
mixed FP16/BF16 spatial I/O. The default `1` delegates path, chunking, and L2
persistence selection to the unified hardware-aware semi-analytical planner
(`planner/cost_model.cpp`, see [ARCHITECTURE.md](ARCHITECTURE.md)), `0` disables
scaled storage, and `force` bypasses the cost comparison. Device SMEM capacity
(`_column_half_smem`), cached `min_lambda >= 1e-5` (keyed by fixed `bias`/`alpha`
identity, snapshot, and `eps`, so dynamic generated weights with a fixed `alpha`
such as `ConvReverseDataNet` remain eligible), and the unpadded `s = 1` occupancy
gate still apply. With `CONVERSE2D_AMP_MODE=off`, storage and compute stay
strictly FP32. `torch.ops.converse2d.prewarm_min_lambda(bias, eps)` prewarms
`min_lambda` outside CUDA Graph capture (invoked automatically by
`USRNetCUDAGraph._capture` inside `begin_graph_cache()` before warmup/capture);
an un-prewarmed cold capture safely falls back to the FP32 spectrum.

- `LoopHalf` uses one CTA per plane for padded and unpadded `s = 1`. It scales
  each row after R2C and each column after the inverse column FFT with an odd
  shared-memory stride. The `128×256`, `256×128`, `192²`, `196²`, and `200²`
  plans use 81.5–93.2 KiB per CTA, and `256²` uses 138.5 KiB. Under `force` on
  unpadded `s = 1`, `LoopHalf` is selected when `FusedGen` is unavailable or
  when `LoopHalf` achieves strictly higher active blocks/SM than `FusedGen`
  (otherwise falling through to `ColumnHalf` if eligible).
- `ColumnHalf` uses three passes for `s = 1, 2, 3`, storing row- and
  column-scaled spectra while keeping FFTs and deconvolution in FP32.
  Supported `sm_90+` paths use 3D TMA, PDL, and occupancy-gated `pipe2_postColF`
  with automatic portable fallback if TMA SMEM configuration fails. Under `1`,
  `planner::plan_s1_mixed` and `planner::plan_alias_mixed` compare `ColumnHalf`
  against `ColumnFloat` (and `LoopHalf` / `FusedGen` for `s = 1`) from queried
  CUDA device attributes and compiled kernel resources (`runtime/kernel_catalog.h`).
- **Polyphase & planner controls**: `CONVERSE2D_POLYPHASE=auto|0|form1_hot|form2b`,
  `CONVERSE2D_POLYPHASE_TRAIN=auto|0|1|form1|form2b`, and
  `CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE=auto|0|1|2` (`2 = RecomputeAll` is
  explicit-only) control explicit-nearest `s ∈ {2, 3, 4}` polyphase routing (see
  [ARCHITECTURE.md](ARCHITECTURE.md) for the full centralized `runtime/config.h`
  switch list). Read-only introspection ops under `torch.ops.converse2d` expose
  hardware queries and planner decisions: `_hardware_profile`, `_plan_s1_mixed`,
  `_plan_alias_mixed`, `_plan_nearest_fp32`, `_nearest_fp32_breakdown`,
  `_plan_nearest_train`, `_nearest_train_breakdown`, `_nearest_stage_occ`, and
  `_inference_path`.
- **Bounded cuFFT plan caches**: both the runtime cuFFT plan cache (`kMaxRuntimePlans = 256`)
  and legacy full-training NVRTC callback plan cache (`kMaxCallbackPlans = 128`,
  tracking and freeing `cudaMalloc` callback `callerInfo` buffers) use bounded
  LRU eviction, are cleared by `torch.ops.converse2d.clear_cache()` (inspected
  via `torch.ops.converse2d._plan_cache_sizes()`), and retain captured plans
  across live `USRNetCUDAGraph` scopes (via `end_graph_cache()`) and unmanaged
  raw CUDA Graph captures.

The RTX 5060 Ti reference measurements below (recorded for `v1.2.0`) use cached
taps, FP16 spatial I/O, and `s = 1`. Latency is the median CUDA-event time per
eager solve. DRAM traffic is the median of three warm-cache Nsight Compute runs,
summing `dram__bytes.sum` over one solve in each run.

| Unpadded shape, B=2 C=32 | Scaled off → LoopHalf (`force` / `1` on `196²`) (ms) | Scaled off → LoopHalf (MiB DRAM) |
| --- | ---: | ---: |
| 192² (`force` only on 99 KiB) | 0.084 → 0.129 | 3.67 → 0 |
| 196² (`auto` & `force`) | 0.227 → 0.148 (**1.53×**) | 47.07 → 0 |
| 200² (`force` only on 99 KiB) | 0.123 → 0.187 | 26.17 → 0 |

ColumnHalf retains `F=4` at both heights. The `F=8` / 32-byte swizzle
candidate passed the five-architecture spill audit and increased latency in
all four cases relative to `F=4`. With `pipe2_postColF` disabled, the
`1024²` candidate took 1.316 ms tiled and 0.247 ms whole.

| Shape, B=2 | C | ColumnFloat / F=4 / F=8 (ms) | ColumnFloat / F=4 / F=8 (MiB DRAM) |
| --- | ---: | ---: | ---: |
| 512² tiled | 64 | 0.966 / 0.991 / 1.036 | 145.15 / 140.92 / 142.45 |
| 512² whole | 10 | 0.167 / 0.155 / 0.162 | 44.38 / 12.77 / 11.75 |
| 1024² tiled | 16 | 1.214 / 1.174 / 1.272 | 160.68 / 122.94 / 160.23 |
| 1024² whole | 3 | 0.241 / 0.225 / 0.240 | 64.86 / 26.35 / 25.21 |

### Opt-in Mixed Precision (`CONVERSE2D_AMP_MODE`, H4)

By default (`CONVERSE2D_AMP_MODE=off`), the strict FP32 dtype contract holds across
all C++ and Python entry points. Opt-in FP16/BF16 Tensor Core execution keeps
master parameters (`weight`, `bias`, `alpha`, `LayerNorm`) and the internal 2D
FFT spectral solver in FP32 while fusing 16-bit spatial I/O directly into the
CUDA kernels:
- `CONVERSE2D_AMP_MODE=off|io|branch|full` (default `off`):
  - `off`: strict FP32 contract (non-FP32 activations rejected);
  - `io`: admit SM-supported FP16/BF16 spatial activations in `Converse2D`, `ConvReverseDataNet`, `_inference_padded_s1`, and NHWC peripheral ops;
  - `branch` (recommended lossless mode): keeps the 70-layer residual highway in FP32 to prevent LayerScale update swamping while running block branches (`LayerNorm` output, 1×1 Tensor Core GEMM with `out_dtype=torch.float32` `wgrad`, exact `erff` GELU bridges, and fused 16-bit `Converse2D` I/O) in 16-bit;
  - `full`: casts the post-`conv1` trunk of `ConverseUSRNet` to 16-bit across all HQS iterations for maximum bandwidth and memory compression.
- `CONVERSE2D_AMP_DTYPE=auto|fp16|bf16` (default `auto`):
  - `auto`: hardware SM-capability policy (`cc < 75` → FP32; `75 <= cc < 80` Turing → FP16; `cc >= 80` Ampere/Ada/Blackwell → FP16 for inference, BF16 for training without `GradScaler`);
  - `fp16` (requires `sm_75+`, pair training with `torch.amp.GradScaler` via `models.util_converse.needs_grad_scaler()`);
  - `bf16` (requires `sm_80+`; explicitly rejected on `sm_75` at both C++ and Python boundaries, and BF16 device kernels are compile-time pruned on `__CUDA_ARCH__ < 800`).
- Runtime diagnostics: `torch.ops.converse2d._set_mixed_io(bool?)`, `torch.ops.converse2d._mixed_io()`, `torch.ops.converse2d._sm_supports_dtype(cc, dtype)`, `models.util_converse.resolve_amp_dtype(...)`, and `models.util_converse.needs_grad_scaler(...)`. `USRNetCUDAGraph` tracks AMP mode/dtype in its model signature and retains any cached 16-bit inference weights for the graph lifetime.

When `CONVERSE2D_TRAINING_PATH=full` is selected, the legacy full-spectrum
kernels reproduce ATen's FP32 complex multiply, which rounds each component once
as a single FMA; which of the two products the SASS fuses differs by architecture
(sm_120 fuses `ai*br` in the imaginary part, sm_80 `ar*bi`). At the first
legacy full-spectrum call on a device the extension compares `at::mul` with both
roundings on 65536 random pairs and makes the kernels follow the matching one;
`torch.ops.converse2d._training_product_pattern()` reports the measurement and
`CONVERSE2D_PRODUCT_PATTERN=0..3` forces a pattern for diagnosis. The measurement
cannot run inside CUDA graph capture.

Under `CONVERSE2D_TRAINING_PATH=full`, eligible CUDA training FFTs also fuse
adjacent copies through cuFFT LTO callbacks compiled at run time with NVRTC:
- the input FFT reads real or circularly padded `x` as `(x, +0)`;
- the output IFFT applies ATen's `1/N` scaling at its store;
- the real/crop VJP reads the gradient straight into the padded spectrum.

Each callback plan is admitted only if a random probe reproduces the replaced
ATen expression bit for bit. Shapes whose callback plan uses a different FFT
algorithm keep ATen; on the RTX 5060 Ti this includes the unpadded 96x96 IFFT.
The kernel FFT and every VJP expression stay ATen. Planes with a side below 16,
plans cuFFT cannot create, and stream capture without a cached plan also use
ATen. Set `CONVERSE2D_FFT_CALLBACKS=0` to force ATen everywhere, or a comma list
of `real,circular,inverse,crop_embed` to enable only those sites.

For the public arbitrary-prior `forward`, `torch.no_grad()`,
`torch.inference_mode()`, or all-frozen inputs under `GradMode` select the
unified half-spectrum CUDA inference path (including versioned two-tier
fixed-kernel caches, zero-sync predicated `df64` fallback for frozen/dynamic
kernels, and graph-owned caches). `model.eval()` alone does not disable
gradients. Historical `v0.4.0` FP32-RFFT2 bytes remain reproducible via
`CONVERSE2D_INFERENCE_PATH=legacy` or `CONVERSE2D_OTF_PRECISION=0`.
Cache entries snapshot kernel sizes, strides and storage offset as well as
identity/version. First-order backward skips unused gradient outputs and
reductions; higher-order derivatives keep the ATen fallback.

### CUDA inference (`s = 1, 2, 3` & general scales)

CUDA calls with GradMode disabled (`no_grad`, `inference_mode`) or all-frozen
inputs under `GradMode` use one of two accelerated paths; CPU keeps the ATen
reference, and `legacy` / `CONVERSE2D_OTF_PRECISION=0` preserve historical
`v0.4.0` arithmetic.

- **Folded M1 compensated pipeline (every scale and plane, FP64-budgeted).**
  - Uses default `C4a` `df64`/FP64 OTF synthesis plus `M1` pure-FP32 `df64`
    compensated spectral solves (`spectral_inference.cu`): inline `df64 |FB|^2`
    (`power=false`, guaranteeing bit-identical cache hits/misses), single-kernel
    `df64 lambda` (`sigmoid_m9_df64 + eps`), and unrounded `Df64Complex Q`
    across all scales (`s = 1, 2, 3` register-resident; `s >= 4` `float4`
    intermediate), gated by normal-range FP32 `eps` and nonfinite fallbacks.
  - Both invert through an own 2D C2R plan admitted per device and shape only if
    a random probe reproduces ATen's `irfft2` bit for bit (eliminating ATen's
    defensive D2D clone), and fold `1/N` into the correction on power-of-two HR
    planes where scaling is exact.
  - Setting `CONVERSE2D_INFERENCE_PATH=legacy` or `CONVERSE2D_OTF_PRECISION=0`
    reproduces exact `v0.4.0` FP32-RFFT2 bytes bit for bit.
- **Fixed / cuFFTDx path (`s = 1, 2, 3`), compiled planes, FP64-budgeted.**
  - **Single-pass SMEM fusion (`s = 1`, `prior == x`)**: packed row-pair
    Hermitian-split fusion for square planes `N in {36, 64, 100}` (default
    cuFFTDx XY transposition, aliased workspace), plus generic loop SMEM fusion
    (`FusedGen`) for `{96x96, 128x128, 128x256, 256x128, 192x192, 196x196,
    200x200}` admitted by an analytical occupancy cliff gate
    (`need_smem <= M_SMEM` and either `2 * need_smem <= M_SMEM` or
    `L2_per_SM >= 512 KiB/SM`; e.g., `196x196` activates on 227 KiB Hopper SMEM
    while cleanly falling back on smaller-SMEM GPUs).
  - **Three-pass cuFFTDx column fusion (`s = 1` general multi-length heights
    covering 17 compiled/factorized lengths including `260, 508, 516` across
    unpadded and all 4 padded modes, plus `s in {2, 3}` alias-coupled HR heights
    `s=2: {16, 64, 128, 256, 512, 1024}`, `s=3: {30, 96, 192, 384}`)**: row
    R2C/C2R around a single cuFFTDx column pass. For `s in {2, 3}`, each column
    block loads `s` coupled column groups (conjugating mirrored columns), solves
    all `s^2` aliased frequencies on chip, and reduces HR DRAM traffic from 6–7
    passes to 3 passes.
  - **Separable taps + I/O-decoupled safety + two-tier cache**: for odd kernel
    heights `kh in {3, 5, 7}` (arbitrary `kw`, covering real `5x5` ConverseBlocks),
    `H(u, v)` is evaluated on chip from compact two-component FP32 tap tables
    with 90° quadrant symmetry (`twid` loads cut 4×). Tap spectral safety is
    decoupled from I/O dtype across FP32/FP16/BF16: fixed parameters cache
    Tier-1 safety certification metadata + separable tables (`256 MiB` cap)
    independently of Tier-2 dense `fb_exact`/$G^T$ payloads
    (`clamp(totalGlobalMem / 16, 256 MiB, 2 GiB)` per device, payload-only
    eviction preserving Tier-1 certification to prevent repeat D2H syncs,
    released by `clear_cache()`), while frozen (`requires_grad=False`) and
    dynamic kernels use zero-sync predicated `df64` fallback via
    `ephemeral_tap_tables`. Other small kernels (`kh * kw <= 64`) use cached
    two-component FP32 `G^T`.
  - **Hardware-parameter L2-resident tiling**: on high-L2/SM GPUs
    (`L2_per_SM >= 512 KiB/SM`, e.g. RTX 5060 Ti `0.89 MiB/SM`), three-pass
    launches tile planes to `<= 0.55 * M_L2` with `cudaStreamAttributeAccessPolicyWindow`
    persistence and clean `cudaLimitPersistingL2CacheSize` reset on cache clear
    or path switch; chunked L2 tiling is preserved during CUDA Graph capture
    (omitting only stream L2 persistence attributes). HBM datacenter GPUs (e.g.
    A100 `0.37 MiB/SM`, H200 `0.45 MiB/SM`) stay single-chunk to preserve SM
    wave utilization.
  - **Cross-SM zero-cast row FFT & `sm_90+` TMA / PDL (`CONVERSE2D_ROW_CUFFTDX=1|0|portable|force`, `CONVERSE2D_TMA=1|0`, `CONVERSE2D_TMA_PIPE2=1|0|force`, `CONVERSE2D_PDL=1|0`)**:
    - On `sm_75`/`sm_80`/`sm_89` (and via `CONVERSE2D_ROW_CUFFTDX=portable`),
      portable zero-cast 1D cuFFTDx row R2C/C2R kernels eliminate intermediate
      FP16/BF16↔FP32 cast round-trips on `W in {128..1024}` (`sm_75` BF16
      compile-time pruned).
    - On Hopper (`sm_90`) and Blackwell (`sm_120`) binaries (including
      multi-arch fatbinaries via decoupled `kTmaDxArch >= 900`, resolved at
      runtime via `cudaGetDriverEntryPointByVersion` with zero `-lcuda` linker
      dependency), three-pass `s=1` and explicit-prior `s in {2, 3}` column
      passes use 3D hardware-swizzled TMA G2S/S2G, native 1D TMA Bulk row
      R2C/C2R (`W in {128..1024}` mixed I/O; `W >= 256` FP32), SM-adaptive
      2-stage `pipe2_postColF` staging (engaged automatically only when 1-buffer
      occupancy is `blk/SM == 1`), and Programmatic Dependent Launch (PDL)
      across multi-pass chains. Write-only `s in {2, 3}` nearest-prior columns
      skip TMA staging in favor of higher-occupancy direct stores while keeping
      zero-cast 1D row C2R.
    - Single-pass `ZSplit` training/inference kernels across all architectures
      (`sm_75+`) fuse vectorized interior loads/stores with pure-SMEM halo
      padding/folding, BF16x2 packed conversions, 90°/180° vertical twiddle
      symmetry, and strict IEEE-754 FP32 Knuth TwoSum warp reductions for scalar
      bias gradients (zero inline PTX in all cuFFTDx and training kernels).

  Eligible kernels are module parameters (trainable leaves outside inference
  mode) with at most 64 taps. Dynamic per-call kernels (USRNet's data module),
  unsupported planes, captures without a graph cache scope and builds without
  cuFFTDx fall back cleanly to the folded pipeline. Results are held to the
  release FP64 budgets in `test_s1_inference.py` and `test_fp32_release.py`.

`CONVERSE2D_INFERENCE_PATH=fixed|folded|legacy` (default `fixed`, read at first
use) selects the path; `legacy` is the v0.4.0 pipeline.
`torch.ops.converse2d._set_inference_path(name)` switches it at run time for
diagnosis and returns the previous name, and
`torch.ops.converse2d._fixed_filter_kind(H, W)` reports an `s = 1` plane's
compiled kernel (0 none, 1 fused, 2 column).

The Python `Converse2D` module establishes an exact nearest-upsampled prior.
For CUDA inference with `scale in {2, 3, 4}` and `kh <= 2, kw <= 2` (Polyphase
Path A1, including `s2k2` and `1x1`/`1x2`/`2x1`/`2x2` kernels), `_nearest_forward`
uses a compile-time-specialized (`template<int S, int KH, int KW>`) pixel-local
FP32 solve; the compatibility `_nearest_k2_s2` entry shares the exact `<2, 2, 2>`
implementation. Per-channel 49-bit compensated FP32 (`df64`) coefficients and
power-of-two overflow rescaling meet the frozen-FP32/independent-FP64 budgets
with zero FP64 device instructions. Regularization is computed in pure FP32
inside the kernel. This is not a guarantee of accurate results for every finite
FP32 input.

Valid small padding is omitted across all Path A1 shapes (`s in {2, 3, 4}`,
`kh <= 2, kw <= 2`) because every active polyphase offset is `(0, 0)` and
cropping complete `s x s` phase blocks cancels it. This eligible module output
is contiguous with storage offset zero, instead of a view into the padded
output. Path A2 (`kh <= s, kw <= s` with `kh > 2` or `kw > 2`, e.g. `s3k3`, `s4k4`) has neighborhood
dependence and retains padding. Invalid padding retains the original errors;
larger valid padding still uses pad/solve/crop. The fast path requires
normal-range FP32 `eps` and active polyphase/non-legacy routing; other positive
finite values retain padded FFT semantics. CPU, differentiable calls, arbitrary
priors and `backend="pytorch"` keep their existing routing, gradient order and
higher derivatives.

## Build

Install PyTorch with the appropriate CUDA build and a compatible CUDA toolkit
and host C++ compiler. From this directory:

```sh
python setup.py build_ext --inplace
python -m pip install . --no-build-isolation
```

For a CPU-only extension, set `CONVERSE2D_CPU_ONLY=1`. On Windows,
`tools/run.ps1` initializes MSVC and CUDA; set `CONVERSE_PYTHON` to select Python
and `CONVERSE_MSVC_VERSION` if a particular installed toolset is needed.
Set `TORCH_CUDA_ARCH_LIST` for the GPU(s) being deployed. Restart Python after
rebuilding; an already loaded extension cannot be replaced in place.

The s=1 fixed filter needs the header-only cuFFTDx library. It is found in the
`nvidia-mathdx` wheel of the building interpreter
(`python -m pip install nvidia-mathdx==25.6.0`), or set
`CONVERSE2D_MATHDX_INCLUDE` to a directory containing `cufftdx.hpp`.
`CONVERSE2D_CUFFTDX=0` builds without it, and its planes then use the folded
pipeline. The cuFFTDx tuning target (`SM<>`) is the lowest supported entry of
`TORCH_CUDA_ARCH_LIST`, sm_80 if unset; its code runs on later architectures
as well.

From the repository root, run the checked JIT build and tests:

```sh
python -m unittest discover -s test -p 'test_*.py' -v
```

Windows equivalent: `./tools/run.ps1 -m unittest discover -s test -p 'test_*.py' -v`.
Build artifacts and source/binary fingerprints stay under `.build/`.

## Use

```python
import torch
import torch_converse2d

x = torch.randn(2, 3, 32, 32, device="cuda", requires_grad=True)
kernel = torch.rand(1, 3, 3, 3, device="cuda", requires_grad=True)
bias = torch.zeros(1, 3, 1, 1, device="cuda", requires_grad=True)
y = torch.ops.converse2d.forward(x, x, kernel, bias, 1)  # half-spectrum training (default)
y.square().mean().backward()
with torch.inference_mode():
    prediction = torch.ops.converse2d.forward(x, x, kernel, bias, 1)  # half-spectrum inference
```

The original `models.converse_core.converse2d_reference` and explicit
`backend="pytorch"` remain full-spectrum references. FP64 is supported only by
that independent Python reference for numerical checking. Default production
modules require FP32 unless opt-in mixed precision (`CONVERSE2D_AMP_MODE`) is
enabled.

## Optional CUDA Graph execution

`USRNetCUDAGraph(model, enabled=False)` calls the model directly on CPU or CUDA,
preserving autograd and the model's FP32 dtype contract. Set `runner.enabled = True`
to capture supported FP32 CUDA inference calls with the model in eval mode and
gradients disabled. Explicit construction defaults to enabled. Switching back to
`False` waits for pending replays and clears captured graphs.
