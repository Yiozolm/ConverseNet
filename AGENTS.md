# ConverseNet

## Repository and experiments

- This repository contains production operators, models, release tests and
  documentation. Preserve existing changes. Use repository-relative paths in
  shared instructions and scripts. Keep machine-specific settings in the
  environment.
- Keep prototypes, benchmark drivers, profiles and results in the relevant
  project in the separate HPC experiments workspace. Read its instructions
  and verify the source revision it builds. Bring validated implementations
  and regression tests into this repository.
- Record the actual baseline commit, local changes, build, GPU, shapes, precision
  settings and selected kernels. Keep earlier results, including failures.
  Historical work is preserved at `1b579ea` and on
  `codex/training-operator-optimization`. The architecture baselines are
  `baseline/pre-simplify-6687e23` and `frozen/t2-gs-16e914d`.

## Operator architecture

- Check the active checkout before editing. In `Converse2D/torch_converse2d/`,
  `converse2d.cpp` registers operators and `dispatch.cpp` validates and routes
  calls. See `Converse2D/ARCHITECTURE.md` in checkouts with the compact layout.
- In that layout, `math/` owns shared arithmetic and OTF construction,
  `runtime/` owns hardware queries, configuration and cache lifetimes, and
  `planner/` owns eligibility, numerical policy and cost estimates.
  Keep forward, backward and fused kernels together by algorithm family in
  `solvers/`. Keep `peripheral/` and `reference/` independent of solver internals.
- Keep includes acyclic. Pass kernel resource metadata to the planner through
  the kernel catalog. Keep solver implementation headers out of the planner.
  Update `Converse2D/build_config.py` and run `test/test_build_layout.py` when
  moving or adding sources. Keep translation-unit basenames unique.
- Keep structural refactors separate from changes to arithmetic or dispatch.
  Prefer shared, explainable algorithms. Justify additional specializations
  with measured benefits and account for their maintenance and build costs.

## Dispatch and precision

- GradMode with any differentiable input selects training. CUDA training defaults
  to `CONVERSE2D_TRAINING_PATH=half` (H1 + H2). `half_h1` selects the general
  half-spectrum solver and `full` the legacy full-spectrum solver. CPU training
  uses full-spectrum ATen. Frozen inputs, `no_grad` and `inference_mode` use
  inference. Half-spectrum describes frequency coverage, independent of dtype.
- Preserve the distinction between explicit nearest upsampling and an arbitrary
  prior passed to `forward(x, x0)`. Verify frozen GradMode behavior separately
  for both entries. Never infer the prior from tensor values.
- Apply numerical safety checks before comparing execution costs. Cache hits
  must preserve the precision guarantees of the current call. Never treat an
  unverified mixed-precision cache entry as certified for FP32.
- Keep the default `CONVERSE2D_AMP_MODE=off` FP32 contract for public tensors
  and complex64 spectra. Mixed precision is supported. Use `io`, `branch` or
  `full` and `CONVERSE2D_AMP_DTYPE=auto|fp16|bf16` as appropriate. Respect
  device capability checks and keep Converse2D weights and bias in FP32.
- Distinguish spatial I/O, spectrum storage, FFT butterfly arithmetic and
  solve/accumulation precision. Current `LoopHalf` and `ColumnHalf` inference
  paths use scaled `__half2` storage with FP32 FFTs and solves.
  `CONVERSE2D_SCALED_SPECTRUM=0|1|force` controls this storage policy.
- **16-bit FFT arithmetic is an active, permitted experiment.** Keep experimental
  routes selectable independently of existing baselines. Document which stages
  run at 16 bits, scaling and normalization, supported shapes and GPU targets,
  and when execution falls back to FP32. Verify actual dispatch before claiming
  accuracy or speedups. Preserve defaults unless intentionally changing them.
- Keep TF32 and fast-math disabled. Preserve broadcast reductions, shared-input
  gradient order, per-call differentiable kernel transforms and higher-order
  ATen fallbacks. Do not cache differentiable kernel spectra across training
  calls. Internal wider accumulators do not imply a public FP64 backend.

## Performance work

- Profile the actual route before tuning. Record the selected kernels and
  compare default dispatch with forced candidates on identical inputs.
  Prefer hardware capabilities and resource limits over device names or
  model-specific exceptions.
- Measure cold and warm calls, eager execution and CUDA Graph replay separately.
  Report wall time, GPU time, blocking synchronization, peak memory and saved
  activations as applicable. Separate operator results from end-to-end results.
  Use paired runs and report outliers as well as aggregate changes.
- Optimize and validate primarily on H200 (`sm_90`) and RTX 5060 Ti (`sm_120`).
  A100 (`sm_80`) is an optional compatibility target. Skip routine A100
  availability probes and do not block merges on A100 access. Record the
  revisions and devices actually tested and flag missing coverage.

## Validation

- For FP32 arithmetic, compare the candidate and `test/fp32_baseline.py` against
  the independent Python FP64 reference in `models/converse_core.py` using
  `test/numerical_policy.py`. Relative-L2 factors are 1.25× normal
  and 1.50× weak, with 1.50× max-abs and the documented floors. Report per-case
  and multi-seed results separately. Identify the path tested, especially when
  a test forces `full` instead of exercising the default. Bitwise comparisons
  remain useful for exact contracts and diagnostics.
- For mixed precision and 16-bit FFTs, compare against FP32 and a matched
  baseline using the same quantized inputs and upstream gradients. Apply the
  relevant dtype-specific tolerances and report errors and nonfinite values.
  Exercise weak regularization, cancellation, large dynamic range, unsupported
  shapes, gradients where applicable, and cold capture/replay for graph changes.
  Short training trajectories do not establish convergence.
- For solver or cache changes, include spectral zeros, broadcast kernels,
  varying batch sizes, FP16/BF16 to FP32 transitions and cache invalidation.
  For training graphs, replay after changing weights in place and compare
  outputs and gradients against a fresh reference.
- For production code changes, use checked builds and run the affected tests
  plus the release suite. See `Converse2D/README.md` and `test/README.md`.
  On Windows, run each command from the root of the checkout under test in a
  fresh PowerShell session with the same toolchain settings.

  ```powershell
  & ./tools/run.ps1 test/extension_loader.py
  & ./tools/run.ps1 -m unittest discover -s test -p 'test_*.py' -v
  ```
