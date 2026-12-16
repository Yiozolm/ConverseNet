"""Tests for LoopHalf and the padded s=1 ColumnFloat/ColumnHalf kernels."""
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from numerical_policy import assert_budget, error_metrics
from support import CUDATestCase, ExtensionTestCase


# Dynamic SMEM bytes for the cuFFTDx plans. The second value is the unpadded
# LoopFloat plan size, or zero when that shape only has a three-pass plan.
_LOOP_PLANS = {
    (128, 256): (83_472, 148_480),
    (256, 128): (84_240, 149_504),
    (192, 192): (87_952, 161_280),
    (196, 196): (91_792, 167_776),
    (200, 200): (95_456, 174_400),
    (256, 256): (141_840, 0),
}


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    ad = a.detach().double()
    bd = b.detach().double()
    return float((ad - bd).norm() / bd.norm().clamp_min(1e-30))


def _device_cc() -> int:
    maj, minr = torch.cuda.get_device_capability(0)
    return maj * 10 + minr


def _has_bf16() -> bool:
    return _device_cc() >= 80


def _column_fixture(size, kernel, *, width=None, pad=2, batch=1, channels=2, batched_kernels=False):
    generator = torch.Generator(device="cuda").manual_seed(9700 + size + kernel)
    width = size if width is None else width
    x = torch.randn(batch, channels, size - 2 * pad, width - 2 * pad,
                    device="cuda", generator=generator)
    weight = torch.randn(batch if batched_kernels else 1, channels, kernel * kernel,
                         device="cuda", generator=generator).softmax(-1)
    weight = weight.reshape(-1, channels, kernel, kernel).requires_grad_()
    bias = torch.zeros(1, channels, 1, 1, device="cuda", requires_grad=True)
    return x, weight, bias


def _column_call(x, weight, bias, mode, *, pad=2, padding_mode="circular", eps=1e-5):
    with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": mode}):
        if pad == 0:
            return torch.ops.converse2d.forward(x, x, weight, bias, 1, eps, "v7")
        return torch.ops.converse2d._inference_padded_s1(x, weight, bias, pad, padding_mode, eps)


def _padded_reference(solve, x, weight, bias, pad, mode, eps):
    if pad:
        x = F.pad(x, (pad,) * 4, mode=mode)
    y = solve(x, x, weight, bias, 1, eps)
    return y[..., pad:-pad, pad:-pad] if pad else y


def _cuda_kernels(call):
    call()  # Warm the tap cache before observing steady-state routing.
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
        output = call()
        torch.cuda.synchronize()
    return output, {event.name for event in trace.events()}


def _column_kernels(call):
    output, names = _cuda_kernels(call)
    return output, {name for name in names if "padded_columns" in name}


class PaddedLargeS1PolicyCPU(ExtensionTestCase):
    def test_prewarm_min_lambda_cpu_tracks_bias_and_epsilon(self):
        bias = torch.nn.Parameter(torch.tensor([0.0, -3.0]))
        ops = torch.ops.converse2d
        self.addCleanup(ops.clear_cache)
        with torch.no_grad():
            for eps in (1e-5, 1e-3):
                self.assertEqual(ops.prewarm_min_lambda(bias, eps), ((bias - 9).sigmoid() + eps).min().item())
            bias.fill_(-40)
            self.assertEqual(ops.prewarm_min_lambda(bias, eps), ((bias - 9).sigmoid() + eps).min().item())
            bias.data = torch.tensor([-8.0, -12.0])
            self.assertEqual(ops.prewarm_min_lambda(bias, eps), ((bias - 9).sigmoid() + eps).min().item())

    def test_cuda_graph_signature_tracks_scaled_spectrum_env(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph

        model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="pytorch").eval()
        runner = USRNetCUDAGraph(model)
        try:
            dev = torch.device("cpu")
            with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "0"}):
                sig_off = runner._model_signature(dev)[0]
            with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "1"}):
                sig_on = runner._model_signature(dev)[0]
            self.assertNotEqual(sig_off, sig_on)
        finally:
            runner.clear()


class PaddedLargeS1CUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_AMP_MODE": "off",
            "CONVERSE2D_AMP_DTYPE": "auto",
            "CONVERSE2D_SCALED_SPECTRUM": "1",
        })
        env.start()
        self.addCleanup(env.stop)
        previous = torch.ops.converse2d._set_inference_path("fixed")
        self.addCleanup(torch.ops.converse2d._set_inference_path, previous)
        self.addCleanup(torch.ops.converse2d._set_mixed_io, None)
        self.addCleanup(torch.ops.converse2d.clear_cache)

    def assert_column_path(self, kernels, storage):
        self.assertTrue(kernels, "no padded column kernel observed")
        self.assertTrue(all(storage in name for name in kernels), kernels)

    def assert_no_scaled_spectrum(self, kernels):
        self.assertFalse(any(token in name for name in kernels for token in
                             ("fused_loop_half_spectrum", "column_half", "__half2")), kernels)

    @torch.no_grad()
    def test_unpadded_loop_half_dispatch_and_accuracy(self):
        from fp32_baseline import converse2d_fp32
        from models.converse_core import converse2d_reference

        props = torch.cuda.get_device_properties(0)
        max_smem = props.shared_memory_per_block_optin
        l2_per_sm = props.L2_cache_size // props.multi_processor_count
        dtypes = [torch.float16, torch.bfloat16] if _has_bf16() else [torch.float16]
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            for (h, w), (half_smem, float_smem) in _LOOP_PLANS.items():
                x, weight, bias = _column_fixture(h, 5, width=w, pad=0, batch=2, batched_kernels=True)
                for dtype in dtypes:
                    with self.subTest(h=h, w=w, dtype=dtype):
                        mixed = x.to(dtype)

                        def call(mode):
                            return _column_call(mixed, weight, bias, mode, pad=0)

                        plain, kernels = _cuda_kernels(lambda: call("0"))
                        self.assert_no_scaled_spectrum(kernels)
                        has_fused_gen = 0 < float_smem <= max_smem
                        plain_has_row_dx = any("row_r2c" in name for name in kernels)
                        col_half_fits = 0 < torch.ops.converse2d._column_half_smem(h, w, padded=False) <= max_smem
                        fp32 = _padded_reference(converse2d_fp32, mixed.float(), weight, bias, 0, "", 1e-5)
                        fp64 = _padded_reference(converse2d_reference, mixed.double(), weight.double(),
                                                 bias.double(), 0, "", 1e-5)
                        tol = 1.5e-3 if dtype == torch.float16 else 4e-3
                        peak_tol = 2e-3 if dtype == torch.float16 else 6e-3
                        for mode in ("1", "force"):
                            with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": mode}):
                                plan_path, _, _, _ = torch.ops.converse2d._plan_s1_mixed(
                                    0, x.shape[0], x.shape[1], h, w, 0, 5, dtype, False, True)
                            actual, kernels = _cuda_kernels(lambda: call(mode))
                            if mode == "force" and half_smem <= max_smem:
                                if not has_fused_gen:
                                    self.assertEqual(plan_path, "loop_half", (mode, plan_path, kernels))
                                elif col_half_fits and (plain_has_row_dx or any("row_r2c" in name for name in kernels)):
                                    # solve_unpadded picks LoopHalf only when its active blocks/SM
                                    # strictly exceed FusedGen (accounting for registers, not only
                                    # SMEM — e.g. 128x256 on sm_90 is 149-reg / 1-block limited),
                                    # otherwise falling through to ColumnHalf when eligible.
                                    self.assertIn(plan_path, ("loop_half", "col_half"), (mode, plan_path, kernels))
                            self.assertEqual(any("fused_loop_half_spectrum" in name for name in kernels),
                                             plan_path == "loop_half", (mode, plan_path, kernels))
                            if plan_path == "col_half":
                                self.assertTrue(any("column_half_taps" in name for name in kernels),
                                                (mode, plan_path, kernels))
                            self.assertEqual(actual.dtype, dtype)
                            for output in (actual, plain):
                                for ref in (fp64, fp32):
                                    metrics = error_metrics(output, ref)
                                    self.assertTrue(metrics["finite"], metrics)
                                    self.assertLess(metrics["rel_l2"], tol, metrics)
                                    peak = float(ref.abs().max())
                                    self.assertLessEqual(metrics["max_abs"], peak_tol * peak + 1e-6, metrics)

    @torch.no_grad()
    def test_loop_half_zero_and_dc_dominated_impulse(self):
        from models.converse_core import converse2d_reference

        max_smem = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
        if max_smem < _LOOP_PLANS[(192, 192)][0]:
            self.skipTest("192² LoopHalf exceeds the device opt-in shared memory")
        dtypes = [torch.float16, torch.bfloat16] if _has_bf16() else [torch.float16]

        def centered(y):
            y = y.double()
            return y - y.mean(dim=(-2, -1), keepdim=True)

        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            for size, pad in ((192, 0), (192, 2), (196, 2)):
                if max_smem < _LOOP_PLANS[(size, size)][0]:
                    continue
                x, weight, bias = _column_fixture(size, 5, pad=pad)
                for dtype in dtypes:
                    with self.subTest(size=size, pad=pad, dtype=dtype):
                        zero = torch.zeros_like(x, dtype=dtype)
                        signal = torch.full_like(zero, 1000)
                        signal[..., 91, 97] += 1024
                        signal64 = signal.double()
                        dc = signal64.mean(dim=(-2, -1)).square().mean()
                        self.assertGreater(float(dc / signal64.square().mean()), 0.999)

                        def call(data, mode="force"):
                            return _column_call(data, weight, bias, mode, pad=pad)

                        actual, kernels = _cuda_kernels(lambda: call(zero))
                        self.assertTrue(torch.equal(actual, zero))
                        uses_half = any("fused_loop_half_spectrum" in name for name in kernels)
                        if pad or max_smem < _LOOP_PLANS[(size, size)][1]:
                            self.assertTrue(uses_half, kernels)
                        elif not uses_half:
                            # The unpadded occupancy gate can retain LoopFloat.
                            self.assertTrue(torch.equal(actual, call(zero, "0")))
                        high = _padded_reference(converse2d_reference, signal64, weight.double(),
                                                 bias.double(), pad, "circular", 1e-5)
                        actual = call(signal)
                        self.assertTrue(torch.isfinite(actual).all().item())
                        self.assertLess(_rel_l2(actual, high), 3e-3)
                        # Compare after rounding the reference to the public I/O dtype.
                        self.assertLess(_rel_l2(centered(actual), centered(high.to(dtype))), 3e-2)

    @torch.no_grad()
    def test_loop_half_weak_regularizer_and_fp32_force_fallback(self):
        from fp32_baseline import converse2d_fp32
        from models.converse_core import converse2d_reference

        for pad in (0, 2):
            x, weight, bias = _column_fixture(192, 3, pad=pad)
            weight.zero_()
            weight[..., 1, 1] = 0.75
            weight[..., 1, 0] = weight[..., 1, 2] = 0.125
            bias.fill_(-40)
            mixed = x.half()
            eps = 1e-6
            with self.subTest(pad=pad), patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
                plain = _column_call(mixed, weight, bias, "0", pad=pad, eps=eps)
                for mode in ("1", "force"):
                    actual, kernels = _cuda_kernels(
                        lambda: _column_call(mixed, weight, bias, mode, pad=pad, eps=eps))
                    self.assert_no_scaled_spectrum(kernels)
                    self.assertTrue(torch.equal(actual, plain))

            with self.subTest(pad=pad), patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "off"}):
                for regime in ("weak", "normal"):
                    if regime == "normal":
                        bias.zero_()
                    actual, kernels = _cuda_kernels(
                        lambda: _column_call(x, weight, bias, "force", pad=pad, eps=eps))
                    self.assert_no_scaled_spectrum(kernels)
                    self.assertEqual(actual.dtype, torch.float32)
                    fp32 = _padded_reference(converse2d_fp32, x, weight, bias, pad, "circular", eps)
                    fp64 = _padded_reference(converse2d_reference, x.double(), weight.double(),
                                             bias.double(), pad, "circular", eps)
                    assert_budget(self, (actual,), (fp32,), (fp64,), regime=regime)

    @torch.no_grad()
    def test_unpadded_loop_half_graph_warm_and_cold_cache(self):
        half_smem, float_smem = _LOOP_PLANS[(192, 192)]
        max_smem = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
        if max_smem < half_smem or float_smem <= max_smem < 2 * half_smem:
            self.skipTest("192² unpadded LoopHalf requires a one-pass or occupancy gain")
        ops = torch.ops.converse2d
        stream = torch.cuda.Stream()
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            for warm in (False, True):
                with self.subTest(warm=warm):
                    x, weight, bias = _column_fixture(192, 5, pad=0)
                    mixed = x.half()
                    stream.wait_stream(torch.cuda.current_stream())
                    graph = torch.cuda.CUDAGraph()
                    ops.begin_graph_cache()
                    try:
                        with torch.cuda.stream(stream):
                            if warm:
                                _column_call(mixed, weight, bias, "force", pad=0)
                        stream.synchronize()
                        with torch.cuda.graph(graph, stream=stream):
                            captured = _column_call(mixed, weight, bias, "force", pad=0)
                    finally:
                        owned_taps = ops.end_graph_cache()

                    def replay():
                        graph.replay()
                        return captured

                    actual, kernels = _cuda_kernels(replay)
                    self.assertEqual(any("fused_loop_half_spectrum" in name for name in kernels), warm, kernels)
                    expected = _column_call(mixed, weight, bias, "force" if warm else "0", pad=0)
                    self.assertTrue(torch.equal(actual, expected))
                    graph.reset()
                    del owned_taps

    @torch.no_grad()
    def test_column_half_padded_and_unpadded_accuracy(self):
        from fp32_baseline import converse2d_fp32
        from models.converse_core import converse2d_reference

        dtypes = [(torch.float16, 1.5e-3)]
        if _has_bf16():
            dtypes.append((torch.bfloat16, 6e-3))
        cases = [(2, "circular", 3), (2, "replicate", 5), (2, "reflect", 7),
                 (2, "constant", 5), (0, "circular", 3)]
        props = torch.cuda.get_device_properties(0)
        big_l2_per_sm = props.L2_cache_size // props.multi_processor_count >= 512 * 1024
        high_sm_hbm = not big_l2_per_sm and props.multi_processor_count >= 80
        has_tma = _device_cc() >= 90
        budget = int(0.55 * props.L2_cache_size) if props.L2_cache_size else 4 << 20
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            for size in (256, 384, 512, 1024):
                if size == 256 and props.shared_memory_per_block_optin >= _LOOP_PLANS[(256, 256)][0]:
                    # The LoopHalf tests cover this shape on large-SMEM GPUs.
                    continue
                pitch = (size // 2 + 8) & ~7
                # Use multiple row/column chunks and a distinct kernel per (B, C).
                batch = 2 + props.L2_cache_size // (2 * size * pitch * 8)
                for mode, settings in (("force", cases), ("1", cases[:4])):
                    for pad, padding_mode, kernel in settings:
                        smem = torch.ops.converse2d._column_half_smem(size, size, padded=pad > 0)
                        fits_half = 0 < smem <= props.shared_memory_per_block_optin
                        if mode == "force" and not fits_half:
                            continue
                        x, weight, bias = _column_fixture(
                            size, kernel, pad=pad, batch=batch if mode == "1" else 1,
                            batched_kernels=mode == "1")
                        high = _padded_reference(converse2d_reference, x.double(), weight.double(),
                                                 bias.double(), pad, padding_mode, 1e-5)
                        baseline = _padded_reference(converse2d_fp32, x, weight, bias,
                                                     pad, padding_mode, 1e-5)
                        for dtype, tol in dtypes:
                            with self.subTest(size=size, pad=pad, padding=padding_mode, kernel=kernel,
                                              dtype=dtype, scaled=mode):
                                mixed = x.to(dtype)

                                def call():
                                    return _column_call(mixed, weight, bias, mode,
                                                        pad=pad, padding_mode=padding_mode)

                                if padding_mode == "reflect" and dtype == torch.float16:
                                    with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": mode}):
                                        plan_path, _, _, _ = torch.ops.converse2d._plan_s1_mixed(
                                            0, x.shape[0], x.shape[1], x.shape[2], x.shape[3],
                                            pad, kernel, dtype, False, True)
                                    actual, all_kernels = _cuda_kernels(call)
                                    kernels = {n for n in all_kernels if "padded_columns" in n}
                                    if mode == "force":
                                        self.assert_column_path(kernels, "__half2")
                                    elif plan_path == "col_half":
                                        self.assert_column_path(kernels, "__half2")
                                    elif plan_path == "col_float":
                                        self.assert_column_path(kernels, "float2")
                                    else:
                                        self.assertEqual(plan_path, "fallback")
                                        self.assertTrue(any("column" in n for n in all_kernels), sorted(all_kernels))
                                else:
                                    actual = call()
                                self.assertEqual(actual.dtype, dtype)
                                metrics = error_metrics(actual, high)
                                self.assertTrue(metrics["finite"], metrics)
                                self.assertLess(metrics["rel_l2"], tol, metrics)
                                self.assertLess(_rel_l2(actual, baseline), tol)

    @torch.no_grad()
    def test_column_half_zero_and_dc_dominated_input(self):
        from models.converse_core import converse2d_reference

        x, weight, bias = _column_fixture(512, 5)
        dtypes = [(torch.float16, 2.0)]
        if _has_bf16():
            dtypes.append((torch.bfloat16, 8.0))
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            for dtype, noise in dtypes:
                with self.subTest(dtype=dtype):
                    zero = _column_call(torch.zeros_like(x, dtype=dtype), weight, bias, "force")
                    self.assertTrue(torch.equal(zero, torch.zeros_like(zero)))
                    # Preserve nonzero noise after converting the large DC level to mixed I/O.
                    signal = (1000 + noise * x).to(dtype)
                    signal[..., 233, 249] += 64
                    signal64 = signal.double()
                    mean = signal64.mean(dim=(-2, -1), keepdim=True)
                    dc_fraction = mean.square().mean() / signal64.square().mean()
                    self.assertGreater(dc_fraction.item(), 0.999)
                    high = _padded_reference(converse2d_reference, signal64, weight.double(),
                                             bias.double(), 2, "circular", 1e-5)
                    actual = _column_call(signal, weight, bias, "force")
                    self.assertTrue(torch.isfinite(actual).all().item())
                    self.assertLess(_rel_l2(actual, high), 3e-3)

                    def centered(y):
                        y = y.double()
                        return y - y.mean(dim=(-2, -1), keepdim=True)

                    # Round the reference once for the zero-mean comparison to
                    # isolate spectral storage from the spatial I/O resolution.
                    self.assertLess(_rel_l2(centered(actual), centered(high.to(dtype))), 3e-2)

    @torch.no_grad()
    def test_column_half_routing_gates_and_fp32_budget(self):
        from fp32_baseline import converse2d_fp32
        from models.converse_core import converse2d_reference

        x, weight, bias = _column_fixture(512, 7)
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            mixed = x.half()
            workspace = x.shape[0] * x.shape[1] * 512 * 264 * 8
            l2 = torch.cuda.get_device_properties(0).L2_cache_size
            budget = int(0.55 * l2) if l2 else 4 << 20
            if workspace <= budget:
                small, kernels = _column_kernels(lambda: _column_call(mixed, weight, bias, "1"))
                self.assert_column_path(kernels, "float2")
                self.assertTrue(torch.equal(small, _column_call(mixed, weight, bias, "0")))
            bias.fill_(-40)
            eps = 1e-8
            large = mixed.repeat(budget // workspace + 1, 1, 1, 1)
            expected = _column_call(large, weight, bias, "0", eps=eps)
            for mode in ("1", "force"):
                actual, kernels = _column_kernels(lambda: _column_call(large, weight, bias, mode, eps=eps))
                self.assert_column_path(kernels, "float2")
                self.assertTrue(torch.equal(actual, expected))
            high = _padded_reference(converse2d_reference, mixed.double(), weight.double(),
                                     bias.double(), 2, "circular", eps)
            self.assertLess(_rel_l2(expected[:1], high), 1e-3)

        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "off"}):
            for regime, eps in (("weak", 1e-8), ("normal", 1e-5)):
                with self.subTest(regime=regime):
                    if regime == "normal":
                        bias.zero_()
                    expected = _column_call(x, weight, bias, "0", eps=eps)
                    actual, kernels = _column_kernels(lambda: _column_call(x, weight, bias, "force", eps=eps))
                    self.assertFalse(any("__half2" in name for name in kernels), kernels)
                    self.assertEqual(actual.dtype, torch.float32)
                    self.assertTrue(torch.equal(actual, expected))
                    baseline = _padded_reference(converse2d_fp32, x, weight, bias, 2, "circular", eps)
                    high = _padded_reference(converse2d_reference, x.double(), weight.double(),
                                             bias.double(), 2, "circular", eps)
                    assert_budget(self, (actual,), (baseline,), (high,), regime=regime)

    @torch.no_grad()
    def test_column_half_cuda_graph_warm_and_cold_cache(self):
        x, weight, bias = _column_fixture(512, 5)
        x = x.half()
        ops = torch.ops.converse2d
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            for warm in (True, False):
                with self.subTest(warm=warm):
                    graph = torch.cuda.CUDAGraph()
                    ops.begin_graph_cache()
                    try:
                        with torch.cuda.stream(stream):
                            if warm:
                                _column_call(x, weight, bias, "force")
                        stream.synchronize()
                        with torch.cuda.graph(graph, stream=stream):
                            captured = _column_call(x, weight, bias, "force")
                    finally:
                        owned_taps = ops.end_graph_cache()
                    graph.replay()
                    expected = _column_call(x, weight, bias, "force" if warm else "0")
                    self.assertTrue(torch.equal(captured, expected))
                    graph.reset()
                    del owned_taps

    def test_loop_half_192_and_column_float_252_accuracy(self):
        from models.util_converse import Converse2D

        dtypes = [("fp16", torch.float16, 4e-3)]
        if _has_bf16():
            dtypes.append(("bf16", torch.bfloat16, 2.5e-2))

        cases = [
            # (H0, W0, pad, pmode, K)
            (192, 192, 2, "circular", 5),
            (192, 192, 2, "replicate", 5),
            (192, 192, 2, "reflect", 5),
            (192, 192, 2, "constant", 3),
            (196, 196, 2, "circular", 7),
            (252, 252, 2, "circular", 5),
            (252, 252, 2, "replicate", 5),
        ]
        with torch.inference_mode():
            for H0, W0, pad, pmode, K in cases:
                g = torch.Generator(device="cuda").manual_seed(9400 + H0 + K)
                B, C = 2, 32
                x32 = torch.randn((B, C, H0, W0), generator=g, device="cuda")
                mod = Converse2D(C, C, K, scale=1, padding=pad, padding_mode=pmode, backend="cuda").cuda()
                with torch.no_grad():
                    w = torch.softmax(torch.randn((1, C, K * K), generator=g, device="cuda"), dim=-1).view(1, C, K, K)
                    mod.weight.copy_(w)
                    mod.bias.zero_()
                y_ref = mod(x32)

                with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io", "CONVERSE2D_SCALED_SPECTRUM": "1"}):
                    for dt_name, dt, tol in dtypes:
                        with self.subTest(H0=H0, pmode=pmode, K=K, dtype=dt_name):
                            yl = mod(x32.to(dt))
                            self.assertEqual(yl.dtype, dt)
                            self.assertTrue(torch.isfinite(yl).all().item())
                            self.assertLess(_rel_l2(yl, y_ref), tol)

    def test_weak_lambda_auto_protection_and_extreme_bf16_scale(self):
        from models.util_converse import Converse2D

        # Weak regularization (min_lambda ~ 1e-8 < 1e-5): LoopHalf must auto-skip
        # so FP16 spectrum quantization never amplifies small denominators.
        g = torch.Generator(device="cuda").manual_seed(9501)
        x32 = torch.randn((2, 16, 192, 192), generator=g, device="cuda")
        mod = Converse2D(16, 16, 5, scale=1, padding=2, padding_mode="circular", eps=1e-8, backend="cuda").cuda()
        with torch.no_grad():
            mod.weight.copy_(torch.softmax(torch.randn((1, 16, 25), generator=g, device="cuda"), dim=-1).view(1, 16, 5, 5))
            mod.bias.fill_(-40.0)
        with torch.inference_mode():
            y_ref = mod(x32)
            with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io", "CONVERSE2D_SCALED_SPECTRUM": "1"}):
                y_fp16 = mod(x32.to(torch.float16))
            self.assertTrue(torch.isfinite(y_fp16).all().item())
            self.assertLess(_rel_l2(y_fp16, y_ref), 1.5e-2)

            # Extreme BF16 amplitude (65536x) exceeds FP16 max (65504) if unscaled;
            # Row and column spectrum scaling must keep output finite and accurate.
            if _has_bf16():
                mod_norm = Converse2D(16, 16, 5, scale=1, padding=2, padding_mode="circular", eps=1e-5, backend="cuda").cuda()
                with torch.no_grad():
                    mod_norm.weight.copy_(mod.weight)
                    mod_norm.bias.zero_()
                x_huge = x32 * 65536.0
                y_huge_ref = mod_norm(x_huge)
                with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io", "CONVERSE2D_SCALED_SPECTRUM": "1"}):
                    y_huge_bf16 = mod_norm(x_huge.to(torch.bfloat16))
                self.assertTrue(torch.isfinite(y_huge_bf16).all().item())
                self.assertLess(_rel_l2(y_huge_bf16, y_huge_ref), 2.5e-2)

    def test_usrnet_192_cuda_graph_capture_and_replay(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph

        torch.manual_seed(9601)
        model = ConverseUSRNet(num_iterations=1, in_channels=64, num_blocks=2, backend="cuda", variant="v7").cuda().eval()
        runner = USRNetCUDAGraph(model, warmup=2)
        g = torch.Generator(device="cuda").manual_seed(9602)
        lr = torch.rand((1, 3, 192, 192), generator=g, device="cuda")
        ker = torch.softmax(torch.randn((1, 1, 49), generator=g, device="cuda"), dim=-1).view(1, 1, 7, 7)

        try:
            with torch.inference_mode():
                y_fp32 = model(lr, ker, 1)
                with patch.dict(os.environ, {
                    "CONVERSE2D_AMP_MODE": "branch",
                    "CONVERSE2D_AMP_DTYPE": "fp16",
                    "CONVERSE2D_SCALED_SPECTRUM": "1",
                }):
                    y_eager = model(lr, ker, 1)
                    y_graph = runner(lr, ker, 1)
                self.assertTrue(torch.equal(y_graph, y_eager))
                self.assertLess(_rel_l2(y_graph, y_fp32), 5e-3)
        finally:
            runner.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
