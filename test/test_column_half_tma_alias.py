"""Scaled half-spectrum inference through the unpadded and alias column passes."""
import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from unittest.mock import patch

import torch
import torch.nn.functional as F

from fp32_baseline import converse2d_fp32
from models.converse_core import converse2d_reference
from numerical_policy import assert_budget, error_metrics
from support import CUDATestCase


def fixture(h, w, scale, *, batch=1, channels=2, kh=3, batched=False):
    gen = torch.Generator(device="cuda").manual_seed(6264 + h + w + scale)
    x = torch.randn((batch, channels, h, w), device="cuda", generator=gen)
    x0 = x if scale == 1 else torch.randn(
        (batch, channels, h * scale, w * scale), device="cuda", generator=gen)
    weight = torch.randn((batch if batched else 1, channels, kh * kh),
                         device="cuda", generator=gen).softmax(-1)
    weight = weight.view(-1, channels, kh, kh).requires_grad_()
    bias = torch.zeros((1, channels, 1, 1), device="cuda", requires_grad=True)
    return x, x0, weight, bias


def solve(data, scale, *, nearest=False, eps=1e-5):
    x, x0, weight, bias = data
    if nearest:
        return torch.ops.converse2d._nearest_forward(x, weight, bias, scale, eps, "v7")
    return torch.ops.converse2d.forward(x, x0, weight, bias, scale, eps, "v7")


def cast_spatial(data, dtype):
    x, x0, weight, bias = data
    mixed = x.to(dtype)
    return mixed, mixed if x0 is x else x0.to(dtype), weight, bias


def reference_inputs(data, scale, nearest):
    x, x0, weight, bias = data
    if nearest:
        x0 = F.interpolate(x.float(), scale_factor=scale, mode="nearest")
    return x, x0, weight, bias


def profile_call(call, *, warm=True):
    if warm:
        call()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
        result = call()
        torch.cuda.synchronize()
    return result, {event.name for event in trace.events()}


class ColumnHalfCUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_INFERENCE_PATH": "fixed",
            "CONVERSE2D_AMP_MODE": "io",
            "CONVERSE2D_AMP_DTYPE": "fp16",
            "CONVERSE2D_SCALED_SPECTRUM": "force",
            "CONVERSE2D_ROW_CUFFTDX": "",
            "CONVERSE2D_TMA": "1",
            "CONVERSE2D_TMA_PIPE2": "0",
        })
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(torch.ops.converse2d._set_mixed_io, None)
        self.addCleanup(torch.ops.converse2d.clear_cache)
        previous = torch.ops.converse2d._set_inference_path("fixed")
        self.addCleanup(torch.ops.converse2d._set_inference_path, previous)
        self.cc = torch.cuda.get_device_capability()[0]
        props = torch.cuda.get_device_properties(0)
        self.max_smem = props.shared_memory_per_block_optin
        self.loop_half_256_fits = self.max_smem >= 141_840
        l2 = self.l2 = props.L2_cache_size
        self.budget = int(0.55 * l2) if l2 > 0 else 4 << 20

    def half_fits(self, h, w, scale, nearest=False):
        smem = torch.ops.converse2d._column_half_smem(h * scale, w * scale, scale, nearest)
        return 0 < smem <= self.max_smem

    def assert_column_float(self, names, scale):
        self.assertFalse(any("column_half" in name for name in names), sorted(names))
        token = "column_taps" if scale == 1 else "alias_"
        self.assertTrue(any(token in name and "column" in name for name in names), sorted(names))

    def assert_kernels(self, names, scale, *, nearest=False, portable=False, pipe2=False):
        col = "column_half_taps" if scale == 1 else "alias_column_half"
        transport = "portable" if portable or self.cc < 9 else "tma"
        column_transport = "portable" if nearest else transport
        if column_transport == "tma":
            column_transport += "_pipe2" if pipe2 else "_1buf"
        self.assertTrue(any(f"{col}_{column_transport}" in name for name in names), sorted(names))
        self.assertTrue(any(f"row_c2r_half_{transport}" in name for name in names), sorted(names))
        r2c = any(f"row_r2c_half_{transport}" in name for name in names)
        self.assertEqual(r2c, not nearest, sorted(names))

    def assert_mixed_accuracy(self, actual, data, scale, nearest=False):
        # Compare with the references on the representable spatial input.
        # The extra FP16 spectrum rounding is measured independently of AMP I/O.
        values = reference_inputs(data, scale, nearest)
        high = converse2d_reference(*(t.double() for t in values), scale, 1e-5)
        baseline = converse2d_fp32(*(t.float() for t in values), scale, 1e-5)
        for ref in (high, baseline):
            metrics = error_metrics(actual, ref)
            self.assertTrue(metrics["finite"], metrics)
            self.assertLess(metrics["rel_l2"], 1.5e-3 if actual.dtype == torch.float16 else 4e-3, metrics)
            peak = float(ref.abs().max())
            self.assertLessEqual(metrics["max_abs"], (0.002 if actual.dtype == torch.float16 else 0.006) * peak + 1e-6,
                                 metrics)

    @torch.no_grad()
    def test_s1_tma_and_portable_accuracy(self):
        dtypes = [torch.float16, torch.bfloat16] if self.cc >= 8 else [torch.float16]
        # Include the rectangular plans and H=768 FactorizedColumnFFT.
        shapes = [(256, 256), (384, 384), (512, 512), (1024, 1024),
                  (128, 192), (192, 128), (200, 512), (768, 512)]
        if self.loop_half_256_fits:
            # On large-SMEM devices, forced 256² uses LoopHalf.
            shapes[0] = (256, 192)
        shapes = [(h, w) for h, w in shapes if self.half_fits(h, w, 1)]
        for index, (h, w) in enumerate(shapes):
            raw = fixture(h, w, 1, kh=(3, 5, 7)[index % 3])
            for dtype in dtypes:
                with self.subTest(h=h, w=w, dtype=dtype):
                    data = cast_spatial(raw, dtype)
                    actual, names = profile_call(lambda: solve(data, 1))
                    self.assert_kernels(names, 1)
                    self.assertEqual(actual.dtype, dtype)
                    self.assert_mixed_accuracy(actual, data, 1)
                    if dtype == torch.float16:
                        with patch.dict(os.environ, {"CONVERSE2D_TMA": "0"}):
                            portable, names = profile_call(lambda: solve(data, 1))
                        self.assert_kernels(names, 1, portable=True)
                        self.assert_mixed_accuracy(portable, data, 1)

    @torch.no_grad()
    def test_alias_tma_portable_and_nearest_accuracy(self):
        dtypes = [torch.float16, torch.bfloat16] if self.cc >= 8 else [torch.float16]
        # Rectangular plans exercise TX=12/24 and factorized heights as well as
        # full tiles, unaligned mirrored loads and DC/Nyquist-only edge tiles.
        shapes = [(2, 128, 128), (2, 192, 192), (2, 256, 256),
                  (3, 64, 64), (3, 128, 128), (2, 96, 128), (2, 384, 256),
                  (2, 512, 256), (3, 96, 128), (3, 192, 128), (3, 256, 128), (2, 64, 64)]
        for index, (scale, h, w) in enumerate(shapes):
            priors = [nearest for nearest in (False, True) if self.half_fits(h, w, scale, nearest)]
            if not priors:
                continue
            raw = fixture(h, w, scale, kh=(3, 5, 7)[index % 3])
            for dtype in dtypes:
                data = cast_spatial(raw, dtype)
                for nearest in priors:
                    with self.subTest(scale=scale, h=h, w=w, dtype=dtype, nearest=nearest):
                        call = lambda: solve(data, scale, nearest=nearest)
                        actual, names = profile_call(call)
                        self.assert_kernels(names, scale, nearest=nearest)
                        self.assertEqual(actual.dtype, dtype)
                        self.assert_mixed_accuracy(actual, data, scale, nearest)
                        if dtype == torch.float16 and not nearest:
                            with patch.dict(os.environ, {"CONVERSE2D_TMA": "0"}):
                                portable, names = profile_call(call)
                            self.assert_kernels(names, scale, portable=True)
                            self.assert_mixed_accuracy(portable, data, scale, nearest)

    @torch.no_grad()
    def test_auto_l2_gate_and_persistent_pipe2(self):
        cases = ((1, 512, False), (2, 256, False), (3, 128, False), (2, 256, True), (3, 128, True))
        for scale, size, nearest in cases:
            if not self.half_fits(size, size, scale, nearest):
                continue
            with self.subTest(scale=scale, nearest=nearest):
                hr = scale * size
                bytes_per_plane = hr * ((hr // 2 + 8) & ~7) * 8
                # Cross the whole-workspace threshold even after compression.
                batch = max(2, (3 * self.budget) // (2 * bytes_per_plane) + 2)
                small = cast_spatial(fixture(size, size, scale, channels=1), torch.float16)
                large = cast_spatial(fixture(size, size, scale, batch=batch, batched=True), torch.float16)
                with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "1"}):
                    if bytes_per_plane <= self.budget:
                        _, names = profile_call(lambda: solve(small, scale, nearest=nearest))
                        self.assertFalse(any("column_half" in name for name in names), names)
                    _, names = profile_call(lambda: solve(large, scale, nearest=nearest))
                    if scale == 1:
                        plan_path, _, _, _ = torch.ops.converse2d._plan_s1_mixed(
                            0, batch, 2, size, size, 0, 3, torch.float16, False, True)
                        expect_half = (plan_path == "col_half")
                    else:
                        plan_path, _, _, _ = torch.ops.converse2d._plan_alias_mixed(
                            0, batch, 2, size, size, scale, nearest, 3, torch.float16, False, True)
                        expect_half = (plan_path == "alias_col_half")
                    if expect_half:
                        self.assert_kernels(names, scale, nearest=nearest)
                    else:
                        self.assert_column_float(names, scale)
                with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "force"}):
                    one, names = profile_call(lambda: solve(large, scale, nearest=nearest))
                    self.assert_kernels(names, scale, nearest=nearest)
                    if self.cc >= 9 and not nearest:
                        with patch.dict(os.environ, {"CONVERSE2D_TMA_PIPE2": "force"}):
                            two, names = profile_call(lambda: solve(large, scale))
                        self.assert_kernels(names, scale, pipe2=True)
                        self.assertTrue(torch.equal(one, two))

    @torch.no_grad()
    def test_zero_dc_weak_regularizer_and_fp32_contract(self):
        for scale, size, nearest in ((1, 256, False), (2, 128, False), (2, 128, True),
                                      (3, 128, False), (3, 128, True)):
            with self.subTest(scale=scale, nearest=nearest):
                raw = fixture(size, size, scale, kh=3)
                x, x0, weight, bias = raw
                # Use a normalized smoothing PSF with a stronger center tap.
                weight.fill_(0.1)
                weight[..., 1, 1] = 0.2
                zero = torch.zeros_like(x).half()
                zero0 = zero if scale == 1 else torch.zeros_like(x0).half()
                actual = solve((zero, zero0, weight, bias), scale, nearest=nearest)
                self.assertTrue(torch.equal(actual, torch.zeros_like(actual)))
                dc = (100 + x).half()
                dc0 = dc if scale == 1 else (100 + x0).half()
                signal = dc.double()
                dc_fraction = signal.mean(dim=(-2, -1)).square().mean() / signal.square().mean()
                self.assertGreater(float(dc_fraction), 0.999)
                data = dc, dc0, weight, bias
                actual = solve(data, scale, nearest=nearest)
                self.assert_mixed_accuracy(actual, data, scale, nearest)
                values = reference_inputs(data, scale, nearest)
                high = converse2d_reference(*(t.double() for t in values), scale, 1e-5)
                high_at_io_precision = high.to(actual.dtype).double()
                centered = lambda y: y - y.mean(dim=(-2, -1), keepdim=True)
                self.assertLess(error_metrics(centered(actual.double()),
                                              centered(high_at_io_precision))["rel_l2"], 0.04)

                for regime, eps in (("weak", 1e-8), ("normal", 1e-5)):
                    bias.fill_(-40 if regime == "weak" else 0)
                    if regime == "weak":
                        mixed = cast_spatial(raw, torch.float16)
                        call = lambda: solve(mixed, scale, nearest=nearest, eps=eps)
                        actual, names = profile_call(call)
                        self.assertFalse(any("column_half" in name for name in names), names)
                        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "0"}):
                            self.assertTrue(torch.equal(actual, call()))

                    with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "off"}):
                        call = lambda: solve(raw, scale, nearest=nearest, eps=eps)
                        actual, names = profile_call(call)
                        self.assertEqual(actual.dtype, torch.float32)
                        self.assertFalse(any("column_half" in name for name in names), names)
                        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "0"}):
                            self.assertTrue(torch.equal(actual, call()))
                    values = reference_inputs(raw, scale, nearest)
                    baseline = converse2d_fp32(*values, scale, eps)
                    high = converse2d_reference(*(t.double() for t in values), scale, eps)
                    assert_budget(self, (actual,), (baseline,), (high,), regime=regime)

    def test_usrnet_cuda_graph_capture_and_replay(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph

        model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="cuda").cuda().eval()
        runner = USRNetCUDAGraph(model, warmup=2)
        self.addCleanup(runner.clear)
        gen = torch.Generator(device="cuda").manual_seed(654)
        kernel = torch.ones((1, 1, 7, 7), device="cuda") / 49

        # Exercise the fixed-weight data solve independently of the generated PSF path.
        def fixed_data_solve(x, kernel, scale):
            x = (x[:, :1] + kernel[..., :1, :1]).expand(-1, model.fixed_psf.shape[1], -1, -1).contiguous()
            if os.environ["CONVERSE2D_AMP_MODE"] != "off":
                x = x.half()
            nearest = model.implicit_nearest
            x0 = x if scale == 1 or nearest else F.interpolate(x, scale_factor=scale, mode="nearest")
            return solve((x, x0, model.fixed_psf, model.fixed_bias), scale, nearest=nearest, eps=model.eps)

        model.eps = 1e-5
        s1_size = 384 if self.loop_half_256_fits else 256
        cases = ((1, s1_size, False), (1, 512, False), (2, 128, True), (2, 256, True), (3, 128, True),
                 (2, 256, False), (3, 128, False))
        with patch.object(model, "_forward_impl", fixed_data_solve), torch.no_grad():
            for scale, size, nearest in cases:
                if not self.half_fits(size, size, scale, nearest):
                    continue
                model.implicit_nearest = nearest
                hr = size * scale
                channels = self.budget // (hr * ((hr // 2 + 8) & ~7) * 8) + 2
                _, _, weight, bias = fixture(2, 2, scale, channels=channels, kh=5)
                model.fixed_psf = torch.nn.Parameter(weight)
                model.fixed_bias = torch.nn.Parameter(bias)
                x = torch.rand((1, 3, size, size), generator=gen, device="cuda")
                for mode in ("force", "1"):
                    with self.subTest(scale=scale, size=size, nearest=nearest, mode=mode), patch.dict(
                        os.environ, {"CONVERSE2D_SCALED_SPECTRUM": mode}
                    ):
                        first = runner(x, kernel, scale)
                        self.assertTrue(torch.equal(first, model(x, kernel, scale)))
                        captures = runner.captures
                        changed = x.mul(0.75)
                        actual, names = profile_call(lambda: runner(changed, kernel, scale), warm=False)
                        self.assertEqual(runner.captures, captures)
                        if mode == "force":
                            expect_half = True
                        elif scale == 1:
                            plan_path, _, _, _ = torch.ops.converse2d._plan_s1_mixed(
                                0, 1, channels, size, size, 0, 5, torch.float16, True, True)
                            expect_half = (plan_path == "col_half")
                        else:
                            plan_path, _, _, _ = torch.ops.converse2d._plan_alias_mixed(
                                0, 1, channels, size, size, scale, nearest, 5, torch.float16, True, True)
                            expect_half = (plan_path == "alias_col_half")
                        if expect_half:
                            self.assert_kernels(names, scale, nearest=nearest)
                        else:
                            self.assert_column_float(names, scale)
                        self.assertTrue(torch.equal(actual, model(changed, kernel, scale)))
                        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "off"}):
                            high = model(changed, kernel, scale)
                        self.assertLess(error_metrics(actual, high)["rel_l2"], 2e-3)

    def test_standard_usrnet_graph_capture_and_replay(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph

        gen = torch.Generator(device="cuda").manual_seed(840)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(841)
            model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="cuda").cuda().eval()
        runner = USRNetCUDAGraph(model, warmup=2)
        self.addCleanup(runner.clear)
        kernel = torch.randn((1, 1, 49), device="cuda", generator=gen).softmax(-1).view(1, 1, 7, 7)
        with torch.inference_mode():
            for scale, size in ((1, 256), (1, 512), (2, 128), (2, 256), (3, 128)):
                x = torch.rand((1, 3, size, size), generator=gen, device="cuda")
                with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "off"}):
                    fp32 = model(x, kernel, scale)
                for mode in ("force", "1"):
                    with self.subTest(scale=scale, size=size, mode=mode), patch.dict(os.environ, {
                        "CONVERSE2D_AMP_MODE": "full", "CONVERSE2D_SCALED_SPECTRUM": mode,
                    }):
                        if (scale, size) == (2, 256):
                            graph, graph_names = profile_call(lambda: runner(x, kernel, scale))
                            eager, names = profile_call(lambda: model(x, kernel, scale))
                            if mode == "force":
                                expect_half = self.half_fits(size, size, scale, True)
                            else:
                                plan_path, _, _, _ = torch.ops.converse2d._plan_alias_mixed(
                                    0, 1, 64, size, size, scale, True, 7, torch.float16, False, True)
                                expect_half = (plan_path == "alias_col_half")
                            if expect_half:
                                self.assert_kernels(graph_names, scale, nearest=True)
                                self.assert_kernels(names, scale, nearest=True)
                            else:
                                self.assert_column_float(graph_names, scale)
                                self.assert_column_float(names, scale)
                        else:
                            graph = runner(x, kernel, scale)
                            eager = model(x, kernel, scale)
                        self.assertTrue(torch.equal(graph, eager))
                        self.assertLess(error_metrics(graph, fp32)["rel_l2"], 5e-3)
                runner.clear()

    def test_fresh_process_cold_start_usrnet_cuda_graph(self):
        repo = Path(__file__).resolve().parents[1]
        child = dedent("""\
            import json
            from pathlib import Path
            import sys

            repo = Path.cwd()
            sys.path[:0] = [str(repo), str(repo / "test")]

            import torch
            from models.converse_usrnet import ConverseUSRNet
            from models.cuda_graph import USRNetCUDAGraph
            from test_column_half_tma_alias import profile_call
            from support import CUDATestCase

            CUDATestCase.setUpClass()
            torch.manual_seed(841)
            model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="cuda").cuda().eval()
            runner = USRNetCUDAGraph(model, warmup=1)
            gen = torch.Generator(device="cuda").manual_seed(840)
            x = torch.rand((1, 3, 256, 256), device="cuda", generator=gen)
            kernel = torch.randn((1, 1, 49), device="cuda", generator=gen).softmax(-1)
            kernel = kernel.view(1, 1, 7, 7)
            checks = CUDATestCase()
            try:
                with torch.inference_mode():
                    # The runner is the first caller of the full model in this process.
                    graph = runner(x, kernel, 2)
                    checks.assertEqual((runner.captures, runner.cached_graphs), (1, 1))
                    changed = x.mul(0.75)
                    replay, names = profile_call(lambda: runner(changed, kernel, 2), warm=False)
                    checks.assertEqual((runner.captures, runner.cached_graphs), (1, 1))
                    checks.assert_bytes_equal(graph, model(x, kernel, 2), "cold graph")
                    checks.assert_bytes_equal(replay, model(changed, kernel, 2), "graph replay")
            finally:
                runner.clear()
            print(json.dumps(sorted(names)))
            """)
        result = subprocess.run(
            [sys.executable, "-c", child], cwd=repo, env={
                **os.environ,
                "CONVERSE2D_SKIP_BUILD": "1",
                "CONVERSE2D_AMP_MODE": "full",
                "CONVERSE2D_SCALED_SPECTRUM": "1",
            }, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        names = json.loads(result.stdout.splitlines()[-1])
        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "1", "CONVERSE2D_TMA_PIPE2": ""}):
            plan_path, _, _, _ = torch.ops.converse2d._plan_alias_mixed(
                0, 1, 64, 256, 256, 2, True, 7, torch.float16, False, True)
        if plan_path == "alias_col_half":
            self.assert_kernels(names, 2, nearest=True)
        else:
            self.assert_column_float(names, 2)

    @torch.no_grad()
    def test_cold_graph_min_lambda_prewarm(self):
        ops = torch.ops.converse2d
        data = cast_spatial(fixture(512, 512, 1), torch.float16)
        bias = data[-1]
        eps = 1e-5
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        for prewarm in (True, False):
            with self.subTest(prewarm=prewarm):
                graph = torch.cuda.CUDAGraph()
                ops.begin_graph_cache()
                try:
                    if prewarm:
                        with torch.cuda.stream(stream):
                            self.assertGreaterEqual(ops.prewarm_min_lambda(bias, eps), eps)
                    with torch.cuda.graph(graph, stream=stream):
                        captured = solve(data, 1, eps=eps)
                finally:
                    owned_taps = ops.end_graph_cache()

                def replay():
                    graph.replay()
                    return captured

                actual, names = profile_call(replay, warm=False)
                if prewarm:
                    self.assert_kernels(names, 1)
                else:
                    self.assert_column_float(names, 1)
                with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "force" if prewarm else "0"}):
                    self.assertTrue(torch.equal(actual, solve(data, 1, eps=eps)))
                graph.reset()
                del owned_taps
