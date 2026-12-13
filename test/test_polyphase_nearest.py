"""Production polyphase explicit-nearest inference accuracy, routing, cache, and Graph gates."""
from contextlib import contextmanager
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from fp32_baseline import converse2d_fp32
from models.converse_core import converse2d_reference
from numerical_policy import assert_budget, comparison, seeded_comparison
from support import CUDATestCase, ExtensionTestCase


@contextmanager
def path_scope(name):
    previous = torch.ops.converse2d._set_inference_path(name)
    try:
        yield
    finally:
        torch.ops.converse2d._set_inference_path(previous)


def _profile_cuda_kernels(call, *, warm=True):
    if warm:
        call()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
        out = call()
        torch.cuda.synchronize()
    return out, {e.name for e in trace.events()}


def _check_nearest_budget(test, actual, x, weight, bias, scale, eps=1e-5, regime=None):
    if regime is None:
        regime = "weak" if eps < 1e-5 else "normal"
    with torch.no_grad():
        prior = F.interpolate(x, scale_factor=scale, mode="nearest")
        baseline = converse2d_fp32(x, prior, weight, bias, scale, eps)
        high = converse2d_reference(
            x.double(), prior.double(), weight.double(), bias.double(), scale, eps
        )
    assert_budget(test, (actual,), (baseline,), (high,), regime=regime)


class PolyphasePortable(ExtensionTestCase):
    def test_cpu_nearest_forward_preserves_reference(self):
        gen = torch.Generator().manual_seed(51001)
        for scale, kh, kw in ((2, 2, 2), (3, 3, 3), (3, 5, 5), (4, 4, 4), (4, 5, 5)):
            x = torch.randn(2, 3, 6, 8, generator=gen)
            w = torch.randn(1, 3, kh, kw, generator=gen) * 0.2
            b = torch.randn(1, 3, 1, 1, generator=gen)
            with torch.no_grad():
                actual = torch.ops.converse2d._nearest_forward(x, w, b, scale, 1e-5, "v7")
                _check_nearest_budget(self, actual, x, w, b, scale, 1e-5)


class PolyphaseNearestCUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_AMP_MODE": "off",
            "CONVERSE2D_POLYPHASE": "",
        })
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(torch.ops.converse2d.clear_cache)
        prev = torch.ops.converse2d._set_inference_path("fixed")
        self.addCleanup(torch.ops.converse2d._set_inference_path, prev)

    @torch.no_grad()
    def test_path_a_generalized_fftfree_all_shapes_broadcasts_and_stress(self):
        ops = torch.ops.converse2d
        gen = torch.Generator(device="cuda").manual_seed(51101)
        # All 29 (scale, kh, kw) combos with 1 <= kh <= scale, 1 <= kw <= scale
        for scale in (2, 3, 4):
            for kh in range(1, scale + 1):
                for kw in range(1, scale + 1):
                    for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
                        with self.subTest(scale=scale, kh=kh, kw=kw, kb=kb, kc=kc):
                            x = torch.randn(2, 3, 8, 9, generator=gen, device="cuda")
                            w = torch.randn(kb, kc, kh, kw, generator=gen, device="cuda") * 0.25
                            b = torch.randn(1, 3, 1, 1, generator=gen, device="cuda")
                            actual, names = _profile_cuda_kernels(
                                lambda: ops._nearest_forward(x, w, b, scale, 1e-5, "v7")
                            )
                            expected_tok = (
                                "polyphase_local_pointwise_kernel"
                                if (kh <= 2 and kw <= 2)
                                else "polyphase_local_tiled_kernel"
                            )
                            self.assertTrue(any(expected_tok in n for n in names), sorted(names))
                            _check_nearest_budget(self, actual, x, w, b, scale, 1e-5)

        # Edge shapes (1x1, 1x5, 5x1, non-tile-multiple 33x35) + layouts + negative metadata
        for scale, kh, kw in ((3, 3, 3), (4, 4, 4), (3, 2, 3)):
            for h, w_dim in ((1, 1), (1, 5), (5, 1), (33, 35)):
                x = torch.randn(2, 3, h, w_dim, generator=gen, device="cuda")
                w = torch.randn(1, 3, kh, kw, generator=gen, device="cuda") * 0.2
                b = torch.randn(1, 3, 1, 1, generator=gen, device="cuda")
                actual = ops._nearest_forward(torch._neg_view(x), w, b, scale, 1e-5, "v7")
                _check_nearest_budget(self, actual, torch._neg_view(x), w, b, scale, 1e-5)

        # Extreme finite weights (1e20 -> w*w overflows FP32) and weak regularization
        for scale, kh, kw in ((2, 2, 2), (3, 3, 3), (4, 4, 4)):
            x = torch.ones((1, 1, 4, 4), device="cuda")
            w = torch.full((1, 1, kh, kw), 1e20, device="cuda")
            b = torch.zeros((1, 1, 1, 1), device="cuda")
            actual = ops._nearest_forward(x, w, b, scale, 1e-5, "v7")
            self.assertTrue(torch.isfinite(actual).all())
            _check_nearest_budget(self, actual, x, w, b, scale, 1e-5)

            xw = torch.randn(2, 3, 16, 16, generator=gen, device="cuda") * 1e-5
            ww = torch.rand(1, 3, kh, kw, generator=gen, device="cuda") * (1e-3 / (kh * kw))
            bw = torch.full((1, 3, 1, 1), -40.0, device="cuda")
            actual_w = ops._nearest_forward(xw, ww, bw, scale, 1e-8, "v7")
            _check_nearest_budget(self, actual_w, xw, ww, bw, scale, 1e-8, regime="weak")

        # Non-normal eps falls back cleanly to FFT path
        x = torch.randn(1, 2, 8, 8, generator=gen, device="cuda")
        w = torch.randn(1, 2, 3, 3, generator=gen, device="cuda") * 0.2
        b = torch.zeros(1, 2, 1, 1, device="cuda")
        for eps in (1e-50, 1e39):
            actual = ops._nearest_forward(x, w, b, 3, eps, "v7")
            self.assertTrue(torch.isfinite(actual).all())

    @torch.no_grad()
    def test_path_b_and_c_lr_cufftdx_dispatch_accuracy_and_spectral_zero_gate(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        gen = torch.Generator(device="cuda").manual_seed(51201)

        # Core compiled LR sizes (including factorized H=48 and rectangular 48x64),
        # odd/even/rectangular kernels, fixed & dynamic kernels, and kc=1 broadcast.
        cases = [
            # (scale, H, W, kh, kw, kb, kc, fixed, expected_col_tok)
            (2, 32, 32, 3, 3, 1, 4, True,  "poly_col_form2b_cold_kernel"),
            (2, 48, 64, 5, 5, 2, 4, False, "poly_col_form2b_cold_kernel"),
            (2, 64, 64, 4, 4, 1, 1, True,  "poly_col_form2b_cold_kernel"),
            (2, 96, 96, 7, 7, 1, 4, True,  "poly_col_form2b_cold_kernel"),
            (3, 48, 48, 5, 5, 1, 4, True,  "poly_col_form1_hot_kernel"),
            (3, 64, 64, 7, 7, 1, 1, True,  "poly_col_form1_hot_kernel"),
            (3, 64, 64, 7, 7, 2, 4, False, "poly_col_form2b_cold_kernel"),
            (3, 96, 96, 6, 6, 1, 4, True,  "poly_col_form1_hot_kernel"),
            (4, 32, 32, 5, 7, 1, 4, True,  "poly_col_form1_hot_kernel"),
            (4, 64, 64, 7, 7, 1, 4, True,  "poly_col_form1_hot_kernel"),
            (4, 64, 64, 7, 7, 2, 4, False, "poly_col_form2b_cold_kernel"),
        ]
        for scale, h, w_dim, kh, kw, kb, kc, fixed, expected_tok in cases:
            with self.subTest(scale=scale, h=h, w=w_dim, kh=kh, kw=kw, kb=kb, kc=kc, fixed=fixed):
                x = torch.randn(2, 4, h, w_dim, generator=gen, device="cuda")
                w = torch.randn(kb, kc, kh, kw, generator=gen, device="cuda") * 0.2
                b = torch.randn(1, 4, 1, 1, generator=gen, device="cuda")
                if fixed:
                    w = torch.nn.Parameter(w)
                    b = torch.nn.Parameter(b)
                actual, names = _profile_cuda_kernels(
                    lambda: ops._nearest_forward(x, w, b, scale, 1e-5, "v7")
                )
                self.assertTrue(any(expected_tok in n for n in names), sorted(names))
                _check_nearest_budget(self, actual, x, w, b, scale, 1e-5)

        # Exact spectral-zero box kernels under weak reg:
        # s=2 uses Form 2b directly; s=3 fixed MUST detect kappa_null > 25 and gate to Form 2b!
        for scale, kh in ((2, 4), (3, 6)):
            with self.subTest(speczero=(scale, kh)):
                x = torch.randn(2, 4, 32, 32, generator=gen, device="cuda") * 1e-3
                w = torch.nn.Parameter(torch.full((1, 4, kh, kh), 1.0 / (kh * kh), device="cuda"))
                b = torch.nn.Parameter(torch.full((1, 4, 1, 1), -40.0, device="cuda"))
                actual, names = _profile_cuda_kernels(
                    lambda: ops._nearest_forward(x, w, b, scale, 1e-8, "v7")
                )
                self.assertTrue(any("poly_col_form2b_cold_kernel" in n for n in names), sorted(names))
                self.assertFalse(any("poly_col_form1_" in n for n in names), sorted(names))
                _check_nearest_budget(self, actual, x, w, b, scale, 1e-8, regime="weak")

        # Fallback for uncompiled sizes (65x65) and kh > 7
        for h, w_dim, kh in ((65, 65, 5), (32, 32, 9)):
            x = torch.randn(1, 4, h, w_dim, generator=gen, device="cuda")
            w = torch.randn(1, 4, kh, kh, generator=gen, device="cuda") * 0.1
            b = torch.zeros(1, 4, 1, 1, device="cuda")
            actual = ops._nearest_forward(x, w, b, 3, 1e-5, "v7")
            _check_nearest_budget(self, actual, x, w, b, 3, 1e-5)

    @torch.no_grad()
    def test_cache_invalidation_env_overrides_and_legacy_isolation(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        gen = torch.Generator(device="cuda").manual_seed(51301)
        x = torch.randn(1, 4, 64, 64, generator=gen, device="cuda")
        w = torch.nn.Parameter(torch.randn(1, 4, 5, 5, generator=gen, device="cuda") * 0.2)
        b = torch.nn.Parameter(torch.zeros(1, 4, 1, 1, device="cuda"))

        # Populate Form 1 Hot cache at s=3
        out1 = ops._nearest_forward(x, w, b, 3, 1e-5, "v7")
        _check_nearest_budget(self, out1, x, w, b, 3, 1e-5)
        # Mutate weight & bias in-place -> Snapshot version must invalidate cache!
        w.mul_(0.5).add_(0.05)
        b.add_(1.5)
        out2 = ops._nearest_forward(x, w, b, 3, 1e-5, "v7")
        self.assertFalse(torch.allclose(out1, out2))
        _check_nearest_budget(self, out2, x, w, b, 3, 1e-5)

        # CONVERSE2D_POLYPHASE=0 and legacy path must bypass polyphase cleanly
        with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "0"}):
            out_off, names_off = _profile_cuda_kernels(
                lambda: ops._nearest_forward(x, w, b, 3, 1e-5, "v7")
            )
            self.assertFalse(any("poly_" in n or "polyphase_" in n for n in names_off), sorted(names_off))
            torch.testing.assert_close(out2, out_off, atol=2e-5, rtol=2e-5)

        with path_scope("legacy"):
            _, names_leg = _profile_cuda_kernels(
                lambda: ops._nearest_forward(x, w, b, 3, 1e-5, "v7")
            )
            self.assertFalse(any("poly_" in n or "polyphase_" in n for n in names_leg), sorted(names_leg))

    @torch.no_grad()
    def test_cuda_graph_capture_and_replay_bit_exact(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        gen = torch.Generator(device="cuda").manual_seed(51401)

        # Cover Path A (k=3, s=3), Path B Form 1 Hot (s=3, k=5 fixed), Path C Form 2b (s=2, k=5 & s=3, k=7 dyn)
        configs = [
            ("path_a_k3_s3",    3, 3, 32, 32, True,  True),
            ("path_b_s3_k5_fx", 3, 5, 64, 64, True,  True),
            ("path_c_s2_k5_fx", 2, 5, 64, 64, True,  True),
            ("path_c_s3_k7_dy", 3, 7, 64, 64, False, True),
            ("cold_graph_s3",   3, 5, 48, 48, True,  False),  # cold capture with 0 warmup!
        ]
        for label, scale, kh, h, w_dim, fixed, do_warm in configs:
            with self.subTest(case=label):
                ops.clear_cache()
                x = torch.randn(1, 8, h, w_dim, generator=gen, device="cuda")
                w = torch.randn(1, 8, kh, kh, generator=gen, device="cuda") * 0.2
                b = torch.randn(1, 8, 1, 1, generator=gen, device="cuda")
                if fixed:
                    w = torch.nn.Parameter(w)
                    b = torch.nn.Parameter(b)

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                ops.begin_graph_cache()
                graph = torch.cuda.CUDAGraph()
                try:
                    if do_warm:
                        with torch.cuda.stream(stream):
                            _ = ops._nearest_forward(x, w, b, scale, 1e-5, "v7")
                        stream.synchronize()
                    with torch.cuda.graph(graph, stream=stream):
                        out_g = ops._nearest_forward(x, w, b, scale, 1e-5, "v7")
                finally:
                    owned = ops.end_graph_cache()

                x.add_(0.13)
                if not fixed:
                    w.mul_(0.88)
                    b.add_(0.25)
                graph.replay()
                torch.cuda.synchronize()
                out_e = ops._nearest_forward(x, w, b, scale, 1e-5, "v7")
                if do_warm:
                    self.assertTrue(torch.equal(out_g, out_e), label)
                else:
                    # Cold uncached capture safely falls back to Form 2b (no D2H sync)
                    with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "form2b"}):
                        out_2b = ops._nearest_forward(x, w, b, scale, 1e-5, "v7")
                    self.assertTrue(torch.equal(out_g, out_2b), label)
                    torch.testing.assert_close(out_g, out_e, atol=2e-5, rtol=2e-5)
                _check_nearest_budget(self, out_g, x, w, b, scale, 1e-5)
                graph.reset()
                del owned

    @torch.no_grad()
    def test_module_integration_converse2d_and_usrnet(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph
        from models.util_converse import Converse2D

        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        gen = torch.Generator(device="cuda").manual_seed(51501)

        # Converse2D with scale=3,4 and k=3,4,5 (both Path A and Path B/C)
        for scale, kh, pad in ((3, 3, 0), (3, 5, 0), (4, 4, 0), (4, 5, 0), (3, 3, 2)):
            with self.subTest(scale=scale, kh=kh, pad=pad):
                layer = Converse2D(8, 8, kh, scale=scale, padding=pad, backend="cuda").cuda().eval()
                x = torch.randn(1, 8, 32, 32, generator=gen, device="cuda")
                actual, names = _profile_cuda_kernels(lambda: layer(x))
                if pad == 0:
                    self.assertTrue(
                        any(("polyphase_" in n or "poly_" in n) for n in names),
                        sorted(names),
                    )
                layer.backend = "pytorch"
                ref = layer(x)
                torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)

        # ConverseUSRNet strict FP32 inference (sf=2,3,4) + USRNetCUDAGraph
        model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="cuda").cuda().eval()
        ref_model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="pytorch").cuda().eval()
        ref_model.load_state_dict(model.state_dict())
        k = torch.randn(1, 1, 49, generator=gen, device="cuda").softmax(-1).view(1, 1, 7, 7)
        runner = USRNetCUDAGraph(model, warmup=1)
        self.addCleanup(runner.clear)
        for sf, lr_hw in ((2, 64), (3, 64), (4, 48)):
            with self.subTest(usrnet_sf=sf):
                x = torch.rand(1, 3, lr_hw, lr_hw, generator=gen, device="cuda")
                actual, names = _profile_cuda_kernels(lambda: model(x, k, sf))
                self.assertTrue(any("poly_col_form2b_cold_kernel" in n for n in names), sorted(names))
                ref = ref_model(x, k, sf)
                torch.testing.assert_close(actual, ref, atol=3e-5, rtol=3e-5)
                graph_out = runner(x, k, sf)
                self.assertTrue(torch.equal(graph_out, actual))
                runner.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
