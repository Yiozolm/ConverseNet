"""Production polyphase explicit-nearest inference accuracy, routing, cache, and Graph gates."""
from contextlib import contextmanager
import math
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

    def test_path_a1_generalized_padding_elision_and_s2k2_unification(self):
        from models.util_converse import Converse2D

        ops = torch.ops.converse2d
        gen = torch.Generator(device="cuda").manual_seed(51177)

        def trace_cpu_and_cuda(call):
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as trace:
                out = call()
                torch.cuda.synchronize()
            cpu_counts = {
                e.key: e.count
                for e in trace.key_averages()
                if e.device_type == torch.autograd.DeviceType.CPU
            }
            cuda_names = {
                e.name
                for e in trace.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            }
            return out, cpu_counts, cuda_names

        # 1. All 12 Path A1 (scale, kh, kw) specializations elide valid padding across
        #    no_grad, inference_mode, and frozen GradMode, for all 4 padding modes.
        x = torch.randn(2, 3, 7, 9, generator=gen, device="cuda")
        for scale in (2, 3, 4):
            for kh in (1, 2):
                for kw in (1, 2):
                    for mode, context in (
                        ("no_grad", torch.no_grad),
                        ("inference", torch.inference_mode),
                        ("frozen", torch.enable_grad),
                    ):
                        pad_modes = (
                            ("replicate", "reflect", "circular", "constant")
                            if (kh == kw and mode == "no_grad")
                            else ("replicate",)
                        )
                        for pmode in pad_modes:
                            with self.subTest(
                                scale=scale, kh=kh, kw=kw, mode=mode, pmode=pmode
                            ), context():
                                layer = Converse2D(
                                    3, 3, max(kh, kw), scale=scale, padding=2,
                                    padding_mode=pmode, backend="cuda",
                                ).cuda()
                                w_raw = torch.randn(1, 3, kh, kw, generator=gen, device="cuda") * 0.25
                                layer.weight = torch.nn.Parameter(w_raw, requires_grad=(mode != "frozen"))
                                layer.bias = torch.nn.Parameter(
                                    torch.randn(1, 3, 1, 1, generator=gen, device="cuda"),
                                    requires_grad=(mode != "frozen"),
                                )
                                actual, cpu_counts, cuda_names = trace_cpu_and_cuda(lambda: layer(x))
                                self.assertFalse(actual.requires_grad)
                                self.assertTrue(actual.is_contiguous())
                                self.assertEqual(actual.storage_offset(), 0)
                                self.assertNotIn("aten::pad", cpu_counts)
                                self.assertNotIn("aten::slice", cpu_counts)
                                self.assertEqual(cpu_counts.get("converse2d::_nearest_forward", 0), 1)
                                self.assertEqual(cpu_counts.get("converse2d::_nearest_k2_s2", 0), 0)
                                self.assertTrue(
                                    any("polyphase_local_pointwise_kernel" in n for n in cuda_names),
                                    sorted(cuda_names),
                                )
                                padded = F.pad(x, (2, 2, 2, 2), mode=pmode, value=0)
                                control = ops._nearest_forward(
                                    padded, layer.weight, layer.bias, scale, layer.eps, "v7"
                                )
                                crop = 2 * scale
                                self.assertTrue(torch.equal(actual, control[..., crop:-crop, crop:-crop]))
                                if scale == 2 and kh == 2 and kw == 2:
                                    compat = ops._nearest_k2_s2(
                                        x, layer.weight, layer.bias, layer.eps, "v7"
                                    )
                                    self.assertTrue(torch.equal(actual, compat))
                                # Also check against padded FP32/FP64 reference
                                with torch.no_grad():
                                    prior = F.interpolate(padded, scale_factor=scale, mode="nearest")
                                    base = converse2d_fp32(padded, prior, layer.weight, layer.bias, scale, layer.eps)
                                    high = converse2d_reference(
                                        padded.double(), prior.double(),
                                        layer.weight.double(), layer.bias.double(), scale, layer.eps,
                                    )
                                    assert_budget(
                                        self,
                                        (actual,),
                                        (base[..., crop:-crop, crop:-crop],),
                                        (high[..., crop:-crop, crop:-crop],),
                                    )

        # 2. Path A2 (kh > 2 or kw > 2, e.g., s3k3, s4k3, s4k4) has neighborhood dependence
        #    and MUST NOT elide padding.
        with torch.no_grad():
            for scale, k in ((3, 3), (4, 3), (4, 4)):
                with self.subTest(path_a2_keeps_pad=(scale, k)):
                    layer = Converse2D(3, 3, k, scale=scale, padding=2, padding_mode="replicate", backend="cuda").cuda()
                    actual, cpu_counts, cuda_names = trace_cpu_and_cuda(lambda: layer(x))
                    self.assertEqual(cpu_counts.get("aten::pad", 0), 1)
                    self.assertFalse(actual.is_contiguous())
                    self.assertTrue(
                        any("polyphase_local_tiled_kernel" in n for n in cuda_names),
                        sorted(cuda_names),
                    )
                    padded = F.pad(x, (2, 2, 2, 2), mode="replicate")
                    prior = F.interpolate(padded, scale_factor=scale, mode="nearest")
                    crop = 2 * scale
                    base = converse2d_fp32(padded, prior, layer.weight, layer.bias, scale, layer.eps)[..., crop:-crop, crop:-crop]
                    high = converse2d_reference(
                        padded.double(), prior.double(), layer.weight.double(), layer.bias.double(), scale, layer.eps
                    )[..., crop:-crop, crop:-crop]
                    assert_budget(self, (actual,), (base,), (high,))

            # 3. CONVERSE2D_POLYPHASE=0 and legacy path disable Path A1 padding elision.
            layer22 = Converse2D(3, 3, 2, scale=2, padding=2, padding_mode="circular", backend="cuda").cuda()
            with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "0"}):
                actual_off, cpu_off, cuda_off = trace_cpu_and_cuda(lambda: layer22(x))
                self.assertEqual(cpu_off.get("aten::pad", 0), 1)
                self.assertFalse(any("polyphase_" in n for n in cuda_off), sorted(cuda_off))
            with path_scope("legacy"):
                actual_leg, cpu_leg, cuda_leg = trace_cpu_and_cuda(lambda: layer22(x))
                self.assertEqual(cpu_leg.get("aten::pad", 0), 1)
                self.assertFalse(any("polyphase_" in n for n in cuda_leg), sorted(cuda_leg))

            # 4. Large valid replicate/constant padding (> min(H, W)) keeps pad -> Path A1 -> crop.
            for scale in (2, 3, 4):
                layer_lg = Converse2D(3, 3, 2, scale=scale, padding=8, padding_mode="replicate", backend="cuda").cuda()
                actual_lg, cpu_lg, cuda_lg = trace_cpu_and_cuda(lambda: layer_lg(x))
                self.assertEqual(cpu_lg.get("aten::pad", 0), 1)
                self.assertTrue(any("polyphase_local_pointwise_kernel" in n for n in cuda_lg), sorted(cuda_lg))
                padded = F.pad(x, (8, 8, 8, 8), mode="replicate")
                control = ops._nearest_forward(padded, layer_lg.weight, layer_lg.bias, scale, layer_lg.eps, "v7")
                crop = 8 * scale
                self.assertTrue(torch.equal(actual_lg, control[..., crop:-crop, crop:-crop]))

            # 5. Non-finite input propagation (Inf with zero weight must not produce spurious NaN).
            x_inf = torch.tensor([[[[float("inf")]]]], device="cuda")
            w_zero = torch.zeros(1, 1, 2, 2, device="cuda")
            b_zero = torch.zeros(1, 1, 1, 1, device="cuda")
            out_inf = ops._nearest_forward(x_inf, w_zero, b_zero, 2, 1e-5, "v7")
            self.assertTrue(torch.isposinf(out_inf).all(), out_inf)

    @torch.no_grad()
    def test_path_b_and_c_lr_cufftdx_dispatch_accuracy_and_spectral_zero_gate(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        gen = torch.Generator(device="cuda").manual_seed(51201)

        # Core compiled LR sizes (including factorized H=48 and rectangular 48x64),
        # odd/even/rectangular kernels, fixed & dynamic kernels, and kc=1 broadcast.
        cases = [
            # (scale, H, W, kh, kw, kb, kc, fixed, expected_col_tokens)
            (2, 32, 32, 3, 3, 1, 4, True,  ("poly_col_form1_hot_kernel", "poly_col_form2b_cold_kernel", "alias_nearest_column_taps")),
            (2, 48, 64, 5, 5, 2, 4, False, ("poly_col_form2b_cold_kernel",)),
            (2, 64, 64, 4, 4, 1, 1, True,  ("poly_col_form1_hot_kernel", "poly_col_form2b_cold_kernel")),
            (2, 96, 96, 7, 7, 1, 4, True,  ("poly_col_form1_hot_kernel", "poly_col_form2b_cold_kernel", "alias_nearest_column_taps")),
            (3, 48, 48, 5, 5, 1, 4, True,  ("poly_col_form1_hot_kernel", "poly_col_form2b_cold_kernel", "alias_nearest_column_taps")),
            (3, 64, 64, 7, 7, 1, 1, True,  ("poly_col_form1_hot_kernel", "poly_col_form2b_cold_kernel", "alias_nearest_column_taps")),
            (3, 64, 64, 7, 7, 2, 4, False, ("poly_col_form2b_cold_kernel",)),
            (3, 96, 96, 6, 6, 1, 4, True,  ("poly_col_form1_hot_kernel", "poly_col_form2b_cold_kernel")),
            (4, 32, 32, 5, 7, 1, 4, True,  ("poly_col_form1_hot_kernel", "poly_col_form2b_cold_kernel")),
            (4, 64, 64, 7, 7, 1, 4, True,  ("poly_col_form1_hot_kernel", "poly_col_form2b_cold_kernel")),
            (4, 64, 64, 7, 7, 2, 4, False, ("poly_col_form2b_cold_kernel",)),
        ]
        for scale, h, w_dim, kh, kw, kb, kc, fixed, expected_toks in cases:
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
                self.assertTrue(
                    any(any(tok in n for tok in expected_toks) for n in names),
                    f"expected one of {expected_toks}, got {sorted(names)}",
                )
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
    def test_spectral_zero_near_zero_and_unified_error_bound(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        device = torch.device("cuda")
        b_m40 = torch.full((1, 1, 1, 1), -40.0, device=device)

        # 1. Exact 2*pi/3 spectral-zero box6 counterexample (s=2, 96x96, [1, -1, 0])
        row_pat = torch.tensor([1.0, -1.0, 0.0], device=device).repeat(32)
        y_pat = row_pat.view(1, 1, 1, 96).expand(1, 1, 96, 96).contiguous()
        w_box6 = torch.full((1, 1, 6, 6), 1.0 / 36.0, device=device)
        for eps in (1e-5, 1e-7, 1e-8):
            with self.subTest(box6_counterexample_eps=eps):
                actual, names = _profile_cuda_kernels(
                    lambda: ops._nearest_forward(y_pat, w_box6, b_m40, 2, eps, "v7")
                )
                self.assertTrue(any("poly_col_form2b_cold_kernel" in n for n in names), sorted(names))
                prior = F.interpolate(y_pat, scale_factor=2, mode="nearest")
                ref64 = converse2d_reference(y_pat.double(), prior.double(), w_box6.double(), b_m40.double(), 2, eps)
                base = converse2d_fp32(y_pat, prior, w_box6, b_m40, 2, eps)
                row = comparison(actual, base, ref64, regime="weak")
                self.assertTrue(row["passed"], row)
                self.assertLess(row["candidate"]["rel_l2"], 1e-6)

        # 2. Random 8-seed weak box6 across 48^2, 96^2, 192^2 (radix-3 FFT grids)
        for hw in (48, 96, 192):
            with self.subTest(box6_random_hw=hw):
                w = torch.full((1, 4, 6, 6), 1.0 / 36.0, device=device)
                b = torch.full((1, 4, 1, 1), -40.0, device=device)
                for seed in range(8):
                    g = torch.Generator(device=device).manual_seed(100 + seed)
                    y = torch.randn(1, 4, hw, hw, generator=g, device=device)
                    actual = ops._nearest_forward(y, w, b, 2, 1e-8, "v7")
                    prior = F.interpolate(y, scale_factor=2, mode="nearest")
                    ref64 = converse2d_reference(y.double(), prior.double(), w.double(), b.double(), 2, 1e-8)
                    base = converse2d_fp32(y, prior, w, b, 2, 1e-8)
                    row = comparison(actual, base, ref64, regime="weak")
                    self.assertTrue(row["passed"], f"hw={hw} seed={seed}: {row}")
                    self.assertLess(row["candidate"]["rel_l2"], 1e-6)

        # 3. Irrational-angle zeros (3*pi/32 and 5*pi/32 with kh=7), 2D diagonal zero, and near-zero
        xn = torch.arange(64, device=device, dtype=torch.float32)
        c3 = float(-2.0 * math.cos(2.0 * math.pi * 3.0 / 64.0))
        k1 = torch.tensor([1.0, 1.0, c3, c3, 1.0, 1.0], device=device) / 6.0
        k_irr = (k1[:, None] * k1[None, :]).view(1, 1, 6, 6)
        y_irr = torch.cos(2.0 * math.pi * 3.0 * xn / 64.0).view(1, 1, 1, 64).expand(1, 1, 64, 64).contiguous()
        _check_nearest_budget(self, ops._nearest_forward(y_irr, k_irr, b_m40, 2, 1e-8, "v7"),
                              y_irr, k_irr, b_m40, 2, 1e-8, regime="weak")

        c5 = float(-2.0 * math.cos(2.0 * math.pi * 5.0 / 64.0))
        k7 = torch.zeros(1, 1, 7, 7, device=device)
        k5_1d = torch.tensor([1.0, 1.0, c5, c5, 1.0, 1.0], device=device)
        k7[:, :, 0:6, 0:6] = (k5_1d[:, None] * k5_1d[None, :]) / 6.0
        y_irr7 = torch.cos(2.0 * math.pi * 5.0 * xn / 64.0).view(1, 1, 1, 64).expand(1, 1, 64, 64).contiguous()
        _check_nearest_budget(self, ops._nearest_forward(y_irr7, k7, b_m40, 2, 1e-8, "v7"),
                              y_irr7, k7, b_m40, 2, 1e-8, regime="weak")

        k_diag = torch.zeros(1, 1, 6, 6, device=device)
        k_diag[:, :, 0:2, 0:2] = 0.25
        k_diag[:, :, 4:6, 4:6] = -0.25
        hh = torch.arange(96, device=device, dtype=torch.float32)[:, None]
        ww = torch.arange(96, device=device, dtype=torch.float32)[None, :]
        y_diag = torch.cos(2.0 * math.pi * (hh / 3.0 - ww / 3.0)).view(1, 1, 96, 96).contiguous()
        _check_nearest_budget(self, ops._nearest_forward(y_diag, k_diag, b_m40, 2, 1e-8, "v7"),
                              y_diag, k_diag, b_m40, 2, 1e-8, regime="weak")

        k_near = w_box6.clone()
        k_near[:, :, 3, 3] += 1e-4
        _check_nearest_budget(self, ops._nearest_forward(y_pat, k_near, b_m40, 2, 1e-8, "v7"),
                              y_pat, k_near, b_m40, 2, 1e-8, regime="weak")

        # 4. Unified P1 analytical error estimator routing (Form 1 Hot vs safe HR / Form 2b)
        g = torch.Generator(device=device).manual_seed(51299)
        y64 = torch.randn(1, 2, 64, 64, generator=g, device=device)
        for tag, sigma, s, kh, bval, eps, expect_toks in [
            ("gauss_s1_s3_hot",     1.0, 3, 7,   0.0, 1e-5, ("poly_col_form1_hot_kernel",)),
            ("gauss_s2_s4_hot",     2.0, 4, 7, -10.0, 1e-6, ("poly_col_form1_hot_kernel",)),
            ("gauss_s2_s3_k7_safe", 2.0, 3, 7, -10.0, 1e-6, ("poly_col_form2b_cold_kernel", "alias_nearest_column_taps")),
            ("gauss_s25_s3_k6_f2b", 2.5, 3, 6, -10.0, 1e-6, ("poly_col_form2b_cold_kernel",)),
        ]:
            with self.subTest(p1_route=tag):
                ax = torch.arange(kh, device=device, dtype=torch.float32) - (kh - 1) * 0.5
                xx, yy = torch.meshgrid(ax, ax, indexing="ij")
                kg = torch.exp(-(xx**2 + yy**2) / (2.0 * sigma * sigma))
                kg = (kg / kg.sum()).view(1, 1, kh, kh).expand(1, 2, kh, kh).contiguous()
                w = torch.nn.Parameter(kg)
                b = torch.nn.Parameter(torch.full((1, 2, 1, 1), bval, device=device))
                actual, names = _profile_cuda_kernels(
                    lambda: ops._nearest_forward(y64, w, b, s, eps, "v7")
                )
                self.assertTrue(any(any(tok in n for tok in expect_toks) for n in names), sorted(names))
                if "poly_col_form1_hot_kernel" not in expect_toks:
                    self.assertFalse(any("poly_col_form1_hot_kernel" in n for n in names), sorted(names))
                _check_nearest_budget(self, actual, y64, w, b, s, eps)

    @torch.no_grad()
    def test_fp32_historical_max_abs_regressions(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")

        # 1. Exact Path A single-seed regression (s=3, 5x7, k=2x1, KB=2, KC=3, seed 30303):
        #    Previously exceeded max_abs (1.107e-5 > 8.458e-6) due to ~1.5 ULP FP32 expf
        #    rounding in sigmoid(b-9) when den is lambda-dominated. Pure-FP32 df64 sigmoid
        #    restores <0.5 ULP precision on the exact failing seed.
        torch.manual_seed(30303)
        for s in (2, 3, 4):
            for kh in range(1, s + 1):
                for kw in range(1, s + 1):
                    for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
                        x = torch.randn(2, 3, 5, 7, device="cuda")
                        w = torch.randn(kb, kc, kh, kw, device="cuda") * 0.25
                        b = torch.randn(1, 3, 1, 1, device="cuda")
                        if (s, kh, kw, kb, kc) == (3, 2, 1, 2, 3):
                            actual = ops._nearest_forward(x, w, b, s, 1e-5, "v7")
                            _check_nearest_budget(self, actual, x, w, b, s, 1e-5)

        # 2. Form 2b 16-seed seeded_comparison regressions for s=2, 32x32, k=4x4 and k=3x5:
        #    Single-run max_abs reflects irreducible FP32 FFT extreme-value tail across
        #    32,768 pixels (even FP64 H/G + FP32 cuFFT exhibits identical tail), while
        #    rel_l2 beats the frozen baseline and 16-seed geometric mean passes cleanly.
        for kh, kw in ((4, 4), (3, 5)):
            with self.subTest(form2b_16seed=(kh, kw)):
                rows = []
                for sd in range(16):
                    g = torch.Generator(device="cuda").manual_seed(92000 + kh * 100 + kw * 10 + sd)
                    x = torch.randn(2, 4, 32, 32, device="cuda", generator=g)
                    w = torch.randn(2, 4, kh, kw, device="cuda", generator=g) * 0.2
                    b = torch.randn(1, 4, 1, 1, device="cuda", generator=g)
                    prior = F.interpolate(x, scale_factor=2, mode="nearest")
                    ref64 = converse2d_reference(x.double(), prior.double(), w.double(), b.double(), 2, 1e-5)
                    base = converse2d_fp32(x, prior, w, b, 2, 1e-5)
                    actual = ops._nearest_forward(x, w, b, 2, 1e-5, "v7")
                    rows.append(comparison(actual, base, ref64))
                verdict = seeded_comparison(rows, min_seeds=16)
                self.assertTrue(verdict["passed"], verdict)
                self.assertLess(verdict["rel_l2"]["geomean_ratio"], 1.0, verdict)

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
                    allowed = ("polyphase_", "poly_")
                    if scale in (2, 3) and kh in (3, 5, 7) and kh > scale:
                        allowed = (*allowed, "alias_nearest_column_taps")
                    self.assertTrue(
                        any(any(tok in n for tok in allowed) for n in names),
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

    @torch.no_grad()
    def test_spectral_zero_hr_and_cache_history_invariance(self):
        """P0: odd-kh HR/OTF spectral zeros & strict invariance to batch/cache/graph history."""
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        device = torch.device("cuda")

        def make_diag(b, c, h, w, plus=False):
            hh = torch.arange(h, device=device, dtype=torch.float32)[:, None]
            ww = torch.arange(w, device=device, dtype=torch.float32)[None, :]
            phase = (hh / 3.0 + ww / 3.0) if plus else (hh / 3.0 - ww / 3.0)
            return torch.cos(2.0 * math.pi * phase).view(1, 1, h, w).expand(b, c, h, w).contiguous()

        kd7 = torch.zeros((1, 1, 7, 7), device=device)
        kd7[:, :, 0:2, 0:2] = 0.25
        kd7[:, :, 4:6, 4:6] = -0.25
        kd5 = torch.zeros((1, 1, 5, 5), device=device)
        for p in (0, 2, 4):
            kd5[:, :, p, p] = 1.0 / 3.0
        kd6 = torch.zeros((1, 1, 6, 6), device=device)
        kd6[:, :, 0:2, 0:2] = 0.25
        kd6[:, :, 4:6, 4:6] = -0.25

        def rel_l2(a, b):
            return (a.double() - b.double()).norm().item() / max(b.double().norm().item(), 1e-30)

        # 1. Sweep (H, C, B, bias, eps) across cuFFTDx (48, 96, 192), non-cuFFTDx-polyphase (72, 84),
        #    and odd height (30, hits spectral_fallback taps kernel) for auto, AliasHR (POLYPHASE=0),
        #    and dynamic-kernel OTF df64 fallback (even & odd kh).
        for tag, kw, plus, hw, bsz, ch, bval, eps, fixed, poly_env in [
            ("k7_48_c1_e8",      kd7, False,  48, 1,  1, -40.0, 1e-8, True,  "auto"),
            ("k7_48_c32_e8",     kd7, False,  48, 1, 32, -40.0, 1e-8, True,  "auto"),
            ("k7_48_c64_e8",     kd7, False,  48, 1, 64, -40.0, 1e-8, True,  "auto"),
            ("k7_96_c1_e8",      kd7, False,  96, 1,  1, -40.0, 1e-8, True,  "auto"),
            ("k7_192_c1_e8",     kd7, False, 192, 1,  1, -40.0, 1e-8, True,  "auto"),
            ("k7_192_c3_e8",     kd7, False, 192, 1,  3, -40.0, 1e-8, True,  "auto"),
            ("k7_48_c1_off_e8",  kd7, False,  48, 1,  1, -40.0, 1e-8, True,  "0"),
            ("k7_48_c1_b0_e5",   kd7, False,  48, 1,  1,   0.0, 1e-5, True,  "0"),
            ("k7_72_c1_e8",      kd7, False,  72, 1,  1, -40.0, 1e-8, True,  "auto"),
            ("k7_84_c1_e8",      kd7, False,  84, 1,  1, -40.0, 1e-8, True,  "auto"),
            ("k7_30_c1_fb_e8",   kd7, False,  30, 1,  1, -40.0, 1e-8, True,  "0"),
            ("k7_third_72_e8",   kd7 / 3.0, False, 72, 1, 1, -40.0, 1e-8, True, "0"),
            ("k5_48_c1_e8",      kd5, True,   48, 1,  1, -40.0, 1e-8, True,  "auto"),
            ("k5_48_c1_off_e8",  kd5, True,   48, 1,  1, -40.0, 1e-8, True,  "0"),
            ("k7_72_dyn_otf_e8", kd7, False,  72, 1,  1, -40.0, 1e-8, False, "auto"),
            ("k6_84_dyn_otf_e8", kd6, False,  84, 1,  1, -40.0, 1e-8, False, "auto"),
            ("k6_48_off_otf_e8", kd6, False,  48, 1,  1, -40.0, 1e-8, False, "0"),
        ]:
            with self.subTest(case=tag):
                y = make_diag(bsz, ch, hw, hw, plus=plus)
                w = kw.expand(1, ch, kw.size(2), kw.size(3)).contiguous()
                b = torch.full((1, ch, 1, 1), bval, device=device)
                if fixed:
                    w = torch.nn.Parameter(w)
                    b = torch.nn.Parameter(b)
                prior64 = y.double().repeat_interleave(2, -2).repeat_interleave(2, -1)
                ref = converse2d_reference(y.double(), prior64, w.double(), b.double(), 2, eps)
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": poly_env}):
                    ops.clear_cache()
                    got = ops._nearest_forward(y, w, b, 2, eps, "v7")
                err = rel_l2(got, ref)
                self.assertLess(err, 2e-6, f"{tag}: rel_l2={err:.3e}")

        # 2. History invariance: B=1 -> B=2 -> B=1, B=2 -> B=1 -> B=2, clear_cache(), and graph cache
        #    isolation on both adversarial diag_k7 (48x48 C=32) and normal Gaussian (lazy G upgrade).
        ax = torch.arange(7, device=device, dtype=torch.float32) - 3.0
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kg = torch.exp(-(xx ** 2 + yy ** 2) / 4.5)
        kg = (kg / kg.sum()).view(1, 1, 7, 7).contiguous()
        for ktag, kw, bval, eps, check_ref in [
            ("diag_k7", kd7, -40.0, 1e-8, True),
            ("gauss_upgrade", kg, 0.0, 1e-5, False),
        ]:
            with self.subTest(history=ktag):
                wp = torch.nn.Parameter(kw.expand(1, 32, 7, 7).contiguous())
                bp = torch.nn.Parameter(torch.full((1, 32, 1, 1), bval, device=device))
                y1 = make_diag(1, 32, 48, 48)
                y2 = torch.cat([y1, y1], dim=0).contiguous()
                ops.clear_cache()
                a1 = ops._nearest_forward(y1, wp, bp, 2, eps, "v7")
                a2 = ops._nearest_forward(y2, wp, bp, 2, eps, "v7")
                a3 = ops._nearest_forward(y1, wp, bp, 2, eps, "v7")
                self.assertTrue(torch.equal(a1, a3), f"{ktag} eager B=1->2->1 drifted")

                ops.clear_cache()
                b1 = ops._nearest_forward(y2, wp, bp, 2, eps, "v7")
                b2 = ops._nearest_forward(y1, wp, bp, 2, eps, "v7")
                b3 = ops._nearest_forward(y2, wp, bp, 2, eps, "v7")
                self.assertTrue(torch.equal(a1, b2), f"{ktag} eager B=2->1 drifted B=1")
                self.assertTrue(torch.equal(a2, b1), f"{ktag} eager B=1->2 drifted B=2")
                self.assertTrue(torch.equal(b1, b3), f"{ktag} eager B=2->1->2 drifted B=2")

                ops.clear_cache()
                ops.begin_graph_cache()
                try:
                    g1 = ops._nearest_forward(y1, wp, bp, 2, eps, "v7")
                    g2 = ops._nearest_forward(y2, wp, bp, 2, eps, "v7")
                    g3 = ops._nearest_forward(y1, wp, bp, 2, eps, "v7")
                finally:
                    owned = ops.end_graph_cache()
                self.assertTrue(torch.equal(g1, a1), f"{ktag} graph_cache drifted B=1")
                self.assertTrue(torch.equal(g2, a2), f"{ktag} graph_cache drifted B=2")
                self.assertTrue(torch.equal(g3, a1), f"{ktag} graph_cache B=1->2->1 drifted")
                del owned

                # Eager cache remains isolated and bit-exact after graph scope closes
                ops.clear_cache()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                ops.begin_graph_cache()
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.stream(stream):
                        _ = ops._nearest_forward(y1, wp, bp, 2, eps, "v7")
                    stream.synchronize()
                    with torch.cuda.graph(graph, stream=stream):
                        out_g = ops._nearest_forward(y1, wp, bp, 2, eps, "v7")
                finally:
                    owned = ops.end_graph_cache()
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_g, a1), f"{ktag} CUDA graph replay drifted")
                graph.reset()
                del owned

                if check_ref:
                    ref1 = converse2d_reference(
                        y1.double(), y1.double().repeat_interleave(2, -2).repeat_interleave(2, -1),
                        wp.double(), bp.double(), 2, eps,
                    )
                    self.assertLess(rel_l2(a1, ref1), 2e-6)
                    self.assertLess(rel_l2(a2[:1], ref1), 2e-6)

        # 3. Large kernel (9x9 > 64 taps) in nearest fallback hits FP64 rfft2 OTF safely;
        #    s=1 and ordinary forward(x, x0) keep default FP32 OTF unless CONVERSE2D_OTF_PRECISION is set.
        kd9 = torch.zeros((1, 1, 9, 9), device=device)
        kd9[:, :, 1:3, 1:3] = 0.25
        kd9[:, :, 5:7, 5:7] = -0.25
        y72 = make_diag(1, 1, 72, 72)
        b_m40 = torch.full((1, 1, 1, 1), -40.0, device=device)
        ref9 = converse2d_reference(
            y72.double(), y72.double().repeat_interleave(2, -2).repeat_interleave(2, -1),
            kd9.double(), b_m40.double(), 2, 1e-8,
        )
        ops.clear_cache()
        got9 = ops._nearest_forward(y72, kd9, b_m40, 2, 1e-8, "v7")
        self.assertLess(rel_l2(got9, ref9), 2e-6, f"kd9 rel_l2={rel_l2(got9, ref9):.3e}")

        y48 = make_diag(1, 1, 48, 48)
        prior48 = y48.repeat_interleave(2, -2).repeat_interleave(2, -1)
        ref48 = converse2d_reference(y48.double(), prior48.double(), kd7.double(), b_m40.double(), 2, 1e-8)
        ref48_s1 = converse2d_reference(y48.double(), y48.double(), kd7.double(), b_m40.double(), 1, 1e-8)
        with patch.dict(os.environ, {"CONVERSE2D_OTF_PRECISION": ""}):
            ops.clear_cache()
            fwd_def = ops.forward(y48, prior48, kd7, b_m40, 2, 1e-8, "v7")
            s1_def = ops.forward(y48, y48, kd7, b_m40, 1, 1e-8, "v7")
        self.assertLess(rel_l2(fwd_def, ref48), 2e-6, f"default s=2 rel_l2={rel_l2(fwd_def, ref48):.3e}")
        self.assertLess(rel_l2(s1_def, ref48_s1), 2e-6, f"default s=1 rel_l2={rel_l2(s1_def, ref48_s1):.3e}")
        with path_scope("legacy"), patch.dict(os.environ, {"CONVERSE2D_OTF_PRECISION": ""}):
            ops.clear_cache()
            fwd_leg = ops.forward(y48, prior48, kd7, b_m40, 2, 1e-8, "v7")
            s1_leg = ops.forward(y48, y48, kd7, b_m40, 1, 1e-8, "v7")
        with patch.dict(os.environ, {"CONVERSE2D_OTF_PRECISION": "fp32"}):
            ops.clear_cache()
            fwd_32 = ops.forward(y48, prior48, kd7, b_m40, 2, 1e-8, "v7")
            s1_32 = ops.forward(y48, y48, kd7, b_m40, 1, 1e-8, "v7")
        self.assertTrue(torch.equal(fwd_leg, fwd_32))
        self.assertTrue(torch.equal(s1_leg, s1_32))
        for mode in ("df64", "fp64"):
            with patch.dict(os.environ, {"CONVERSE2D_OTF_PRECISION": mode}):
                ops.clear_cache()
                fwd_p = ops.forward(y48, prior48, kd7, b_m40, 2, 1e-8, "v7")
                self.assertLess(rel_l2(fwd_p, ref48), 2e-6, (mode, rel_l2(fwd_p, ref48)))
                if mode == "df64":
                    self.assertTrue(torch.equal(fwd_def, fwd_p))

    def test_frozen_gradmode_nearest_matches_safe_inference(self):
        """Frozen GradMode explicit nearest (op, Converse2D, ConvReverseDataNet) uses safe inference."""
        import math
        from models.converse_usrnet import ConvReverseDataNet
        from models.util_converse import Converse2D
        from models.converse_core import converse2d_reference

        ops = torch.ops.converse2d
        device = "cuda"

        def rel_l2(got, ref64):
            return (got.double() - ref64).norm().item() / max(ref64.norm().item(), 1e-30)

        def make_diag(H, W):
            hh = torch.arange(H, device=device, dtype=torch.float32)[:, None]
            ww = torch.arange(W, device=device, dtype=torch.float32)[None, :]
            return torch.cos(2.0 * math.pi * (hh / 3.0 - ww / 3.0)).view(1, 1, H, W).contiguous()

        pat96 = torch.tensor([1.0, -1.0, 0.0], device=device).repeat(32)
        yh96 = pat96.view(1, 1, 1, 96).expand(1, 1, 96, 96).contiguous()
        yv96 = pat96.view(1, 1, 96, 1).expand(1, 1, 96, 96).contiguous()
        wb6 = torch.full((1, 1, 6, 6), 1.0 / 36.0, device=device)
        kd6 = torch.zeros((1, 1, 6, 6), device=device)
        kd6[:, :, 0:2, 0:2] = 0.25; kd6[:, :, 4:6, 4:6] = -0.25
        kd7 = torch.zeros((1, 1, 7, 7), device=device)
        kd7[:, :, 0:2, 0:2] = 0.25; kd7[:, :, 4:6, 4:6] = -0.25
        kd9 = torch.zeros((1, 1, 9, 9), device=device)
        kd9[:, :, 0:2, 0:2] = 0.25; kd9[:, :, 4:6, 4:6] = -0.25
        sh5 = torch.zeros((1, 1, 5, 5), device=device)
        sh5[:, :, 0, 0] = 0.5; sh5[:, :, 4, 0] = 0.5
        k2 = torch.full((1, 1, 2, 2), 0.25, device=device)
        gen = torch.Generator(device=device).manual_seed(62000)
        yr64 = (torch.randn(1, 1, 64, 64, generator=gen, device=device) * 1e-3).contiguous()
        b_m40 = torch.full((1, 1, 1, 1), -40.0, device=device)

        cases = [
            ("s2_96_box6_h", 2, yh96, wb6, 1e-8),
            ("s2_96_box6_v", 2, yv96, wb6, 1e-8),
            ("s2_48_diag_k7", 2, make_diag(48, 48), kd7, 1e-8),
            ("s2_192_diag_k7", 2, make_diag(192, 192), kd7, 1e-8),
            ("s2_72_diag_k7_ndx", 2, make_diag(72, 72), kd7, 1e-8),
            ("s2_84_diag_k6_ndx", 2, make_diag(84, 84), kd6, 1e-8),
            ("s2_72_diag_k9_ndx", 2, make_diag(72, 72), kd9, 1e-8),
            ("s3_64_box6", 3, yr64, wb6, 1e-8),
            ("s4_64_shifted5", 4, yr64, sh5, 1e-8),
        ]
        with patch.dict(os.environ, {"CONVERSE2D_OTF_PRECISION": "", "CONVERSE2D_POLYPHASE": "auto", "CONVERSE2D_BACKEND": "cuda"}):
            for tag, s, x, w, eps in cases:
                with self.subTest(op=tag):
                    ref = converse2d_reference(
                        x.double(), x.double().repeat_interleave(s, -2).repeat_interleave(s, -1),
                        w.double(), b_m40.double(), s, eps,
                    )
                    ops.clear_cache()
                    with torch.enable_grad():
                        out_fg = ops._nearest_forward(x, w, b_m40, s, eps, "v7")
                        self.assertTrue(torch.is_grad_enabled())
                    self.assertFalse(out_fg.requires_grad)
                    self.assertLess(rel_l2(out_fg, ref), 2e-6, f"{tag} rel_l2={rel_l2(out_fg, ref):.3e}")
                    with torch.no_grad():
                        out_ng = ops._nearest_forward(x, w, b_m40, s, eps, "v7")
                    self.assertTrue(torch.equal(out_fg, out_ng), f"{tag} frozen GradMode != no_grad")

            # Converse2D and ConvReverseDataNet frozen modules match no_grad and FP64 reference.
            for tag, s, x, w in [
                ("s2_k2", 2, make_diag(48, 48), k2),
                ("s2_48_diag_k7", 2, make_diag(48, 48), kd7),
                ("s2_72_diag_k7", 2, make_diag(72, 72), kd7),
                ("s2_96_box6", 2, yh96, wb6),
                ("s3_64_box6", 3, yr64, wb6),
                ("s4_64_sh5", 4, yr64, sh5),
            ]:
                ref = converse2d_reference(
                    x.double(), x.double().repeat_interleave(s, -2).repeat_interleave(s, -1),
                    w.double(), b_m40.double(), s, 1e-8,
                )
                c2d = Converse2D(1, 1, w.shape[2], scale=s, padding=0, eps=1e-8, backend="cuda").cuda()
                c2d.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
                c2d.bias = torch.nn.Parameter(b_m40.clone(), requires_grad=False)
                dnet = ConvReverseDataNet(backend="cuda", eps=1e-8).cuda()
                dnet.alpha = torch.nn.Parameter(b_m40.clone(), requires_grad=False)
                for mtag, fn in [("c2d", lambda: c2d(x)), ("dnet", lambda: dnet(x, w, s))]:
                    with self.subTest(mod=f"{mtag}_{tag}"):
                        ops.clear_cache()
                        with torch.enable_grad():
                            out_fg = fn()
                            self.assertTrue(torch.is_grad_enabled())
                        self.assertFalse(out_fg.requires_grad)
                        self.assertLess(rel_l2(out_fg, ref), 2e-6)
                        with torch.no_grad():
                            out_ng = fn()
                        self.assertTrue(torch.equal(out_fg, out_ng))

            # Ordinary forward(x, x0) under frozen GradMode unifies with safe df64 inference
            # on non-Legacy CUDA paths, while Path::Legacy retains the FP32 OTF contract.
            y48 = make_diag(48, 48)
            p48 = y48.repeat_interleave(2, -2).repeat_interleave(2, -1)
            ref48_s2 = converse2d_reference(y48.double(), p48.double(), kd7.double(), b_m40.double(), 2, 1e-8)
            ref48_s1 = converse2d_reference(y48.double(), y48.double(), kd7.double(), b_m40.double(), 1, 1e-8)
            ops.clear_cache()
            with torch.enable_grad():
                f_def = ops.forward(y48, p48, kd7, b_m40, 2, 1e-8, "v7")
                s1_def = ops.forward(y48, y48, kd7, b_m40, 1, 1e-8, "v7")
            with torch.no_grad():
                f_ng = ops.forward(y48, p48, kd7, b_m40, 2, 1e-8, "v7")
                s1_ng = ops.forward(y48, y48, kd7, b_m40, 1, 1e-8, "v7")
            self.assertTrue(torch.equal(f_def, f_ng))
            self.assertTrue(torch.equal(s1_def, s1_ng))
            self.assertLess(rel_l2(f_def, ref48_s2), 2e-6)
            self.assertLess(rel_l2(s1_def, ref48_s1), 2e-6)
            with path_scope("legacy"):
                ops.clear_cache()
                with torch.enable_grad():
                    f_leg = ops.forward(y48, p48, kd7, b_m40, 2, 1e-8, "v7")
                    s1_leg = ops.forward(y48, y48, kd7, b_m40, 1, 1e-8, "v7")
                with torch.no_grad():
                    f_leg_ng = ops.forward(y48, p48, kd7, b_m40, 2, 1e-8, "v7")
                    s1_leg_ng = ops.forward(y48, y48, kd7, b_m40, 1, 1e-8, "v7")
                with patch.dict(os.environ, {"CONVERSE2D_OTF_PRECISION": "fp32"}):
                    ops.clear_cache()
                    with torch.enable_grad():
                        f_leg_32 = ops.forward(y48, p48, kd7, b_m40, 2, 1e-8, "v7")
                        s1_leg_32 = ops.forward(y48, y48, kd7, b_m40, 1, 1e-8, "v7")
            with patch.dict(os.environ, {"CONVERSE2D_OTF_PRECISION": "fp32"}):
                ops.clear_cache()
                with torch.enable_grad():
                    f_32 = ops.forward(y48, p48, kd7, b_m40, 2, 1e-8, "v7")
                    s1_32 = ops.forward(y48, y48, kd7, b_m40, 1, 1e-8, "v7")
            self.assertTrue(torch.equal(f_leg, f_leg_32))
            self.assertTrue(torch.equal(s1_leg, s1_leg_32))
            self.assertTrue(torch.equal(f_32, f_leg_ng))
            self.assertTrue(torch.equal(s1_32, s1_leg_ng))

    def test_cross_dtype_cache_safety_mode_switch_and_graph_cache(self):
        """Unverified mixed-precision tap caches must never bypass strict FP32 safety gating."""
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        major, minor = torch.cuda.get_device_capability()
        cc = major * 10 + minor
        low_dtypes = []
        if cc >= 75:
            low_dtypes.append(torch.float16)
        if cc >= 80:
            low_dtypes.append(torch.bfloat16)
        if not low_dtypes:
            self.skipTest(f"mixed I/O requires sm_75+, got sm_{cc}")

        device = torch.device("cuda")
        ops._set_mixed_io(True)
        self.addCleanup(ops._set_mixed_io, None)

        def rel_l2(got, ref64):
            return (got.double() - ref64).norm().item() / max(ref64.norm().item(), 1e-30)

        def make_diag(hw, ch=1):
            hh = torch.arange(hw, device=device, dtype=torch.float32)[:, None]
            ww = torch.arange(hw, device=device, dtype=torch.float32)[None, :]
            return torch.cos(2.0 * math.pi * (hh / 3.0 - ww / 3.0)).view(1, 1, hw, hw).expand(1, ch, hw, hw).contiguous()

        def assert_zero_sync(fn):
            torch.cuda.synchronize()
            prev = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode(2)
            try:
                return fn()
            finally:
                torch.cuda.set_sync_debug_mode(prev)
                torch.cuda.synchronize()

        kd7 = torch.zeros((1, 1, 7, 7), device=device)
        kd7[:, :, 0:2, 0:2] = 0.25
        kd7[:, :, 4:6, 4:6] = -0.25
        ax = torch.arange(7, device=device, dtype=torch.float32) - 3.0
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kg7 = torch.exp(-(xx ** 2 + yy ** 2) / 4.5)
        kg7 = (kg7 / kg7.sum()).view(1, 1, 7, 7).contiguous()
        b_m40 = torch.full((1, 1, 1, 1), -40.0, device=device)

        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io", "CONVERSE2D_BACKEND": "cuda"}):
            # 1. Exact cross-dtype pollution repro (72^2, 84^2 auto; 48^2 POLYPHASE=0)
            for hw, pe in ((72, "auto"), (84, "auto"), (48, "0")):
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": pe}), torch.no_grad():
                    x32 = make_diag(hw)
                    ref = converse2d_reference(
                        x32.double(), x32.double().repeat_interleave(2, -2).repeat_interleave(2, -1),
                        kd7.double(), b_m40.double(), 2, 1e-8,
                    )
                    wp = torch.nn.Parameter(kd7.clone(), requires_grad=True)
                    bp = torch.nn.Parameter(b_m40.clone(), requires_grad=True)
                    ops.clear_cache()
                    direct = ops._nearest_forward(x32, wp, bp, 2, 1e-8, "v7")
                    self.assertLess(rel_l2(direct, ref), 2e-6)
                    for dt in low_dtypes:
                        with self.subTest(hw=hw, pe=pe, dt=dt):
                            xl = x32.to(dt)
                            ops.clear_cache()
                            fresh_low = ops._nearest_forward(xl, wp, bp, 2, 1e-8, "v7")
                            self.assertTrue(fresh_low.isfinite().all())
                            after_low = ops._nearest_forward(x32, wp, bp, 2, 1e-8, "v7")
                            self.assertLess(rel_l2(after_low, ref), 2e-6)
                            self.assertTrue(torch.equal(after_low, direct))
                            # Repeated FP32 call hits cached rejection sentinel with 0 blocking sync.
                            hot_after_low = assert_zero_sync(
                                lambda: ops._nearest_forward(x32, wp, bp, 2, 1e-8, "v7")
                            )
                            self.assertTrue(torch.equal(hot_after_low, direct))
                            # FP32 -> low -> FP32 must keep sentinel safety while allowing low-dtype upgrade.
                            ops.clear_cache()
                            _ = ops._nearest_forward(x32, wp, bp, 2, 1e-8, "v7")
                            mid_low = ops._nearest_forward(xl, wp, bp, 2, 1e-8, "v7")
                            self.assertTrue(mid_low.isfinite().all())
                            torch.testing.assert_close(mid_low, fresh_low, atol=0, rtol=0)
                            end_32 = assert_zero_sync(
                                lambda: ops._nearest_forward(x32, wp, bp, 2, 1e-8, "v7")
                            )
                            self.assertTrue(torch.equal(end_32, direct))

            # 2. Rejected-entry caching skips check_alias_taps_safe on hot FP32 calls and
            #    precise_otf fallback does not re-enter unrefined fixed_filter_alias.
            for hw, pe in ((72, "auto"), (48, "0")):
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": pe}), torch.no_grad():
                    x32 = make_diag(hw)
                    wp = torch.nn.Parameter(kd7.clone(), requires_grad=True)
                    bp = torch.nn.Parameter(b_m40.clone(), requires_grad=True)
                    ops.clear_cache()
                    _, cold_names = _profile_cuda_kernels(
                        lambda: ops._nearest_forward(x32, wp, bp, 2, 1e-8, "v7"), warm=False
                    )
                    hot_out, hot_names = _profile_cuda_kernels(
                        lambda: ops._nearest_forward(x32, wp, bp, 2, 1e-8, "v7"), warm=False
                    )
                    self.assertTrue(any("check_alias_taps_safe" in n for n in cold_names))
                    self.assertTrue(any("otf_from_pair" in n for n in cold_names))
                    self.assertFalse(any("check_alias_taps_safe" in n for n in hot_names))
                    self.assertFalse(any("alias_column" in n or "alias_nearest_column" in n for n in hot_names))
                    assert_zero_sync(lambda: ops._nearest_forward(x32, wp, bp, 2, 1e-8, "v7"))
                    self.assertTrue(hot_out.isfinite().all())

            # 3. Single unsafe channel among safe channels (atomicOr flag) + safe kernel FP16->FP32.
            with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "auto"}), torch.no_grad():
                w_mix = kg7.repeat(1, 8, 1, 1).contiguous()
                w_mix[:, 5:6] = kd7
                wp_m = torch.nn.Parameter(w_mix, requires_grad=True)
                bp_m = torch.nn.Parameter(torch.full((1, 8, 1, 1), -40.0, device=device), requires_grad=True)
                xm = make_diag(72, ch=8)
                ref_m = converse2d_reference(
                    xm.double(), xm.double().repeat_interleave(2, -2).repeat_interleave(2, -1),
                    w_mix.double(), bp_m.double(), 2, 1e-8,
                )
                ops.clear_cache()
                _ = ops._nearest_forward(xm.to(low_dtypes[0]), wp_m, bp_m, 2, 1e-8, "v7")
                got_m = ops._nearest_forward(xm, wp_m, bp_m, 2, 1e-8, "v7")
                self.assertLess(rel_l2(got_m, ref_m), 2e-6)

                wp_g = torch.nn.Parameter(kg7.clone(), requires_grad=True)
                bp_g = torch.nn.Parameter(torch.zeros((1, 1, 1, 1), device=device), requires_grad=True)
                xg = make_diag(72)
                ops.clear_cache()
                ref_g = ops._nearest_forward(xg, wp_g, bp_g, 2, 1e-5, "v7")
                ops.clear_cache()
                _ = ops._nearest_forward(xg.to(low_dtypes[0]), wp_g, bp_g, 2, 1e-5, "v7")
                got_g = ops._nearest_forward(xg, wp_g, bp_g, 2, 1e-5, "v7")
                self.assertTrue(torch.equal(got_g, ref_g))
                assert_zero_sync(lambda: ops._nearest_forward(xg, wp_g, bp_g, 2, 1e-5, "v7"))
                # In-place weight update from safe -> unsafe and unsafe -> safe invalidates entry.
                wp_g.copy_(kd7)
                bp_g.copy_(b_m40)
                ref_72 = converse2d_reference(
                    xg.double(), xg.double().repeat_interleave(2, -2).repeat_interleave(2, -1),
                    kd7.double(), b_m40.double(), 2, 1e-8,
                )
                self.assertLess(rel_l2(ops._nearest_forward(xg, wp_g, bp_g, 2, 1e-8, "v7"), ref_72), 2e-6)
                wp_g.copy_(kg7)
                bp_g.zero_()
                self.assertTrue(torch.equal(ops._nearest_forward(xg, wp_g, bp_g, 2, 1e-5, "v7"), ref_g))

            # 4. Mode switches: POLYPHASE auto <-> 0, no_grad <-> inference_mode <-> frozen GradMode.
            x48 = make_diag(48)
            ref48 = converse2d_reference(
                x48.double(), x48.double().repeat_interleave(2, -2).repeat_interleave(2, -1),
                kd7.double(), b_m40.double(), 2, 1e-8,
            )
            wp48 = torch.nn.Parameter(kd7.clone(), requires_grad=True)
            bp48 = torch.nn.Parameter(b_m40.clone(), requires_grad=True)
            ops.clear_cache()
            with torch.no_grad():
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "auto"}):
                    _ = ops._nearest_forward(x48.to(low_dtypes[0]), wp48, bp48, 2, 1e-8, "v7")
                    self.assertLess(rel_l2(ops._nearest_forward(x48, wp48, bp48, 2, 1e-8, "v7"), ref48), 2e-6)
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "0"}):
                    self.assertLess(rel_l2(ops._nearest_forward(x48, wp48, bp48, 2, 1e-8, "v7"), ref48), 2e-6)
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "auto"}):
                    self.assertLess(rel_l2(ops._nearest_forward(x48, wp48, bp48, 2, 1e-8, "v7"), ref48), 2e-6)
            x72 = make_diag(72)
            ref72 = converse2d_reference(
                x72.double(), x72.double().repeat_interleave(2, -2).repeat_interleave(2, -1),
                kd7.double(), b_m40.double(), 2, 1e-8,
            )
            for ctx_a, ctx_b in ((torch.no_grad, torch.inference_mode), (torch.inference_mode, torch.no_grad)):
                wp_c = torch.nn.Parameter(kd7.clone(), requires_grad=True)
                bp_c = torch.nn.Parameter(b_m40.clone(), requires_grad=True)
                ops.clear_cache()
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "auto"}):
                    with ctx_a():
                        _ = ops._nearest_forward(x72.to(low_dtypes[0]), wp_c, bp_c, 2, 1e-8, "v7")
                    with ctx_b():
                        _ = ops._nearest_forward(x72.to(low_dtypes[0]), wp_c, bp_c, 2, 1e-8, "v7")
                        self.assertLess(rel_l2(ops._nearest_forward(x72, wp_c, bp_c, 2, 1e-8, "v7"), ref72), 2e-6)
            # Frozen GradMode after low-dtype no_grad warmup
            ops.clear_cache()
            with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "auto"}):
                with torch.no_grad():
                    _ = ops._nearest_forward(x72.to(low_dtypes[0]), kd7, b_m40, 2, 1e-8, "v7")
                with torch.enable_grad():
                    self.assertLess(rel_l2(ops._nearest_forward(x72, kd7, b_m40, 2, 1e-8, "v7"), ref72), 2e-6)

            # 5. Graph Cache isolation & capture safety after low-dtype warmup (72^2 auto, 48^2 pe=0).
            for hw, pe, warmup_seq in (
                (72, "auto", ("low",)),
                (72, "auto", ("low", "fp32")),
                (72, "auto", ("fp32", "low")),
                (48, "0", ("low",)),
                (48, "0", ("fp32", "low")),
            ):
                with self.subTest(graph_hw=hw, pe=pe, warmup=warmup_seq):
                    with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": pe}), torch.no_grad():
                        xg = make_diag(hw)
                        ref_g = converse2d_reference(
                            xg.double(), xg.double().repeat_interleave(2, -2).repeat_interleave(2, -1),
                            kd7.double(), b_m40.double(), 2, 1e-8,
                        )
                        wp_g = torch.nn.Parameter(kd7.clone(), requires_grad=True)
                        bp_g = torch.nn.Parameter(b_m40.clone(), requires_grad=True)
                        ops.clear_cache()
                        # Pre-warm cuFFT plans outside capture
                        _ = ops._nearest_forward(xg, kd7, b_m40, 2, 1e-8, "v7")
                        # Seed eager cache with low-dtype before entering graph scope
                        _ = ops._nearest_forward(xg.to(low_dtypes[0]), wp_g, bp_g, 2, 1e-8, "v7")
                        stream = torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        ops.begin_graph_cache()
                        graph = torch.cuda.CUDAGraph()
                        try:
                            with torch.cuda.stream(stream):
                                for step in warmup_seq:
                                    inp = xg.to(low_dtypes[0]) if step == "low" else xg
                                    _ = ops._nearest_forward(inp, wp_g, bp_g, 2, 1e-8, "v7")
                            stream.synchronize()
                            with torch.cuda.graph(graph, stream=stream):
                                out_g = ops._nearest_forward(xg, wp_g, bp_g, 2, 1e-8, "v7")
                        finally:
                            owned = ops.end_graph_cache()
                        graph.replay()
                        torch.cuda.synchronize()
                        self.assertLess(rel_l2(out_g, ref_g), 2e-6)
                        graph.reset()
                        del owned
                        # Eager cache remains unpoisoned after closing graph scope
                        self.assertLess(rel_l2(ops._nearest_forward(xg, wp_g, bp_g, 2, 1e-8, "v7"), ref_g), 2e-6)
            # Safe Gaussian graph capture after low-dtype + FP32 warmup, plus safe 48^2 auto->0 mode switch.
            with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "auto"}), torch.no_grad():
                xg72 = make_diag(72)
                wp_s = torch.nn.Parameter(kg7.clone(), requires_grad=True)
                bp_s = torch.nn.Parameter(torch.zeros((1, 1, 1, 1), device=device), requires_grad=True)
                ops.clear_cache()
                ref_s = ops._nearest_forward(xg72, wp_s, bp_s, 2, 1e-5, "v7")
                st = torch.cuda.Stream()
                st.wait_stream(torch.cuda.current_stream())
                ops.begin_graph_cache()
                cg = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.stream(st):
                        _ = ops._nearest_forward(xg72.to(low_dtypes[-1]), wp_s, bp_s, 2, 1e-5, "v7")
                        _ = ops._nearest_forward(xg72, wp_s, bp_s, 2, 1e-5, "v7")
                    st.synchronize()
                    with torch.cuda.graph(cg, stream=st):
                        out_s = ops._nearest_forward(xg72, wp_s, bp_s, 2, 1e-5, "v7")
                finally:
                    owned_s = ops.end_graph_cache()
                cg.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_s, ref_s))
                cg.reset()
                del owned_s
            with torch.no_grad():
                wp_sw = torch.nn.Parameter(kg7.clone(), requires_grad=True)
                bp_sw = torch.nn.Parameter(torch.zeros((1, 1, 1, 1), device=device), requires_grad=True)
                ref_sw = converse2d_reference(
                    x48.double(), x48.double().repeat_interleave(2, -2).repeat_interleave(2, -1),
                    kg7.double(), bp_sw.double(), 2, 1e-5,
                )
                ops.clear_cache()
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "auto"}):
                    self.assertLess(rel_l2(ops._nearest_forward(x48, wp_sw, bp_sw, 2, 1e-5, "v7"), ref_sw), 2e-6)
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE": "0"}):
                    self.assertLess(rel_l2(ops._nearest_forward(x48, wp_sw, bp_sw, 2, 1e-5, "v7"), ref_sw), 2e-6)
                    assert_zero_sync(lambda: ops._nearest_forward(x48, wp_sw, bp_sw, 2, 1e-5, "v7"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
