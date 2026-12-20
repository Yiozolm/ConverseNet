"""Public default dispatch and budgeted Python FP32 training regressions.

The admission checks require finite outputs/VJPs within independent FP64 budgets.
CONVERSE2D_EXACT_REGRESSION=1 additionally checks the historical byte identity.
FP64 reference checks and higher-order comparisons live in test_fp32_release.py.
Run from the checkout with ``python -m unittest discover -s test
-p test_full_spectrum_default.py -v``. CPU-only builds skip all CUDA cases.
"""
import os
import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F

from support import (ExtensionTestCase, CUDATestCase, capture, fixture, leaves,
                     has_full_solve, has_half_training_node, training_path_scope,
                     profiled, compare_spatial, check_operator_results)
from models.converse_core import converse2d_reference
from fp32_baseline import converse2d_reference as baseline_reference
from numerical_policy import SEEDED_MIN_SEEDS, comparison, seeded_comparison


class PublicModule(torch.nn.Module):
    def forward(self, *args):
        return torch.ops.converse2d.forward(*args, 2, 1e-5, "v7")


class DefaultFullSpectrumCPU(ExtensionTestCase):
    def test_cpu_keeps_differentiable_reference_fallback(self):
        raw, upstream = fixture(2)
        data = leaves(raw, "cpu")
        output, events = profiled(lambda: torch.ops.converse2d.forward(*data, 2))
        self.assertFalse(has_full_solve(output))
        self.assertIn("aten::fft_fft2", events)
        self.assertIn("aten::fft_ifft2", events)
        self.assertNotIn("aten::fft_rfft2", events)
        self.assertEqual(output.dtype, torch.float32)
        gradients = torch.autograd.grad(output, data, upstream)
        for value in (output, *gradients):
            self.assertTrue(torch.isfinite(value).all().item())
        reference = converse2d_reference(*data, 2)
        reference_gradients = torch.autograd.grad(reference, data, upstream)
        for actual, expected in zip((output, *gradients), (reference, *reference_gradients)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

class TrainingPathCPU(ExtensionTestCase):
    def test_training_path_default_round_trip_and_validation(self):
        self.assertEqual(torch.ops.converse2d._training_path(), "half")
        previous = torch.ops.converse2d._set_training_path("half_h1")
        try:
            self.assertEqual(previous, "half")
            self.assertEqual(torch.ops.converse2d._training_path(), "half_h1")
            self.assertEqual(torch.ops.converse2d._set_training_path("full"), "half_h1")
            self.assertEqual(torch.ops.converse2d._training_path(), "full")
            with self.assertRaisesRegex(RuntimeError, "training path"):
                torch.ops.converse2d._set_training_path("invalid")
        finally:
            torch.ops.converse2d._set_training_path(previous)


class DefaultFullSpectrumCUDA(CUDATestCase):
    def setUp(self):
        scope = training_path_scope("full")
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def check_python_budget(self, scale, *, shared=False, strided=False, kb=1, kc=3, weak=None):
        raw, upstream = fixture(scale, kb=kb, kc=kc, weak=weak)
        eps = 1e-8 if weak is not None else 1e-5
        output = compare_spatial(self, raw, upstream, scale=scale, shared=shared,
                                 strided=strided, eps=eps)
        self.assertTrue(has_full_solve(output), "public v7 must use FullSolve")

    def test_grad_enabled_v7_uses_full_fft_and_full_solve(self):
        raw, _ = fixture(2)
        # Any one trainable argument must trigger the same training route.
        for index in range(4):
            with self.subTest(trainable_argument=index):
                data = leaves(raw, "cuda", needs=tuple(i == index for i in range(4)))
                output, events = profiled(lambda: torch.ops.converse2d.forward(*data, 2))
                self.assertTrue(has_full_solve(output))
                self.assertIn("aten::fft_fft2", events)
                self.assertIn("aten::fft_ifft2", events)
                self.assertNotIn("aten::fft_rfft2", events)
                self.assertNotIn("aten::fft_irfft2", events)

    def test_eval_with_grad_uses_training_and_train_no_grad_uses_inference(self):
        raw, _ = fixture(2)
        data = leaves(raw, "cuda")
        model = PublicModule().eval()
        self.assertTrue(has_full_solve(model(*data)), "eval() must not disable trainable FullSolve")
        model.train()
        for mode in (torch.no_grad, torch.inference_mode):
            with self.subTest(mode=mode.__name__):
                with mode():
                    output, events = profiled(lambda: model(*data))
                self.assertFalse(output.requires_grad)
                self.assertFalse(has_full_solve(output))
                self.assertIn("aten::fft_rfft2", events)
                self.assertTrue("aten::fft_irfft2" in events or
                                "converse2d::irfft2_unnormalized" in events)
                self.assertNotIn("aten::fft_fft2", events)

    def test_grad_enabled_frozen_inputs_keep_half_spectrum(self):
        raw, _ = fixture(2)
        data = leaves(raw, "cuda", needs=(False,) * 4)
        with torch.enable_grad():
            output, events = profiled(lambda: torch.ops.converse2d.forward(*data, 2))
        self.assertFalse(output.requires_grad)
        self.assertIn("aten::fft_rfft2", events)
        self.assertTrue("aten::fft_irfft2" in events or
                        "converse2d::irfft2_unnormalized" in events)
        self.assertNotIn("aten::fft_fft2", events)

    def test_non_fp32_and_legacy_variants_are_rejected(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float64):
            raw, _ = fixture(2, dtype=dtype)
            with self.assertRaisesRegex(RuntimeError, "FP32"):
                torch.ops.converse2d.forward(*leaves(raw, "cuda"), 2)
        raw, _ = fixture(2)
        for variant in ("v2", "v3", "v4", "v5", "v6"):
            with self.assertRaisesRegex(RuntimeError, "only variant v7"):
                torch.ops.converse2d.forward(*leaves(raw, "cuda"), 2, 1e-5, variant)

    def test_all_scales_broadcasts_outputs_and_four_vjps_meet_fp64_budget(self):
        for scale in (1, 2, 3):
            for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
                with self.subTest(scale=scale, kb=kb, kc=kc):
                    self.check_python_budget(scale, kb=kb, kc=kc)

    def test_s1_shared_input_accumulation_meets_fp64_budget(self):
        for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
            with self.subTest(kb=kb, kc=kc):
                self.check_python_budget(1, shared=True, kb=kb, kc=kc)

    def test_s1_large_broadcasts_shared_inputs_and_strided_vjps_meet_fp64_budget(self):
        # Odd extents exercise partial launch tails; batch/channel broadcasts
        # require separate reductions before combining kernel-gradient terms.
        batch, channels, height, width = 4, 32, 65, 67
        for kb, kc in ((1, 1), (1, channels), (batch, 1), (batch, channels)):
            generator = torch.Generator(device="cpu").manual_seed(97371 + 17 * kb + kc)
            raw = [
                torch.randn(batch, channels, height, width, generator=generator),
                torch.randn(batch, channels, height, width, generator=generator),
                torch.softmax(torch.randn(kb, kc, 25, generator=generator), -1).reshape(kb, kc, 5, 5),
                torch.randn(1, channels, 1, 1, generator=generator),
            ]
            # Slice after transfer: transferring an already strided CPU view
            # can make it dense and silently stop exercising strided VJPs.
            backing = torch.randn(batch, channels, height, 2 * width, generator=generator).cuda()
            backing.div_((batch * channels * height * width) ** 0.5)
            upstream = backing[..., ::2]
            self.assertFalse(upstream.is_contiguous())
            for shared in (False, True):
                with self.subTest(kb=kb, kc=kc, shared=shared):
                    compare_spatial(self, raw, upstream, scale=1, shared=shared)


    def test_s1_kernel_broadcasts_shared_and_transposed_inputs_meet_fp64_budget(self):
        # Covers the no-broadcast and reduction paths without asserting any
        # kernel implementation name or launch count.
        channels, height, width = 5, 19, 23
        for batch in (1, 4):
            for kb in sorted({1, batch}):
                for kc in (1, channels):
                    generator = torch.Generator().manual_seed(97801 + batch * 31 + kb * 7 + kc)
                    raw = [
                        torch.randn(batch, channels, height, width, generator=generator),
                        torch.randn(batch, channels, height, width, generator=generator),
                        torch.randn(kb, kc, 3, 5, generator=generator) / 15 ** .5,
                        torch.randn(1, channels, 1, 1, generator=generator),
                    ]
                    upstream = torch.randn(batch, channels, height, width * 2,
                                           generator=generator).cuda()[..., ::2]
                    self.assertFalse(upstream.is_contiguous())
                    for shared in (False, True):
                        for transpose in (False, True):
                            with self.subTest(batch=batch, kb=kb, kc=kc,
                                              shared=shared, transpose=transpose):
                                compare_spatial(self, raw, upstream, scale=1,
                                                shared=shared, transpose=transpose)


    def test_s1_shared_input_gradient_subsets_meet_fp64_budget(self):
        for batch in (1, 4):
            generator = torch.Generator().manual_seed(97899 + batch)
            raw = [torch.randn(batch, 3, 7, 9, generator=generator),
                   torch.randn(batch, 3, 3, 3, generator=generator) / 3,
                   torch.randn(1, 3, 1, 1, generator=generator)]
            upstream = torch.randn(batch, 3, 7, 9, generator=generator).cuda()
            for mask in range(1, 8):
                needs = tuple(bool(mask & (1 << i)) for i in range(3))
                with self.subTest(batch=batch, needs=needs):
                    compare_spatial(self, raw, upstream, scale=1,
                                    shared=True, needs=needs)

    def test_internal_s1_shared_conjugated_transposed_vjps(self):
        # Arbitrary complex (not necessarily Hermitian) spectra test the layout
        # boundary directly. This derivative tolerance is separate from the
        # spatial FP64 budget tests above.
        def reference(y, p, k, regularizer):
            power = k.real.square() + k.imag.square()
            q = (y - k * p) / (power + regularizer)
            return p + k.conj() * q

        for batch in (1, 4):
            for kb, kc in ((1, 1), (1, 3), (batch, 1), (batch, 3)):
                for shared in (False, True):
                    with self.subTest(batch=batch, kb=kb, kc=kc, shared=shared):
                        generator = torch.Generator().manual_seed(97941 + batch * 7 + kb + kc)
                        raw = [
                            torch.randn(batch, 3, 7, 9, dtype=torch.complex64, generator=generator),
                            torch.randn(batch, 3, 7, 9, dtype=torch.complex64, generator=generator),
                            torch.randn(kb, kc, 7, 9, dtype=torch.complex64, generator=generator),
                            .25 + torch.rand(1, 3, 1, 1, generator=generator),
                        ]
                        upstream = torch.randn(batch, 3, 7, 18, dtype=torch.complex64,
                                               generator=generator).cuda()[..., ::2].conj()
                        self.assertTrue(upstream.is_conj())
                        self.assertFalse(upstream.is_contiguous())

                        def run(call):
                            data = []
                            for value in raw:
                                value = value.cuda().transpose(-1, -2).contiguous().transpose(-1, -2)
                                if value.is_complex():
                                    value = value.conj()
                                    self.assertTrue(value.is_conj())
                                    self.assertFalse(value.is_contiguous())
                                data.append(value.detach().requires_grad_())
                            if shared:
                                data[1] = data[0]
                            requested = (data[0], data[2], data[3]) if shared else data
                            output = call(*data)
                            return (output, *torch.autograd.grad(output, requested, upstream))

                        actual = run(lambda *data: torch.ops.converse2d._training_full_spectral(*data, 1))
                        expected = run(reference)
                        for value, target in zip(actual, expected):
                            self.assertTrue(torch.isfinite(value).all().item())
                            torch.testing.assert_close(value, target, atol=3e-5, rtol=3e-5)

    def check_s2_spatial_budget(self, *, batch, channels, height, width,
                               kh, kw, kb, kc, transpose, seed):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        scale = 2
        raw = [
            torch.randn(batch, channels, height, width, generator=generator),
            torch.randn(batch, channels, height * scale, width * scale, generator=generator),
            torch.softmax(torch.randn(kb, kc, kh * kw, generator=generator), -1).reshape(kb, kc, kh, kw),
            torch.randn(1, channels, 1, 1, generator=generator),
        ]
        # Create the slice on CUDA so transfers cannot silently densify the VJP.
        backing = torch.randn(batch, channels, height * scale, width * scale * 2,
                              generator=generator).cuda()
        backing.div_((batch * channels * height * width * scale * scale) ** 0.5)
        upstream = backing[..., ::2]
        self.assertFalse(upstream.is_contiguous())

        compare_spatial(self, raw, upstream, scale=scale, transpose=transpose)

    def test_s2_odd_rectangular_broadcasts_and_strided_vjps_meet_fp64_budget(self):
        # Odd LR extents cover partial launch tails with all kernel broadcast
        # combinations; both FFT layouts must preserve the Python FP32 result.
        for kb, kc in ((1, 1), (1, 32), (4, 1), (4, 32)):
            for transpose in (False, True):
                with self.subTest(kb=kb, kc=kc, transpose=transpose):
                    self.check_s2_spatial_budget(
                        batch=4, channels=32, height=33, width=35, kh=5, kw=5,
                        kb=kb, kc=kc, transpose=transpose, seed=97401 + 17 * kb + kc)

    def test_s2_width_one_outputs_and_vjps_meet_fp64_budget(self):
        # A singleton LR width exercises a distinct reduction geometry. The
        # HR prior still has two columns, so its transposed layout is noncontiguous.
        for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
            for transpose in (False, True):
                with self.subTest(kb=kb, kc=kc, transpose=transpose):
                    self.check_s2_spatial_budget(
                        batch=2, channels=3, height=5, width=1, kh=3, kw=1,
                        kb=kb, kc=kc, transpose=transpose, seed=97483 + 17 * kb + kc)

    def test_noncontiguous_public_inputs_meet_fp64_budget(self):
        for scale in (1, 2, 3):
            with self.subTest(scale=scale):
                self.check_python_budget(scale, strided=True)
        self.check_python_budget(1, shared=True, strided=True)

    def test_weak_regularization_meets_fp64_budget(self):
        for scale in (1, 2, 3):
            for amplitude in (0.0, 1e-6, 1e-3):
                with self.subTest(scale=scale, amplitude=amplitude):
                    self.check_python_budget(scale, weak=amplitude)
        self.check_python_budget(1, shared=True, weak=1e-6)

    def test_transposed_fft_layout_meets_output_and_vjp_budget(self):
        # A transposed complex spectrum can choose a different cuFFT IFFT plan.
        # Slice-strided inputs alone do not exercise this layout distinction.
        for scale, height, width in ((1, 256, 257), (2, 31, 37), (3, 17, 19)):
            with self.subTest(scale=scale, height=height, width=width):
                generator = torch.Generator().manual_seed(97301 + scale)
                x = torch.randn(2, 3, width, height, generator=generator).transpose(-1, -2).cuda().requires_grad_()
                prior = torch.randn(2, 3, width*scale, height*scale, generator=generator).transpose(-1, -2).cuda().requires_grad_()
                weight = torch.softmax(torch.randn(1, 3, 9, generator=generator), -1).reshape(1, 3, 3, 3).cuda().requires_grad_()
                bias = torch.zeros(1, 3, 1, 1, device='cuda', requires_grad=True)
                data = (x, prior, weight, bias)
                actual = torch.ops.converse2d.forward(*data, scale, 1e-5)
                expected = converse2d_reference(*data, scale, 1e-5)
                upstream = torch.randn(actual.shape, generator=generator).cuda() / actual.numel()**.5
                actual_grads = torch.autograd.grad(actual, data, upstream)
                expected_grads = torch.autograd.grad(expected, data, upstream)
                self.assertTrue(has_full_solve(actual))
                self.assertEqual(actual.stride(), expected.stride())
                check_operator_results(self, (actual, *actual_grads), data, upstream, scale)


class DefaultHalfSpectrumCUDA(CUDATestCase):
    def test_default_grad_enabled_uses_half_spectrum_training(self):
        self.assertEqual(torch.ops.converse2d._training_path(), "half")
        raw, _ = fixture(2)
        for index in range(4):
            with self.subTest(trainable_argument=index):
                data = leaves(raw, "cuda", needs=tuple(i == index for i in range(4)))
                output, events = profiled(lambda: torch.ops.converse2d.forward(*data, 2))
                self.assertTrue(output.requires_grad)
                self.assertTrue(has_half_training_node(output))
                self.assertFalse(has_full_solve(output))
                self.assertNotIn("aten::fft_fft2", events)
                self.assertNotIn("aten::fft_ifft2", events)

        data = leaves(raw, "cuda")
        model = PublicModule().eval()
        eval_out = model(*data)
        self.assertTrue(has_half_training_node(eval_out))
        self.assertFalse(has_full_solve(eval_out))
        model.train()
        for mode in (torch.no_grad, torch.inference_mode):
            with self.subTest(mode=mode.__name__), mode():
                output = model(*data)
                self.assertFalse(output.requires_grad)
                self.assertFalse(has_half_training_node(output))

    def _check_seeded_spatial(self, scale, *, kb=1, kc=3, shared=False,
                              strided=False, transpose=False, weak=None,
                              height=16, width=20):
        regime = "weak" if weak is not None else "normal"
        eps = 1e-8 if weak is not None else 1e-5
        n_out = 4 if shared else 5
        rows = [[] for _ in range(n_out)]
        for seed in range(SEEDED_MIN_SEEDS):
            g = torch.Generator(device="cpu").manual_seed(91000 + seed * 89 + scale * 17 + kb * 7 + kc)
            raw = [torch.randn(2, 3, height, width, generator=g),
                   torch.randn(2, 3, height * scale, width * scale, generator=g),
                   torch.rand(kb, kc, 3, 3, generator=g) / 9,
                   torch.randn(1, 3, 1, 1, generator=g)]
            up = torch.randn(raw[1].shape, generator=g)
            if weak is not None:
                raw[0].mul_(1e-5)
                raw[1].mul_(1e-5)
                raw[2].mul_(weak)
                raw[3].fill_(-40)
                up.mul_(1e-5)
            kw = dict(scale=scale, shared=shared, strided=strided, transpose=transpose, eps=eps)
            actual = capture(torch.ops.converse2d.forward, raw, up, **kw)
            expected = capture(baseline_reference, raw, up, **kw)
            high = capture(converse2d_reference, raw, up, dtype=torch.float64, **kw)
            if seed == 0:
                self.assertTrue(has_half_training_node(actual[0]))
                self.assertFalse(has_full_solve(actual[0]))
            for idx, (a, b, r) in enumerate(zip(actual, expected, high)):
                rows[idx].append(comparison(a, b, r, regime=regime))
        for idx, tensor_rows in enumerate(rows):
            verdict = seeded_comparison(tensor_rows, regime=regime)
            self.assertTrue(verdict["passed"], f"output/VJP {idx}: {verdict}")

    def test_half_and_half_h1_meet_fp64_budgets_across_scales_and_layouts(self):
        for path_name in ("half", "half_h1"):
            with training_path_scope(path_name):
                for scale in (1, 2, 3, 4):
                    for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
                        with self.subTest(path=path_name, scale=scale, kb=kb, kc=kc):
                            self._check_seeded_spatial(scale, kb=kb, kc=kc)
                for scale in (1, 2, 3):
                    with self.subTest(path=path_name, scale=scale, layout="strided"):
                        self._check_seeded_spatial(scale, strided=True)
                    with self.subTest(path=path_name, scale=scale, layout="transpose"):
                        self._check_seeded_spatial(scale, transpose=True)
                    with self.subTest(path=path_name, scale=scale, regime="weak"):
                        self._check_seeded_spatial(scale, weak=1e-6)
                with self.subTest(path=path_name, scale=1, shared=True):
                    self._check_seeded_spatial(1, shared=True, height=32, width=40)

    def test_alias_column_threshold_is_decoupled_from_inference_path(self):
        prev_inf = torch.ops.converse2d._set_inference_path("fixed")
        try:
            for inf_name in ("fixed", "folded", "legacy"):
                torch.ops.converse2d._set_inference_path(inf_name)
                xs = torch.randn(1, 2, 48, 48, device="cuda", requires_grad=True)
                ps = torch.randn(1, 2, 96, 96, device="cuda", requires_grad=True)
                xl = torch.randn(1, 2, 128, 128, device="cuda", requires_grad=True)
                pl = torch.randn(1, 2, 256, 256, device="cuda", requires_grad=True)
                w = (0.05 * torch.randn(1, 2, 3, 3, device="cuda")).requires_grad_(True)
                b = torch.zeros(1, 2, 1, 1, device="cuda", requires_grad=True)
                with self.subTest(inference_path=inf_name):
                    # In default auto mode, _nearest_forward uses the unified cost model (decoupled
                    # from inference_path) while explicit-prior forward() and POLYPHASE_TRAIN=0 retain
                    # the static 96 KB alias-column threshold.
                    out_ns = torch.ops.converse2d._nearest_forward(xs, w, b, 2, 1e-5, "v7")
                    out_is = torch.ops.converse2d.forward(xs, ps, w, b, 2, 1e-5, "v7")
                    self.assertTrue(
                        "SpatialSelfOrNearestTrain" in out_ns.grad_fn.name()
                        or "AliasNearestTrain" in out_ns.grad_fn.name(),
                        out_ns.grad_fn.name(),
                    )
                    if inf_name == "fixed":
                        ref_ns_name = out_ns.grad_fn.name()
                    else:
                        self.assertEqual(out_ns.grad_fn.name(), ref_ns_name)
                    with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "0"}):
                        out_ns_leg = torch.ops.converse2d._nearest_forward(xs, w, b, 2, 1e-5, "v7")
                        self.assertIn("SpatialSelfOrNearestTrain", out_ns_leg.grad_fn.name())
                    self.assertIn("SpatialIndepTrain", out_is.grad_fn.name())
                    if torch.ops.converse2d._fixed_filter_kind(100, 100):
                        out_nl = torch.ops.converse2d._nearest_forward(xl, w, b, 2, 1e-5, "v7")
                        out_il = torch.ops.converse2d.forward(xl, pl, w, b, 2, 1e-5, "v7")
                        self.assertIn("AliasNearestTrain", out_nl.grad_fn.name())
                        self.assertIn("AliasIndepTrain", out_il.grad_fn.name())
                        with patch.dict(os.environ, {"CONVERSE2D_ALIAS_COLUMN_TRAIN": "1"}):
                            forced = torch.ops.converse2d._nearest_forward(xs, w, b, 2, 1e-5, "v7")
                            self.assertIn("AliasNearestTrain", forced.grad_fn.name())
                        with patch.dict(os.environ, {"CONVERSE2D_ALIAS_COLUMN_TRAIN": "0"}):
                            disabled = torch.ops.converse2d._nearest_forward(xl, w, b, 2, 1e-5, "v7")
                            self.assertIn("SpatialSelfOrNearestTrain", disabled.grad_fn.name())
        finally:
            torch.ops.converse2d._set_inference_path(prev_inf)

    def test_module_padded_s1_and_nearest_dispatch_under_default_half(self):
        from models.util_converse import Converse2D
        for mode in ("circular", "replicate", "reflect", "constant"):
            with self.subTest(padding_mode=mode), patch.dict(os.environ, {"CONVERSE2D_BACKEND": ""}):
                rows = [[] for _ in range(4)]
                for seed in range(SEEDED_MIN_SEEDS):
                    g = torch.Generator().manual_seed(98801 + seed * 53)
                    torch.manual_seed(98901 + seed * 53)
                    x_raw = torch.randn(2, 3, 16, 20, generator=g)
                    layer = Converse2D(3, 3, 3, scale=1, padding=2, padding_mode=mode, backend="cuda").cuda()
                    x = x_raw.cuda().requires_grad_(True)
                    actual, events = profiled(lambda: layer(x))
                    if seed == 0:
                        expected_op = ("converse2d::_training_circular_s1"
                                       if mode == "circular" else "converse2d::_training_padded_s1")
                        self.assertIn(expected_op, events)
                        self.assertNotIn("aten::fft_fft2", events)
                    up = torch.randn(actual.shape, generator=g).cuda()
                    grads = torch.autograd.grad(actual, (x, layer.weight, layer.bias), up)

                    def run_ref(solver, dtype):
                        xr = x_raw.to(device="cuda", dtype=dtype).requires_grad_(True)
                        wr = layer.weight.detach().to(dtype).requires_grad_(True)
                        br = layer.bias.detach().to(dtype).requires_grad_(True)
                        xp = F.pad(xr, (2, 2, 2, 2), mode=mode, value=0)
                        out = solver(xp, xp, wr, br, 1, float(layer.eps))[..., 2:-2, 2:-2]
                        return (out, *torch.autograd.grad(out, (xr, wr, br), up.to(dtype)))

                    expected = run_ref(baseline_reference, torch.float32)
                    high = run_ref(converse2d_reference, torch.float64)
                    for idx, (a, b, r) in enumerate(zip((actual, *grads), expected, high)):
                        rows[idx].append(comparison(a, b, r))
                for idx, tensor_rows in enumerate(rows):
                    verdict = seeded_comparison(tensor_rows)
                    self.assertTrue(verdict["passed"], f"padded({mode}) output/VJP {idx}: {verdict}")

    def test_s1_training_otf_intrastep_reuse_no_cross_step_cache_or_sync(self):
        # Verify s=1 training reuses fb_exact only within one fwd->bwd step (1 OTF build
        # per step, 0 persistent VRAM across steps, 0 blocking syncs) and reflects in-place
        # weight updates both eagerly and inside CUDA Graph training replay.
        ops = torch.ops.converse2d
        device = torch.device("cuda")
        c = torch.arange(7, device=device, dtype=torch.float32) - 3.0
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        g7 = torch.exp(-(yy * yy + xx * xx) / 4.5)
        g7 = (g7 / g7.sum()).view(1, 1, 7, 7)

        for H in (128, 256):
            with self.subTest(H=H):
                torch.manual_seed(91100 + H)
                x = torch.randn((2, 16, H, H), device=device, requires_grad=True)
                w = g7.expand(1, 16, 7, 7).contiguous().clone().detach().requires_grad_(True)
                b = torch.zeros((1, 16, 1, 1), device=device, requires_grad=True)
                ug = torch.randn_like(x)

                # Warmup once
                y0 = ops.forward(x, x, w, b, 1, 1e-5, "v7")
                _ = torch.autograd.grad(y0, (x, w, b), ug)
                del y0
                torch.cuda.synchronize()

                # 1. Zero blocking syncs, 1 OTF build per fwd+bwd step, 0 persistent VRAM delta
                base_mem = torch.cuda.memory_allocated(device)
                prev_sync = torch.cuda.get_sync_debug_mode()
                torch.cuda.set_sync_debug_mode(2)
                try:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                        y1 = ops.forward(x, x, w, b, 1, 1e-5, "v7")
                        g1 = torch.autograd.grad(y1, (x, w, b), ug)
                finally:
                    torch.cuda.set_sync_debug_mode(prev_sync)
                del y1, g1
                torch.cuda.synchronize()
                end_mem = torch.cuda.memory_allocated(device)
                self.assertEqual(end_mem, base_mem, "training must not retain persistent OTF across steps")
                otf_calls = sum(
                    ev.count for ev in prof.key_averages()
                    if ev.device_type.name == "CUDA" and "otf_from_pair" in ev.key.lower()
                )
                self.assertEqual(otf_calls, 1, f"expected 1 intra-step OTF build, got {otf_calls}")

                # 2. In-place weight mutation must immediately reflect in next step vs FP64 ref
                with torch.no_grad():
                    w.mul_(0.8).add_(0.02 * torch.randn_like(w))
                    b.add_(0.7)
                y2 = ops.forward(x, x, w, b, 1, 1e-5, "v7")
                g2 = torch.autograd.grad(y2, (x, w, b), ug)
                x64 = x.detach().double().requires_grad_(True)
                w64 = w.detach().double().requires_grad_(True)
                b64 = b.detach().double().requires_grad_(True)
                y64 = converse2d_reference(x64, x64, w64, b64, 1, 1e-5)
                g64 = torch.autograd.grad(y64, (x64, w64, b64), ug.double())
                for idx, (cand, ref) in enumerate(zip((y2, *g2), (y64, *g64))):
                    rel = (cand.double() - ref).norm().item() / max(ref.norm().item(), 1e-30)
                    self.assertLess(rel, 2e-6, f"H={H} tensor {idx} rel_l2={rel:.3e}")

                # 3. CUDA Graph training replay after in-place weight update
                del y2, g2
                xg = x.detach().clone().requires_grad_(True)
                wg = w.detach().clone().requires_grad_(True)
                bg = b.detach().clone().requires_grad_(True)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        yw = ops.forward(xg, xg, wg, bg, 1, 1e-5, "v7")
                        _ = torch.autograd.grad(yw, (xg, wg, bg), ug)
                        del yw
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    yg = ops.forward(xg, xg, wg, bg, 1, 1e-5, "v7")
                    gg = torch.autograd.grad(yg, (xg, wg, bg), ug)
                with torch.no_grad():
                    wg.mul_(1.15)
                    bg.sub_(0.4)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    graph.replay()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                ye = ops.forward(xg, xg, wg, bg, 1, 1e-5, "v7")
                ge = torch.autograd.grad(ye, (xg, wg, bg), ug)
                for idx, (cg, ce) in enumerate(zip((yg, *gg), (ye, *ge))):
                    torch.testing.assert_close(cg, ce, atol=1e-5, rtol=1e-5)
                graph.reset()

    def test_s1_training_otf_reuse_persample_and_channel_broadcast(self):
        # Verify RC3b intra-step OTF save/reuse across all four (kb, kc) broadcast
        # geometries—including per-sample kernels (kb=B) and channel-broadcast
        # kernels (kc=1)—on ZSplitS1Train, ColumnS1Train, and TapsS1SharedTrain,
        # and verify saved OTF memory follows 8 * kb * kc * H * (W // 2 + 1) bytes
        # (independent of B only when kb=1; linear in B when kb=B; 1/C when kc=1).
        ops = torch.ops.converse2d
        device = torch.device("cuda")
        has_dx = bool(ops._fixed_filter_kind(100, 100))
        c = torch.arange(7, device=device, dtype=torch.float32) - 3.0
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        g7 = torch.exp(-(yy * yy + xx * xx) / 4.5)
        g7 = (g7 / g7.sum()).view(1, 1, 7, 7)

        B, C = 3, 8
        shapes = [
            (128, 128, "ZSplitS1Train" if has_dx else "TapsS1SharedTrain"),
            (256, 256, "ColumnS1Train" if has_dx else "TapsS1SharedTrain"),
            (90, 94, "TapsS1SharedTrain"),
        ]
        for H, W, expected_node in shapes:
            for kb, kc in ((1, C), (B, C), (1, 1), (B, 1)):
                with self.subTest(H=H, W=W, kb=kb, kc=kc):
                    gen = torch.Generator(device="cpu").manual_seed(94100 + H * 3 + kb * 17 + kc)
                    x = torch.randn((B, C, H, W), generator=gen).to(device).requires_grad_(True)
                    # Distinct per-(kb, kc) perturbations on top of high-risk Gaussian kernel
                    # ensure any kb/kc indexing bug produces an immediate gradient mismatch.
                    pert = 0.03 * torch.randn((kb, kc, 7, 7), generator=gen).to(device)
                    w = (g7.expand(kb, kc, 7, 7) + pert).contiguous().detach().requires_grad_(True)
                    b = (0.2 * torch.randn((1, C, 1, 1), generator=gen)).to(device).requires_grad_(True)
                    ug = torch.randn((B, C, H, W), generator=gen).to(device)

                    # Warmup once
                    yw = ops.forward(x, x, w, b, 1, 1e-5, "v7")
                    self.assertIn(expected_node, yw.grad_fn.name())
                    _ = torch.autograd.grad(yw, (x, w, b), ug)
                    del yw
                    torch.cuda.synchronize()

                    # Zero blocking sync, 1 OTF build per fwd+bwd step, 0 persistent VRAM delta
                    base_mem = torch.cuda.memory_allocated(device)
                    prev_sync = torch.cuda.get_sync_debug_mode()
                    torch.cuda.set_sync_debug_mode(2)
                    try:
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                            y1 = ops.forward(x, x, w, b, 1, 1e-5, "v7")
                            g1 = torch.autograd.grad(y1, (x, w, b), ug)
                    finally:
                        torch.cuda.set_sync_debug_mode(prev_sync)
                    otf_calls = sum(
                        ev.count for ev in prof.key_averages()
                        if ev.device_type.name == "CUDA" and "otf_from_pair" in ev.key.lower()
                    )
                    self.assertEqual(otf_calls, 1, f"({H},{W}) kb={kb} kc={kc}: otf_calls={otf_calls}")

                    # Capture output/grads on CPU FP64 before freeing CUDA tensors to verify 0 persistent VRAM
                    y1_cpu = y1.detach().cpu().double()
                    g1_cpu = [t.detach().cpu().double() for t in g1]
                    del y1, g1
                    torch.cuda.synchronize()
                    self.assertEqual(
                        torch.cuda.memory_allocated(device), base_mem,
                        f"({H},{W}) kb={kb} kc={kc} leaked persistent VRAM",
                    )

                    # Compare output and VJPs against independent FP64 reference
                    x64 = x.detach().double().requires_grad_(True)
                    w64 = w.detach().double().requires_grad_(True)
                    b64 = b.detach().double().requires_grad_(True)
                    y64 = converse2d_reference(x64, x64, w64, b64, 1, 1e-5)
                    g64 = torch.autograd.grad(y64, (x64, w64, b64), ug.double())
                    for idx, (cand, ref) in enumerate(zip((y1_cpu, *g1_cpu), (y64.detach().cpu(), *(t.detach().cpu() for t in g64)))):
                        rel = (cand - ref).norm().item() / max(ref.norm().item(), 1e-30)
                        self.assertLess(rel, 2e-6, f"({H},{W}) kb={kb} kc={kc} t={idx} rel_l2={rel:.3e}")
                    del x64, w64, b64, y64, g64

                    # In-place weight update must reflect immediately on next step
                    with torch.no_grad():
                        w.mul_(0.85).add_(0.015 * torch.randn_like(w))
                        b.add_(0.3)
                    y2 = ops.forward(x, x, w, b, 1, 1e-5, "v7")
                    g2 = torch.autograd.grad(y2, (x, w, b), ug)
                    x64 = x.detach().double().requires_grad_(True)
                    w64 = w.detach().double().requires_grad_(True)
                    b64 = b.detach().double().requires_grad_(True)
                    y64 = converse2d_reference(x64, x64, w64, b64, 1, 1e-5)
                    g64 = torch.autograd.grad(y64, (x64, w64, b64), ug.double())
                    for idx, (cand, ref) in enumerate(zip((y2, *g2), (y64, *g64))):
                        rel = (cand.double() - ref).norm().item() / max(ref.norm().item(), 1e-30)
                        self.assertLess(rel, 2e-6, f"mutated ({H},{W}) kb={kb} kc={kc} t={idx} rel={rel:.3e}")
                    del x, w, b, ug, y2, g2, x64, w64, b64, y64, g64

        # Verify saved activation OTF memory formula: 8 * kb * kc * H * (W // 2 + 1) bytes
        # (independent of B when kb=1; scales linearly with B when kb=B; 1/C when kc=1).
        Hm, Wm, Cm = 256, 256, 16
        half_w = Wm // 2 + 1

        def measure_saved_extra_bytes(batch_sz, kb_val, kc_val):
            xm = torch.randn((batch_sz, Cm, Hm, Wm), device=device, requires_grad=True)
            wm = g7.expand(kb_val, kc_val, 7, 7).contiguous().clone().detach().requires_grad_(True)
            bm = torch.zeros((1, Cm, 1, 1), device=device, requires_grad=True)
            # Warmup once so allocator/plans settle
            ym0 = ops.forward(xm, xm, wm, bm, 1, 1e-5, "v7")
            _ = torch.autograd.grad(ym0, (xm, wm, bm), torch.ones_like(ym0))
            del ym0
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated(device)
            ym = ops.forward(xm, xm, wm, bm, 1, 1e-5, "v7")
            torch.cuda.synchronize()
            after = torch.cuda.memory_allocated(device)
            extra = (after - before) - ym.nbytes
            del ym, xm, wm, bm
            torch.cuda.synchronize()
            return extra

        # kb=1: extra saved bytes must NOT grow with batch size B (B=1 vs B=4)
        extra_kb1_b1 = measure_saved_extra_bytes(1, 1, Cm)
        extra_kb1_b4 = measure_saved_extra_bytes(4, 1, Cm)
        self.assertEqual(extra_kb1_b4, extra_kb1_b1,
                         f"kb=1 saved extra should be B-independent: B1={extra_kb1_b1}, B4={extra_kb1_b4}")

        # kb=B: extra saved bytes must grow linearly with B (3 * (otf + tab_per_b))
        extra_kbb_b4 = measure_saved_extra_bytes(4, 4, Cm)
        expected_otf_delta = 3 * 8 * Cm * Hm * half_w
        expected_tab_delta = 3 * 8 * Cm * half_w * 7
        self.assertLess(
            abs((extra_kbb_b4 - extra_kb1_b1) - (expected_otf_delta + expected_tab_delta)),
            65536,
            f"kb=B saved extra delta={extra_kbb_b4 - extra_kb1_b1}, "
            f"expected~{expected_otf_delta + expected_tab_delta}",
        )

        # kc=1 vs kc=C at kb=B=2 (stays inside <1 MiB small-pool granularity for exact byte check)
        extra_kbb_kcC_b2 = measure_saved_extra_bytes(2, 2, Cm)
        extra_kbb_kc1_b2 = measure_saved_extra_bytes(2, 2, 1)
        expected_kc_drop_b2 = 2 * (Cm - 1) * 8 * Hm * half_w
        self.assertLess(
            abs((extra_kbb_kcC_b2 - extra_kbb_kc1_b2) - expected_kc_drop_b2),
            65536,
            f"kc=1 (B=2) drop={extra_kbb_kcC_b2 - extra_kbb_kc1_b2}, expected~{expected_kc_drop_b2}",
        )

        # CUDA Graph training replay with per-sample channel-broadcast kernel (kb=B, kc=1)
        xg = torch.randn((B, C, 128, 128), device=device, requires_grad=True)
        wg = (g7.expand(B, 1, 7, 7) + 0.02 * torch.randn((B, 1, 7, 7), device=device)).contiguous().detach().requires_grad_(True)
        bg = torch.zeros((1, C, 1, 1), device=device, requires_grad=True)
        ug = torch.randn_like(xg)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                yw = ops.forward(xg, xg, wg, bg, 1, 1e-5, "v7")
                _ = torch.autograd.grad(yw, (xg, wg, bg), ug)
                del yw
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            yg = ops.forward(xg, xg, wg, bg, 1, 1e-5, "v7")
            gg = torch.autograd.grad(yg, (xg, wg, bg), ug)
        with torch.no_grad():
            wg.mul_(1.12).add_(0.01)
            bg.sub_(0.25)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        ye = ops.forward(xg, xg, wg, bg, 1, 1e-5, "v7")
        ge = torch.autograd.grad(ye, (xg, wg, bg), ug)
        for idx, (cg, ce) in enumerate(zip((yg, *gg), (ye, *ge))):
            torch.testing.assert_close(cg, ce, atol=1e-5, rtol=1e-5)
        graph.reset()


if __name__ == '__main__':
    unittest.main(verbosity=2)
