"""Regression tests for Stage 6 (H4) mixed-precision (FP16/BF16) inference & training."""
import copy
import math
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from support import CUDATestCase, ExtensionTestCase, training_path_scope


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    ad = a.detach().double()
    bd = b.detach().double()
    return float((ad - bd).norm() / bd.norm().clamp_min(1e-30))


def _device_cc() -> int:
    maj, minr = torch.cuda.get_device_capability(0)
    return maj * 10 + minr


def _has_bf16() -> bool:
    return _device_cc() >= 80


class MixedPrecisionH4CPU(ExtensionTestCase):
    """CPU-only checks for SM capability policy, env controls, and Graph signatures."""

    def tearDown(self):
        torch.ops.converse2d._set_mixed_io(None)

    def test_sm_policy_matrix_cpp_and_python(self):
        from models.util_converse import (
            amp_dtype_setting,
            amp_mode,
            needs_grad_scaler,
            resolve_amp_dtype,
            sm_supports_mixed_dtype,
        )

        ops = torch.ops.converse2d
        for cc in (70, 75, 80, 89, 120):
            self.assertTrue(ops._sm_supports_dtype(cc, torch.float32))
            self.assertEqual(ops._sm_supports_dtype(cc, torch.float16), cc >= 75)
            self.assertEqual(ops._sm_supports_dtype(cc, torch.bfloat16), cc >= 80)
            self.assertTrue(sm_supports_mixed_dtype(cc, torch.float32))
            self.assertEqual(sm_supports_mixed_dtype(cc, torch.float16), cc >= 75)
            self.assertEqual(sm_supports_mixed_dtype(cc, torch.bfloat16), cc >= 80)

        self.assertEqual(resolve_amp_dtype(cc_override=70, is_training=False, mode="branch", dtype="auto"), torch.float32)
        self.assertEqual(resolve_amp_dtype(cc_override=75, is_training=False, mode="branch", dtype="auto"), torch.float16)
        self.assertEqual(resolve_amp_dtype(cc_override=75, is_training=True, mode="branch", dtype="auto"), torch.float16)
        self.assertTrue(needs_grad_scaler(cc_override=75, mode="branch", dtype="auto"))

        for cc in (80, 89, 120):
            self.assertEqual(resolve_amp_dtype(cc_override=cc, is_training=False, mode="branch", dtype="auto"), torch.float16)
            self.assertEqual(resolve_amp_dtype(cc_override=cc, is_training=True, mode="branch", dtype="auto"), torch.bfloat16)
            self.assertFalse(needs_grad_scaler(cc_override=cc, mode="branch", dtype="auto"))
            self.assertTrue(needs_grad_scaler(cc_override=cc, mode="branch", dtype="fp16"))

        for bad_cc, bad_dt in ((70, "fp16"), (70, "bf16"), (75, "bf16")):
            with self.assertRaises(ValueError):
                resolve_amp_dtype(cc_override=bad_cc, is_training=True, mode="branch", dtype=bad_dt)

        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "branch", "CONVERSE2D_AMP_DTYPE": "bf16"}):
            self.assertEqual(amp_mode(), "branch")
            self.assertEqual(amp_dtype_setting(), "bf16")
            self.assertTrue(ops._mixed_io())
        self.assertFalse(ops._mixed_io())

        prev = ops._set_mixed_io(True)
        self.assertFalse(prev)
        self.assertTrue(ops._mixed_io())
        self.assertTrue(ops._set_mixed_io(None))
        self.assertFalse(ops._mixed_io())

        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "invalid_mode"}):
            with self.assertRaises(ValueError):
                amp_mode()
        with patch.dict(os.environ, {"CONVERSE2D_AMP_DTYPE": "fp8"}):
            with self.assertRaises(ValueError):
                amp_dtype_setting()

    def test_cuda_graph_signature_tracks_amp_env_and_runtime(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph

        model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="pytorch").eval()
        runner = USRNetCUDAGraph(model)
        dev = torch.device("cpu")
        try:
            sig_off = runner._model_signature(dev)[0]
            with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "branch", "CONVERSE2D_AMP_DTYPE": "fp16"}):
                sig_branch_fp16 = runner._model_signature(dev)[0]
            with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "branch", "CONVERSE2D_AMP_DTYPE": "bf16"}):
                sig_branch_bf16 = runner._model_signature(dev)[0]
            with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "full", "CONVERSE2D_AMP_DTYPE": "auto"}):
                sig_full_auto = runner._model_signature(dev)[0]
            self.assertNotEqual(sig_off, sig_branch_fp16)
            self.assertNotEqual(sig_branch_fp16, sig_branch_bf16)
            self.assertNotEqual(sig_branch_bf16, sig_full_auto)
        finally:
            runner.clear()


class MixedPrecisionH4CUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_PERIPHERAL_FUSION": "1",
            "CONVERSE2D_PERIPHERAL_RECOMPUTE": "none",
            "CONVERSE2D_AMP_MODE": "off",
            "CONVERSE2D_AMP_DTYPE": "auto",
        })
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(torch.ops.converse2d._set_mixed_io, None)
        self.addCleanup(torch.ops.converse2d.clear_cache)

    def test_negative_fp32_contract_when_amp_off(self):
        from models.converse_usrnet import ConvReverseDataNet
        from models.util_converse import Converse2D

        ops = torch.ops.converse2d
        c2d = Converse2D(16, 16, 3, scale=1, padding=1).cuda()
        dnet = ConvReverseDataNet().cuda()
        w16 = torch.softmax(torch.randn(1, 16, 9, device="cuda"), dim=-1).view(1, 16, 3, 3)
        b16 = torch.zeros(1, 16, 1, 1, device="cuda")

        for dt in (torch.float16, torch.bfloat16):
            x = torch.randn(1, 16, 32, 32, device="cuda", dtype=dt)
            with self.assertRaisesRegex(RuntimeError, "FP32"):
                ops.forward(x, x, w16, b16, 1, 1e-5, "v7")
            with self.assertRaisesRegex(ValueError, "FP32"):
                c2d(x)
            with self.assertRaisesRegex(ValueError, "FP32"):
                dnet(torch.randn(1, 64, 32, 32, device="cuda", dtype=dt),
                     torch.randn(1, 64, 7, 7, device="cuda"), 1)

    def test_standalone_converse2d_mixed_inference_and_training(self):
        from models.util_converse import Converse2D

        ops = torch.ops.converse2d
        dtypes = [("fp16", torch.float16, 3e-3)]
        if _has_bf16():
            dtypes.append(("bf16", torch.bfloat16, 2e-2))

        inf_cases = [
            ("zsplit_100_p0", 4, 64, 100, 100, 5, 1, 0, "circular", False),
            ("zsplit_96_p2_circ", 4, 128, 96, 96, 5, 1, 2, "circular", False),
            ("zsplit_96_p2_repl", 4, 64, 96, 96, 5, 1, 2, "replicate", False),
            ("zsplit_96_p2_refl", 4, 64, 96, 96, 5, 1, 2, "reflect", False),
            ("zsplit_96_p2_const", 4, 64, 96, 96, 5, 1, 2, "constant", False),
            ("zsplit_96_kb", 4, 64, 96, 96, 7, 1, 0, "circular", True),
            ("gen_128x256_p0", 2, 32, 128, 256, 5, 1, 0, "circular", False),
            ("col_256x256_p0", 2, 32, 256, 256, 5, 1, 0, "circular", False),
            ("alias_64to128_s2", 4, 64, 64, 64, 5, 2, 0, "circular", False),
            ("alias_32to96_s3_kb", 4, 64, 32, 32, 7, 3, 0, "circular", True),
        ]
        with torch.no_grad():
            for label, B, C, H, W, K, sf, pad, pmode, batch_k in inf_cases:
                g = torch.Generator(device="cuda").manual_seed(7100 + H + W + sf)
                x32 = torch.randn((B, C, H, W), generator=g, device="cuda")
                kb = B if batch_k else 1
                w = torch.softmax(torch.randn((kb, C, K * K), generator=g, device="cuda"), dim=-1).view(kb, C, K, K)
                b = torch.zeros((1, C, 1, 1), device="cuda")

                if pad > 0:
                    c_mod = Converse2D(C, C, K, scale=sf, padding=pad, padding_mode=pmode, backend="cuda").cuda()
                    c_mod.weight.data.copy_(w)
                    c_mod.bias.data.copy_(b)
                    y_ref = c_mod(x32)
                elif sf > 1:
                    y_ref = ops._nearest_forward(x32, w, b, sf, 1e-5, "v7")
                else:
                    y_ref = ops.forward(x32, x32, w, b, sf, 1e-5, "v7")

                with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
                    for dt_name, dt, tol in dtypes:
                        with self.subTest(phase="inf", case=label, dtype=dt_name):
                            xl = x32.to(dt)
                            if pad > 0:
                                yl = c_mod(xl)
                            elif sf > 1:
                                yl = ops._nearest_forward(xl, w, b, sf, 1e-5, "v7")
                            else:
                                yl = ops.forward(xl, xl, w, b, sf, 1e-5, "v7")
                            self.assertEqual(yl.dtype, dt)
                            self.assertTrue(torch.isfinite(yl).all().item())
                            self.assertLess(_rel_l2(yl, y_ref), tol)

        train_cases = [
            ("zsplit_96_p2_circ", 2, 64, 96, 96, 5, 1, 2, "circular", False),
            ("zsplit_96_p2_repl", 2, 64, 96, 96, 5, 1, 2, "replicate", False),
            ("zsplit_96_p2_refl", 2, 64, 96, 96, 5, 1, 2, "reflect", False),
            ("zsplit_96_p2_const", 2, 64, 96, 96, 5, 1, 2, "constant", False),
            ("zsplit_96_p0_kb", 2, 64, 96, 96, 7, 1, 0, "circular", True),
            ("fallback_256_p0", 2, 32, 256, 256, 5, 1, 0, "circular", False),
            ("fallback_s3_kb", 2, 64, 32, 32, 7, 3, 0, "circular", True),
        ]
        trn_dtypes = [("fp16", torch.float16, 6e-3)]
        if _has_bf16():
            trn_dtypes.append(("bf16", torch.bfloat16, 4e-2))

        for label, B, C, H, W, K, sf, pad, pmode, batch_k in train_cases:
            g = torch.Generator(device="cuda").manual_seed(7200 + H + W + sf)
            x32 = torch.randn((B, C, H, W), generator=g, device="cuda", requires_grad=True)
            kb = B if batch_k else 1
            w32 = torch.softmax(torch.randn((kb, C, K * K), generator=g, device="cuda"), dim=-1).view(kb, C, K, K).requires_grad_(True)
            b32 = torch.zeros((1, C, 1, 1), device="cuda", requires_grad=True)
            up32 = torch.randn((B, C, H * sf, W * sf), generator=g, device="cuda")

            if pad > 0:
                y32 = ops._training_padded_s1(x32, w32, b32, pad, pmode, 1e-5)
            elif sf > 1:
                y32 = ops._nearest_forward(x32, w32, b32, sf, 1e-5, "v7")
            else:
                y32 = ops.forward(x32, x32, w32, b32, sf, 1e-5, "v7")
            y32.backward(up32)

            with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
                for dt_name, dt, tol in trn_dtypes:
                    with self.subTest(phase="train", case=label, dtype=dt_name):
                        xl = x32.detach().to(dt).requires_grad_(True)
                        wl = w32.detach().clone().requires_grad_(True)
                        bl = b32.detach().clone().requires_grad_(True)
                        if pad > 0:
                            yl = ops._training_padded_s1(xl, wl, bl, pad, pmode, 1e-5)
                        elif sf > 1:
                            yl = ops._nearest_forward(xl, wl, bl, sf, 1e-5, "v7")
                        else:
                            yl = ops.forward(xl, xl, wl, bl, sf, 1e-5, "v7")
                        yl.backward(up32.to(dt))
                        self.assertEqual(yl.dtype, dt)
                        self.assertEqual(xl.grad.dtype, dt)
                        self.assertEqual(wl.grad.dtype, torch.float32)
                        self.assertEqual(bl.grad.dtype, torch.float32)
                        for t in (yl, xl.grad, wl.grad, bl.grad):
                            self.assertTrue(torch.isfinite(t).all().item())
                        self.assertLess(_rel_l2(yl, y32), tol)
                        self.assertLess(_rel_l2(xl.grad, x32.grad), tol)
                        self.assertLess(_rel_l2(wl.grad, w32.grad), tol * 2.5)

    def test_mixed_spatial_fallback_second_derivatives(self):
        from models.converse_core import converse2d_reference

        if _device_cc() < 75:
            self.skipTest("mixed FP16 I/O requires SM75 or later")

        ops = torch.ops.converse2d
        dtypes = [("fp16", torch.float16, 6e-3)]
        if _has_bf16():
            dtypes.append(("bf16", torch.bfloat16, 4e-2))
        cases = (
            ("shared", 1, 130, 130, 0),
            ("explicit_prior", 2, 16, 18, 0),
            ("nearest", 2, 16, 18, 0),
            ("padded", 1, 130, 130, 2),
        )
        eps = 1e-2

        def second_derivatives(out, targets):
            inputs = tuple(targets.values())
            g1 = torch.autograd.grad(out.float().square().mean(), inputs, create_graph=True)
            for name, grad in zip(targets, g1):
                self.assertTrue(grad.requires_grad, name)
            g2 = torch.autograd.grad(sum(g.float().square().sum() for g in g1),
                                     inputs, allow_unused=True)
            for name, grad in zip(targets, g2):
                self.assertIsNotNone(grad, name)
                self.assertTrue(torch.isfinite(grad).all().item(), name)
            return g2

        def native_derivatives(mode, scale, pad, dtype, targets, path):
            x, weight, bias = (targets[name] for name in ("x", "weight", "bias"))
            with training_path_scope(path):
                if pad:
                    out = ops._training_padded_s1(x, weight, bias, pad, "reflect", eps)
                elif mode == "nearest":
                    out = ops._nearest_forward(x, weight, bias, scale, eps, "v7")
                else:
                    out = ops.forward(x, targets.get("prior", x), weight, bias, scale, eps, "v7")
                self.assertEqual(out.dtype, dtype)
                if path != "full":
                    self.assertIn("MixedSpatialFallbackTrain", out.grad_fn.name())
                return second_derivatives(out, targets)

        for mode, scale, h, w, pad in cases:
            generator = torch.Generator(device="cuda").manual_seed(7250 + h + pad)
            x32 = torch.randn((1, 2, h, w), generator=generator, device="cuda")
            w32 = torch.randn((1, 2, 9), generator=generator, device="cuda")
            w32 = w32.softmax(-1).view(1, 2, 3, 3)
            b32 = torch.full((1, 2, 1, 1), 4.0, device="cuda")
            targets_by_name = {"x": x32}
            if mode == "explicit_prior":
                targets_by_name["prior"] = torch.randn(
                    (1, 2, h * scale, w * scale), generator=generator, device="cuda")
            targets_by_name.update(weight=w32, bias=b32)

            for dtype_name, dtype, tol in dtypes:
                with self.subTest(mode=mode, dtype=dtype_name), patch.dict(os.environ, {
                    "CONVERSE2D_AMP_MODE": "io", "CONVERSE2D_AMP_DTYPE": dtype_name,
                }):
                    targets = {
                        name: (value.to(dtype) if name in ("x", "prior") else value)
                        .detach().requires_grad_(True)
                        for name, value in targets_by_name.items()
                    }
                    x, weight, bias = (targets[name] for name in ("x", "weight", "bias"))
                    xf = x.float()
                    if pad:
                        xf = F.pad(xf, (pad,) * 4, mode="reflect")
                    if mode == "explicit_prior":
                        pf = targets["prior"].float()
                    elif mode == "nearest":
                        pf = F.interpolate(xf, scale_factor=scale, mode="nearest")
                    else:
                        pf = xf
                    ref = converse2d_reference(xf, pf, weight, bias, scale, eps)
                    if pad:
                        ref = ref[..., pad:-pad, pad:-pad]
                    ref_g2 = second_derivatives(ref.to(dtype), targets)
                    full_g2 = native_derivatives(mode, scale, pad, dtype, targets, "full")

                    for path in ("half", "half_h1"):
                        with self.subTest(path=path):
                            g2 = native_derivatives(mode, scale, pad, dtype, targets, path)
                            for name, grad, full, ref_grad in zip(targets, g2, full_g2, ref_g2):
                                self.assertLess(_rel_l2(grad, full), tol, f"{name} vs full")
                                self.assertLess(_rel_l2(grad, ref_grad), tol, f"{name} vs Python FP32")

    def test_weak_regularization_dweight_overflow_immunity(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(7301)
        x32 = torch.randn((2, 32, 96, 96), generator=g, device="cuda", requires_grad=True)
        w32 = torch.softmax(torch.randn((1, 32, 25), generator=g, device="cuda"), dim=-1).view(1, 32, 5, 5).requires_grad_(True)
        b32 = torch.full((1, 32, 1, 1), -40.0, device="cuda", requires_grad=True)
        up32 = torch.randn((2, 32, 96, 96), generator=g, device="cuda")

        y32 = ops._training_padded_s1(x32, w32, b32, 2, "circular", 1e-8)
        y32.backward(up32)
        self.assertGreater(float(w32.grad.abs().max().item()), 65504.0)

        dtypes = [torch.float16] + ([torch.bfloat16] if _has_bf16() else [])
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            for dt in dtypes:
                xl = x32.detach().to(dt).requires_grad_(True)
                wl = w32.detach().clone().requires_grad_(True)
                bl = b32.detach().clone().requires_grad_(True)
                yl = ops._training_padded_s1(xl, wl, bl, 2, "circular", 1e-8)
                yl.backward(up32.to(dt))
                self.assertTrue(torch.isfinite(wl.grad).all().item())
                self.assertLess(_rel_l2(wl.grad, w32.grad), 5e-2)

    def test_mixed_peripherals_and_tensor_core_wgrad_fp32_out(self):
        ops = torch.ops.converse2d
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            for C in (64, 128):
                g = torch.Generator(device="cuda").manual_seed(7400 + C)
                x32 = torch.randn((4 * 32 * 32, C), generator=g, device="cuda")
                w = torch.randn(C, generator=g, device="cuda")
                b = torch.randn(C, generator=g, device="cuda")
                dy32 = torch.randn((4 * 32 * 32, C), generator=g, device="cuda")
                rg32 = torch.randn_like(x32)

                y_ref, m_ref, d_ref = ops._channel_layernorm_pure_nhwc_forward_stats(x32, w, b, 1e-5)
                dx_ref, dw_ref, _ = ops._channel_layernorm_pure_nhwc_backward(
                    dy32, x32, m_ref, d_ref, w, rg32, True, True, True)

                combos = [
                    (torch.float32, torch.float16, 3e-3),
                    (torch.float16, torch.float16, 4e-3),
                ]
                if _has_bf16():
                    combos.extend([
                        (torch.float32, torch.bfloat16, 2e-2),
                        (torch.bfloat16, torch.bfloat16, 3e-2),
                    ])
                for in_dt, out_dt, tol in combos:
                    xin = x32.to(in_dt)
                    yl, ml, dl = ops._channel_layernorm_pure_nhwc_forward_stats(xin, w, b, 1e-5, out_dt)
                    dxl, dwl, dbl = ops._channel_layernorm_pure_nhwc_backward(
                        dy32.to(out_dt), xin, ml, dl, w, rg32.to(in_dt), True, True, True)
                    self.assertEqual(yl.dtype, out_dt)
                    self.assertEqual(dxl.dtype, in_dt)
                    self.assertEqual(dwl.dtype, torch.float32)
                    self.assertEqual(dbl.dtype, torch.float32)
                    self.assertLess(_rel_l2(yl, y_ref), tol)
                    self.assertLess(_rel_l2(dxl, dx_ref), tol)
                    self.assertLess(_rel_l2(dwl, dw_ref), tol)

        # Verify Tensor Core out_dtype=FP32 avoids FP16 wgrad overflow (>65504).
        M, Cin, Cout = 147456, 64, 128
        dy_scaled = torch.full((M, Cout), 1.5, device="cuda", dtype=torch.float16)
        act_nhwc = torch.full((M, Cin), 0.5, device="cuda", dtype=torch.float16)
        wgrad_fp16 = torch.mm(dy_scaled.t(), act_nhwc)
        wgrad_fp32 = torch.mm(dy_scaled.t(), act_nhwc, out_dtype=torch.float32)
        self.assertFalse(torch.isfinite(wgrad_fp16).all().item())
        self.assertTrue(torch.isfinite(wgrad_fp32).all().item())
        self.assertAlmostEqual(float(wgrad_fp32[0, 0].item()), 110592.0, places=2)

    def test_converse_block_amp_modes_slabbing_recompute_and_higher_order(self):
        from models.util_converse import ConverseBlockAlphaVariant, resolve_amp_dtype

        has_bf = _has_bf16()
        auto_full_dt = resolve_amp_dtype(torch.device("cuda"), is_training=True, mode="full", dtype="auto")
        for B in (1, 8):
            torch.manual_seed(7500 + B)
            blk_base = ConverseBlockAlphaVariant(64, 64, kernel_size=5, scale=1, padding=2, padding_mode="circular").cuda()
            with torch.no_grad():
                blk_base.alpha1.fill_(0.2)
                blk_base.alpha2.fill_(0.2)
            g = torch.Generator(device="cuda").manual_seed(7510 + B)
            x32 = torch.randn((B, 64, 96, 96), generator=g, device="cuda", requires_grad=True)
            up32 = torch.randn_like(x32)

            b_ref = copy.deepcopy(blk_base)
            y_ref = b_ref(x32)
            y_ref.backward(up32)

            modes = [
                ("fp16_branch", "branch", "fp16", "none", torch.float32, 6e-3),
                ("fp16_full", "full", "fp16", "none", torch.float16, 8e-3),
                ("fp16_branch_memfull", "branch", "fp16", "full", torch.float32, 6e-3),
                ("auto_branch", "branch", "auto", "none", torch.float32, 3.5e-2 if has_bf else 6e-3),
                ("auto_full", "full", "auto", "none", auto_full_dt, 5e-2 if has_bf else 8e-3),
            ]
            if has_bf:
                modes.extend([
                    ("bf16_branch", "branch", "bf16", "none", torch.float32, 3.5e-2),
                    ("bf16_full_memfull", "full", "bf16", "full", torch.bfloat16, 5e-2),
                ])

            for label, mode, dt_str, rec, x_dt, tol in modes:
                with self.subTest(B=B, mode=label):
                    env = {
                        "CONVERSE2D_AMP_MODE": mode,
                        "CONVERSE2D_AMP_DTYPE": dt_str,
                        "CONVERSE2D_PERIPHERAL_RECOMPUTE": rec,
                    }
                    with patch.dict(os.environ, env):
                        bm = copy.deepcopy(blk_base)
                        xm = x32.detach().to(x_dt).requires_grad_(True)
                        ym = bm(xm)
                        ym.backward(up32.to(x_dt))
                        self.assertEqual(ym.dtype, x_dt)
                        self.assertEqual(xm.grad.dtype, x_dt)
                        for p in bm.parameters():
                            self.assertIsNotNone(p.grad)
                            self.assertEqual(p.grad.dtype, torch.float32)
                            self.assertTrue(torch.isfinite(p.grad).all().item())
                        self.assertLess(_rel_l2(ym, y_ref), tol)
                        self.assertLess(_rel_l2(xm.grad, x32.grad), tol)
                        self.assertLess(_rel_l2(bm.conv1[1].weight.grad, b_ref.conv1[1].weight.grad), tol * 2.0)

        # Higher-order create_graph=True fallback under mixed branch mode
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "branch", "CONVERSE2D_AMP_DTYPE": "fp16"}):
            x_ho = torch.randn((1, 64, 16, 16), device="cuda", requires_grad=True)
            y_ho = blk_base(x_ho)
            g1 = torch.autograd.grad(y_ho.square().mean(), (x_ho, blk_base.alpha1), create_graph=True)
            g2 = torch.autograd.grad(sum(v.square().mean() for v in g1), (x_ho, blk_base.alpha1))
            for t in g2:
                self.assertTrue(torch.isfinite(t).all().item())

    def test_usrnet_inference_cuda_graph_and_training_convergence(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph
        from models.util_converse import needs_grad_scaler

        torch.manual_seed(7601)
        model = ConverseUSRNet(num_iterations=2, in_channels=64, num_blocks=2, backend="cuda", variant="v7").cuda().eval()
        runner = USRNetCUDAGraph(model, warmup=2)
        g = torch.Generator(device="cuda").manual_seed(7602)
        lr = torch.rand((2, 3, 32, 32), generator=g, device="cuda")
        hr = torch.rand((2, 3, 96, 96), generator=g, device="cuda")
        ker = torch.softmax(torch.randn((2, 1, 49), generator=g, device="cuda"), dim=-1).view(2, 1, 7, 7)

        try:
            with torch.inference_mode():
                y_fp32 = runner(lr, ker, 3)
                self.assertEqual(runner.captures, 1)
                with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "branch", "CONVERSE2D_AMP_DTYPE": "auto"}):
                    y_branch_eager = model(lr, ker, 3)
                    y_branch_graph = runner(lr, ker, 3)
                self.assertEqual(runner.captures, 2)
                torch.testing.assert_close(y_branch_graph, y_branch_eager, atol=2e-4, rtol=2e-4)
                self.assertLess(_rel_l2(y_branch_graph, y_fp32), 5e-3)

                with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "full", "CONVERSE2D_AMP_DTYPE": "fp16"}):
                    y_full_eager = model(lr, ker, 3)
                    y_full_graph = runner(lr, ker, 3)
                self.assertEqual(runner.captures, 3)
                torch.testing.assert_close(y_full_graph, y_full_eager, atol=2e-4, rtol=2e-4)
                self.assertLess(_rel_l2(y_full_graph, y_fp32), 2e-2)
        finally:
            runner.clear()

        # Multi-step training convergence (Eager + CUDA Graph + GradScaler)
        init_state = copy.deepcopy(model.state_dict())
        train_modes = [
            ("fp32", "off", "auto", False),
            ("auto_branch_graph", "branch", "auto", True),
            ("fp16_full_graph", "full", "fp16", True),
        ]
        if _has_bf16():
            train_modes.append(("bf16_branch_eager", "branch", "bf16", False))

        final_losses = {}
        for label, mode, dt_str, use_graph in train_modes:
            with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": mode, "CONVERSE2D_AMP_DTYPE": dt_str}):
                m = ConverseUSRNet(num_iterations=2, in_channels=64, num_blocks=2, backend="cuda", variant="v7").cuda()
                m.load_state_dict(copy.deepcopy(init_state))
                use_scaler = needs_grad_scaler(torch.device("cuda"))
                opt = torch.optim.Adam(m.parameters(), lr=2e-4, fused=True, capturable=use_graph)
                scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, growth_interval=2000) if use_scaler else None
                steps = 10
                losses = []
                if not use_graph:
                    for _ in range(steps):
                        opt.zero_grad(set_to_none=True)
                        loss = F.l1_loss(m(lr, ker, 3), hr)
                        if scaler is not None:
                            scaler.scale(loss).backward()
                            scaler.step(opt)
                            scaler.update()
                        else:
                            loss.backward()
                            opt.step()
                        losses.append(float(loss.detach().item()))
                else:
                    s_lr, s_ker, s_hr = lr.clone(), ker.clone(), hr.clone()
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(2):
                            opt.zero_grad(set_to_none=False)
                            lw = F.l1_loss(m(s_lr, s_ker, 3), s_hr)
                            if scaler is not None:
                                scaler.scale(lw).backward()
                                scaler.step(opt)
                                scaler.update()
                            else:
                                lw.backward()
                                opt.step()
                    torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    m.load_state_dict(copy.deepcopy(init_state))
                    for st in opt.state.values():
                        for v in st.values():
                            if torch.is_tensor(v):
                                v.zero_()
                    if scaler is not None:
                        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, growth_interval=2000)
                        with torch.cuda.stream(stream):
                            _ = scaler._get_scale_async()
                        torch.cuda.current_stream().wait_stream(stream)
                    loss_buf = torch.zeros((), device="cuda")
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        opt.zero_grad(set_to_none=False)
                        lg = F.l1_loss(m(s_lr, s_ker, 3), s_hr)
                        loss_buf.copy_(lg.detach())
                        if scaler is not None:
                            scaler.scale(lg).backward()
                            scaler.step(opt)
                            scaler.update()
                        else:
                            lg.backward()
                            opt.step()
                    for _ in range(steps):
                        graph.replay()
                        torch.cuda.synchronize()
                        losses.append(float(loss_buf.item()))
                    del graph

                for p in m.parameters():
                    self.assertTrue(torch.isfinite(p).all().item(), label)
                self.assertTrue(all(math.isfinite(v) for v in losses), label)
                self.assertLess(losses[-1], losses[0], f"{label}: loss did not decrease")
                final_losses[label] = losses[-1]

        ref_loss = final_losses["fp32"]
        for label, val in final_losses.items():
            rel = abs(val - ref_loss) / max(abs(ref_loss), 1e-6)
            self.assertLess(rel, 5e-3, f"{label} diverged from FP32: {val} vs {ref_loss}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
