"""Production native CUDA polyphase training accuracy, gradient mask, higher-order, and routing gates."""
import math
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from fp32_baseline import converse2d_fp32
from models.converse_core import converse2d_reference
from numerical_policy import SEEDED_MIN_SEEDS, comparison, seeded_comparison
from support import (
    CUDATestCase,
    has_full_solve,
    has_half_training_node,
    training_path_scope,
)


def _has_grad_node(tensor, token):
    pending = [tensor.grad_fn] if tensor.grad_fn is not None else []
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if token in node.name():
            return True
        pending.extend(parent for parent, _ in node.next_functions if parent is not None)
    return False


class PolyphaseTrainingCUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_AMP_MODE": "off",
            "CONVERSE2D_POLYPHASE_TRAIN": "",
            "CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE": "",
            "CONVERSE2D_ALIAS_COLUMN_TRAIN": "",
        })
        env.start()
        self.addCleanup(env.stop)
        prev_tp = torch.ops.converse2d._set_training_path("half")
        self.addCleanup(torch.ops.converse2d._set_training_path, prev_tp)

    def _run_vjp(self, fn, y, w, b, g, dtype):
        yt = y.to(dtype).detach().clone().requires_grad_(True)
        wt = w.to(dtype).detach().clone().requires_grad_(True)
        bt = b.to(dtype).detach().clone().requires_grad_(True)
        out = fn(yt, wt, bt)
        return (out.detach(), *torch.autograd.grad(out, (yt, wt, bt), g.to(dtype)))

    def test_auto_dispatch_and_env_override(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        w7 = (torch.randn(1, 4, 7, 7, device="cuda") * 0.2).requires_grad_(True)
        w6 = (torch.randn(1, 4, 6, 6, device="cuda") * 0.2).requires_grad_(True)
        b = torch.zeros(1, 4, 1, 1, device="cuda", requires_grad=True)

        # s=4 routes to PolyphaseNearestTrain in auto mode (even at tiny B=1, C=4, 32x32)
        x32 = torch.randn(1, 4, 32, 32, device="cuda", requires_grad=True)
        o4 = ops._nearest_forward(x32, w7, b, 4, 1e-5, "v7")
        self.assertIn("PolyphaseNearestTrain", o4.grad_fn.name())

        # s=3 at realistic C=64, 128x128 beats AliasNearestTrain on sm_80/90/120 -> Polyphase
        x128 = torch.randn(1, 64, 128, 128, device="cuda", requires_grad=True)
        w7_64 = (torch.randn(1, 64, 7, 7, device="cuda") * 0.2).requires_grad_(True)
        b_64 = torch.zeros(1, 64, 1, 1, device="cuda", requires_grad=True)
        o3_128 = ops._nearest_forward(x128, w7_64, b_64, 3, 1e-5, "v7")
        self.assertIn("PolyphaseNearestTrain", o3_128.grad_fn.name())

        # Tiny s=3 (B=1, C=4, 64x64) avoids gate/sync overhead and stays on a valid half-training fallback
        x64 = torch.randn(1, 4, 64, 64, device="cuda", requires_grad=True)
        o3_small = ops._nearest_forward(x64, w7, b, 3, 1e-5, "v7")
        self.assertNotIn("PolyphaseNearestTrain", o3_small.grad_fn.name())
        self.assertTrue(has_half_training_node(o3_small))

        # s=2 even kernel in auto mode picks a valid half-training route (cost model chooses
        # Polyphase on narrow-FP64 GPUs and SpatialSelfOrNearestTrain on high-FP64 GPUs)
        o2e = ops._nearest_forward(x64, w6, b, 2, 1e-5, "v7")
        self.assertTrue(has_half_training_node(o2e))

        # Explicit CONVERSE2D_POLYPHASE_TRAIN=0 disables polyphase training
        with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "0"}):
            o4_off = ops._nearest_forward(x32, w7, b, 4, 1e-5, "v7")
            self.assertNotIn("PolyphaseNearestTrain", o4_off.grad_fn.name())

        # Explicit CONVERSE2D_POLYPHASE_TRAIN=force enables s=2 odd kernel
        with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "force"}):
            o2f = ops._nearest_forward(x32, w7, b, 2, 1e-5, "v7")
            self.assertIn("PolyphaseNearestTrain", o2f.grad_fn.name())

    def test_seeded_accuracy_cufftdx_and_general_cufft(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "force"}):
            configs = [
                # (scale, H, W, kh, kw, kb, kc, regime)
                (2, 32, 32, 3, 3, 1, 4, "normal"),
                (2, 32, 32, 5, 5, 1, 4, "normal"),
                (2, 32, 32, 6, 6, 2, 4, "normal"),
                (2, 32, 32, 7, 7, 1, 4, "normal"),
                (2, 16, 20, 3, 5, 2, 1, "normal"),  # general cuFFT + rect + broadcast
                (3, 32, 32, 5, 5, 1, 4, "normal"),
                (3, 32, 32, 7, 7, 1, 4, "normal"),
                (3, 32, 32, 7, 7, 1, 4, "weak"),
                (4, 32, 32, 5, 5, 1, 4, "normal"),
                (4, 32, 32, 7, 7, 1, 4, "normal"),
                (4, 16, 16, 7, 7, 1, 1, "normal"),  # general cuFFT + kc=1 broadcast
                (2, 48, 64, 5, 5, 1, 4, "normal"),  # factorized H=48 + rect
            ]
            for s, H, W, kh, kw, kb, kc, regime in configs:
                eps = 1e-8 if regime == "weak" else 1e-5
                with self.subTest(s=s, H=H, W=W, kh=kh, kw=kw, kb=kb, kc=kc, regime=regime):
                    rows = {l: [] for l in ("out", "dy", "dk", "db")}
                    for seed in range(SEEDED_MIN_SEEDS):
                        torch.manual_seed(71000 + s * 1000 + kh * 100 + H + seed)
                        y = torch.randn(2, 4, H, W, device="cuda")
                        w = torch.randn(kb, kc, kh, kw, device="cuda") * 0.2
                        b = torch.randn(1, 4, 1, 1, device="cuda")
                        g = torch.randn(2, 4, H * s, W * s, device="cuda")
                        if regime == "weak":
                            y *= 1e-5
                            w *= 1e-3
                            b = torch.full_like(b, -40.0)
                            g *= 1e-5
                        high = self._run_vjp(
                            lambda yt, wt, bt: converse2d_reference(
                                yt, yt.repeat_interleave(s, -2).repeat_interleave(s, -1), wt, bt, s, eps
                            ),
                            y, w, b, g, torch.float64,
                        )
                        base = self._run_vjp(
                            lambda yt, wt, bt: converse2d_fp32(
                                yt, yt.repeat_interleave(s, -2).repeat_interleave(s, -1), wt, bt, s, eps
                            ),
                            y, w, b, g, torch.float32,
                        )
                        got = self._run_vjp(
                            lambda yt, wt, bt: ops._nearest_forward(yt, wt, bt, s, eps, "v7"),
                            y, w, b, g, torch.float32,
                        )
                        for idx, lbl in enumerate(("out", "dy", "dk", "db")):
                            rows[lbl].append(comparison(got[idx], base[idx], high[idx], regime=regime))
                    for lbl in ("out", "dy", "dk", "db"):
                        verdict = seeded_comparison(rows[lbl], regime=regime)
                        self.assertTrue(verdict["passed"], f"{lbl}: {verdict}")

    def test_gradient_masks_lazy_neg_and_higher_order(self):
        ops = torch.ops.converse2d
        with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "force"}):
            torch.manual_seed(72001)
            for s, hw in ((2, 32), (3, 16), (4, 32)):
                y = torch.randn(2, 3, hw, hw, device="cuda")
                w = torch.randn(1, 3, 5, 5, device="cuda") * 0.2
                b = torch.randn(1, 3, 1, 1, device="cuda")
                g = torch.randn(2, 3, hw * s, hw * s, device="cuda")
                # Reference all-3 grads
                ref = self._run_vjp(
                    lambda yt, wt, bt: ops._nearest_forward(yt, wt, bt, s, 1e-5, "v7"),
                    y, w, b, g, torch.float32,
                )
                # Every non-empty subset of (need_y, need_w, need_b)
                for mask in ((True, False, False), (False, True, False), (False, False, True),
                             (True, True, False), (False, True, True)):
                    yt = y.detach().clone().requires_grad_(mask[0])
                    wt = w.detach().clone().requires_grad_(mask[1])
                    bt = b.detach().clone().requires_grad_(mask[2])
                    out = ops._nearest_forward(yt, wt, bt, s, 1e-5, "v7")
                    req = [t for t, m in zip((yt, wt, bt), mask) if m]
                    grads = torch.autograd.grad(out, req, g)
                    j = 0
                    for idx, m in enumerate(mask):
                        if m:
                            torch.testing.assert_close(grads[j], ref[idx + 1], atol=1e-6, rtol=1e-6)
                            j += 1

            # Lazy negative input & non-contiguous strided upstream gradient
            y_src = torch.randn(1, 2, 16, 32, device="cuda")
            y_nc = torch._neg_view(y_src[..., ::2]).detach().requires_grad_(True)
            w = (torch.randn(1, 2, 5, 5, device="cuda") * 0.2).requires_grad_(True)
            b = torch.randn(1, 2, 1, 1, device="cuda", requires_grad=True)
            out = ops._nearest_forward(y_nc, w, b, 3, 1e-5, "v7")
            g_big = torch.randn(1, 2, 48, 96, device="cuda")
            grads = torch.autograd.grad(out, (y_nc, w, b), g_big[..., ::2])
            self.assertTrue(all(torch.isfinite(t).all() for t in grads))

            # Higher-order (create_graph=True) exact 2nd-derivative parity across
            # contiguous, non-contiguous, strided, lazy-neg, leaf & non-leaf inputs,
            # partial masks, and both Form 1 and Form 2b routes.
            for env_mode in ("force", "form2b"):
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": env_mode}):
                    for layout in ("contig", "nc_w", "nc_b", "neg_w", "neg_b", "nc_x", "neg_x",
                                   "nonleaf_nc_w", "nonleaf_neg_w", "nonleaf_neg_b"):
                        with self.subTest(higher_order=(env_mode, layout)):
                            torch.manual_seed(72101)
                            x_base = torch.randn(1, 2, 8, 8, device="cuda")
                            w_base = torch.randn(1, 2, 5, 5, device="cuda") * 0.2
                            b_base = torch.randn(1, 2, 1, 1, device="cuda")

                            def _run_2nd(use_cuda_op):
                                if layout == "nonleaf_nc_w":
                                    xl = x_base.clone().requires_grad_(True)
                                    wl = w_base.clone().requires_grad_(True)
                                    bl = b_base.clone().requires_grad_(True)
                                    xv, wv, bv = xl, wl.transpose(-1, -2), bl
                                elif layout == "nonleaf_neg_w":
                                    xl = x_base.clone().requires_grad_(True)
                                    wl = w_base.clone().requires_grad_(True)
                                    bl = b_base.clone().requires_grad_(True)
                                    xv, wv, bv = xl, torch._neg_view(wl), bl
                                elif layout == "nonleaf_neg_b":
                                    xl = x_base.clone().requires_grad_(True)
                                    wl = w_base.clone().requires_grad_(True)
                                    bl = b_base.clone().requires_grad_(True)
                                    xv, wv, bv = xl, wl, torch._neg_view(bl)
                                else:
                                    xv, wv, bv = x_base.clone(), w_base.clone(), b_base.clone()
                                    if layout == "nc_w":
                                        wv = wv.transpose(-1, -2)
                                    elif layout == "nc_b":
                                        bv = torch.stack((bv, bv), -1)[..., 0]
                                    elif layout == "neg_w":
                                        wv = torch._neg_view(wv)
                                    elif layout == "neg_b":
                                        bv = torch._neg_view(bv)
                                    elif layout == "nc_x":
                                        xv = xv.transpose(-1, -2)
                                    elif layout == "neg_x":
                                        xv = torch._neg_view(xv)
                                    xl = xv.detach().requires_grad_(True)
                                    wl = wv.detach().requires_grad_(True)
                                    bl = bv.detach().requires_grad_(True)
                                    xv, wv, bv = xl, wl, bl
                                if use_cuda_op:
                                    out2 = ops._nearest_forward(xv, wv, bv, 4, 1e-5, "v7")
                                else:
                                    out2 = converse2d_fp32(
                                        xv, xv.repeat_interleave(4, -2).repeat_interleave(4, -1),
                                        wv, bv, 4, 1e-5,
                                    )
                                gy, gw, gb = torch.autograd.grad(
                                    out2.square().mean(), (xl, wl, bl), create_graph=True
                                )
                                h_loss = gy.square().sum() + gw.square().sum() + gb.square().sum()
                                return torch.autograd.grad(h_loss, (xl, wl, bl))

                            ref_h = _run_2nd(False)
                            got_h = _run_2nd(True)
                            for got_t, ref_t in zip(got_h, ref_h):
                                self.assertTrue(torch.isfinite(got_t).all())
                                torch.testing.assert_close(got_t, ref_t, atol=2e-4, rtol=2e-4)

            # Partial gradient masks with combined non-contiguous + lazy-neg under create_graph=True
            for mask in ((True, False, False), (False, True, False), (False, False, True),
                         (True, True, False), (False, True, True)):
                with self.subTest(higher_order_mask=mask):
                    y2 = torch._neg_view(torch.randn(1, 2, 8, 8, device="cuda").transpose(-1, -2)).detach().requires_grad_(mask[0])
                    w2 = torch._neg_view(torch.randn(1, 2, 5, 5, device="cuda").transpose(-1, -2) * 0.2).detach().requires_grad_(mask[1])
                    b2 = torch._neg_view(torch.stack((torch.randn(1, 2, 1, 1, device="cuda"),) * 2, -1)[..., 0]).detach().requires_grad_(mask[2])
                    out2 = ops._nearest_forward(y2, w2, b2, 4, 1e-5, "v7")
                    req = [t for t, m in zip((y2, w2, b2), mask) if m]
                    gs = torch.autograd.grad(out2.square().mean(), req, create_graph=True)
                    hs = torch.autograd.grad(sum(t.square().sum() for t in gs), req)
                    self.assertTrue(all(torch.isfinite(t).all() for t in hs))

    def test_spectral_zero_and_near_zero_form2b_error_gate(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        device = torch.device("cuda")

        def _profile_cuda(fn):
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                out = fn()
                torch.cuda.synchronize()
            return out, {
                e.name for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            }

        # 1. Verify well-conditioned kernel stays on Form 1 while spectral-zero gates to Form 2b
        #    (force mode keeps the tiny C=4, 64x64 gate check inside PolyphaseNearestTrain across all GPUs).
        torch.manual_seed(74001)
        y64 = torch.randn(1, 4, 64, 64, device=device, requires_grad=True)
        w_good = (torch.randn(1, 4, 7, 7, device=device) * 0.2).requires_grad_(True)
        b_good = torch.zeros(1, 4, 1, 1, device=device, requires_grad=True)
        g_s3 = torch.randn(1, 4, 192, 192, device=device)
        with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "force"}):
            _, names_good = _profile_cuda(
                lambda: torch.autograd.grad(ops._nearest_forward(y64, w_good, b_good, 3, 1e-5, "v7"),
                                            (y64, w_good, b_good), g_s3)
            )
            self.assertTrue(any("train_col_fwd_kernel" in n for n in names_good), sorted(names_good))
            self.assertFalse(any("form2b" in n for n in names_good), sorted(names_good))

            w_box6 = torch.full((1, 4, 6, 6), 1.0 / 36.0, device=device, requires_grad=True)
            b_m40 = torch.full((1, 4, 1, 1), -40.0, device=device, requires_grad=True)
            _, names_bad = _profile_cuda(
                lambda: torch.autograd.grad(ops._nearest_forward(y64, w_box6, b_m40, 3, 1e-8, "v7"),
                                            (y64, w_box6, b_m40), g_s3)
            )
            self.assertTrue(any("poly_train_form2b_fwd_spectral_kernel" in n for n in names_bad), sorted(names_bad))
            self.assertTrue(any("poly_train_form2b_bwd_spectral_kernel" in n for n in names_bad), sorted(names_bad))
            self.assertFalse(any("train_col_fwd_kernel" in n for n in names_bad), sorted(names_bad))

        # 2. All 4 weak-reg spectral-zero stress regimes x 8 seeds = 32 cases (out, dy, dk, db).
        w_2tap = torch.zeros(1, 4, 5, 5, device=device)
        w_2tap[:, :, 0, 0] = 0.5
        w_2tap[:, :, 4, 4] = 0.5
        stress_cases = [
            ("s2_k6_96_box", 2, 96, 96, torch.full((1, 4, 6, 6), 1.0 / 36.0, device=device)),
            ("s2_k4_64_box", 2, 64, 64, torch.full((1, 4, 4, 4), 1.0 / 16.0, device=device)),
            ("s3_k6_64_box", 3, 64, 64, torch.full((1, 4, 6, 6), 1.0 / 36.0, device=device)),
            ("s4_k5_64_2tap", 4, 64, 64, w_2tap),
        ]
        with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "force"}):
            for cname, s, H, W, w in stress_cases:
                with self.subTest(stress=cname):
                    rows = {lbl: [] for lbl in ("out", "dy", "dk", "db")}
                    for seed in range(SEEDED_MIN_SEEDS):
                        torch.manual_seed(74100 + s * 100 + seed)
                        y = torch.randn(1, 4, H, W, device=device)
                        b = torch.full((1, 4, 1, 1), -40.0, device=device)
                        g = torch.randn(1, 4, H * s, W * s, device=device)
                        hi = self._run_vjp(
                            lambda yt, wt, bt: converse2d_reference(
                                yt, yt.repeat_interleave(s, -2).repeat_interleave(s, -1), wt, bt, s, 1e-8
                            ),
                            y, w, b, g, torch.float64,
                        )
                        bs = self._run_vjp(
                            lambda yt, wt, bt: converse2d_fp32(
                                yt, yt.repeat_interleave(s, -2).repeat_interleave(s, -1), wt, bt, s, 1e-8
                            ),
                            y, w, b, g, torch.float32,
                        )
                        gt = self._run_vjp(
                            lambda yt, wt, bt: ops._nearest_forward(yt, wt, bt, s, 1e-8, "v7"),
                            y, w, b, g, torch.float32,
                        )
                        for idx, lbl in enumerate(("out", "dy", "dk", "db")):
                            rows[lbl].append(comparison(gt[idx], bs[idx], hi[idx], regime="weak"))
                    for lbl in ("out", "dy", "dk", "db"):
                        verdict = seeded_comparison(rows[lbl], regime="weak")
                        self.assertTrue(verdict["passed"], f"{cname} {lbl}: {verdict}")
                    for lbl in ("out", "dy"):
                        med_rel = sorted(r["candidate"]["rel_l2"] for r in rows[lbl])[SEEDED_MIN_SEEDS // 2]
                        self.assertLess(med_rel, 1e-6, f"{cname} {lbl} med_rel={med_rel}")

            # 3. Irrational-angle zero, 2D diagonal zero, near-zero, normal-reg spectral zero,
            #    non-dx general cuFFT (36x36) spectral zero, mixed-bias kc=1, w=0, and w=1e20.
            c3 = float(-2.0 * math.cos(2.0 * math.pi * 3.0 / 64.0))
            k1 = torch.tensor([1.0, 1.0, c3, c3, 1.0, 1.0], device=device) / 6.0
            k_irr = (k1[:, None] * k1[None, :]).view(1, 1, 6, 6)
            k_diag = torch.zeros(1, 1, 6, 6, device=device)
            k_diag[:, :, 0:2, 0:2] = 0.25
            k_diag[:, :, 4:6, 4:6] = -0.25
            k_near = torch.full((1, 2, 6, 6), 1.0 / 36.0, device=device)
            k_near[:, :, 3, 3] += 1e-4
            b_m40_2 = torch.full((1, 2, 1, 1), -40.0, device=device)
            b_zero_2 = torch.zeros(1, 2, 1, 1, device=device)
            b_mix_2 = torch.tensor([5.0, -40.0], device=device).view(1, 2, 1, 1)
            extra_cases = [
                ("irrational_k6_64", 2, 64, 64, k_irr, b_m40_2, 1e-8, "weak"),
                ("diag_k6_96", 2, 96, 96, k_diag, b_m40_2, 1e-8, "weak"),
                ("near_zero_96", 2, 96, 96, k_near, b_m40_2, 1e-8, "weak"),
                ("box6_normal_reg", 2, 96, 96, torch.full((1, 2, 6, 6), 1.0 / 36.0, device=device), b_zero_2, 1e-5, "normal"),
                ("box6_nondx_36", 2, 36, 36, torch.full((1, 2, 6, 6), 1.0 / 36.0, device=device), b_m40_2, 1e-8, "weak"),
                ("mixed_bias_kc1", 2, 96, 96, torch.full((1, 1, 6, 6), 1.0 / 36.0, device=device), b_mix_2, 1e-8, "weak"),
                ("zero_weight_s3", 3, 32, 32, torch.zeros(1, 2, 5, 5, device=device), b_zero_2, 1e-5, "normal"),
            ]
            for tag, s, H, W, w, b, eps, regime in extra_cases:
                with self.subTest(extra=tag):
                    torch.manual_seed(74500 + H + s)
                    y = torch.randn(1, 2, H, W, device=device)
                    g = torch.randn(1, 2, H * s, W * s, device=device)
                    hi = self._run_vjp(
                        lambda yt, wt, bt: converse2d_reference(
                            yt, yt.repeat_interleave(s, -2).repeat_interleave(s, -1), wt, bt, s, eps
                        ),
                        y, w, b, g, torch.float64,
                    )
                    bs = self._run_vjp(
                        lambda yt, wt, bt: converse2d_fp32(
                            yt, yt.repeat_interleave(s, -2).repeat_interleave(s, -1), wt, bt, s, eps
                        ),
                        y, w, b, g, torch.float32,
                    )
                    gt = self._run_vjp(
                        lambda yt, wt, bt: ops._nearest_forward(yt, wt, bt, s, eps, "v7"),
                        y, w, b, g, torch.float32,
                    )
                    for idx, lbl in enumerate(("out", "dy", "dk", "db")):
                        row = comparison(gt[idx], bs[idx], hi[idx], regime=regime)
                        self.assertTrue(row["passed"], f"{tag} {lbl}: {row}")

            # Extreme finite weight (w=1e20) must route safely to double Form 2b without NaN/Inf.
            y_s = torch.randn(1, 1, 8, 8, device=device, requires_grad=True)
            w_h = torch.full((1, 1, 3, 3), 1e20, device=device, requires_grad=True)
            b_s = torch.zeros(1, 1, 1, 1, device=device, requires_grad=True)
            o_h = ops._nearest_forward(y_s, w_h, b_s, 3, 1e-5, "v7")
            gh = torch.autograd.grad(o_h.sum(), (y_s, w_h, b_s))
            self.assertTrue(torch.isfinite(o_h).all() and all(torch.isfinite(t).all() for t in gh))

    def test_form2b_direct_shapes_masks_and_cuda_graph_capture(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        device = torch.device("cuda")

        # 1. Direct Form 2b seeded accuracy on cuFFTDx + general cuFFT + H>256 + odd/rect/broadcast.
        with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "form2b"}):
            configs = [
                (2, 2, 4, 48, 64, 7, 7, 1, 4),   # cuFFTDx s=2 kh=7 (has_p2)
                (3, 2, 4, 32, 48, 6, 7, 1, 1),   # cuFFTDx s=3 rect + kc=1
                (4, 2, 4, 32, 32, 7, 7, 1, 4),   # cuFFTDx s=4
                (2, 2, 4, 17, 23, 5, 6, 2, 1),   # general cuFFT odd + kb=B, kc=1
                (3, 1, 2, 260, 16, 5, 5, 1, 2),  # general cuFFT H > MAX_TH_SMEM (256)
                (4, 2, 3, 13, 17, 5, 5, 2, 3),   # general cuFFT odd s=4
            ]
            for cid, (s, B, C, H, W, kh, kw, kb, kc) in enumerate(configs):
                with self.subTest(f2b_cfg=(s, H, W, kh, kw, kb, kc)):
                    rows = {lbl: [] for lbl in ("out", "dy", "dk", "db")}
                    for seed in range(SEEDED_MIN_SEEDS):
                        torch.manual_seed(75000 + cid * 100 + seed)
                        y = torch.randn(B, C, H, W, device=device)
                        w = torch.randn(kb, kc, kh, kw, device=device) * 0.2
                        b = torch.randn(1, C, 1, 1, device=device)
                        g = torch.randn(B, C, H * s, W * s, device=device)
                        hi = self._run_vjp(
                            lambda yt, wt, bt: converse2d_reference(
                                yt, yt.repeat_interleave(s, -2).repeat_interleave(s, -1), wt, bt, s, 1e-5
                            ),
                            y, w, b, g, torch.float64,
                        )
                        bs = self._run_vjp(
                            lambda yt, wt, bt: converse2d_fp32(
                                yt, yt.repeat_interleave(s, -2).repeat_interleave(s, -1), wt, bt, s, 1e-5
                            ),
                            y, w, b, g, torch.float32,
                        )
                        gt = self._run_vjp(
                            lambda yt, wt, bt: ops._nearest_forward(yt, wt, bt, s, 1e-5, "v7"),
                            y, w, b, g, torch.float32,
                        )
                        for idx, lbl in enumerate(("out", "dy", "dk", "db")):
                            rows[lbl].append(comparison(gt[idx], bs[idx], hi[idx], regime="normal"))
                    for lbl in ("out", "dy", "dk", "db"):
                        verdict = seeded_comparison(rows[lbl], regime="normal")
                        self.assertTrue(verdict["passed"], f"{lbl}: {verdict}")

            # 2. All 7 gradient masks in Form 2b (both cuFFTDx and general cuFFT)
            for s, H, W in ((2, 32, 32), (3, 17, 21), (4, 32, 32)):
                torch.manual_seed(75900 + s)
                y = torch.randn(2, 3, H, W, device=device)
                w = torch.randn(1, 3, 7, 5, device=device) * 0.2
                b = torch.randn(1, 3, 1, 1, device=device)
                g = torch.randn(2, 3, H * s, W * s, device=device)
                ref = self._run_vjp(
                    lambda yt, wt, bt: ops._nearest_forward(yt, wt, bt, s, 1e-5, "v7"),
                    y, w, b, g, torch.float32,
                )
                for mask in ((True, False, False), (False, True, False), (False, False, True),
                             (True, True, False), (True, False, True), (False, True, True)):
                    yt = y.detach().clone().requires_grad_(mask[0])
                    wt = w.detach().clone().requires_grad_(mask[1])
                    bt = b.detach().clone().requires_grad_(mask[2])
                    out = ops._nearest_forward(yt, wt, bt, s, 1e-5, "v7")
                    req = [t for t, m in zip((yt, wt, bt), mask) if m]
                    grads = torch.autograd.grad(out, req, g)
                    j = 0
                    for idx, m in enumerate(mask):
                        if m:
                            torch.testing.assert_close(grads[j], ref[idx + 1], atol=1e-6, rtol=1e-6)
                            j += 1

        # 3. CUDA Graph capture of forward must NOT sync D2H:
        #    (a) in `force` mode, PolyphaseNearestTrain skips the D2H gate and matches Form 2b bit-for-bit;
        #    (b) in `auto` mode, the cost model chooses Form 2b vs fallback safely with zero D2H sync.
        xg = torch.randn(1, 4, 32, 32, device=device, requires_grad=True)
        wg = (torch.randn(1, 4, 5, 5, device=device) * 0.2).requires_grad_(True)
        bg = torch.randn(1, 4, 1, 1, device=device, requires_grad=True)
        with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "form2b"}):
            out_e_pre = ops._nearest_forward(xg, wg, bg, 4, 1e-5, "v7")
            del out_e_pre
        for cap_env, bit_exact in (("force", True), ("auto", False)):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": cap_env}):
                with torch.cuda.stream(stream):
                    _ = ops._nearest_forward(xg, wg, bg, 4, 1e-5, "v7")
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out_g = ops._nearest_forward(xg, wg, bg, 4, 1e-5, "v7")
            with torch.no_grad():
                xg.add_(0.25)
            graph.replay()
            torch.cuda.synchronize()
            with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "form2b"}):
                out_e = ops._nearest_forward(xg, wg, bg, 4, 1e-5, "v7")
            if bit_exact:
                self.assertIn("PolyphaseNearestTrain", out_g.grad_fn.name())
                self.assertTrue(torch.equal(out_g.detach(), out_e.detach()))
            else:
                torch.testing.assert_close(out_g.detach(), out_e.detach(), atol=2e-5, rtol=2e-5)
            graph.reset()

    def test_module_training_dispatch_converse2d_and_usrnet(self):
        from models.converse_usrnet import ConvReverseDataNet
        from models.util_converse import Converse2D

        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        device = torch.device("cuda")

        # Default strict FP32 auto dispatch across Converse2D and ConvReverseDataNet (C=64, pad=0):
        # s=3@128 and s=4@64 must route to PolyphaseNearestTrain on all architectures;
        # s=2@64 (k=2, k=6) must hit a valid half-training node (and Polyphase under force).
        for s, k, hw, expect_poly_auto in (
            (3, 7, 128, True),
            (4, 7, 64, True),
            (2, 2, 64, False),
            (2, 6, 64, False),
        ):
            with self.subTest(module_dispatch=(s, k, hw)):
                x = torch.randn(1, 64, hw, hw, device=device, requires_grad=True)
                layer = Converse2D(64, 64, k, scale=s, padding=0, backend="cuda").cuda().train()
                out_c2d = layer(x)
                if expect_poly_auto:
                    self.assertTrue(_has_grad_node(out_c2d, "PolyphaseNearestTrain"), out_c2d.grad_fn)
                self.assertTrue(has_half_training_node(out_c2d))
                self.assertFalse(has_full_solve(out_c2d))

                dnet = ConvReverseDataNet(backend="cuda").cuda().train()
                kw = (torch.randn(1, 64, k, k, device=device) * 0.1).requires_grad_(True)
                out_d = dnet(x, kw, s)
                if expect_poly_auto:
                    self.assertTrue(_has_grad_node(out_d, "PolyphaseNearestTrain"), out_d.grad_fn)
                self.assertTrue(has_half_training_node(out_d))
                self.assertFalse(has_full_solve(out_d))

                if not expect_poly_auto:
                    with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "force"}):
                        self.assertTrue(_has_grad_node(layer(x), "PolyphaseNearestTrain"))
                        self.assertTrue(_has_grad_node(dnet(x, kw, s), "PolyphaseNearestTrain"))

                # Explicit CONVERSE2D_POLYPHASE_TRAIN=0 bypasses PolyphaseNearestTrain cleanly
                with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "0"}):
                    out_c2d_off = layer(x)
                    out_d_off = dnet(x, kw, s)
                    self.assertFalse(_has_grad_node(out_c2d_off, "PolyphaseNearestTrain"))
                    self.assertFalse(_has_grad_node(out_d_off, "PolyphaseNearestTrain"))
                    self.assertTrue(has_half_training_node(out_c2d_off))
                    self.assertTrue(has_half_training_node(out_d_off))

                # Full training path must still bypass nearest/polyphase and use FullSolve
                with training_path_scope("full"):
                    out_c2d_full = layer(x)
                    out_d_full = dnet(x, kw, s)
                    self.assertTrue(has_full_solve(out_c2d_full))
                    self.assertTrue(has_full_solve(out_d_full))
                    self.assertFalse(_has_grad_node(out_c2d_full, "PolyphaseNearestTrain"))
                    self.assertFalse(_has_grad_node(out_d_full, "PolyphaseNearestTrain"))

    def test_usrnet_short_adam_trajectory_parity(self):
        from models.converse_usrnet import ConverseUSRNet

        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")

        # Verify actual PolyphaseNearestTrain execution inside ConverseUSRNet in auto mode
        # (well-conditioned alpha=9.0 so untrained kernelnet passes err_est <= 1e-6 Form 1 gate
        # at sf=3 128x128 and sf=4 32x32), force mode (sf=2 32x32 at alpha=0.0, covering Form 2b),
        # and auto two-stage safe fallback (sf=3 128x128 at alpha=0.0 where est_f1 ~ 1.18e-6).
        for sf, hw, poly_env, alpha_init, expect_poly in (
            (3, 128, "auto",  9.0, True),
            (4,  32, "auto",  9.0, True),
            (2,  32, "force", 0.0, True),
            (3, 128, "auto",  0.0, False),
        ):
            with self.subTest(usrnet_adam=(sf, hw, poly_env, alpha_init)):
                torch.manual_seed(73001 + sf * 100 + hw)
                x = torch.rand(1, 3, hw, hw, device="cuda")
                tgt = torch.rand(1, 3, hw * sf, hw * sf, device="cuda")
                k = torch.randn(1, 1, 49, device="cuda").softmax(-1).view(1, 1, 7, 7)

                m_ref = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="cuda").cuda().train()
                m_ref.d.alpha.data.fill_(alpha_init)
                m_poly = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="cuda").cuda().train()
                m_poly.load_state_dict(m_ref.state_dict())
                opt_ref = torch.optim.Adam(m_ref.parameters(), lr=1e-4)
                opt_poly = torch.optim.Adam(m_poly.parameters(), lr=1e-4)

                for step in range(3):
                    with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "0"}):
                        opt_ref.zero_grad()
                        out_ref = m_ref(x, k, sf)
                        if step == 0:
                            self.assertFalse(
                                _has_grad_node(out_ref, "PolyphaseNearestTrain"),
                                f"sf={sf}: ref unexpectedly hit PolyphaseNearestTrain",
                            )
                        l_ref = F.mse_loss(out_ref, tgt)
                        l_ref.backward()
                        opt_ref.step()
                    with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": poly_env}):
                        opt_poly.zero_grad()
                        out_poly = m_poly(x, k, sf)
                        if step == 0:
                            if expect_poly:
                                self.assertTrue(
                                    _has_grad_node(out_poly, "PolyphaseNearestTrain"),
                                    f"sf={sf} env={poly_env}: poly did NOT hit PolyphaseNearestTrain",
                                )
                            self.assertTrue(has_half_training_node(out_poly))
                        l_poly = F.mse_loss(out_poly, tgt)
                        l_poly.backward()
                        opt_poly.step()

                self.assertLess(abs(l_poly.item() - l_ref.item()) / max(abs(l_ref.item()), 1e-12), 1e-5)
                for (name, pr), (_, pp) in zip(m_ref.named_parameters(), m_poly.named_parameters()):
                    rel = float((pp.detach() - pr.detach()).norm() / pr.detach().norm().clamp_min(1e-12))
                    self.assertLess(rel, 1e-4, f"sf={sf} param={name} rel={rel}")

    def test_recompute_modes_parity_masks_and_saved_vram(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        device = torch.device("cuda")

        # 1. Exact parity across SaveAll (0), RecomputeYZ (1), and RecomputeAll (all)
        #    for Form 1 / Form 2b and cuFFTDx / general cuFFT (including non-contiguous & lazy-neg x).
        cases = [
            ("f1_dx_s3", "form1", 2, 4, 48, 64, 3, 7, 5, False),
            ("f1_dx_s3_nc", "form1", 2, 4, 64, 64, 3, 5, 5, True),
            ("f1_cufft_s2", "form1", 2, 4, 17, 23, 2, 6, 5, False),
            ("f2b_dx_s4", "form2b", 2, 4, 32, 32, 4, 7, 7, False),
            ("f2b_cufft_s3", "form2b", 2, 3, 13, 19, 3, 5, 6, False),
        ]
        for tag, pmode, B, C, H, W, s, kh, kw, noncontig in cases:
            with self.subTest(recompute_case=tag):
                torch.manual_seed(76000 + H + s)
                x0 = torch.randn(B, C, H, W, device=device)
                w0 = torch.randn(1, C, kh, kw, device=device) * 0.2
                b0 = torch.randn(1, C, 1, 1, device=device)
                g0 = torch.randn(B, C, H * s, W * s, device=device)

                def _run(rmode, mask=(True, True, True)):
                    with patch.dict(os.environ, {
                        "CONVERSE2D_POLYPHASE_TRAIN": pmode,
                        "CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE": rmode,
                    }):
                        xv = torch._neg_view(x0.transpose(-1, -2)) if noncontig else x0.clone()
                        xt = xv.detach().requires_grad_(mask[0])
                        wt = w0.clone().requires_grad_(mask[1])
                        bt = b0.clone().requires_grad_(mask[2])
                        out = ops._nearest_forward(xt, wt, bt, s, 1e-5, "v7")
                        req = [t for t, m in zip((xt, wt, bt), mask) if m]
                        gs = torch.autograd.grad(out, req, g0)
                        return out.detach(), gs

                ref_out, ref_gs = _run("0")
                for rmode in ("1", "all"):
                    got_out, got_gs = _run(rmode)
                    torch.testing.assert_close(got_out, ref_out, atol=0.0, rtol=0.0)
                    for idx, (gt, rt) in enumerate(zip(got_gs, ref_gs)):
                        # out/dy/db are deterministic (db/dk use double atomicAdd so allow 1e-6)
                        tol = 0.0 if idx == 0 else 1e-6
                        torch.testing.assert_close(gt, rt, atol=tol, rtol=tol)

        # 2. All partial gradient masks under RecomputeAll (Form 1 & Form 2b)
        torch.manual_seed(76201)
        x0 = torch.randn(2, 3, 32, 32, device=device)
        w0 = torch.randn(1, 3, 5, 5, device=device) * 0.2
        b0 = torch.randn(1, 3, 1, 1, device=device)
        g0 = torch.randn(2, 3, 96, 96, device=device)
        for pmode in ("form1", "form2b"):
            with patch.dict(os.environ, {
                "CONVERSE2D_POLYPHASE_TRAIN": pmode,
                "CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE": "0",
            }):
                ref = self._run_vjp(lambda yt, wt, bt: ops._nearest_forward(yt, wt, bt, 3, 1e-5, "v7"),
                                    x0, w0, b0, g0, torch.float32)
            with patch.dict(os.environ, {
                "CONVERSE2D_POLYPHASE_TRAIN": pmode,
                "CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE": "all",
            }):
                for mask in ((True, False, False), (False, True, False), (False, False, True),
                             (True, True, False), (True, False, True), (False, True, True)):
                    xt = x0.clone().requires_grad_(mask[0])
                    wt = w0.clone().requires_grad_(mask[1])
                    bt = b0.clone().requires_grad_(mask[2])
                    out = ops._nearest_forward(xt, wt, bt, 3, 1e-5, "v7")
                    req = [t for t, m in zip((xt, wt, bt), mask) if m]
                    gs = torch.autograd.grad(out, req, g0)
                    j = 0
                    for idx, m in enumerate(mask):
                        if m:
                            torch.testing.assert_close(gs[j], ref[idx + 1], atol=1e-6, rtol=1e-6)
                            j += 1

        # 3. Saved-activation memory drops strictly: all (0 B) < 1 (num+dhat only) < 0 (full)
        xm = torch.randn(2, 32, 128, 128, device=device, requires_grad=True)
        wm = (torch.randn(1, 32, 7, 7, device=device) * 0.2).requires_grad_(True)
        bm = torch.zeros(1, 32, 1, 1, device=device, requires_grad=True)
        saved_bytes = {}
        for rmode in ("0", "1", "all"):
            with patch.dict(os.environ, {
                "CONVERSE2D_POLYPHASE_TRAIN": "form1",
                "CONVERSE2D_POLYPHASE_TRAIN_RECOMPUTE": rmode,
            }):
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                out = ops._nearest_forward(xm, wm, bm, 3, 1e-5, "v7")
                torch.cuda.synchronize()
                saved_bytes[rmode] = torch.cuda.memory_allocated() - base - out.nbytes
                del out
        self.assertEqual(saved_bytes["all"], 0, saved_bytes)
        self.assertGreater(saved_bytes["1"], 0, saved_bytes)
        self.assertLess(saved_bytes["1"], saved_bytes["0"], saved_bytes)

    def test_two_stage_post_gate_dispatch_and_planner_ops(self):
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        device = torch.device("cuda")

        # 1. Read-only planner & hardware introspection ops return coherent values
        hw = ops._hardware_profile(0)
        self.assertEqual(len(hw), 20)
        self.assertGreater(hw[1], 0)  # sm_count
        self.assertGreater(hw[13], 0)  # fp64_perf_ratio
        occ = ops._nearest_stage_occ(0, 128, 128, 3, 7)
        self.assertEqual(len(occ), 17 * 5)

        # Eager vs Graph inference plans keep path unified (bit-exact replay) & disable persist under capture
        for s, kh, f1_el in ((2, 7, True), (2, 7, False), (3, 7, True), (4, 7, True)):
            pe = ops._plan_nearest_fp32(0, 1, 64, 128, 128, s, kh, kh, True, f1_el, False)
            pg = ops._plan_nearest_fp32(0, 1, 64, 128, 128, s, kh, kh, True, f1_el, True)
            self.assertEqual(pe[0], pg[0], (s, kh, f1_el, pe, pg))
            self.assertFalse(pg[2], pg)
            self.assertGreater(pe[3], 0.0)
            self.assertGreater(pg[3], 0.0)

        # 2. Two-stage post-gate dispatch on Auto s3 k7 128x128 Gaussian runs build_num_den ONCE (reused)
        yy = torch.arange(7, device=device, dtype=torch.float32) - 3.0
        kg = torch.exp(-(yy[None, None, :, None] ** 2 + yy[None, None, None, :] ** 2) / 2.0)
        kg = (kg / kg.sum()).expand(1, 64, 7, 7).contiguous().requires_grad_(True)
        y128 = torch.randn(1, 64, 128, 128, device=device, requires_grad=True)
        b64 = torch.zeros(1, 64, 1, 1, device=device, requires_grad=True)
        g384 = torch.randn(1, 64, 384, 384, device=device)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pr:
            o = ops._nearest_forward(y128, kg, b64, 3, 1e-5, "v7")
            torch.autograd.grad(o, (y128, kg, b64), g384)
            torch.cuda.synchronize()
        bnd_count = sum(1 for e in pr.events() if e.device_type == torch.autograd.DeviceType.CUDA
                        and "poly_train_build_num_den_kernel" in e.name)
        self.assertEqual(bnd_count, 1)

        # 3. Two-stage post-gate fallback: when Form 1 rejects (1e-6 < err_est <= 1e-5) and fallback < Form 2b,
        #    Auto safely bails out to the fallback (matching Form 2b within FP32 tolerance).
        pl = ops._plan_nearest_train(0, 1, 64, 128, 128, 2, 1, 64, 6, 6, True, False, True)
        bd_us, _ = ops._nearest_train_breakdown(0, 1, 64, 128, 128, 2, 1, 64, 6, 6, True, False, True)
        if pl[0] and pl[5] < bd_us[6]:  # use_polyphase and fallback_us < f2b_us
            gen = torch.Generator(device=device).manual_seed(10000)
            w_trig = (torch.randn(1, 64, 6, 6, generator=gen, device=device) * 0.2).requires_grad_(True)
            g256 = torch.randn(1, 64, 256, 256, device=device)
            o_auto = ops._nearest_forward(y128, w_trig, b64, 2, 1e-5, "v7")
            self.assertIn("SpatialSelfOrNearestTrain", o_auto.grad_fn.name())
            with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "form2b"}):
                o_f2b = ops._nearest_forward(y128, w_trig, b64, 2, 1e-5, "v7")
            torch.testing.assert_close(o_auto, o_f2b, atol=2e-5, rtol=2e-5)
            ga = torch.autograd.grad(o_auto, (y128, w_trig, b64), g256)
            self.assertTrue(all(torch.isfinite(t).all() for t in ga))

        # 4. 2D diagonal spectral zero (err_est > 1e-5) MUST stay on Form 2b (never fall back to Alias/Spatial)
        hh = torch.arange(96, device=device, dtype=torch.float32)[:, None]
        ww = torch.arange(96, device=device, dtype=torch.float32)[None, :]
        yd = torch.cos(2.0 * math.pi * (hh / 3.0 - ww / 3.0)).view(1, 1, 96, 96).contiguous()
        kd7 = torch.zeros((1, 1, 7, 7), device=device)
        kd7[:, :, 0:2, 0:2] = 0.25
        kd7[:, :, 4:6, 4:6] = -0.25
        for bval, eps in ((0.0, 1e-5), (-40.0, 1e-5), (-40.0, 1e-8)):
            with torch.no_grad():
                wp = torch.nn.Parameter(kd7.clone())
                bp = torch.nn.Parameter(torch.full((1, 1, 1, 1), bval, device=device))
                ops.clear_cache()
                got_i = ops._nearest_forward(yd, wp, bp, 2, eps, "v7")
                ref_i = converse2d_reference(
                    yd.double(), yd.repeat_interleave(2, -2).repeat_interleave(2, -1).double(),
                    kd7.double(), bp.double(), 2, eps,
                )
                rel = (got_i.double() - ref_i).norm().item() / ref_i.norm().item()
                self.assertLess(rel, 2e-6, (bval, eps, rel))

        # 5. Higher-order (create_graph=True) with non-contiguous weight via Auto two-stage prebuilt (num, dhat)
        torch.manual_seed(77301)
        xs = torch.randn(1, 2, 32, 32, device=device, requires_grad=True)
        ws_leaf = (torch.randn(1, 2, 5, 5, device=device) * 0.1).requires_grad_(True)
        bs_leaf = torch.zeros(1, 2, 1, 1, device=device, requires_grad=True)
        ws_nc = ws_leaf.transpose(-1, -2)
        oa = ops._nearest_forward(xs, ws_nc, bs_leaf, 4, 1e-5, "v7")
        self.assertIn("PolyphaseNearestTrain", oa.grad_fn.name())
        g1 = torch.autograd.grad(oa.square().mean(), (xs, ws_leaf, bs_leaf), create_graph=True)
        g2 = torch.autograd.grad(sum(t.square().sum() for t in g1), (xs, ws_leaf, bs_leaf))
        self.assertTrue(all(torch.isfinite(t).all() for t in g2))

    def test_odd_kernel_hr_training_spectral_zero_safety(self):
        """P0: AliasNearestTrain, SpatialSelfOrNearestTrain, and Auto match FP64 on spectral zeros."""
        ops = torch.ops.converse2d
        if not ops._fixed_filter_kind(64, 64):
            self.skipTest("extension built without cuFFTDx")
        device = torch.device("cuda")
        prev_tp = ops._training_path()
        try:
            kd7 = torch.zeros((1, 1, 7, 7), device=device)
            kd7[:, :, 0:2, 0:2] = 0.25
            kd7[:, :, 4:6, 4:6] = -0.25
            kd5 = torch.zeros((1, 1, 5, 5), device=device)
            for p in (0, 2, 4):
                kd5[:, :, p, p] = 1.0 / 3.0

            def rel_l2(a, b):
                return (a.double() - b.double()).norm().item() / max(b.double().norm().item(), 1e-30)

            for tag, kw, plus, hw, bval, eps in [
                ("kd7_48_b0_e5",  kd7, False, 48,   0.0, 1e-5),
                ("kd7_48_bm40_e8", kd7, False, 48, -40.0, 1e-8),
                ("kd7_96_bm40_e5", kd7, False, 96, -40.0, 1e-5),
                ("kd7_96_bm40_e8", kd7, False, 96, -40.0, 1e-8),
                ("kd5_48_bm40_e8", kd5, True,  48, -40.0, 1e-8),
            ]:
                hh = torch.arange(hw, device=device, dtype=torch.float32)[:, None]
                ww = torch.arange(hw, device=device, dtype=torch.float32)[None, :]
                phase = (hh / 3.0 + ww / 3.0) if plus else (hh / 3.0 - ww / 3.0)
                y = torch.cos(2.0 * math.pi * phase).view(1, 1, hw, hw).contiguous()
                b = torch.full((1, 1, 1, 1), bval, device=device)
                g = torch.randn(1, 1, hw * 2, hw * 2, generator=torch.Generator(device=device).manual_seed(9001 + hw), device=device)
                hi = self._run_vjp(
                    lambda yt, wt, bt: converse2d_reference(
                        yt, yt.repeat_interleave(2, -2).repeat_interleave(2, -1), wt, bt, 2, eps
                    ),
                    y, kw, b, g, torch.float64,
                )
                for pname, tp, pe, ae in (
                    ("alias", "half", "0", "1"),
                    ("spatial", "half_h1", "0", "0"),
                    ("auto", "half", "auto", ""),
                ):
                    with self.subTest(case=tag, path=pname):
                        ops._set_training_path(tp)
                        env = {"CONVERSE2D_POLYPHASE_TRAIN": pe}
                        if ae:
                            env["CONVERSE2D_ALIAS_COLUMN_TRAIN"] = ae
                        else:
                            env["CONVERSE2D_ALIAS_COLUMN_TRAIN"] = ""
                        with patch.dict(os.environ, env):
                            got = self._run_vjp(
                                lambda yt, wt, bt: ops._nearest_forward(yt, wt, bt, 2, eps, "v7"),
                                y, kw, b, g, torch.float32,
                            )
                        self.assertLess(rel_l2(got[0], hi[0]), 2e-6, f"{tag}/{pname} out")
                        self.assertLess(rel_l2(got[1], hi[1]), 2e-6, f"{tag}/{pname} dy")
                        self.assertLess(rel_l2(got[2], hi[2]), 2e-6, f"{tag}/{pname} dk")
                        # db vanishes (~1e-21) at exact spectral zero; verify bounded absolute error
                        self.assertLess((got[3].double() - hi[3]).abs().max().item(), 1e-6, f"{tag}/{pname} db")
        finally:
            ops._set_training_path(prev_tp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
