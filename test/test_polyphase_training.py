"""Production native CUDA polyphase training accuracy, gradient mask, higher-order, and routing gates."""
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from fp32_baseline import converse2d_fp32
from models.converse_core import converse2d_reference
from numerical_policy import SEEDED_MIN_SEEDS, comparison, seeded_comparison
from support import CUDATestCase


class PolyphaseTrainingCUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_AMP_MODE": "off",
            "CONVERSE2D_POLYPHASE_TRAIN": "",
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

        # s=4 always routes to PolyphaseNearestTrain in auto mode
        x32 = torch.randn(1, 4, 32, 32, device="cuda", requires_grad=True)
        o4 = ops._nearest_forward(x32, w7, b, 4, 1e-5, "v7")
        self.assertIn("PolyphaseNearestTrain", o4.grad_fn.name())

        # s=3 >= 64x64 routes to PolyphaseNearestTrain in auto mode
        x64 = torch.randn(1, 4, 64, 64, device="cuda", requires_grad=True)
        o3 = ops._nearest_forward(x64, w7, b, 3, 1e-5, "v7")
        self.assertIn("PolyphaseNearestTrain", o3.grad_fn.name())

        # s=2 even kernel routes to PolyphaseNearestTrain in auto mode
        o2e = ops._nearest_forward(x64, w6, b, 2, 1e-5, "v7")
        self.assertIn("PolyphaseNearestTrain", o2e.grad_fn.name())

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

            # Higher-order (create_graph=True) second derivative check
            y2 = torch.randn(1, 2, 8, 8, device="cuda", requires_grad=True)
            w2 = (torch.randn(1, 2, 5, 5, device="cuda") * 0.2).requires_grad_(True)
            b2 = torch.randn(1, 2, 1, 1, device="cuda", requires_grad=True)
            out2 = ops._nearest_forward(y2, w2, b2, 4, 1e-5, "v7")
            gy, gw, gb = torch.autograd.grad(out2.square().mean(), (y2, w2, b2), create_graph=True)
            h_loss = gy.square().sum() + gw.square().sum() + gb.square().sum()
            hy, hw, hb = torch.autograd.grad(h_loss, (y2, w2, b2))
            self.assertTrue(all(torch.isfinite(t).all() for t in (hy, hw, hb)))

    def test_usrnet_short_adam_trajectory_parity(self):
        from models.converse_usrnet import ConverseUSRNet
        torch.manual_seed(73001)
        x = torch.rand(1, 3, 32, 32, device="cuda")
        tgt = torch.rand(1, 3, 96, 96, device="cuda")
        k = torch.randn(1, 1, 49, device="cuda").softmax(-1).view(1, 1, 7, 7)

        m_ref = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="cuda").cuda().train()
        m_poly = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="cuda").cuda().train()
        m_poly.load_state_dict(m_ref.state_dict())
        opt_ref = torch.optim.Adam(m_ref.parameters(), lr=1e-4)
        opt_poly = torch.optim.Adam(m_poly.parameters(), lr=1e-4)

        for _ in range(3):
            with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "0"}):
                opt_ref.zero_grad()
                l_ref = F.mse_loss(m_ref(x, k, 3), tgt)
                l_ref.backward()
                opt_ref.step()
            with patch.dict(os.environ, {"CONVERSE2D_POLYPHASE_TRAIN": "force"}):
                opt_poly.zero_grad()
                l_poly = F.mse_loss(m_poly(x, k, 3), tgt)
                l_poly.backward()
                opt_poly.step()

        self.assertLess(abs(l_poly.item() - l_ref.item()) / max(abs(l_ref.item()), 1e-12), 1e-5)
        for (_, pr), (_, pp) in zip(m_ref.named_parameters(), m_poly.named_parameters()):
            rel = float((pp.detach() - pr.detach()).norm() / pr.detach().norm().clamp_min(1e-12))
            self.assertLess(rel, 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
