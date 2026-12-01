"""Regression tests for P1/P2 peripheral fusion, NHWC 1x1 GEMM/GELU, recomputation & CUDA Graphs."""
import copy
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from numerical_policy import comparison
from support import CUDATestCase


class PeripheralNHWCFusionCUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_PERIPHERAL_FUSION": "1",
            "CONVERSE2D_PERIPHERAL_RECOMPUTE": "none",
        })
        env.start()
        self.addCleanup(env.stop)

    def test_layernorm_nhwc_and_fused_residual_add_bitwise(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6101)
        for C in (32, 48, 64, 96, 128, 192):
            for B, H, W in ((2, 17, 19), (4, 32, 32)):
                x = torch.randn((B, C, H, W), generator=g, device="cuda")
                w = torch.randn((C,), generator=g, device="cuda")
                b = torch.randn((C,), generator=g, device="cuda")
                dy_nchw = torch.randn((B, C, H, W), generator=g, device="cuda")
                res_g = torch.randn((B, C, H, W), generator=g, device="cuda")
                dy_nhwc = dy_nchw.permute(0, 2, 3, 1).contiguous().view(-1, C)

                y_nchw, m1, d1 = ops._channel_layernorm_forward_stats(x, w, b, 1e-5)
                y_nhwc, m2, d2 = ops._channel_layernorm_nhwc_forward_stats(x, w, b, 1e-5)
                self.assert_bytes_equal(y_nhwc, y_nchw.permute(0, 2, 3, 1).contiguous().view(-1, C), f"LN fwd C={C}")
                self.assert_bytes_equal(m1, m2, f"LN mean C={C}")
                self.assert_bytes_equal(d1, d2, f"LN den C={C}")

                dx1, dw1, db1 = ops._channel_layernorm_backward(dy_nchw, x, m1, d1, w, True, True, True)
                dx2, dw2, db2 = ops._channel_layernorm_nhwc_backward(dy_nhwc, x, m2, d2, w, None, True, True, True)
                self.assert_bytes_equal(dx1, dx2, f"LN dx C={C}")
                self.assert_bytes_equal(dw1, dw2, f"LN dw C={C}")
                self.assert_bytes_equal(db1, db2, f"LN db C={C}")

                dx3, dw3, db3 = ops._channel_layernorm_nhwc_backward(dy_nhwc, x, m2, d2, w, res_g, True, True, True)
                self.assert_bytes_equal(dx3, dx1 + res_g, f"LN dx+res C={C}")
                self.assert_bytes_equal(dw1, dw3, f"LN dw+res C={C}")
                self.assert_bytes_equal(db1, db3, f"LN db+res C={C}")

    def test_alpha_residual_fused_and_nhwc_dbias(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6201)
        for B, C, H, W in ((2, 64, 33, 31), (4, 64, 48, 48)):
            alpha = torch.randn((1, C, 1, 1), generator=g, device="cuda")
            branch = torch.randn((B, C, H, W), generator=g, device="cuda")
            res = torch.randn((B, C, H, W), generator=g, device="cuda")
            up = torch.randn((B, C, H, W), generator=g, device="cuda")

            a1, b1, r1 = (t.clone().requires_grad_(True) for t in (alpha, branch, res))
            y_fused = ops._alpha_residual_fused(a1, b1, r1)
            da1, db1, dr1 = torch.autograd.grad(y_fused, (a1, b1, r1), up)

            a0, b0, r0 = (t.clone().requires_grad_(True) for t in (alpha, branch, res))
            y_ref = a0 * b0 + r0
            da0, db0, dr0 = torch.autograd.grad(y_ref, (a0, b0, r0), up)

            a64, b64, r64 = (t.double().requires_grad_(True) for t in (alpha, branch, res))
            da64, db64, dr64 = torch.autograd.grad(a64 * b64 + r64, (a64, b64, r64), up.double())

            self.assert_bytes_equal(y_fused, y_ref, "alpha_res_fused fwd")
            self.assert_bytes_equal(db1, db0, "alpha_res_fused d_branch")
            self.assert_bytes_equal(dr1, dr0, "alpha_res_fused d_res")
            self.assertTrue(comparison(da1, da0, da64)["passed"])

            br_nhwc = branch.permute(0, 2, 3, 1).contiguous().view(-1, C)
            y_nhwc = ops._alpha_residual_nhwc_forward(alpha, br_nhwc, res)
            self.assert_bytes_equal(y_nhwc, y_ref, "alpha_res_nhwc fwd")
            da_n, dbr_n, dpb_n = ops._alpha_residual_nhwc_backward(up, alpha, br_nhwc, True, True, True)
            self.assert_bytes_equal(dbr_n, db0.permute(0, 2, 3, 1).contiguous().view(-1, C), "alpha_res_nhwc d_br")
            self.assertTrue(comparison(da_n, da0, da64)["passed"])
            dpb_ref = db0.sum(dim=(0, 2, 3))
            dpb_64 = db64.sum(dim=(0, 2, 3))
            self.assertTrue(comparison(dpb_n, dpb_ref, dpb_64)["passed"])

    def test_fused_exact_gelu_layout_bridges_and_dbias(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6301)
        for B, C, H, W in ((2, 64, 33, 31), (4, 128, 32, 32)):
            x_nchw = torch.randn((B, C, H, W), generator=g, device="cuda")
            x_nhwc = x_nchw.permute(0, 2, 3, 1).contiguous().view(-1, C)
            dy_nchw = torch.randn((B, C, H, W), generator=g, device="cuda")
            dy_nhwc = dy_nchw.permute(0, 2, 3, 1).contiguous().view(-1, C)

            x32 = x_nchw.clone().requires_grad_(True)
            y32 = F.gelu(x32)
            dx32 = torch.autograd.grad(y32, x32, dy_nchw)[0]
            x64 = x_nchw.double().requires_grad_(True)
            y64 = F.gelu(x64)
            dx64 = torch.autograd.grad(y64, x64, dy_nchw.double())[0]
            db32 = dx32.sum(dim=(0, 2, 3))
            db64 = dx64.sum(dim=(0, 2, 3))

            # Mode 0: NHWC bwd + fused bias grad
            dx0, db0 = ops._fused_gelu_nhwc_bwd_bias(dy_nhwc, x_nhwc, True)
            self.assertTrue(comparison(dx0.view(B, H, W, C).permute(0, 3, 1, 2), dx32, dx64)["passed"])
            self.assertTrue(comparison(db0, db32, db64)["passed"])

            # Mode 1: NHWC -> NCHW fwd & bwd + fused bias grad
            y1 = ops._fused_gelu_nhwc_to_nchw_fwd(x_nhwc, B, H, W)
            dx1, db1 = ops._fused_gelu_nhwc_to_nchw_bwd(dy_nchw, x_nhwc, True)
            self.assertTrue(comparison(y1, y32, y64)["passed"])
            self.assertTrue(comparison(dx1.view(B, H, W, C).permute(0, 3, 1, 2), dx32, dx64)["passed"])
            self.assertTrue(comparison(db1, db32, db64)["passed"])

            # Mode 2: NCHW -> NHWC fwd & bwd
            y2 = ops._fused_gelu_nchw_to_nhwc_fwd(x_nchw)
            dx2 = ops._fused_gelu_nchw_to_nhwc_bwd(dy_nhwc, x_nchw)
            self.assertTrue(comparison(y2.view(B, H, W, C).permute(0, 3, 1, 2), y32, y64)["passed"])
            self.assertTrue(comparison(dx2, dx32, dx64)["passed"])

    def test_converse_block_recompute_bitwise_and_higher_order(self):
        import models.util_converse as util
        from models.util_converse import ConverseBlockAlphaVariant

        torch.manual_seed(6401)
        block = ConverseBlockAlphaVariant(64, 64, kernel_size=3, scale=1, padding=2, padding_mode="circular").cuda()
        with torch.no_grad():
            block.alpha1.normal_(0, 0.2)
            block.alpha2.normal_(0, 0.2)
        for m in block.modules():
            if hasattr(m, "backend"):
                m.backend = "cuda"

        g = torch.Generator(device="cuda").manual_seed(6402)
        x_raw = torch.randn((2, 64, 32, 32), generator=g, device="cuda")
        up = torch.randn_like(x_raw)

        # Reference with peripheral fusion disabled
        with patch.dict(os.environ, {"CONVERSE2D_PERIPHERAL_FUSION": "0"}):
            x_ref = x_raw.clone().requires_grad_(True)
            y_ref = block(x_ref)
            grads_ref = torch.autograd.grad(y_ref, (x_ref, *block.parameters()), up)

        # Verify none, ffn, full recomputation are bitwise identical to each other & match reference
        mode_outputs = {}
        for mode in ("none", "ffn", "full"):
            with patch.dict(os.environ, {"CONVERSE2D_PERIPHERAL_RECOMPUTE": mode}):
                x_t = x_raw.clone().requires_grad_(True)
                y_t = block(x_t)
                grads_t = torch.autograd.grad(y_t, (x_t, *block.parameters()), up)
                mode_outputs[mode] = (y_t, *grads_t)
                torch.testing.assert_close(y_t, y_ref, atol=2e-5, rtol=2e-5)
                for gt, gr in zip(grads_t, grads_ref):
                    torch.testing.assert_close(gt, gr, atol=5e-5, rtol=5e-5)

        for mode in ("ffn", "full"):
            for a, b in zip(mode_outputs[mode], mode_outputs["none"]):
                self.assert_bytes_equal(a, b, f"recompute={mode} vs none")

        # Verify forced sm_8x NN transpose branch matches TN branch cleanly
        with patch.object(util, "_use_nn_weight_transpose", return_value=True):
            x_nn = x_raw.clone().requires_grad_(True)
            y_nn = block(x_nn)
            grads_nn = torch.autograd.grad(y_nn, (x_nn, *block.parameters()), up)
            torch.testing.assert_close(y_nn, y_ref, atol=2e-5, rtol=2e-5)
            for gt, gr in zip(grads_nn, grads_ref):
                torch.testing.assert_close(gt, gr, atol=5e-5, rtol=5e-5)

        # Verify higher-order create_graph=True fallback
        x_ho = x_raw[:1, :, :16, :16].clone().requires_grad_(True)
        y_ho = block(x_ho)
        g1 = torch.autograd.grad(y_ho.square().mean(), (x_ho, block.alpha1, block.alpha2), create_graph=True)
        g2 = torch.autograd.grad(sum(v.square().mean() for v in g1), (x_ho, block.alpha1, block.alpha2))
        for t in g2:
            self.assertTrue(torch.isfinite(t).all().item())

    def test_usrnet_training_cuda_graph_capture(self):
        from models.converse_usrnet import ConverseUSRNet

        torch.manual_seed(6501)
        m_eager = ConverseUSRNet(num_iterations=2, in_channels=64, num_blocks=2, backend="cuda", variant="v7").cuda()
        m_graph = copy.deepcopy(m_eager)
        opt_e = torch.optim.Adam(m_eager.parameters(), lr=1e-4, fused=True, capturable=True)
        opt_g = torch.optim.Adam(m_graph.parameters(), lr=1e-4, fused=True, capturable=True)

        g = torch.Generator(device="cuda").manual_seed(6502)
        lr_in = torch.rand((2, 3, 16, 16), generator=g, device="cuda")
        hr_gt = torch.rand((2, 3, 48, 48), generator=g, device="cuda")
        ker = torch.softmax(torch.randn((2, 1, 49), generator=g, device="cuda"), dim=-1).view(2, 1, 7, 7)

        with patch.dict(os.environ, {"CONVERSE2D_PERIPHERAL_RECOMPUTE": "full"}):
            s_lr, s_ker, s_hr = lr_in.clone(), ker.clone(), hr_gt.clone()
            # Standard PyTorch training CUDA Graph recipe: warm up on a side stream
            # so cuFFT plans and AccumulateGrad nodes bind to a non-default stream.
            cap_stream = torch.cuda.Stream()
            cap_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cap_stream):
                for _ in range(3):
                    opt_g.zero_grad(set_to_none=False)
                    loss_w = F.l1_loss(m_graph(s_lr, s_ker, 3), s_hr)
                    loss_w.backward()
                    opt_g.step()
                del loss_w
            torch.cuda.current_stream().wait_stream(cap_stream)

            # Sync eager model & optimizer to the exact same post-warmup state
            m_eager.load_state_dict(m_graph.state_dict())
            opt_e.load_state_dict(copy.deepcopy(opt_g.state_dict()))
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                opt_g.zero_grad(set_to_none=False)
                loss_g = F.l1_loss(m_graph(s_lr, s_ker, 3), s_hr)
                loss_g.backward()
                opt_g.step()
            torch.cuda.synchronize()

            for _ in range(3):
                opt_e.zero_grad(set_to_none=False)
                loss_e = F.l1_loss(m_eager(s_lr, s_ker, 3), s_hr)
                loss_e.backward()
                opt_e.step()
                graph.replay()
                torch.cuda.synchronize()
                self.assertLess(abs(loss_e.item() - loss_g.item()), 1e-5)
            graph.reset()


if __name__ == "__main__":
    unittest.main(verbosity=2)
