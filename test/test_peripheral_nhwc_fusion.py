"""Regression tests for P1/P2/P3 peripheral fusion, NHWC 1x1 GEMM/GELU, L2 slabbing & CUDA Graphs."""
import copy
import os
import unittest
from itertools import product
from unittest.mock import patch

import torch
import torch.nn.functional as F

from numerical_policy import SEEDED_MIN_SEEDS, comparison, seeded_comparison
from support import CUDATestCase


def _converse_block_fp64_grads(block, x_raw, up):
    from models.converse_core import converse2d_reference

    p64 = {n: p.detach().double().requires_grad_(True) for n, p in block.named_parameters()}
    x64 = x_raw.detach().double().requires_grad_(True)

    def ln64(t, w, b, eps):
        return F.layer_norm(t.permute(0, 2, 3, 1), (w.numel(),), w, b, eps).permute(0, 3, 1, 2)

    h64 = ln64(x64, p64["conv1.0.weight"], p64["conv1.0.bias"], float(block.conv1[0].eps))
    h64 = F.gelu(F.conv2d(h64, p64["conv1.1.weight"], p64["conv1.1.bias"]))
    pad = int(block.conv1[3].padding)
    hp = F.pad(h64, (pad, pad, pad, pad), mode=block.conv1[3].padding_mode)
    hc = converse2d_reference(hp, hp, p64["conv1.3.weight"], p64["conv1.3.bias"], 1, float(block.conv1[3].eps))
    h64 = hc[..., pad:-pad, pad:-pad] if pad else hc
    h64 = F.conv2d(F.gelu(h64), p64["conv1.5.weight"], p64["conv1.5.bias"])
    x1_64 = p64["alpha1"] * h64 + x64
    h2_64 = ln64(x1_64, p64["conv2.0.weight"], p64["conv2.0.bias"], float(block.conv2[0].eps))
    h2_64 = F.conv2d(F.gelu(F.conv2d(h2_64, p64["conv2.1.weight"], p64["conv2.1.bias"])),
                     p64["conv2.3.weight"], p64["conv2.3.bias"])
    y64 = p64["alpha2"] * h2_64 + x1_64
    return torch.autograd.grad(y64, (x64, *(p64[n] for n, _ in block.named_parameters())), up.double())


class PeripheralHardwarePolicy(unittest.TestCase):
    def test_ampere_nn_workaround_excludes_ada(self):
        import models.util_converse as util

        dev = torch.device("cuda", 0)
        for cc, expected in (((8, 0), True), ((8, 6), True), ((8, 9), False),
                             ((9, 0), False), ((12, 0), False)):
            with self.subTest(cc=cc), patch.dict(util._AMPERE_NN_CAP_CACHE, {}, clear=True), \
                 patch.object(torch.cuda, "get_device_capability", return_value=cc) as capability:
                self.assertIs(util._is_ampere_device(dev), expected)
                self.assertIs(util._is_ampere_device(dev), expected)
                capability.assert_called_once_with(0)

    def test_tensor_core_to_fp32_ratios(self):
        from models.util_converse import _sm_tc_fp32_mult

        for cc, expected in (((7, 5), 8.0), ((8, 0), 16.0), ((8, 6), 2.0), ((8, 9), 4.0),
                             ((9, 0), 15.0), ((10, 0), 16.0), ((12, 0), 2.0), ((12, 1), 2.0)):
            with self.subTest(cc=cc):
                self.assertEqual(_sm_tc_fp32_mult(*cc), expected)

    def test_cublaslt_gelu_bias_epilogue_disabled_on_turing(self):
        import models.util_converse as util

        dev = torch.device("cuda", 0)
        for cc, dtype, expected in (
            ((7, 5), torch.float16, False),
            ((8, 0), torch.float16, True),
            ((8, 9), torch.bfloat16, True),
            ((9, 0), torch.float16, True),
            ((12, 0), torch.float16, True),
            ((12, 0), torch.float32, False),
        ):
            with self.subTest(cc=cc, dtype=dtype), \
                 patch.dict(util._SM_CC_CACHE, {}, clear=True), \
                 patch.object(torch.cuda, "get_device_capability", return_value=cc), \
                 patch.object(util, "_use_cublaslt", return_value=True):
                self.assertIs(util._should_fuse_lt_gelu(dtype, dev), expected)


class PeripheralNHWCFusionCUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_PERIPHERAL_FUSION": "1",
            "CONVERSE2D_PERIPHERAL_RECOMPUTE": "none",
        })
        env.start()
        self.addCleanup(env.stop)

    def test_layernorm_pure_nhwc_and_fused_residual_add(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6101)
        for C in (32, 48, 64, 96, 128, 192):
            for B, H, W in ((2, 17, 19), (4, 32, 32)):
                x = torch.randn((B, C, H, W), generator=g, device="cuda")
                w = torch.randn((C,), generator=g, device="cuda")
                b = torch.randn((C,), generator=g, device="cuda")
                dy_nchw = torch.randn((B, C, H, W), generator=g, device="cuda")
                res_g = torch.randn((B, C, H, W), generator=g, device="cuda")
                x_nhwc = ops._layout_nchw_to_nhwc(x)
                dy_nhwc = ops._layout_nchw_to_nhwc(dy_nchw)
                rg_nhwc = ops._layout_nchw_to_nhwc(res_g)

                y_nchw, m1, d1 = ops._channel_layernorm_forward_stats(x, w, b, 1e-5)
                y_nhwc, m2, d2 = ops._channel_layernorm_pure_nhwc_forward_stats(x_nhwc, w, b, 1e-5)
                torch.testing.assert_close(y_nhwc, y_nchw.permute(0, 2, 3, 1).contiguous().view(-1, C), atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(m1, m2, atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(d1, d2, atol=2e-6, rtol=2e-6)

                dx1, dw1, db1 = ops._channel_layernorm_backward(dy_nchw, x, m1, d1, w, True, True, True)
                dx2, dw2, db2 = ops._channel_layernorm_pure_nhwc_backward(dy_nhwc, x_nhwc, m2, d2, w, None, True, True, True)
                torch.testing.assert_close(ops._layout_nhwc_to_nchw(dx2, B, H, W), dx1, atol=5e-6, rtol=5e-6)
                torch.testing.assert_close(dw2, dw1, atol=5e-5, rtol=5e-5)
                torch.testing.assert_close(db2, db1, atol=5e-5, rtol=5e-5)

                dx3, dw3, db3 = ops._channel_layernorm_pure_nhwc_backward(dy_nhwc, x_nhwc, m2, d2, w, rg_nhwc, True, True, True)
                torch.testing.assert_close(ops._layout_nhwc_to_nchw(dx3, B, H, W), dx1 + res_g, atol=5e-6, rtol=5e-6)
                self.assert_bytes_equal(dw2, dw3, f"LN dw+res C={C}")
                self.assert_bytes_equal(db2, db3, f"LN db+res C={C}")

    def test_alpha_residual_pure_nhwc_and_dbias(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6201)
        for B, C, H, W in ((2, 64, 33, 31), (4, 64, 48, 48), (1, 32, 96, 96)):
            alpha = torch.randn((1, C, 1, 1), generator=g, device="cuda")
            branch = torch.randn((B, C, H, W), generator=g, device="cuda")
            res = torch.randn((B, C, H, W), generator=g, device="cuda")
            up = torch.randn((B, C, H, W), generator=g, device="cuda")

            a0, b0, r0 = (t.clone().requires_grad_(True) for t in (alpha, branch, res))
            y_ref = a0 * b0 + r0
            da0, db0, dr0 = torch.autograd.grad(y_ref, (a0, b0, r0), up)

            a64, b64, r64 = (t.double().requires_grad_(True) for t in (alpha, branch, res))
            da64, db64, dr64 = torch.autograd.grad(a64 * b64 + r64, (a64, b64, r64), up.double())

            br_nhwc = ops._layout_nchw_to_nhwc(branch)
            res_nhwc = ops._layout_nchw_to_nhwc(res)
            up_nhwc = ops._layout_nchw_to_nhwc(up)
            y_pure = ops._alpha_residual_pure_nhwc_forward(alpha, br_nhwc, res_nhwc)
            self.assert_bytes_equal(ops._layout_nhwc_to_nchw(y_pure, B, H, W), y_ref, "alpha_res_pure_nhwc fwd")

            da_pure, dbr_pure, dpb_pure = ops._alpha_residual_pure_nhwc_backward(
                up_nhwc, alpha, br_nhwc, True, True, True)
            self.assert_bytes_equal(dbr_pure, db0.permute(0, 2, 3, 1).contiguous().view(-1, C), "alpha_res_pure_nhwc d_br")
            self.assertTrue(comparison(da_pure, da0, da64)["passed"])
            dpb_ref = db0.sum(dim=(0, 2, 3))
            dpb_64 = db64.sum(dim=(0, 2, 3))
            self.assertTrue(comparison(dpb_pure, dpb_ref, dpb_64)["passed"])

    def test_fused_exact_gelu_layout_bridges_and_dbias(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6301)
        for B, C, H, W in ((2, 64, 33, 31), (4, 128, 32, 32), (1, 32, 96, 96)):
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

        # Reference with peripheral fusion disabled + independent FP64 reference
        # (Converse2D deconvolution amplifies 1e-6 IEEE-FP32 cuDNN/cuBLAS diffs).
        with patch.dict(os.environ, {"CONVERSE2D_PERIPHERAL_FUSION": "0"}):
            x_ref = x_raw.clone().requires_grad_(True)
            y_ref = block(x_ref)
            grads_ref = torch.autograd.grad(y_ref, (x_ref, *block.parameters()), up)

        grads_64 = None

        def check_grads(grads_cand):
            nonlocal grads_64
            for i, (gt, gr) in enumerate(zip(grads_cand, grads_ref)):
                try:
                    torch.testing.assert_close(gt, gr, atol=5e-5, rtol=5e-5)
                except AssertionError:
                    if grads_64 is None:
                        grads_64 = _converse_block_fp64_grads(block, x_raw, up)
                    report = comparison(gt, gr, grads_64[i])
                    self.assertTrue(report["passed"], report)

        # Verify none, ffn, full recomputation are bitwise identical to each other & match reference
        mode_outputs = {}
        for mode in ("none", "ffn", "full"):
            with patch.dict(os.environ, {"CONVERSE2D_PERIPHERAL_RECOMPUTE": mode}):
                x_t = x_raw.clone().requires_grad_(True)
                y_t = block(x_t)
                grads_t = torch.autograd.grad(y_t, (x_t, *block.parameters()), up)
                mode_outputs[mode] = (y_t, *grads_t)
                torch.testing.assert_close(y_t, y_ref, atol=2e-5, rtol=2e-5)
                check_grads(grads_t)

        for mode in ("ffn", "full"):
            for a, b in zip(mode_outputs[mode], mode_outputs["none"]):
                self.assert_bytes_equal(a, b, f"recompute={mode} vs none")

        # Verify forced sm_8x NN transpose branch matches TN branch cleanly
        with patch.object(util, "_use_nn_weight_transpose", return_value=True):
            x_nn = x_raw.clone().requires_grad_(True)
            y_nn = block(x_nn)
            grads_nn = torch.autograd.grad(y_nn, (x_nn, *block.parameters()), up)
            torch.testing.assert_close(y_nn, y_ref, atol=2e-5, rtol=2e-5)
            check_grads(grads_nn)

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

    def test_device_ridge_point_and_l2_slab_ranges(self):
        import models.util_converse as util

        ridge = torch.ops.converse2d._device_fp32_ridge_point(0)
        self.assertTrue(isinstance(ridge, float) and ridge > 0.0 and torch.isfinite(torch.tensor(ridge)).item())

        dev = torch.device("cuda", 0)
        self.assertEqual(util._batch_slab_ranges(1, 64, 96, 96, dev), ((0, 1),))

        with patch.dict(os.environ, {"CONVERSE2D_L2_SLAB_BUDGET": "0"}):
            self.assertEqual(util._batch_slab_ranges(16, 64, 96, 96, dev), ((0, 16),))

        # Compute-bound HBM ridge (<= C/3 = 21.33) disables slabbing automatically.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CONVERSE2D_L2_SLAB_BUDGET", None)
            with patch.object(util, "_device_fp32_ridge_point", return_value=12.53), \
                 patch.object(util, "_device_l2_bytes", return_value=40 * 1024 * 1024), \
                 patch.object(util, "_device_sm_count", return_value=36):
                self.assertEqual(util._batch_slab_ranges(16, 64, 96, 96, dev, live_planes=3), ((0, 16),))

            # Bandwidth-bound GDDR ridge (> C/3) derives balanced L2-resident slabs.
            with patch.object(util, "_device_fp32_ridge_point", return_value=54.14), \
                 patch.object(util, "_device_l2_bytes", return_value=32 * 1024 * 1024), \
                 patch.object(util, "_device_sm_count", return_value=36):
                train_slabs = util._batch_slab_ranges(16, 64, 96, 96, dev, live_planes=3)
                inf_slabs = util._batch_slab_ranges(16, 64, 96, 96, dev, live_planes=5)
                odd_slabs = util._batch_slab_ranges(10, 64, 96, 96, dev, live_planes=3)
                oversized_sample = util._batch_slab_ranges(4, 64, 512, 512, dev, live_planes=3)
                self.assertEqual(train_slabs, ((0, 4), (4, 8), (8, 12), (12, 16)))
                self.assertEqual(inf_slabs, tuple((i, i + 2) for i in range(0, 16, 2)))
                self.assertEqual(odd_slabs, ((0, 4), (4, 7), (7, 10)))
                self.assertEqual(oversized_sample, ((0, 4),))

    def test_l2_slab_policy_by_hardware_and_dtype(self):
        import models.util_converse as util

        dev = torch.device("cuda", 0)
        profiles = (
            ((7, 5), 40, 4, 25.0, False),
            ((8, 0), 108, 40, 12.53, False),
            ((8, 9), 58, 48, 40.0, True),
            ((9, 0), 132, 60, 14.8, False),
            ((12, 0), 36, 32, 54.14, True),
        )
        for cc, sms, l2_mib, ridge, should_slab in profiles:
            with self.subTest(cc=cc), patch.dict(os.environ, {}, clear=False), \
                 patch.object(util, "_device_sm_count", return_value=sms), \
                 patch.object(util, "_device_l2_bytes", return_value=l2_mib * 1024 * 1024), \
                 patch.object(util, "_device_fp32_ridge_point", return_value=ridge), \
                 patch.object(torch.cuda, "get_device_capability", return_value=cc), \
                 patch.dict(util._SM_CC_CACHE, {}, clear=True):
                os.environ.pop("CONVERSE2D_L2_SLAB_BUDGET", None)
                mixed_dtype = torch.float16 if cc == (7, 5) else torch.bfloat16
                for dtype in (torch.float32, mixed_dtype):
                    with self.subTest(dtype=dtype):
                        args = (16, 64, 96, 96, dev)
                        slabs = util._batch_slab_ranges(*args, branch_dtype=dtype)
                        self.assertEqual(len(slabs) > 1, should_slab)
                        with patch.dict(os.environ, {"CONVERSE2D_L2_SLAB_BUDGET": "0.0625"}):
                            forced = util._batch_slab_ranges(*args, branch_dtype=dtype)
                        self.assertEqual(forced, tuple((i, i + 1) for i in range(16)))

    def test_layernorm_two_stage_reduction_and_backward_into_bitwise(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6601)
        # blocks > 256 exercises layernorm_reduce_stage1/2 on both reg64 (C<=64) and ilp4 (C>64).
        for B, C, H, W in ((6, 64, 64, 64), (9, 128, 64, 64)):
            x = torch.randn((B, C, H, W), generator=g, device="cuda")
            w = torch.randn((C,), generator=g, device="cuda")
            b = torch.randn((C,), generator=g, device="cuda")
            dy_nchw = torch.randn((B, C, H, W), generator=g, device="cuda")
            res_g = torch.randn((B, C, H, W), generator=g, device="cuda")
            dy_nhwc = dy_nchw.permute(0, 2, 3, 1).contiguous().view(-1, C)

            x_nhwc = ops._layout_nchw_to_nhwc(x)
            rg_nhwc = ops._layout_nchw_to_nhwc(res_g)
            _, m1, d1 = ops._channel_layernorm_forward_stats(x, w, b, 1e-5)
            _, m2, d2 = ops._channel_layernorm_pure_nhwc_forward_stats(x_nhwc, w, b, 1e-5)
            dx1, dw1, db1 = ops._channel_layernorm_backward(dy_nchw, x, m1, d1, w, True, True, True)
            dx2, dw2, db2 = ops._channel_layernorm_pure_nhwc_backward(dy_nhwc, x_nhwc, m2, d2, w, rg_nhwc, True, True, True)
            torch.testing.assert_close(ops._layout_nhwc_to_nchw(dx2, B, H, W), dx1 + res_g, atol=5e-6, rtol=5e-6)
            torch.testing.assert_close(dw2, dw1, atol=5e-5, rtol=5e-5)
            torch.testing.assert_close(db2, db1, atol=5e-5, rtol=5e-5)

            # Zero-copy _into writing into a contiguous batch slice matches allocating call bit-for-bit.
            out_dx = torch.empty(((B + 2) * H * W, C), device="cuda")
            sl = slice(H * W, (1 + B) * H * W)
            dw_into, db_into = ops._channel_layernorm_pure_nhwc_backward_into(
                dy_nhwc, x_nhwc, m2, d2, w, rg_nhwc, out_dx[sl], True, True, True)
            self.assert_bytes_equal(out_dx[sl], dx2, f"LN _into dx C={C}")
            self.assert_bytes_equal(dw_into, dw2, f"LN _into dw C={C}")
            self.assert_bytes_equal(db_into, db2, f"LN _into db C={C}")

            # Independent FP64 budget check on the 2-stage parameter reductions.
            def aten_ln(xi, wi, bi):
                u = xi.mean(1, keepdim=True)
                s = (xi - u).pow(2).mean(1, keepdim=True)
                return wi[:, None, None] * ((xi - u) / torch.sqrt(s + 1e-5)) + bi[:, None, None]

            x32, w32, b32 = (t.clone().requires_grad_(True) for t in (x, w, b))
            dw32, db32 = torch.autograd.grad(aten_ln(x32, w32, b32), (w32, b32), dy_nchw)
            x64, w64, b64 = (t.double().requires_grad_(True) for t in (x, w, b))
            dw64, db64 = torch.autograd.grad(aten_ln(x64, w64, b64), (w64, b64), dy_nchw.double())
            self.assertTrue(comparison(dw1, dw32, dw64)["passed"], f"LN 2-stage dw FP64 C={C}")
            self.assertTrue(comparison(db1, db32, db64)["passed"], f"LN 2-stage db FP64 C={C}")

    def test_zero_copy_into_ops_match_allocating_bitwise(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6701)
        B, C, H, W = 5, 64, 33, 35
        alpha = torch.randn((1, C, 1, 1), generator=g, device="cuda")
        x_nchw = torch.randn((B, C, H, W), generator=g, device="cuda")
        res = torch.randn((B, C, H, W), generator=g, device="cuda")
        x_nhwc = x_nchw.permute(0, 2, 3, 1).contiguous().view(-1, C)
        dy_nhwc = torch.randn_like(x_nhwc)

        res_nhwc = ops._layout_nchw_to_nhwc(res)
        ref_ar = ops._alpha_residual_pure_nhwc_forward(alpha, x_nhwc, res_nhwc)
        buf_ar = torch.empty(((B + 2) * H * W, C), device="cuda")
        sl = slice(H * W, (1 + B) * H * W)
        ops._alpha_residual_pure_nhwc_forward_into(alpha, x_nhwc, res_nhwc, buf_ar[sl])
        self.assert_bytes_equal(buf_ar[sl], ref_ar, "alpha_residual_pure_nhwc_forward_into")

        ref_g1 = ops._fused_gelu_nhwc_to_nchw_fwd(x_nhwc, B, H, W)
        buf_g1 = torch.empty((B + 2, C, H, W), device="cuda")
        ops._fused_gelu_nhwc_to_nchw_fwd_into(x_nhwc, B, H, W, buf_g1[1:1 + B])
        self.assert_bytes_equal(buf_g1[1:1 + B], ref_g1, "fused_gelu_nhwc_to_nchw_fwd_into")

        ref_g2 = ops._fused_gelu_nchw_to_nhwc_bwd(dy_nhwc, x_nchw)
        buf_g2 = torch.empty((B + 2, C, H, W), device="cuda")
        ops._fused_gelu_nchw_to_nhwc_bwd_into(dy_nhwc, x_nchw, buf_g2[1:1 + B])
        self.assert_bytes_equal(buf_g2[1:1 + B], ref_g2, "fused_gelu_nchw_to_nhwc_bwd_into")

    def test_large_batch_slabbed_block_training_and_inference(self):
        import models.util_converse as util
        from models.util_converse import ConverseBlockAlphaVariant

        torch.manual_seed(6801)
        block = ConverseBlockAlphaVariant(64, 64, kernel_size=3, scale=1, padding=2, padding_mode="circular").cuda()
        with torch.no_grad():
            block.alpha1.normal_(0, 0.2)
            block.alpha2.normal_(0, 0.2)
        for m in block.modules():
            if hasattr(m, "backend"):
                m.backend = "cuda"

        g = torch.Generator(device="cuda").manual_seed(6802)
        B, C, H, W = 7, 64, 48, 48
        x_raw = torch.randn((B, C, H, W), generator=g, device="cuda")
        up = torch.randn_like(x_raw)

        # Force multi-slab execution independent of host GPU L2/ridge (7 samples -> 3+ slabs).
        slab_env = {"CONVERSE2D_L2_SLAB_BUDGET": "0.06"}
        with patch.dict(os.environ, slab_env):
            slabs = util._batch_slab_ranges(B, C, H, W, x_raw.device, live_planes=3)
            self.assertGreater(len(slabs), 1, f"expected multiple slabs, got {slabs}")

        # Reference unslabbed training
        with patch.dict(os.environ, {"CONVERSE2D_L2_SLAB_BUDGET": "0", "CONVERSE2D_PERIPHERAL_RECOMPUTE": "none"}):
            x_ref = x_raw.clone().requires_grad_(True)
            y_ref = block(x_ref)
            grads_ref = torch.autograd.grad(y_ref, (x_ref, *block.parameters()), up)

        # Slabbed training: none == ffn == full bitwise identical, matching unslabbed reference
        grads_64 = None
        slab_outputs = {}
        for mode in ("none", "ffn", "full"):
            with patch.dict(os.environ, {**slab_env, "CONVERSE2D_PERIPHERAL_RECOMPUTE": mode}):
                x_t = x_raw.clone().requires_grad_(True)
                y_t = block(x_t)
                grads_t = torch.autograd.grad(y_t, (x_t, *block.parameters()), up)
                slab_outputs[mode] = (y_t, *grads_t)
                torch.testing.assert_close(y_t, y_ref, atol=2e-5, rtol=2e-5)
                for i, (gt, gr) in enumerate(zip(grads_t, grads_ref)):
                    try:
                        torch.testing.assert_close(gt, gr, atol=5e-5, rtol=5e-5)
                    except AssertionError:
                        if grads_64 is None:
                            grads_64 = _converse_block_fp64_grads(block, x_raw, up)
                        report = comparison(gt, gr, grads_64[i])
                        self.assertTrue(report["passed"], report)

        for mode in ("ffn", "full"):
            for a, b in zip(slab_outputs[mode], slab_outputs["none"]):
                self.assert_bytes_equal(a, b, f"slabbed recompute={mode} vs none")

        # Partial gradient masks & forced Ampere NN mm+add_ path under slabbing
        with patch.dict(os.environ, {**slab_env, "CONVERSE2D_PERIPHERAL_RECOMPUTE": "full"}), \
             patch.object(util, "_is_ampere_device", return_value=True):
            x_p = x_raw.clone().requires_grad_(False)
            y_p = block(x_p)
            req = [block.conv1[1].weight, block.conv2[1].weight, block.conv2[3].bias]
            g_p = torch.autograd.grad(y_p, req, up)
            torch.testing.assert_close(y_p, y_ref, atol=2e-5, rtol=2e-5)
            for gp in g_p:
                self.assertTrue(torch.isfinite(gp).all().item())

        # Higher-order create_graph=True fallback under slabbing
        with patch.dict(os.environ, {**slab_env, "CONVERSE2D_PERIPHERAL_RECOMPUTE": "full"}):
            x_ho = x_raw[:3, :, :16, :16].clone().requires_grad_(True)
            y_ho = block(x_ho)
            g1 = torch.autograd.grad(y_ho.square().mean(), (x_ho, block.alpha1, block.alpha2), create_graph=True)
            g2 = torch.autograd.grad(sum(v.square().mean() for v in g1), (x_ho, block.alpha1, block.alpha2))
            for t in g2:
                self.assertTrue(torch.isfinite(t).all().item())

        # Slabbed inference (no_grad and inference_mode) matches unslabbed inference
        for ctx_mgr in (torch.no_grad, torch.inference_mode):
            with ctx_mgr():
                with patch.dict(os.environ, {"CONVERSE2D_L2_SLAB_BUDGET": "0"}):
                    y_inf_ref = block(x_raw)
                with patch.dict(os.environ, slab_env):
                    y_inf_slab = block(x_raw)
            torch.testing.assert_close(y_inf_slab, y_inf_ref, atol=1e-5, rtol=1e-5)

    def test_dx_train_finalize_large_batch_and_broadcast_edge_cases(self):
        from fp32_baseline import converse2d_fp32 as baseline_fp32
        from models.converse_core import converse2d_reference

        ops = torch.ops.converse2d
        prev_path = ops._set_training_path("half")
        try:
            cases = (
                (8, 64, 64, 64, 1, 64, 3, 3, (True, True, True)),
                (8, 64, 64, 64, 8, 64, 5, 5, (True, True, True)),
                (8, 64, 64, 64, 1, 1, 7, 11, (True, True, True)),
                (8, 64, 64, 64, 1, 64, 3, 3, (False, True, False)),
                (8, 64, 64, 64, 1, 64, 3, 3, (False, False, True)),
            )
            for idx, (B, C, H, W, KB, KC, kh, kw, needs) in enumerate(cases):
                with self.subTest(B=B, KB=KB, KC=KC, kh=kh, kw=kw, needs=needs):
                    g = torch.Generator(device="cpu").manual_seed(6901 + idx * 17)
                    raw_x = torch.randn((B, C, H, W), generator=g)
                    raw_w = torch.softmax(torch.randn((KB, KC, kh * kw), generator=g), dim=-1).view(KB, KC, kh, kw)
                    raw_b = torch.randn((1, C, 1, 1), generator=g)
                    up = torch.randn((B, C, H, W), generator=g).cuda() / (B * C * H * W) ** 0.5

                    def run_fn(fn, dtype):
                        x = raw_x.to(device="cuda", dtype=dtype).requires_grad_(needs[0])
                        w = raw_w.to(device="cuda", dtype=dtype).requires_grad_(needs[1])
                        b = raw_b.to(device="cuda", dtype=dtype).requires_grad_(needs[2])
                        out = fn(x, x, w, b, 1, 1e-5)
                        req = [t for t, n in zip((x, w, b), needs) if n]
                        grads = torch.autograd.grad(out, req, up.to(dtype)) if req else ()
                        return (out, *grads)

                    actual = run_fn(lambda x, x0, w, b, s, e: ops.forward(x, x0, w, b, s, e, "v7"), torch.float32)
                    base = run_fn(baseline_fp32, torch.float32)
                    ref64 = run_fn(converse2d_reference, torch.float64)
                    for t_idx, (a, b, r) in enumerate(zip(actual, base, ref64)):
                        res = comparison(a, b, r)
                        self.assertTrue(res["passed"], f"tensor {t_idx} failed FP64 budget: {res}")
        finally:
            ops._set_training_path(prev_path)

    def test_pure_nhwc_layernorm_alpha_res_and_fused_bridge(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6951)
        for C in (32, 48, 64, 96, 128, 192):
            for B, H, W in ((2, 17, 19), (4, 32, 32)):
                x = torch.randn((B, C, H, W), generator=g, device="cuda")
                br = torch.randn((B, C, H, W), generator=g, device="cuda")
                alpha = torch.randn((1, C, 1, 1), generator=g, device="cuda")
                w = torch.randn((C,), generator=g, device="cuda")
                b = torch.randn((C,), generator=g, device="cuda")
                dy = torch.randn((B, C, H, W), generator=g, device="cuda")
                res_g = torch.randn((B, C, H, W), generator=g, device="cuda")

                x_nhwc = ops._layout_nchw_to_nhwc(x)
                self.assert_bytes_equal(x_nhwc, x.permute(0, 2, 3, 1).contiguous().view(-1, C), f"nchw2nhwc C={C}")
                self.assert_bytes_equal(ops._layout_nhwc_to_nchw(x_nhwc, B, H, W), x, f"nhwc2nchw C={C}")

                br_nhwc = ops._layout_nchw_to_nhwc(br)
                dy_nhwc = ops._layout_nchw_to_nhwc(dy)
                rg_nhwc = ops._layout_nchw_to_nhwc(res_g)

                y_ref_nchw, m_ref, d_ref = ops._channel_layernorm_forward_stats(x, w, b, 1e-5)
                y_ref = ops._layout_nchw_to_nhwc(y_ref_nchw)
                y_p, m_p, d_p = ops._channel_layernorm_pure_nhwc_forward_stats(x_nhwc, w, b, 1e-5)
                torch.testing.assert_close(y_p, y_ref, atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(m_p, m_ref, atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(d_p, d_ref, atol=2e-6, rtol=2e-6)

                dx_nchw_ref, dw_ref, db_ref = ops._channel_layernorm_backward(
                    dy, x, m_ref, d_ref, w, True, True, True)
                dx_ref = dx_nchw_ref + res_g
                dx_p, dw_p, db_p = ops._channel_layernorm_pure_nhwc_backward(
                    dy_nhwc, x_nhwc, m_p, d_p, w, rg_nhwc, True, True, True)
                torch.testing.assert_close(ops._layout_nhwc_to_nchw(dx_p, B, H, W), dx_ref, atol=5e-6, rtol=5e-6)
                torch.testing.assert_close(dw_p, dw_ref, atol=5e-5, rtol=5e-5)
                torch.testing.assert_close(db_p, db_ref, atol=5e-5, rtol=5e-5)

                dx_buf = torch.empty_like(x_nhwc)
                dw_i, db_i = ops._channel_layernorm_pure_nhwc_backward_into(
                    dy_nhwc, x_nhwc, m_p, d_p, w, rg_nhwc, dx_buf, True, True, True)
                self.assert_bytes_equal(dx_buf, dx_p, f"pure_ln_into dx C={C}")
                self.assert_bytes_equal(dw_i, dw_p, f"pure_ln_into dw C={C}")
                self.assert_bytes_equal(db_i, db_p, f"pure_ln_into db C={C}")

                # Fused AlphaRes + LayerNorm pure NHWC
                x_ar_ref = alpha * br + x
                ln_ar_ref_nchw, _, _ = ops._channel_layernorm_forward_stats(x_ar_ref, w, b, 1e-5)
                ln_ar_ref = ops._layout_nchw_to_nhwc(ln_ar_ref_nchw)
                x_ar_p, ln_ar_p, _, _ = ops._alpha_residual_layernorm_pure_nhwc_forward(
                    alpha, br_nhwc, x_nhwc, w, b, 1e-5, None, False)
                self.assert_bytes_equal(ops._layout_nhwc_to_nchw(x_ar_p, B, H, W), x_ar_ref, f"fused_ar_ln x C={C}")
                torch.testing.assert_close(ln_ar_p, ln_ar_ref, atol=2e-6, rtol=2e-6)

                # Pure NHWC AlphaRes forward / _into / _to_nchw_into / backward
                ar_p = ops._alpha_residual_pure_nhwc_forward(alpha, br_nhwc, x_nhwc)
                self.assert_bytes_equal(ar_p, x_ar_p, f"pure_ar fwd C={C}")
                ar_buf = torch.empty_like(x_nhwc)
                ops._alpha_residual_pure_nhwc_forward_into(alpha, br_nhwc, x_nhwc, ar_buf)
                self.assert_bytes_equal(ar_buf, ar_p, f"pure_ar _into C={C}")
                ar_nchw = torch.empty_like(x)
                ops._alpha_residual_pure_nhwc_to_nchw_into(alpha, br_nhwc, x_nhwc, ar_nchw)
                self.assert_bytes_equal(ar_nchw, x_ar_ref, f"pure_ar_to_nchw C={C}")

                dbr_ref = (dy * alpha).permute(0, 2, 3, 1).contiguous().view(-1, C)
                da_ref = (dy * br).sum(dim=(0, 2, 3), keepdim=True)
                dbias_ref = (dy * alpha).sum(dim=(0, 2, 3))
                da_p, dbr_p, dbias_p = ops._alpha_residual_pure_nhwc_backward(dy_nhwc, alpha, br_nhwc, True, True, True)
                self.assert_bytes_equal(dbr_p, dbr_ref, f"pure_ar bwd dbr C={C}")
                torch.testing.assert_close(da_p, da_ref, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(dbias_p, dbias_ref, atol=2e-5, rtol=2e-5)

        # Scalar fallback check for C % 4 != 0
        C_odd = 34
        x_odd = torch.randn((2 * 15, C_odd), generator=g, device="cuda")
        br_odd = torch.randn((2 * 15, C_odd), generator=g, device="cuda")
        dy_odd = torch.randn((2 * 15, C_odd), generator=g, device="cuda")
        a_odd = torch.randn((1, C_odd, 1, 1), generator=g, device="cuda")
        y_odd = ops._alpha_residual_pure_nhwc_forward(a_odd, br_odd, x_odd)
        self.assert_bytes_equal(y_odd, a_odd.view(1, C_odd) * br_odd + x_odd, "pure_ar scalar fallback")
        da_o, dbr_o, db_o = ops._alpha_residual_pure_nhwc_backward(dy_odd, a_odd, br_odd, True, True, True)
        self.assert_bytes_equal(dbr_o, dy_odd * a_odd.view(1, C_odd), "pure_ar bwd scalar fallback")
        torch.testing.assert_close(da_o.view(C_odd), (dy_odd * br_odd).sum(0), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(db_o, dbr_o.sum(0), atol=2e-5, rtol=2e-5)

    def test_pure_nhwc_16bit_aligned_and_vec4_fallback(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6953)
        dtypes = [torch.float16]
        if torch.cuda.get_device_capability() >= (8, 0):
            dtypes.append(torch.bfloat16)

        def vec4_aligned(t):
            storage = t.new_empty(t.numel() + 4)
            v = storage[4:].view_as(t)
            v.copy_(t)
            self.assertEqual(v.data_ptr() % 16, 8)
            return v

        def exact(actual, reference):
            self.assertTrue(torch.equal(actual.view(torch.int16), reference.view(torch.int16)))

        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            for c in (32, 48, 64, 96, 128, 192):
                w, b, a = (torch.randn(c, generator=g, device="cuda") for _ in range(3))
                alpha = a.view(1, c, 1, 1)
                for dt in dtypes:
                    with self.subTest(channels=c, dtype=dt):
                        x, branch, dy = (torch.randn(137, c, generator=g, device="cuda").to(dt) for _ in range(3))
                        x4, branch4, dy4 = (vec4_aligned(t) for t in (x, branch, dy))
                        z = ops._alpha_residual_pure_nhwc_forward(alpha, branch, x)
                        z4 = ops._alpha_residual_pure_nhwc_forward(alpha, branch4, x4)
                        exact(z, z4)
                        exact(z, (a * branch.float() + x.float()).to(dt))
                        da, dbranch, dbias = ops._alpha_residual_pure_nhwc_backward(dy, alpha, branch, True, True, True)
                        da4, dbranch4, dbias4 = ops._alpha_residual_pure_nhwc_backward(dy4, alpha, branch4, True, True, True)
                        exact(dbranch, dbranch4)
                        exact(dbranch, (dy.float() * a).to(dt))
                        self.assert_bytes_equal(da, da4, "alpha gradient reduction order")
                        self.assert_bytes_equal(dbias, dbias4, "alpha bias gradient reduction order")
                        torch.testing.assert_close(da.double().view(c), (dy.double() * branch.double()).sum(0), atol=1e-5, rtol=1e-6)
                        torch.testing.assert_close(dbias.double(), (dy.double() * a.double()).sum(0), atol=1e-5, rtol=1e-6)

                        dx, db = ops._fused_gelu_nhwc_bwd_bias(dy, x, True)
                        dx4, db4 = ops._fused_gelu_nhwc_bwd_bias(dy4, x4, True)
                        exact(dx, dx4)
                        self.assert_bytes_equal(db, db4, "GELU bias gradient reduction order")
                        xr = x.double().requires_grad_()
                        gelu = torch.autograd.grad(torch.nn.functional.gelu(xr), xr, dy.double())[0]
                        torch.testing.assert_close(db.double(), gelu.sum(0), atol=1e-5, rtol=1e-6)
                        eps = torch.finfo(dt).eps
                        torch.testing.assert_close(dx.float(), gelu.float(), atol=eps, rtol=eps)

                        y, mean, den = ops._channel_layernorm_pure_nhwc_forward_stats(x, w, b, 1e-5)
                        y4, _, _ = ops._channel_layernorm_pure_nhwc_forward_stats(x4, w, b, 1e-5)
                        torch.testing.assert_close(y.float(), y4.float(), atol=eps, rtol=eps)
                        dx, dw, db = ops._channel_layernorm_pure_nhwc_backward(dy, x, mean, den, w, None, True, True, True)
                        wr, br = w.double().requires_grad_(), b.double().requires_grad_()
                        yr = torch.nn.functional.layer_norm(xr, (c,), wr, br, 1e-5)
                        dxr, dwr, dbr = torch.autograd.grad(yr, (xr, wr, br), dy.double())
                        torch.testing.assert_close(y.float(), yr.float(), atol=eps, rtol=eps)
                        torch.testing.assert_close(dx.float(), dxr.float(), atol=eps, rtol=eps)
                        torch.testing.assert_close(dw.double(), dwr, atol=2e-5, rtol=2e-6)
                        torch.testing.assert_close(db.double(), dbr, atol=2e-5, rtol=2e-6)
                        fused_z, fused_y, _, _ = ops._alpha_residual_layernorm_pure_nhwc_forward(
                            alpha, branch, x, w, b, 1e-5, None, True)
                        exact(fused_z, z)
                        expected = torch.nn.functional.layer_norm(z.double(), (c,), w.double(), b.double(), 1e-5)
                        torch.testing.assert_close(fused_y.float(), expected.float(), atol=eps, rtol=eps)

    def test_pure_nhwc_layernorm_large_backward_fp64_budget(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6952)
        C, eps = 64, 1e-5
        w, b = (torch.randn(C, generator=g, device="cuda") for _ in range(2))
        # 32 pixels per CTA at C=64. The large case uses two stages above 42 SMs.
        for pixels in (64 * 64, 8 * 64 * 64):
            with self.subTest(pixels=pixels):
                x, dy = (torch.randn((pixels, C), generator=g, device="cuda") for _ in range(2))
                _, mean, den = ops._channel_layernorm_pure_nhwc_forward_stats(x, w, b, eps)
                grads = ops._channel_layernorm_pure_nhwc_backward(
                    dy, x, mean, den, w, None, True, True, True)

                def reference(dtype):
                    xi, wi, bi = (t.detach().to(dtype).requires_grad_() for t in (x, w, b))
                    centered = xi - xi.mean(dim=1, keepdim=True)
                    norm = centered / (centered.square().mean(dim=1, keepdim=True) + eps).sqrt()
                    return torch.autograd.grad(norm * wi + bi, (xi, wi, bi), dy.to(dtype))

                fp32, fp64 = reference(torch.float32), reference(torch.float64)
                for name, result, baseline, expected in zip(("dx", "dw", "db"), grads, fp32, fp64):
                    report = comparison(result, baseline, expected)
                    self.assertTrue(report["passed"], (name, report))

    def test_pointwise_lt_strict_fp32_mixed_and_cuda_graph(self):
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6961)
        M, K, N = 4096, 64, 128
        x = torch.randn((M, K), generator=g, device="cuda")
        w = torch.randn((N, K), generator=g, device="cuda")
        wt = w.t().contiguous()
        b = torch.randn((N,), generator=g, device="cuda")
        dy = torch.randn((M, N), generator=g, device="cuda")

        y_lin = ops._pointwise_lt_linear(x, w, b, False)
        y_mm = ops._pointwise_lt_mm(x, wt, b, False)
        y_ref = F.linear(x, w, b)
        y64 = F.linear(x.double(), w.double(), b.double())
        self.assertTrue(comparison(y_lin, y_ref, y64)["passed"])
        self.assertTrue(comparison(y_mm, y_ref, y64)["passed"])

        dw = ops._pointwise_lt_wgrad(dy, x)
        dw_ref = torch.matmul(dy.t(), x)
        torch.testing.assert_close(dw, dw_ref, atol=2e-4, rtol=1e-5)

        # Large-M production training slab wgrad matches strict FP64 reference
        x_lg = torch.randn((32768, K), generator=g, device="cuda")
        dy_lg = torch.randn((32768, N), generator=g, device="cuda")
        dw_lg = ops._pointwise_lt_wgrad(dy_lg, x_lg)
        dw_lg_64 = torch.matmul(dy_lg.double().t(), x_lg.double())
        rel_l2 = float((dw_lg.double() - dw_lg_64).norm() / dw_lg_64.norm().clamp_min(1e-30))
        self.assertLess(rel_l2, 2e-6, f"pointwise_lt_wgrad FP32 rel_l2={rel_l2}")

        acc = torch.ones((N, K), device="cuda")
        ops._pointwise_lt_wgrad_acc(dy, x, acc)
        torch.testing.assert_close(acc, 1.0 + dw_ref, atol=5e-4, rtol=2e-5)

        # FP16 linear + fused GELU_BIAS epilogue
        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io"}):
            xh, wh, bh, dyh = (t.half() for t in (x, w, b, dy))
            yh = ops._pointwise_lt_linear(xh, wh, bh, True)
            yh_ref = F.gelu(F.linear(xh.float(), wh.float(), bh.float())).half()
            torch.testing.assert_close(yh.float(), yh_ref.float(), atol=5e-3, rtol=5e-3)
            dwh = ops._pointwise_lt_wgrad(dyh, xh)
            self.assertEqual(dwh.dtype, torch.float32)
            torch.testing.assert_close(dwh, torch.matmul(dyh.float().t(), xh.float()), atol=5e-2, rtol=1e-2)

        # CUDA Graph capture safety
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _ = ops._pointwise_lt_linear(x, w, b, False)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            yg = ops._pointwise_lt_linear(x, w, b, False)
        graph.replay()
        torch.cuda.synchronize()
        self.assert_bytes_equal(yg, y_lin, "pointwise_lt cuda graph replay")
        graph.reset()

    def test_wgrad_helpers_dispatch_and_accumulate_in_fp32(self):
        import models.util_converse as util

        util._try_import_converse2d_ext()
        ops = torch.ops.converse2d
        g = torch.Generator(device="cuda").manual_seed(6962)
        mixed = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        shapes = ((4096, 64, 128), (4 * 96 * 96, 64, 128), (4 * 96 * 96, 128, 64))
        for dtype, (pixels, c_in, c_out) in product((torch.float32, mixed), shapes):
            mode = "off" if dtype == torch.float32 else "io"
            with self.subTest(dtype=dtype, pixels=pixels, c_in=c_in, c_out=c_out), \
                 patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": mode}):
                rows, acc_rows = [], []
                for _ in range(SEEDED_MIN_SEEDS):
                    x = torch.randn((pixels, c_in), generator=g, device="cuda").to(dtype)
                    dy = torch.randn((pixels, c_out), generator=g, device="cuda").to(dtype)
                    with patch.dict(os.environ, {"CONVERSE2D_CUBLASLT": "0"}):
                        baseline = util._wgrad_mm(dy, x)
                        baseline_acc = util._acc_wgrad(torch.ones_like(baseline), dy, x)
                    reference = dy.double().t() @ x.double()
                    with (
                        patch.dict(os.environ, {"CONVERSE2D_CUBLASLT": "1"}),
                        patch.object(ops, "_pointwise_lt_wgrad", wraps=ops._pointwise_lt_wgrad) as wgrad,
                        patch.object(ops, "_pointwise_lt_wgrad_acc", wraps=ops._pointwise_lt_wgrad_acc) as wgrad_acc,
                    ):
                        result = util._wgrad_mm(dy, x)
                        acc = torch.ones_like(baseline)
                        self.assertIs(util._acc_wgrad(acc, dy, x), acc)
                        wgrad.assert_called_once_with(dy, x)
                        wgrad_acc.assert_called_once_with(dy, x, acc)
                    rows.append(comparison(result, baseline, reference))
                    acc_rows.append(comparison(acc, baseline_acc, 1.0 + reference))
                # Independent, cancelling dot products are sensitive to reduction order.
                for comparisons in (rows, acc_rows):
                    report = seeded_comparison(comparisons)
                    self.assertTrue(report["passed"], report)

    def test_multi_block_nhwc_highway_inference_training_and_recompute(self):
        from models.converse_usrnet import MultiConverseBlockAlphaVariant

        torch.manual_seed(6971)
        body = MultiConverseBlockAlphaVariant(
            in_channels=64, num_blocks=3, kernel_size=3, scale=1, padding=2, padding_mode="circular"
        ).cuda()
        with torch.no_grad():
            for blk in body.m_body:
                blk.alpha1.normal_(0, 0.2)
                blk.alpha2.normal_(0, 0.2)
        for m in body.modules():
            if hasattr(m, "backend"):
                m.backend = "cuda"

        g = torch.Generator(device="cuda").manual_seed(6972)
        x_raw = torch.randn((4, 64, 32, 32), generator=g, device="cuda")
        up = torch.randn_like(x_raw)

        with patch.dict(os.environ, {"CONVERSE2D_PERIPHERAL_FUSION": "0"}):
            with torch.no_grad():
                y_inf_ref = body(x_raw)
            x_ref = x_raw.clone().requires_grad_(True)
            y_ref = body(x_ref)
            grads_ref = torch.autograd.grad(y_ref, (x_ref, *body.parameters()), up)

        # Inference single-slab & multi-slab
        for budget in ("0", "0.06"):
            with torch.no_grad(), patch.dict(os.environ, {"CONVERSE2D_L2_SLAB_BUDGET": budget}):
                y_inf = body(x_raw)
            torch.testing.assert_close(y_inf, y_inf_ref, atol=3e-5, rtol=3e-5)

        # Training recompute none == ffn == full bitwise identical, matching unfused ref
        for budget in ("0", "0.06"):
            outs = {}
            for mode in ("none", "ffn", "full"):
                with patch.dict(os.environ, {
                    "CONVERSE2D_L2_SLAB_BUDGET": budget,
                    "CONVERSE2D_PERIPHERAL_RECOMPUTE": mode,
                }):
                    xt = x_raw.clone().requires_grad_(True)
                    yt = body(xt)
                    gt = torch.autograd.grad(yt, (xt, *body.parameters()), up)
                    outs[mode] = (yt, *gt)
                    torch.testing.assert_close(yt, y_ref, atol=5e-5, rtol=5e-5)
                    for a, b in zip(gt, grads_ref):
                        torch.testing.assert_close(a, b, atol=5e-4, rtol=3e-4)
            for mode in ("ffn", "full"):
                for a, b in zip(outs[mode], outs["none"]):
                    self.assert_bytes_equal(a, b, f"multi_highway budget={budget} recompute={mode}")

        # Higher-order create_graph=True fallback
        x_ho = x_raw[:1, :, :16, :16].clone().requires_grad_(True)
        y_ho = body(x_ho)
        g1 = torch.autograd.grad(y_ho.square().mean(), (x_ho, body.m_body[0].alpha1), create_graph=True)
        g2 = torch.autograd.grad(sum(v.square().mean() for v in g1), (x_ho, body.m_body[0].alpha1))
        for t in g2:
            self.assertTrue(torch.isfinite(t).all().item())

        # Hook registration cleanly falls back so hooks fire
        seen = []
        handle = body.m_body[1].register_forward_hook(lambda m, i, o: seen.append(o.shape))
        try:
            with torch.no_grad():
                y_hook = body(x_raw[:1])
            self.assertEqual(seen, [y_hook.shape])
        finally:
            handle.remove()


if __name__ == "__main__":
    unittest.main(verbosity=2)
