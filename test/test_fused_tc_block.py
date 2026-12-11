"""Unit tests for fused Tensor Core inference ops (Pre, Post, FlashFFN, PostFfn)."""
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from support import CUDATestCase, ExtensionTestCase


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    ad = a.detach().double()
    bd = b.detach().double()
    return float((ad - bd).norm() / bd.norm().clamp_min(1e-30))


def _device_cc() -> int:
    maj, minr = torch.cuda.get_device_capability(0)
    return maj * 10 + minr


def _has_bf16() -> bool:
    return _device_cc() >= 80


class FusedTCBlockPolicyCPU(ExtensionTestCase):
    def test_env_policy_and_graph_signature(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph
        from models.util_converse import _fused_tc_block_policy

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CONVERSE2D_FUSED_TC_BLOCK", None)
            self.assertEqual(_fused_tc_block_policy(), "auto")
        for raw, expected in (("auto", "auto"), ("1", "on"), ("on", "on"), ("0", "off"), ("off", "off")):
            with patch.dict(os.environ, {"CONVERSE2D_FUSED_TC_BLOCK": raw}):
                self.assertEqual(_fused_tc_block_policy(), expected)
        with patch.dict(os.environ, {"CONVERSE2D_FUSED_TC_BLOCK": "bogus"}):
            with self.assertRaises(ValueError):
                _fused_tc_block_policy()

        model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="pytorch").eval()
        runner = USRNetCUDAGraph(model)
        try:
            dev = torch.device("cpu")
            with patch.dict(os.environ, {"CONVERSE2D_FUSED_TC_BLOCK": "off"}):
                sig_off = runner._model_signature(dev)[0]
            with patch.dict(os.environ, {"CONVERSE2D_FUSED_TC_BLOCK": "on"}):
                sig_on = runner._model_signature(dev)[0]
            self.assertNotEqual(sig_off, sig_on)
        finally:
            runner.clear()


class FusedTCBlockCUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_PERIPHERAL_FUSION": "1",
            "CONVERSE2D_AMP_MODE": "off",
            "CONVERSE2D_AMP_DTYPE": "auto",
            "CONVERSE2D_FUSED_TC_BLOCK": "auto",
        })
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(torch.ops.converse2d._set_mixed_io, None)
        self.addCleanup(torch.ops.converse2d.clear_cache)

    def test_requires_mixed_io_gate(self):
        ops = torch.ops.converse2d
        x = torch.randn((32, 64), device="cuda", dtype=torch.float32)
        ln_w = torch.ones(64, device="cuda")
        ln_b = torch.zeros(64, device="cuda")
        w1 = torch.randn((128, 64), device="cuda", dtype=torch.float16)
        b1 = torch.zeros(128, device="cuda")
        with self.assertRaisesRegex(RuntimeError, "mixed I/O"):
            ops._fused_conv1_pre_tc_fwd(x, ln_w, ln_b, w1, b1, 1, 4, 8, 1e-5, torch.float16, True)

    def test_pre_post_ffn_postffn_accuracy_shapes_and_dtypes(self):
        ops = torch.ops.converse2d
        dtypes = [(torch.float16, 4e-3)]
        if _has_bf16():
            dtypes.append((torch.bfloat16, 2.5e-2))

        with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "branch"}), torch.inference_mode():
            for C in (64, 128, 192):
                for B, H, W in ((1, 31, 37), (2, 32, 32)):
                    g = torch.Generator(device="cuda").manual_seed(9100 + C + H * 3 + B)
                    x32 = torch.randn((B * H * W, C), generator=g, device="cuda")
                    ln1_w = torch.randn(C, generator=g, device="cuda") * 0.2 + 1.0
                    ln1_b = torch.randn(C, generator=g, device="cuda") * 0.1
                    ln2_w = torch.randn(C, generator=g, device="cuda") * 0.2 + 1.0
                    ln2_b = torch.randn(C, generator=g, device="cuda") * 0.1
                    w1_1 = torch.randn((2 * C, C), generator=g, device="cuda") * (C ** -0.5)
                    b1_1 = torch.randn(2 * C, generator=g, device="cuda") * 0.1
                    w1_2 = torch.randn((C, 2 * C), generator=g, device="cuda") * ((2 * C) ** -0.5)
                    b1_2 = torch.randn(C, generator=g, device="cuda") * 0.1
                    w2_1 = torch.randn((2 * C, C), generator=g, device="cuda") * (C ** -0.5)
                    b2_1 = torch.randn(2 * C, generator=g, device="cuda") * 0.1
                    w2_2 = torch.randn((C, 2 * C), generator=g, device="cuda") * ((2 * C) ** -0.5)
                    b2_2 = torch.randn(C, generator=g, device="cuda") * 0.1
                    alpha1 = torch.randn((1, C, 1, 1), generator=g, device="cuda") * 0.2
                    alpha2 = torch.randn((1, C, 1, 1), generator=g, device="cuda") * 0.2
                    y_nchw_32 = torch.randn((B, 2 * C, H, W), generator=g, device="cuda")

                    # FP64 references
                    x64 = x32.double()
                    pre_ref = F.gelu(
                        F.linear(F.layer_norm(x64, (C,), ln1_w.double(), ln1_b.double(), 1e-5),
                                 w1_1.double(), b1_1.double())
                    ).view(B, H, W, 2 * C).permute(0, 3, 1, 2).contiguous()

                    y64_nhwc = F.gelu(y_nchw_32.double().permute(0, 2, 3, 1).contiguous().view(-1, 2 * C))
                    post_ref = x64 + alpha1.double().view(1, C) * F.linear(y64_nhwc, w1_2.double(), b1_2.double())

                    ffn_h64 = F.gelu(
                        F.linear(F.layer_norm(post_ref, (C,), ln2_w.double(), ln2_b.double(), 1e-5),
                                 w2_1.double(), b2_1.double())
                    )
                    ffn_ref = post_ref + alpha2.double().view(1, C) * F.linear(ffn_h64, w2_2.double(), b2_2.double())
                    ffn_nchw_ref = ffn_ref.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

                    for low_dt, tol in dtypes:
                        for res_dt in (torch.float32, low_dt):
                            with self.subTest(C=C, shape=(B, H, W), low=low_dt, res=res_dt):
                                x_in = x32.to(res_dt)
                                pre_out = ops._fused_conv1_pre_tc_fwd(
                                    x_in, ln1_w, ln1_b, w1_1.to(low_dt), b1_1, B, H, W, 1e-5, low_dt, True)
                                self.assertEqual(pre_out.dtype, low_dt)
                                self.assertEqual(tuple(pre_out.shape), (B, 2 * C, H, W))
                                self.assertLess(_rel_l2(pre_out, pre_ref), tol)

                                post_out = ops._fused_conv1_post_tc_fwd(
                                    y_nchw_32.to(low_dt), x_in, w1_2.to(low_dt), b1_2, alpha1, B, H, W)
                                self.assertEqual(post_out.dtype, res_dt)
                                self.assertLess(_rel_l2(post_out, post_ref), tol)

                                ffn_out = ops._fused_ffn_tc_fwd(
                                    post_out, ln2_w, ln2_b, w2_1.to(low_dt), b2_1,
                                    w2_2.to(low_dt), b2_2, alpha2, 1e-5, low_dt, None, B, H, W, -1)
                                self.assertEqual(ffn_out.dtype, res_dt)
                                self.assertLess(_rel_l2(ffn_out, ffn_ref), tol * 1.5)

                                out_buf = torch.empty((B, C, H, W), device="cuda", dtype=res_dt)
                                ffn_nchw = ops._fused_ffn_tc_fwd(
                                    post_out, ln2_w, ln2_b, w2_1.to(low_dt), b2_1,
                                    w2_2.to(low_dt), b2_2, alpha2, 1e-5, low_dt, out_buf, B, H, W, -1)
                                self.assertEqual(ffn_nchw.data_ptr(), out_buf.data_ptr())
                                self.assertLess(_rel_l2(ffn_nchw, ffn_nchw_ref), tol * 1.5)

                                if C == 64:
                                    mega_buf = torch.empty((B, C, H, W), device="cuda", dtype=res_dt)
                                    mega_out = ops._fused_post_ffn_tc_fwd(
                                        y_nchw_32.to(low_dt), x_in, w1_2.to(low_dt), b1_2, alpha1,
                                        ln2_w, ln2_b, w2_1.to(low_dt), b2_1, w2_2.to(low_dt), b2_2,
                                        alpha2, 1e-5, low_dt, mega_buf, B, H, W, -1)
                                    self.assertLess(_rel_l2(mega_out, ffn_nchw_ref), tol * 1.5)

    def test_converse_block_and_usrnet_cuda_graph_parity(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph

        torch.manual_seed(9201)
        model = ConverseUSRNet(num_iterations=2, in_channels=64, num_blocks=2, backend="cuda", variant="v7").cuda().eval()
        runner = USRNetCUDAGraph(model, warmup=2)
        g = torch.Generator(device="cuda").manual_seed(9202)
        lr = torch.rand((2, 3, 32, 32), generator=g, device="cuda")
        ker = torch.softmax(torch.randn((2, 1, 49), generator=g, device="cuda"), dim=-1).view(2, 1, 7, 7)

        try:
            with torch.inference_mode():
                y_fp32 = model(lr, ker, 3)
                modes = [("branch", "fp16", 5e-3), ("full", "fp16", 2e-2)]
                if _has_bf16():
                    modes.append(("branch", "bf16", 2.5e-2))
                for mode, dt_str, tol in modes:
                    with self.subTest(mode=mode, dtype=dt_str):
                        with patch.dict(os.environ, {
                            "CONVERSE2D_AMP_MODE": mode,
                            "CONVERSE2D_AMP_DTYPE": dt_str,
                            "CONVERSE2D_FUSED_TC_BLOCK": "off",
                        }):
                            y_unfused = model(lr, ker, 3)
                        with patch.dict(os.environ, {
                            "CONVERSE2D_AMP_MODE": mode,
                            "CONVERSE2D_AMP_DTYPE": dt_str,
                            "CONVERSE2D_FUSED_TC_BLOCK": "on",
                        }):
                            y_fused_eager = model(lr, ker, 3)
                            y_fused_graph = runner(lr, ker, 3)
                        self.assertTrue(torch.equal(y_fused_graph, y_fused_eager))
                        self.assertLess(_rel_l2(y_fused_eager, y_fp32), tol)
                        self.assertLess(_rel_l2(y_fused_eager, y_unfused), tol)
        finally:
            runner.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
