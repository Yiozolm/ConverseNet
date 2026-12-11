"""Unit tests for LoopHalf (plane-scaled __half2 SMEM) and padded ColumnFloat s=1 kernels."""
import os
import unittest
from unittest.mock import patch

import torch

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


class PaddedLargeS1PolicyCPU(ExtensionTestCase):
    def test_cuda_graph_signature_tracks_scaled_spectrum_env(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph

        model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend="pytorch").eval()
        runner = USRNetCUDAGraph(model)
        try:
            dev = torch.device("cpu")
            with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "0"}):
                sig_off = runner._model_signature(dev)[0]
            with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "1"}):
                sig_on = runner._model_signature(dev)[0]
            self.assertNotEqual(sig_off, sig_on)
        finally:
            runner.clear()


class PaddedLargeS1CUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_AMP_MODE": "off",
            "CONVERSE2D_AMP_DTYPE": "auto",
            "CONVERSE2D_SCALED_SPECTRUM": "1",
        })
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(torch.ops.converse2d._set_mixed_io, None)
        self.addCleanup(torch.ops.converse2d.clear_cache)

    def test_loop_half_192_and_column_float_252_accuracy(self):
        from models.util_converse import Converse2D

        dtypes = [("fp16", torch.float16, 4e-3)]
        if _has_bf16():
            dtypes.append(("bf16", torch.bfloat16, 2.5e-2))

        cases = [
            # (H0, W0, pad, pmode, K)
            (192, 192, 2, "circular", 5),
            (192, 192, 2, "replicate", 5),
            (192, 192, 2, "reflect", 5),
            (192, 192, 2, "constant", 3),
            (196, 196, 2, "circular", 7),
            (252, 252, 2, "circular", 5),
            (252, 252, 2, "replicate", 5),
        ]
        with torch.inference_mode():
            for H0, W0, pad, pmode, K in cases:
                g = torch.Generator(device="cuda").manual_seed(9400 + H0 + K)
                B, C = 2, 32
                x32 = torch.randn((B, C, H0, W0), generator=g, device="cuda")
                mod = Converse2D(C, C, K, scale=1, padding=pad, padding_mode=pmode, backend="cuda").cuda()
                with torch.no_grad():
                    w = torch.softmax(torch.randn((1, C, K * K), generator=g, device="cuda"), dim=-1).view(1, C, K, K)
                    mod.weight.copy_(w)
                    mod.bias.zero_()
                y_ref = mod(x32)

                with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io", "CONVERSE2D_SCALED_SPECTRUM": "1"}):
                    for dt_name, dt, tol in dtypes:
                        with self.subTest(H0=H0, pmode=pmode, K=K, dtype=dt_name):
                            yl = mod(x32.to(dt))
                            self.assertEqual(yl.dtype, dt)
                            self.assertTrue(torch.isfinite(yl).all().item())
                            self.assertLess(_rel_l2(yl, y_ref), tol)

    def test_weak_lambda_auto_protection_and_extreme_bf16_scale(self):
        from models.util_converse import Converse2D

        # Weak regularization (min_lambda ~ 1e-8 < 1e-5): LoopHalf must auto-skip
        # so FP16 spectrum quantization never amplifies small denominators.
        g = torch.Generator(device="cuda").manual_seed(9501)
        x32 = torch.randn((2, 16, 192, 192), generator=g, device="cuda")
        mod = Converse2D(16, 16, 5, scale=1, padding=2, padding_mode="circular", eps=1e-8, backend="cuda").cuda()
        with torch.no_grad():
            mod.weight.copy_(torch.softmax(torch.randn((1, 16, 25), generator=g, device="cuda"), dim=-1).view(1, 16, 5, 5))
            mod.bias.fill_(-40.0)
        with torch.inference_mode():
            y_ref = mod(x32)
            with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io", "CONVERSE2D_SCALED_SPECTRUM": "1"}):
                y_fp16 = mod(x32.to(torch.float16))
            self.assertTrue(torch.isfinite(y_fp16).all().item())
            self.assertLess(_rel_l2(y_fp16, y_ref), 1.5e-2)

            # Extreme BF16 amplitude (65536x) exceeds FP16 max (65504) if unscaled;
            # power-of-2 plane scaling must keep output finite and accurate.
            if _has_bf16():
                mod_norm = Converse2D(16, 16, 5, scale=1, padding=2, padding_mode="circular", eps=1e-5, backend="cuda").cuda()
                with torch.no_grad():
                    mod_norm.weight.copy_(mod.weight)
                    mod_norm.bias.zero_()
                x_huge = x32 * 65536.0
                y_huge_ref = mod_norm(x_huge)
                with patch.dict(os.environ, {"CONVERSE2D_AMP_MODE": "io", "CONVERSE2D_SCALED_SPECTRUM": "1"}):
                    y_huge_bf16 = mod_norm(x_huge.to(torch.bfloat16))
                self.assertTrue(torch.isfinite(y_huge_bf16).all().item())
                self.assertLess(_rel_l2(y_huge_bf16, y_huge_ref), 2.5e-2)

    def test_usrnet_192_cuda_graph_capture_and_replay(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph

        torch.manual_seed(9601)
        model = ConverseUSRNet(num_iterations=1, in_channels=64, num_blocks=2, backend="cuda", variant="v7").cuda().eval()
        runner = USRNetCUDAGraph(model, warmup=2)
        g = torch.Generator(device="cuda").manual_seed(9602)
        lr = torch.rand((1, 3, 192, 192), generator=g, device="cuda")
        ker = torch.softmax(torch.randn((1, 1, 49), generator=g, device="cuda"), dim=-1).view(1, 1, 7, 7)

        try:
            with torch.inference_mode():
                y_fp32 = model(lr, ker, 1)
                with patch.dict(os.environ, {
                    "CONVERSE2D_AMP_MODE": "branch",
                    "CONVERSE2D_AMP_DTYPE": "fp16",
                    "CONVERSE2D_SCALED_SPECTRUM": "1",
                }):
                    y_eager = model(lr, ker, 1)
                    y_graph = runner(lr, ker, 1)
                self.assertTrue(torch.equal(y_graph, y_eager))
                self.assertLess(_rel_l2(y_graph, y_fp32), 5e-3)
        finally:
            runner.clear()


if __name__ == "__main__":
    unittest.main(verbosity=2)
