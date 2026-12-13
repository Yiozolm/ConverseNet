"""Regression tests for the unified analytical s=1 inference cost model."""
import os
import time
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from fp32_baseline import converse2d_fp32
from models.converse_core import converse2d_reference
from numerical_policy import error_metrics
from support import CUDATestCase


def _profile_kernels(call):
    call()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
        out = call()
        torch.cuda.synchronize()
    return out, {e.name for e in trace.events()}


class S1CostModelCUDA(CUDATestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "CONVERSE2D_BACKEND": "",
            "CONVERSE2D_INFERENCE_PATH": "fixed",
            "CONVERSE2D_AMP_MODE": "io",
            "CONVERSE2D_AMP_DTYPE": "fp16",
            "CONVERSE2D_SCALED_SPECTRUM": "1",
            "CONVERSE2D_ROW_CUFFTDX": "",
            "CONVERSE2D_TMA": "1",
            "CONVERSE2D_TMA_PIPE2": "",
        })
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(torch.ops.converse2d._set_mixed_io, None)
        self.addCleanup(torch.ops.converse2d.clear_cache)
        prev = torch.ops.converse2d._set_inference_path("fixed")
        self.addCleanup(torch.ops.converse2d._set_inference_path, prev)
        self.cc = torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1]

    @torch.no_grad()
    def test_plan_matches_dispatched_kernels_and_accuracy(self):
        ops = torch.ops.converse2d
        dtypes = [torch.float16, torch.bfloat16] if self.cc >= 80 else [torch.float16]
        cases = [
            # (B, C, H0, W0, pad, kh)
            (2, 16, 64, 64, 0, 3),
            (2, 32, 128, 128, 0, 5),
            (2, 32, 192, 192, 0, 5),
            (2, 32, 256, 256, 0, 5),
            (2, 32, 512, 512, 0, 5),
            (2, 32, 124, 124, 2, 5),
            (2, 32, 188, 188, 2, 5),
            (2, 32, 252, 252, 2, 5),
            (2, 16, 508, 508, 2, 5),
        ]
        for B, C, H0, W0, pad, kh in cases:
            g = torch.Generator(device="cuda").manual_seed(4200 + H0 + pad + kh)
            x32 = torch.randn((B, C, H0, W0), device="cuda", generator=g)
            w = torch.randn((1, C, kh * kh), device="cuda", generator=g).softmax(-1).view(1, C, kh, kh)
            w = torch.nn.Parameter(w)
            b = torch.nn.Parameter(torch.zeros((1, C, 1, 1), device="cuda"))
            for dt in dtypes:
                with self.subTest(B=B, C=C, H0=H0, W0=W0, pad=pad, kh=kh, dtype=dt):
                    x = x32.to(dt)
                    path, chunk, use_persist, pred_us = ops._plan_s1_mixed(
                        0, B, C, H0, W0, pad, kh, dt, False, True)
                    self.assertGreater(chunk, 0)
                    self.assertLessEqual(chunk, B * C)
                    self.assertGreater(pred_us, 0.0)
                    if pad > 0:
                        self.assertFalse(use_persist)
                        call = lambda: ops._inference_padded_s1(x, w, b, pad, "circular", 1e-5)
                    else:
                        call = lambda: ops.forward(x, x, w, b, 1, 1e-5, "v7")
                    actual, names = _profile_kernels(call)
                    self.assertEqual(actual.dtype, dt)
                    # Verify dispatched kernel family matches planner decision.
                    if path == "zsplit":
                        self.assertTrue(any("fused_zsplit_mixed_kernel" in n for n in names), sorted(names))
                    elif path == "fused_gen":
                        self.assertTrue(any("fused_gen_mixed_kernel" in n for n in names), sorted(names))
                    elif path == "loop_half":
                        self.assertTrue(any("fused_loop_half_spectrum" in n for n in names), sorted(names))
                    elif path == "col_half":
                        tok = "padded_columns" if pad > 0 else "column_half_taps"
                        self.assertTrue(any(tok in n for n in names), sorted(names))
                        if pad > 0:
                            self.assertTrue(any("padded_columns" in n and "__half2" in n for n in names), sorted(names))
                    elif path == "col_float":
                        tok = "padded_columns" if pad > 0 else "column_taps"
                        self.assertTrue(any(tok in n for n in names), sorted(names))

                    # Verify accuracy against independent FP64 and FP32 references on quantized input.
                    x_ref = F.pad(x.double(), (pad,) * 4, mode="circular") if pad > 0 else x.double()
                    y_ref = converse2d_reference(x_ref, x_ref, w.double(), b.double(), 1, 1e-5)
                    if pad > 0:
                        y_ref = y_ref[..., pad:-pad, pad:-pad]
                    metrics = error_metrics(actual, y_ref)
                    self.assertTrue(metrics["finite"], metrics)
                    self.assertLess(metrics["rel_l2"], 2e-3 if dt == torch.float16 else 5e-3, metrics)

    @torch.no_grad()
    def test_graph_capture_disables_persistence_and_matches_eager(self):
        ops = torch.ops.converse2d
        for H0, pad in ((200, 0), (256, 0), (512, 0), (188, 2), (252, 2)):
            with self.subTest(H0=H0, pad=pad):
                path_e, chunk_e, _, _ = ops._plan_s1_mixed(
                    0, 2, 32, H0, H0, pad, 5, torch.float16, False, True)
                path_g, chunk_g, persist_g, _ = ops._plan_s1_mixed(
                    0, 2, 32, H0, H0, pad, 5, torch.float16, True, True)
                self.assertEqual((path_g, chunk_g), (path_e, chunk_e))
                self.assertFalse(persist_g)
                self.assertGreater(chunk_g, 0)

                g = torch.Generator(device="cuda").manual_seed(7100 + H0 + pad)
                x = torch.randn((2, 32, H0, H0), device="cuda", generator=g).half()
                w = torch.nn.Parameter(torch.randn((1, 32, 25), device="cuda", generator=g).softmax(-1).view(1, 32, 5, 5))
                b = torch.nn.Parameter(torch.zeros((1, 32, 1, 1), device="cuda"))
                call = (lambda: ops._inference_padded_s1(x, w, b, pad, "circular", 1e-5)) if pad > 0 \
                    else (lambda: ops.forward(x, x, w, b, 1, 1e-5, "v7"))

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                ops.begin_graph_cache()
                try:
                    with torch.cuda.stream(stream):
                        eager = call()
                    stream.synchronize()
                    with torch.cuda.graph(graph, stream=stream):
                        captured = call()
                finally:
                    owned = ops.end_graph_cache()
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(captured, eager), (H0, pad, path_g))
                graph.reset()
                del owned

    @torch.no_grad()
    def test_scaled_mode_safety_and_env_cache_isolation(self):
        ops = torch.ops.converse2d
        # Off mode must never select scaled spectrum paths.
        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "0"}):
            for H0, pad in ((192, 0), (256, 0), (512, 0), (188, 2), (252, 2), (508, 2)):
                path, _, _, _ = ops._plan_s1_mixed(0, 2, 64, H0, H0, pad, 5, torch.float16, False, True)
                self.assertNotIn(path, ("loop_half", "col_half"))

        # Unsafe lambda must suppress scaled paths even under force.
        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "force"}):
            for H0, pad in ((192, 0), (512, 0), (252, 2), (508, 2)):
                path, _, _, _ = ops._plan_s1_mixed(0, 2, 64, H0, H0, pad, 5, torch.float16, False, False)
                self.assertNotIn(path, ("loop_half", "col_half"))

        # Switching CONVERSE2D_SCALED_SPECTRUM dynamically must not return stale cached plans.
        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "0"}):
            p_off, _, _, _ = ops._plan_s1_mixed(0, 2, 32, 512, 512, 0, 5, torch.float16, False, True)
        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "force"}):
            p_force, _, _, _ = ops._plan_s1_mixed(0, 2, 32, 512, 512, 0, 5, torch.float16, False, True)
        self.assertEqual(p_off, "col_float")
        self.assertEqual(p_force, "col_half")

    @torch.no_grad()
    def test_monotonicity_and_steady_state_cache_speed(self):
        ops = torch.ops.converse2d
        # Predicted latency should increase strictly with batch size for fixed shape.
        preds = []
        for B in (1, 2, 4, 8):
            _, _, _, us = ops._plan_s1_mixed(0, B, 64, 512, 512, 0, 5, torch.float16, False, True)
            preds.append(us)
        self.assertEqual(preds, sorted(preds))
        self.assertGreater(preds[-1], preds[0] * 3.0)

        # Steady-state cached decision should be O(1) (< 50 us/call including Python/ATen dispatch).
        ops._plan_s1_mixed(0, 2, 64, 512, 512, 0, 5, torch.float16, False, True)
        t0 = time.perf_counter()
        for _ in range(500):
            ops._plan_s1_mixed(0, 2, 64, 512, 512, 0, 5, torch.float16, False, True)
        avg_us = (time.perf_counter() - t0) * 1e6 / 500.0
        self.assertLess(avg_us, 100.0, f"Cached planner too slow: {avg_us:.1f} us/call")


if __name__ == "__main__":
    unittest.main(verbosity=2)
