"""Regression tests for the unified analytical s in {2, 3} alias inference cost model."""
import os
import time
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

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


class AliasCostModelCUDA(CUDATestCase):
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
            # (B, C, H, W, scale, nearest, kh)
            (2, 16, 64, 64, 2, False, 3),
            (2, 16, 64, 64, 2, True, 3),
            (2, 32, 128, 128, 2, False, 5),
            (2, 32, 128, 128, 2, True, 5),
            (2, 32, 256, 256, 2, False, 3),
            (2, 32, 256, 256, 2, True, 7),
            (2, 16, 100, 100, 2, False, 3),   # non-row_tma Ws=200
            (2, 32, 128, 128, 3, False, 3),
            (2, 32, 128, 128, 3, True, 5),
            (2, 16, 96, 128, 3, True, 3),     # rectangular Hs=288, Ws=384
            (2, 16, 100, 100, 3, True, 3),    # factorized non-row_tma Hs=300
        ]
        for B, C, H, W, scale, nearest, kh in cases:
            g = torch.Generator(device="cuda").manual_seed(6400 + scale * 131 + H * 17 + W + kh + int(nearest))
            x32 = torch.randn((B, C, H, W), device="cuda", generator=g)
            x032 = None if nearest else torch.randn((B, C, H * scale, W * scale), device="cuda", generator=g)
            w = torch.randn((1, C, kh * kh), device="cuda", generator=g).softmax(-1).view(1, C, kh, kh)
            w = torch.nn.Parameter(w)
            b = torch.nn.Parameter(torch.zeros((1, C, 1, 1), device="cuda"))
            for dt in dtypes:
                with self.subTest(B=B, C=C, H=H, W=W, scale=scale, nearest=nearest, kh=kh, dtype=dt):
                    x = x32.to(dt)
                    x0 = None if nearest else x032.to(dt)
                    path, chunk, _, pred_us = ops._plan_alias_mixed(
                        0, B, C, H, W, scale, nearest, kh, dt, False, True)
                    self.assertIn(path, ("alias_col_float", "alias_col_half"))
                    self.assertGreater(chunk, 0)
                    self.assertLessEqual(chunk, B * C)
                    self.assertGreater(pred_us, 0.0)

                    call = (lambda: ops._nearest_forward(x, w, b, scale, 1e-5, "v7")) if nearest \
                        else (lambda: ops.forward(x, x0, w, b, scale, 1e-5, "v7"))
                    actual, names = _profile_kernels(call)
                    self.assertEqual(actual.dtype, dt)
                    if path == "alias_col_half":
                        self.assertTrue(any("alias_column_half" in n for n in names), sorted(names))
                    else:
                        self.assertFalse(any("alias_column_half" in n for n in names), sorted(names))
                        self.assertTrue(
                            any(("alias_column" in n or "alias_nearest_column" in n) for n in names),
                            sorted(names),
                        )

                    x_ref = x.double()
                    x0_ref = F.interpolate(x_ref, scale_factor=scale, mode="nearest") if nearest else x0.double()
                    y_ref = converse2d_reference(x_ref, x0_ref, w.double(), b.double(), scale, 1e-5)
                    metrics = error_metrics(actual, y_ref)
                    self.assertTrue(metrics["finite"], metrics)
                    self.assertLess(metrics["rel_l2"], 2e-3 if dt == torch.float16 else 5e-3, metrics)

    @torch.no_grad()
    def test_graph_capture_disables_persistence_and_matches_eager(self):
        ops = torch.ops.converse2d
        cases = [
            (2, 32, 100, 100, 2, False, 3),
            (2, 32, 256, 256, 2, False, 5),
            (2, 32, 256, 256, 2, True, 5),
            (2, 32, 128, 128, 3, False, 3),
            (2, 32, 128, 128, 3, True, 3),
        ]
        for B, C, H, W, scale, nearest, kh in cases:
            with self.subTest(H=H, W=W, scale=scale, nearest=nearest):
                path_e, chunk_e, _, _ = ops._plan_alias_mixed(
                    0, B, C, H, W, scale, nearest, kh, torch.float16, False, True)
                path_g, chunk_g, persist_g, _ = ops._plan_alias_mixed(
                    0, B, C, H, W, scale, nearest, kh, torch.float16, True, True)
                self.assertEqual((path_g, chunk_g), (path_e, chunk_e))
                self.assertFalse(persist_g)
                self.assertGreater(chunk_g, 0)

                g = torch.Generator(device="cuda").manual_seed(8100 + scale * 97 + H + int(nearest))
                x = torch.randn((B, C, H, W), device="cuda", generator=g).half()
                x0 = None if nearest else torch.randn((B, C, H * scale, W * scale), device="cuda", generator=g).half()
                w = torch.nn.Parameter(torch.randn((1, C, kh * kh), device="cuda", generator=g).softmax(-1).view(1, C, kh, kh))
                b = torch.nn.Parameter(torch.zeros((1, C, 1, 1), device="cuda"))
                call = (lambda: ops._nearest_forward(x, w, b, scale, 1e-5, "v7")) if nearest \
                    else (lambda: ops.forward(x, x0, w, b, scale, 1e-5, "v7"))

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
                self.assertTrue(torch.equal(captured, eager), (H, W, scale, nearest, path_g))
                graph.reset()
                del owned

    @torch.no_grad()
    def test_scaled_mode_safety_and_env_cache_isolation(self):
        ops = torch.ops.converse2d
        # Off mode must never select scaled spectrum paths.
        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "0"}):
            for H, scale, nearest in ((256, 2, False), (256, 2, True), (128, 3, False), (128, 3, True)):
                path, _, _, _ = ops._plan_alias_mixed(0, 2, 64, H, H, scale, nearest, 5, torch.float16, False, True)
                self.assertEqual(path, "alias_col_float")

        # Unsafe lambda must suppress scaled paths even under force.
        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "force"}):
            for H, scale, nearest in ((256, 2, False), (256, 2, True), (128, 3, False), (128, 3, True)):
                path, _, _, _ = ops._plan_alias_mixed(0, 2, 64, H, H, scale, nearest, 5, torch.float16, False, False)
                self.assertEqual(path, "alias_col_float")

        # Dynamic env flips must not return stale cached plans.
        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "0"}):
            p_off, _, _, _ = ops._plan_alias_mixed(0, 2, 32, 256, 256, 2, False, 5, torch.float16, False, True)
        with patch.dict(os.environ, {"CONVERSE2D_SCALED_SPECTRUM": "force"}):
            p_force, _, _, _ = ops._plan_alias_mixed(0, 2, 32, 256, 256, 2, False, 5, torch.float16, False, True)
        self.assertEqual(p_off, "alias_col_float")
        self.assertEqual(p_force, "alias_col_half")

        # Uncompiled alias height must return fallback cleanly.
        p_fb, _, _, _ = ops._plan_alias_mixed(0, 1, 8, 53, 53, 2, True, 3, torch.float16, False, True)
        self.assertEqual(p_fb, "fallback")

    @torch.no_grad()
    def test_monotonicity_and_steady_state_cache_speed(self):
        ops = torch.ops.converse2d
        preds = []
        for B in (1, 2, 4, 8):
            _, _, _, us = ops._plan_alias_mixed(0, B, 64, 256, 256, 2, True, 5, torch.float16, False, True)
            preds.append(us)
        self.assertEqual(preds, sorted(preds))
        self.assertGreater(preds[-1], preds[0] * 3.0)

        ops._plan_alias_mixed(0, 2, 64, 256, 256, 2, True, 5, torch.float16, False, True)
        t0 = time.perf_counter()
        for _ in range(500):
            ops._plan_alias_mixed(0, 2, 64, 256, 256, 2, True, 5, torch.float16, False, True)
        avg_us = (time.perf_counter() - t0) * 1e6 / 500.0
        self.assertLess(avg_us, 100.0, f"Cached alias planner too slow: {avg_us:.1f} us/call")


if __name__ == "__main__":
    unittest.main(verbosity=2)
