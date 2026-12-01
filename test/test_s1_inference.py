"""s=1 CUDA inference pipeline: folded correction with an own inverse plan, and
the cuFFTDx fixed filter for the prior equal to x (inference_pipeline.h,
fixed_filter.h). Paths are compared against the frozen FP32 baseline and the
independent FP64 reference; byte checks protect caches, graphs and the exact
power-of-two fold."""
import unittest

import torch
from support import CUDATestCase, ExtensionTestCase, profiled
from fp32_baseline import converse2d_fp32
from models.converse_core import converse2d_reference
from numerical_policy import assert_budget

FUSED = ((36, 36), (64, 64), (96, 96), (100, 100), (128, 128))
COLUMN = ((96, 75), (128, 75), (256, 64), (512, 20), (1024, 9))


class path_scope:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.previous = torch.ops.converse2d._set_inference_path(self.name)

    def __exit__(self, *exc):
        torch.ops.converse2d._set_inference_path(self.previous)


def problem(b, c, h, w, *, kb=1, kc=None, k=3, seed=0, kind='softmax', weak=None):
    """x, weight, bias and eps on the CPU; values originate in FP32."""
    g = torch.Generator().manual_seed(4100 + seed + 7 * h + w + 31 * kb)
    kc = c if kc is None else kc
    x = torch.randn(b, c, h, w, generator=g)
    if kind == 'softmax':
        weight = torch.randn(kb, kc, k * k, generator=g).softmax(-1).reshape(kb, kc, k, k)
    elif kind == 'uniform':
        weight = torch.rand(kb, kc, k, k, generator=g) / (k * k)
    elif kind == 'delta':
        weight = torch.zeros(kb, kc, k, k)
        weight[..., k // 2, k // 2] = 1
    else:
        raise ValueError(kind)
    bias = torch.randn(1, c, 1, 1, generator=g) * .1
    eps = 1e-5
    if kind == 'softmax' and seed % 3 == 1:
        x.mul_(torch.logspace(-3, 3, w))  # dynamic range along the width
    if weak is not None:
        x.mul_(1e-5)
        weight.mul_(weak)
        bias.fill_(-40)
        eps = 1e-8
    return [x, weight, bias], eps


def parameters(raw, trainable=True):
    """CUDA copies; weight and bias as module parameters (trainable leaves)."""
    x, weight, bias = (v.cuda() for v in raw)
    return [x, weight.requires_grad_(trainable), bias.requires_grad_(trainable)]


def budgeted(test, actual, data, eps):
    x, weight, bias = (v.detach() for v in data)
    expected = converse2d_fp32(x.contiguous(), x.contiguous(), weight, bias.contiguous(), 1, eps)
    high = converse2d_reference(x.double(), x.double(), weight.double(), bias.double(), 1, eps)
    assert_budget(test, (actual,), (expected,), (high,), regime='weak' if eps < 1e-5 else 'normal')


def forward(data, eps, *, prior=None, mode=torch.no_grad):
    x, weight, bias = data
    with mode():
        return torch.ops.converse2d.forward(x, x if prior is None else prior, weight, bias, 1, eps)


class InferencePathCPU(ExtensionTestCase):
    def test_path_selection_round_trips_and_rejects_unknown_names(self):
        previous = torch.ops.converse2d._set_inference_path('legacy')
        try:
            self.assertEqual(torch.ops.converse2d._set_inference_path('folded'), 'legacy')
            with self.assertRaisesRegex(RuntimeError, 'inference path'):
                torch.ops.converse2d._set_inference_path('fast')
            self.assertEqual(torch.ops.converse2d._set_inference_path('fixed'), 'folded')
        finally:
            torch.ops.converse2d._set_inference_path(previous)


class FoldedInferenceCUDA(CUDATestCase):
    def tearDown(self):
        torch.ops.converse2d.clear_cache()

    def test_folded_path_matches_legacy_bytes(self):
        # The correction forms |FB|^2 with the cached spectrum's rounding; the
        # own C2R plan is admitted only if it reproduces ATen's irfft2; 1/N is
        # folded only where it is 2^-k. Every plane keeps the original bytes.
        planes = ((8, 16), (16, 16), (32, 64), (64, 32), (5, 7), (9, 7), (33, 35),
                  (50, 50), (100, 37), (1, 6))
        for h, w in planes:
            for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
                for weak in (None, 1e-6):
                    for shared in (False, True):
                        for mode in (torch.no_grad, torch.inference_mode):
                            with self.subTest(plane=(h, w), broadcast=(kb, kc), weak=weak,
                                              shared=shared, mode=mode.__name__):
                                raw, eps = problem(2, 3, h, w, kb=kb, kc=kc, k=min(3, h, w),
                                                   kind='uniform', weak=weak)
                                data = [v.cuda() for v in raw]
                                prior = None if shared else torch.randn_like(data[0])
                                with path_scope('legacy'):
                                    expected = forward(data, eps, prior=prior, mode=mode)
                                torch.ops.converse2d.clear_cache()
                                with path_scope('folded'):
                                    actual = forward(data, eps, prior=prior, mode=mode)
                                    again = forward(data, eps, prior=prior, mode=mode)
                                self.assert_bytes_equal(actual, expected, 'folded s=1 path')
                                self.assert_bytes_equal(again, expected, 'folded s=1 cache hit')

    def test_folded_inverse_is_routed_through_the_own_plan_or_aten(self):
        raw, eps = problem(2, 3, 32, 32, kind='uniform')
        data = [v.cuda() for v in raw]
        with path_scope('folded'):
            _, events = profiled(lambda: forward(data, eps))
        self.assertIn('aten::fft_rfft2', events)
        self.assertTrue('converse2d::irfft2_unnormalized' in events or 'aten::fft_irfft2' in events)


@unittest.skipUnless(CUDATestCase is not None, 'CUDA required')
class FixedFilterCUDA(CUDATestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.ops.converse2d._fixed_filter_kind(100, 100):
            raise unittest.SkipTest('extension built without cuFFTDx (nvidia-mathdx)')

    def tearDown(self):
        torch.ops.converse2d.clear_cache()

    def assert_fixed(self, call):
        # The fixed filter never runs ATen's rfft2.
        output, events = profiled(call)
        self.assertNotIn('aten::fft_rfft2', events)
        return output

    def test_compiled_planes(self):
        kind = torch.ops.converse2d._fixed_filter_kind
        for plane in FUSED:
            self.assertEqual(kind(*plane), 1, plane)
        for plane in COLUMN + ((100, 99), (1024, 2048), (2048, 64)):
            self.assertEqual(kind(*plane), 2, plane)
        for plane in ((37, 37), (50, 50), (128, 1), (132, 132), (4096, 64)):
            self.assertEqual(kind(*plane), 0, plane)

    def test_budgets_over_planes_broadcasts_and_regimes(self):
        for h, w in FUSED + COLUMN:
            torch.ops.converse2d.clear_cache()
            for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
                for seed, (kind, weak) in enumerate((('softmax', None), ('softmax', None),
                                                     ('uniform', None), ('delta', None),
                                                     ('uniform', 0.0), ('uniform', 1e-6),
                                                     ('uniform', 1e-3))):
                    with self.subTest(plane=(h, w), broadcast=(kb, kc), kind=kind, weak=weak):
                        raw, eps = problem(2, 3, h, w, kb=kb, kc=kc, seed=seed, kind=kind, weak=weak)
                        data = parameters(raw)
                        actual = self.assert_fixed(lambda: forward(data, eps))
                        budgeted(self, actual, data, eps)

    def test_kernel_sizes_layouts_and_contexts(self):
        for h, w in ((100, 100), (128, 75)):
            for k in (1, 2, 5, 7, 8):
                for layout in ('contiguous', 'strided', 'transpose'):
                    for mode in (torch.no_grad, torch.inference_mode):
                        with self.subTest(plane=(h, w), k=k, layout=layout, mode=mode.__name__):
                            raw, eps = problem(2, 3, h, w, k=k, seed=k)
                            data = parameters(raw)
                            if layout == 'strided':
                                data[0] = torch.stack((data[0], data[0]), -1)[..., 0]
                            elif layout == 'transpose':
                                data[0] = data[0].transpose(-1, -2).contiguous().transpose(-1, -2)
                            actual = self.assert_fixed(lambda: forward(data, eps, mode=mode))
                            budgeted(self, actual, data, eps)

    def test_ineligible_calls_keep_the_folded_path(self):
        cases = {'more than 64 taps': dict(k=9),
                 'arbitrary prior': dict(prior=True),
                 'unaligned input': dict(offset=True),
                 'kernels computed per call': dict(trainable=False)}
        for name, options in cases.items():
            with self.subTest(case=name):
                raw, eps = problem(2, 3, 100, 100, k=options.get('k', 3))
                data = parameters(raw, options.get('trainable', True))
                if options.get('offset'):
                    storage = torch.empty(data[0].numel() + 1, device='cuda')
                    shifted = storage[1:].view_as(data[0])
                    shifted.copy_(data[0])
                    data[0] = shifted
                    self.assertTrue(data[0].is_contiguous())
                prior = torch.randn_like(data[0]) if options.get('prior') else None
                output, events = profiled(lambda: forward(data, eps, prior=prior))
                self.assertIn('aten::fft_rfft2', events)
                if prior is None:
                    budgeted(self, output, data, eps)

    def test_frozen_grad_mode_keeps_the_original_arithmetic(self):
        raw, eps = problem(2, 3, 100, 100)
        data = parameters(raw, trainable=False)
        with path_scope('legacy'):
            expected = forward(data, eps, mode=torch.enable_grad)
        torch.ops.converse2d.clear_cache()
        actual, events = profiled(lambda: forward(data, eps, mode=torch.enable_grad))
        self.assertIn('aten::fft_rfft2', events)
        self.assert_bytes_equal(actual, expected, 'frozen GradMode')

    def test_transfer_cache_reuse_and_invalidation(self):
        for h, w in ((64, 64), (128, 75)):
            raw, eps = problem(2, 3, h, w, kind='uniform')
            data = parameters(raw)
            weight, bias = data[1], data[2]

            def fresh():
                torch.ops.converse2d.clear_cache()
                return forward(data, eps)

            for change in ('weight', 'bias', 'layout', 'negative'):
                with self.subTest(plane=(h, w), change=change):
                    torch.ops.converse2d.clear_cache()
                    old = forward(data, eps)
                    hit, events = profiled(lambda: forward(data, eps))
                    self.assertNotIn('aten::sigmoid', events)  # transfer function reused
                    self.assert_bytes_equal(hit, old, 'transfer cache hit')
                    with torch.no_grad():
                        if change == 'weight':
                            weight.mul_(1.5)
                        elif change == 'bias':
                            bias.add_(.25)
                        elif change == 'layout':
                            weight.data = weight.data.transpose(-1, -2)
                        else:
                            weight.data = torch._neg_view(weight.data)
                    changed = forward(data, eps)
                    self.assertFalse(torch.equal(changed, old))
                    self.assert_bytes_equal(changed, fresh(), f'{change} invalidation')
                    if change == 'negative':
                        weight.data = torch._neg_view(weight.data)

    def test_streams_and_modes_have_separate_entries(self):
        raw, eps = problem(2, 3, 100, 100)
        data = parameters(raw)
        expected = forward(data, eps)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            on_stream = forward(data, eps)
            inference = forward(data, eps, mode=torch.inference_mode)
        torch.cuda.current_stream().wait_stream(stream)
        self.assert_bytes_equal(on_stream, expected, 'side stream')
        self.assert_bytes_equal(inference, expected, 'inference_mode')

    def test_graph_scope_owns_the_transfer_function(self):
        for h, w in ((100, 100), (128, 75)):
            for k in (3, 4):
                with self.subTest(plane=(h, w), k=k):
                    raw, eps = problem(2, 3, h, w, k=k)
                    data = parameters(raw)
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    graph = torch.cuda.CUDAGraph()
                    torch.ops.converse2d.begin_graph_cache()
                    try:
                        with torch.cuda.stream(stream):
                            for _ in range(2):
                                forward(data, eps)
                        stream.synchronize()
                        with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
                            output = torch.ops.converse2d.forward(data[0], data[0], data[1], data[2], 1, eps)
                    finally:
                        owned = torch.ops.converse2d.end_graph_cache()
                    if k in (3, 5, 7):
                        taps = [t for t in owned if t.dtype == torch.complex64 and t.shape[-2:] == (w // 2 + 1, k)]
                        self.assertEqual(len(taps), 1)
                    else:
                        transfer = [t for t in owned if t.dtype == torch.complex64 and t.shape[-2:] == (w // 2 + 1, h)]
                        self.assertEqual(len(transfer), 1)
                    torch.ops.converse2d.clear_cache()
                    data[0].copy_(torch.randn_like(data[0]))
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assert_bytes_equal(output, forward(data, eps), 'graph-owned replay')
                    del graph

    def test_l2_tiled_multi_plane_budget_and_persistence_cleanup(self):
        # Large multi-plane tensor triggers L2-resident tiling on high-L2/SM GPUs.
        raw, eps = problem(4, 16, 256, 256, k=5, kind='softmax')
        data = parameters(raw)
        actual = self.assert_fixed(lambda: forward(data, eps))
        budgeted(self, actual, data, eps)
        # Switching paths or clearing cache must leave subsequent paths healthy.
        with path_scope('folded'):
            folded_out = forward(data, eps)
        budgeted(self, folded_out, data, eps)

    def test_capture_without_scope_keeps_the_folded_path(self):
        # An eager transfer function could be evicted before replay: a capture
        # without a graph cache scope keeps the folded path, which prepares its
        # PSF spectrum inside the graph.
        raw, eps = problem(2, 3, 64, 64)
        data = parameters(raw)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward(data, eps)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
            output = torch.ops.converse2d.forward(data[0], data[0], data[1], data[2], 1, eps)
        with torch.no_grad():
            data[1].mul_(.5)  # same storage: the captured nodes read the new taps
        graph.replay()
        torch.cuda.synchronize()
        torch.ops.converse2d.clear_cache()
        with path_scope('folded'):
            expected = forward(data, eps)
        self.assert_bytes_equal(output, expected, 'capture without scope')

    def test_lazy_negative_input_views_match_materialized(self):
        for h, w in ((64, 64), (100, 100), (96, 96), (128, 128), (128, 75)):
            for path_name in ('fixed', 'folded'):
                with self.subTest(plane=(h, w), path=path_name):
                    raw, eps = problem(2, 3, h, w, k=5, kind='softmax')
                    data = parameters(raw)
                    neg_data = [torch._neg_view(data[0]), data[1], data[2]]
                    self.assertTrue(neg_data[0].is_neg())
                    mat_data = [neg_data[0].resolve_neg().contiguous(), data[1], data[2]]
                    with path_scope(path_name):
                        expected = forward(mat_data, eps)
                        actual = forward(neg_data, eps)
                    self.assert_bytes_equal(actual, expected, 'lazy negative input')

    def test_concurrent_multi_stream_fixed_and_folded(self):
        for h, w, path_name in ((100, 100, 'fixed'), (128, 75, 'fixed'), (64, 64, 'folded')):
            with self.subTest(plane=(h, w), path=path_name):
                raw_a, eps = problem(2, 4, h, w, k=5, seed=1, kind='softmax')
                raw_b, _ = problem(2, 4, h, w, k=5, seed=2, kind='uniform')
                data_a = parameters(raw_a)
                data_b = parameters(raw_b)
                with path_scope(path_name):
                    ref_a = forward(data_a, eps)
                    ref_b = forward(data_b, eps)
                    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
                    s1.wait_stream(torch.cuda.current_stream())
                    s2.wait_stream(torch.cuda.current_stream())
                    outs_a, outs_b = [], []
                    for _ in range(4):
                        with torch.cuda.stream(s1):
                            outs_a.append(forward(data_a, eps))
                        with torch.cuda.stream(s2):
                            outs_b.append(forward(data_b, eps))
                    torch.cuda.current_stream().wait_stream(s1)
                    torch.cuda.current_stream().wait_stream(s2)
                for out in outs_a:
                    self.assert_bytes_equal(out, ref_a, 'multi-stream A')
                for out in outs_b:
                    self.assert_bytes_equal(out, ref_b, 'multi-stream B')

    def test_non_taps_and_column_taps_barrier_variants(self):
        for h, w, ks in ((100, 100, (2, 4)), (128, 128, (2, 4, 5, 7)),
                         (256, 64, (2, 3, 5, 7)), (512, 20, (2, 3, 5, 7))):
            for k in ks:
                with self.subTest(plane=(h, w), k=k):
                    raw, eps = problem(2, 3, h, w, k=k, seed=k, kind='softmax')
                    data = parameters(raw)
                    actual = self.assert_fixed(lambda: forward(data, eps))
                    budgeted(self, actual, data, eps)


def problem_sx(b, c, h, w, scale, *, kb=1, kc=None, k=3, seed=0, kind='softmax', weak=None):
    raw, eps = problem(b, c, h, w, kb=kb, kc=kc, k=k, seed=seed + scale * 13, kind=kind, weak=weak)
    x, weight, bias = raw
    g = torch.Generator().manual_seed(7700 + seed + h * 17 + w + scale)
    x0 = torch.randn(b, c, h * scale, w * scale, generator=g)
    if weak is not None:
        x0.mul_(1e-5)
    return [x, x0, weight, bias], eps


def budgeted_sx(test, actual, data, scale, eps):
    x, x0, weight, bias = (v.detach() for v in data)
    expected = converse2d_fp32(x.contiguous(), x0.contiguous(), weight, bias.contiguous(), scale, eps)
    high = converse2d_reference(x.double(), x0.double(), weight.double(), bias.double(), scale, eps)
    assert_budget(test, (actual,), (expected,), (high,), regime='weak' if eps < 1e-5 else 'normal')


class FoldedAliasInferenceCUDA(CUDATestCase):
    def tearDown(self):
        torch.ops.converse2d.clear_cache()

    def test_folded_sx_matches_legacy_bytes(self):
        cases = (
            (2, (8, 8)), (2, (8, 16)), (2, (17, 20)), (2, (9, 7)),
            (3, (10, 11)), (3, (9, 7)), (3, (16, 16)),
        )
        for scale, (h, w) in cases:
            for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
                for weak in (None, 1e-6):
                    for mode in (torch.no_grad, torch.inference_mode):
                        with self.subTest(scale=scale, plane=(h, w), broadcast=(kb, kc),
                                          weak=weak, mode=mode.__name__):
                            raw, eps = problem_sx(2, 3, h, w, scale, kb=kb, kc=kc,
                                                  kind='uniform', weak=weak)
                            data = [v.cuda() for v in raw]
                            with path_scope('legacy'), mode():
                                expected = torch.ops.converse2d.forward(*data, scale, eps)
                            torch.ops.converse2d.clear_cache()
                            with path_scope('folded'), mode():
                                actual = torch.ops.converse2d.forward(*data, scale, eps)
                                again = torch.ops.converse2d.forward(*data, scale, eps)
                            self.assert_bytes_equal(actual, expected, 'folded s>1 path')
                            self.assert_bytes_equal(again, expected, 'folded s>1 cache hit')


@unittest.skipUnless(CUDATestCase is not None, 'CUDA required')
class FixedAliasCUDA(CUDATestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.ops.converse2d._fixed_filter_kind(100, 100):
            raise unittest.SkipTest('extension built without cuFFTDx (nvidia-mathdx)')

    def tearDown(self):
        torch.ops.converse2d.clear_cache()

    def test_alias_budgets_over_scales_kernels_and_regimes(self):
        specs = (
            (2, 8, 10), (2, 32, 40), (2, 64, 64), (2, 128, 128),
            (3, 10, 11), (3, 32, 40), (3, 64, 64), (3, 128, 128),
        )
        for scale, h, w in specs:
            torch.ops.converse2d.clear_cache()
            for k in (3, 5, 7):
                for kb, kc in ((1, 3), (2, 1)):
                    with self.subTest(scale=scale, lr=(h, w), k=k, broadcast=(kb, kc)):
                        raw, eps = problem_sx(2, 3, h, w, scale, kb=kb, kc=kc, k=k, kind='softmax')
                        x, x0, weight, bias = (v.cuda() for v in raw)
                        data = [x, x0, weight.requires_grad_(True), bias.requires_grad_(True)]
                        with torch.no_grad():
                            actual = torch.ops.converse2d.forward(*data, scale, eps)
                        budgeted_sx(self, actual, data, scale, eps)

    def test_alias_weak_and_unsupported_height_fallback(self):
        for scale, h, w in ((2, 32, 32), (3, 32, 32)):
            for weak in (0.0, 1e-6, 1e-3):
                with self.subTest(scale=scale, weak=weak):
                    raw, eps = problem_sx(2, 3, h, w, scale, kind='uniform', weak=weak)
                    x, x0, weight, bias = (v.cuda() for v in raw)
                    data = [x, x0, weight.requires_grad_(True), bias.requires_grad_(True)]
                    with torch.no_grad():
                        actual = torch.ops.converse2d.forward(*data, scale, eps)
                    budgeted_sx(self, actual, data, scale, eps)
        # Unsupported prime HR height (13*3 = 39) falls back cleanly to folded.
        raw, eps = problem_sx(2, 3, 13, 15, 3, kind='softmax')
        x, x0, weight, bias = (v.cuda() for v in raw)
        data = [x, x0, weight.requires_grad_(True), bias.requires_grad_(True)]
        with path_scope('folded'), torch.no_grad():
            expected = torch.ops.converse2d.forward(*data, 3, eps)
        torch.ops.converse2d.clear_cache()
        with path_scope('fixed'), torch.no_grad():
            actual = torch.ops.converse2d.forward(*data, 3, eps)
        self.assert_bytes_equal(actual, expected, 'unsupported s=3 height fallback')

    def test_alias_lazy_negative_inputs_and_multi_stream(self):
        for scale, h, w in ((2, 32, 32), (3, 32, 32)):
            for path_name in ('fixed', 'folded'):
                with self.subTest(scale=scale, path=path_name):
                    raw, eps = problem_sx(2, 3, h, w, scale, k=5, kind='softmax')
                    x, x0, weight, bias = (v.cuda() for v in raw)
                    w_param = weight.requires_grad_(True)
                    b_param = bias.requires_grad_(True)
                    neg_x, neg_x0 = torch._neg_view(x), torch._neg_view(x0)
                    mat_x = neg_x.resolve_neg().contiguous()
                    mat_x0 = neg_x0.resolve_neg().contiguous()
                    with path_scope(path_name), torch.no_grad():
                        expected = torch.ops.converse2d.forward(mat_x, mat_x0, w_param, b_param, scale, eps)
                        actual = torch.ops.converse2d.forward(neg_x, neg_x0, w_param, b_param, scale, eps)
                    self.assert_bytes_equal(actual, expected, 'alias lazy negative input')
        # Concurrent multi-stream alias fixed-filter execution.
        raw_a, eps = problem_sx(2, 4, 32, 40, 2, k=5, seed=1, kind='softmax')
        raw_b, _ = problem_sx(2, 4, 32, 40, 2, k=5, seed=2, kind='uniform')
        a = [raw_a[0].cuda(), raw_a[1].cuda(), raw_a[2].cuda().requires_grad_(True), raw_a[3].cuda().requires_grad_(True)]
        b = [raw_b[0].cuda(), raw_b[1].cuda(), raw_b[2].cuda().requires_grad_(True), raw_b[3].cuda().requires_grad_(True)]
        with path_scope('fixed'), torch.no_grad():
            ref_a = torch.ops.converse2d.forward(*a, 2, eps)
            ref_b = torch.ops.converse2d.forward(*b, 2, eps)
            s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
            s1.wait_stream(torch.cuda.current_stream())
            s2.wait_stream(torch.cuda.current_stream())
            outs_a, outs_b = [], []
            for _ in range(4):
                with torch.cuda.stream(s1):
                    outs_a.append(torch.ops.converse2d.forward(*a, 2, eps))
                with torch.cuda.stream(s2):
                    outs_b.append(torch.ops.converse2d.forward(*b, 2, eps))
            torch.cuda.current_stream().wait_stream(s1)
            torch.cuda.current_stream().wait_stream(s2)
        for out in outs_a:
            self.assert_bytes_equal(out, ref_a, 'alias multi-stream A')
        for out in outs_b:
            self.assert_bytes_equal(out, ref_b, 'alias multi-stream B')

    def test_alias_graph_scope_and_eviction_replay(self):
        for scale, h, w in ((2, 32, 40), (3, 32, 40)):
            with self.subTest(scale=scale):
                raw, eps = problem_sx(2, 3, h, w, scale, k=5, kind='softmax')
                x, x0, weight, bias = (v.cuda() for v in raw)
                w_param = weight.requires_grad_(True)
                b_param = bias.requires_grad_(True)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                torch.ops.converse2d.begin_graph_cache()
                try:
                    with torch.cuda.stream(stream), torch.no_grad():
                        for _ in range(2):
                            torch.ops.converse2d.forward(x, x0, w_param, b_param, scale, eps)
                    stream.synchronize()
                    with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
                        output = torch.ops.converse2d.forward(x, x0, w_param, b_param, scale, eps)
                finally:
                    owned = torch.ops.converse2d.end_graph_cache()
                self.assertTrue(any(t.dtype == torch.complex64 for t in owned))
                torch.ops.converse2d.clear_cache()
                x.copy_(torch.randn_like(x))
                x0.copy_(torch.randn_like(x0))
                graph.replay()
                torch.cuda.synchronize()
                with torch.no_grad():
                    expected = torch.ops.converse2d.forward(x, x0, w_param, b_param, scale, eps)
                self.assert_bytes_equal(output, expected, 'alias graph-owned replay')
                del graph


if __name__ == '__main__':
    unittest.main(verbosity=2)
