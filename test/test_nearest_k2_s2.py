"""Production fused-lambda nearest k2/s2 accuracy, routing and lifetime gates."""
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from support import (ROOT, CUDATestCase, ExtensionTestCase, has_full_solve,
                     has_half_training_node, profiler_activities, training_path_scope)
from fp32_baseline import converse2d_fp32 as frozen_half
from fp32_baseline import converse2d_reference as frozen_full
from models.converse_core import converse2d_reference as reference64
from numerical_policy import comparison


OP = 'converse2d::_nearest_k2_s2'
NEAREST_OP = 'converse2d::_nearest_forward'


def data(device='cuda', *, kb=1, kc=3):
    generator = torch.Generator().manual_seed(43017 + kb + kc)
    return (torch.randn(2, 3, 5, 7, generator=generator).to(device),
            (torch.randn(kb, kc, 2, 2, generator=generator) * .25).to(device),
            (torch.randn(1, 3, 1, 1, generator=generator) * .2).to(device))


def solve(fn, values, eps=1e-5):
    x, weight, bias = values
    return fn(x, F.interpolate(x, scale_factor=2, mode='nearest'), weight, bias, 2, eps)


def production(values, eps=1e-5, variant='v7'):
    return torch.ops.converse2d._nearest_k2_s2(*values, eps, variant)


def traced(call):
    with torch.profiler.profile(activities=profiler_activities()) as trace:
        out = call()
    return out, {
        event.key: event.count
        for event in trace.key_averages()
        if event.device_type == torch.autograd.DeviceType.CPU
    }


def check_budget(test, actual, values, eps=1e-5):
    with torch.no_grad():
        baseline = solve(frozen_half, values, eps)
        high = solve(reference64, tuple(value.double() for value in values), eps)
    result = comparison(actual, baseline, high, regime='weak' if eps < 1e-5 else 'normal')
    test.assertTrue(result['passed'], result)
    if eps >= 1e-5:
        torch.testing.assert_close(actual, baseline, atol=1e-5, rtol=1e-5)


class NearestK2Portable(ExtensionTestCase):
    def test_cpu_direct_api_retains_original_operator(self):
        values = data('cpu')
        with torch.no_grad():
            actual = production(values)
            check_budget(self, actual, values)
        values = tuple(value.detach().requires_grad_() for value in values)
        actual = production(values)
        baseline = solve(torch.ops.converse2d.forward, values)
        upstream = torch.ones_like(actual)
        torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
        ag = torch.autograd.grad(actual, values, upstream)
        bg = torch.autograd.grad(baseline, values, upstream)
        for a, b in zip(ag, bg):
            torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)

    def test_cpu_auto_module_does_not_select_cuda_helper(self):
        from models.util_converse import Converse2D
        layer = Converse2D(3, 3, 2, scale=2, padding=0, backend='auto')
        with torch.no_grad(), patch.dict(os.environ, {'CONVERSE2D_BACKEND': ''}):
            actual, counts = traced(lambda: layer(data('cpu')[0]))
            self.assertEqual(counts.get(OP, 0), 0)
            self.assertEqual(counts.get(NEAREST_OP, 0), 0)
            check_budget(self, actual, (data('cpu')[0], layer.weight, layer.bias))


class NearestK2CUDA(CUDATestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {'CONVERSE2D_BACKEND': ''})
        environment.start()
        self.addCleanup(environment.stop)

    def test_actual_operator_all_inference_modes_and_broadcasts(self):
        for kb, kc in ((1, 1), (1, 3), (2, 1), (2, 3)):
            for mode, context in (('no_grad', torch.no_grad), ('inference_mode', torch.inference_mode),
                                  ('frozen', torch.enable_grad)):
                with self.subTest(kb=kb, kc=kc, mode=mode):
                    values = tuple(value.requires_grad_(mode != 'frozen') for value in data(kb=kb, kc=kc))
                    with context():
                        actual, counts = traced(lambda: production(values))
                        unified = torch.ops.converse2d._nearest_forward(*values, 2, 1e-5, 'v7')
                    self.assertEqual(counts.get(OP, 0), 1)
                    self.assertNotIn('aten::fft_fft2', counts)
                    self.assertNotIn('aten::fft_rfft2', counts)
                    self.assertNotIn('aten::sigmoid', counts)
                    self.assertFalse(actual.requires_grad)
                    self.assertTrue(torch.equal(actual, unified))
                    check_budget(self, actual, values)

    def test_each_differentiable_input_retains_full_training(self):
        from models.util_converse import Converse2D
        for requested in range(3):
            with self.subTest(requested=requested):
                layer = Converse2D(3, 3, 2, scale=2, padding=0, backend='cuda').cuda()
                layer.weight.requires_grad_(requested == 1)
                layer.bias.requires_grad_(requested == 2)
                x = data()[0].requires_grad_(requested == 0)
                values = x, layer.weight, layer.bias
                actual_half, counts_half = traced(lambda: layer(x))
                self.assertEqual(counts_half.get(OP, 0), 0)
                self.assertTrue(has_half_training_node(actual_half))
                self.assertFalse(has_full_solve(actual_half))
                direct_half = production(values)
                self.assertTrue(has_half_training_node(direct_half))
                baseline_half = solve(torch.ops.converse2d.forward, values)
                targets = [value for value in values if value.requires_grad]
                upstream = torch.ones_like(actual_half)
                for result in (actual_half, direct_half):
                    torch.testing.assert_close(result, baseline_half, atol=3e-5, rtol=3e-5)
                    gradients = torch.autograd.grad(result, targets, upstream)
                    control = torch.autograd.grad(baseline_half, targets, upstream, retain_graph=True)
                    for a, b in zip(gradients, control):
                        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)

                with training_path_scope('full'):
                    actual, counts = traced(lambda: layer(x))
                    self.assertEqual(counts.get(OP, 0), 0)
                    self.assertTrue(has_full_solve(actual))
                    direct = production(values)
                    self.assertTrue(has_full_solve(direct))
                    baseline = solve(torch.ops.converse2d.forward, values)
                    for result in (actual, direct):
                        torch.testing.assert_close(result, baseline, atol=0, rtol=0)
                        gradients = torch.autograd.grad(result, targets, upstream)
                        control = torch.autograd.grad(baseline, targets, upstream, retain_graph=True)
                        for a, b in zip(gradients, control):
                            torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)

    def test_layouts_negative_metadata_and_padding(self):
        from models.util_converse import Converse2D
        for layout in ('transpose', 'strided', 'channels_last', 'negative'):
            values = list(data())
            if layout == 'transpose':
                values = [value.transpose(-1, -2).contiguous().transpose(-1, -2) for value in values]
            elif layout == 'strided':
                values = [torch.stack((value, value), -1)[..., 0] for value in values]
            elif layout == 'channels_last':
                values[0] = values[0].contiguous(memory_format=torch.channels_last)
            else:
                values = [torch._neg_view(value) for value in values]
            with self.subTest(layout=layout), torch.no_grad():
                check_budget(self, production(values), values)
        for padding_mode in ('replicate', 'reflect', 'circular', 'constant'):
            with self.subTest(padding=padding_mode), torch.no_grad():
                layer = Converse2D(3, 3, 2, scale=2, padding=2,
                                   padding_mode=padding_mode, backend='cuda').cuda()
                x = data()[0]
                actual, counts = traced(lambda: layer(x))
                self.assertEqual(counts.get(NEAREST_OP, 0), 1)
                self.assertEqual(counts.get(OP, 0), 0)
                self.assertNotIn('aten::fft_rfft2', counts)
                self.assertNotIn('aten::fft_fft2', counts)
                self.assertNotIn('aten::pad', counts)
                padded = F.pad(x, (2, 2, 2, 2), mode=padding_mode, value=0)
                values = padded, layer.weight, layer.bias
                baseline = solve(frozen_half, values)[..., 4:-4, 4:-4]
                high = solve(reference64, tuple(value.double() for value in values))[..., 4:-4, 4:-4]
                check = comparison(actual, baseline, high)
                self.assertTrue(check['passed'], check)
                torch.testing.assert_close(actual, baseline, atol=1e-5, rtol=1e-5)

    def test_backend_and_non_target_routes_remain_native(self):
        from models.util_converse import Converse2D
        x = data()[0]
        layer = Converse2D(3, 3, 2, scale=2, padding=0, backend='pytorch').cuda()
        with torch.no_grad():
            result, counts = traced(lambda: layer(x))
            self.assertEqual(counts.get(OP, 0), 0)
            self.assertEqual(counts.get(NEAREST_OP, 0), 0)
            self.assertIn('aten::fft_fft2', counts)
            layer.backend = 'cuda'
            with patch.dict(os.environ, {'CONVERSE2D_BACKEND': 'pytorch'}):
                result, counts = traced(lambda: layer(x))
                self.assertEqual(counts.get(OP, 0), 0)
                self.assertEqual(counts.get(NEAREST_OP, 0), 0)
            for kernel_size, scale in ((2, 1), (3, 2), (2, 3)):
                other = Converse2D(3, 3, kernel_size, scale=scale, padding=0, backend='cuda').cuda()
                result, counts = traced(lambda: other(x))
                self.assertEqual(counts.get(OP, 0), 0)
                if scale == 1:
                    self.assertEqual(counts.get(NEAREST_OP, 0), 0)
            values = data()
            arbitrary_prior = torch.randn(2, 3, 10, 14, device='cuda')
            _, counts = traced(lambda: torch.ops.converse2d.forward(values[0], arbitrary_prior,
                                                                   values[1], values[2], 2))
            self.assertEqual(counts.get(OP, 0), 0)
            self.assertEqual(counts.get(NEAREST_OP, 0), 0)
            self.assertIn('aten::fft_rfft2', counts)

    def test_inference_padding_cancels_whole_phase_blocks(self):
        from models.util_converse import Converse2D
        for mode, context in (('no_grad', torch.no_grad), ('inference', torch.inference_mode),
                              ('frozen', torch.enable_grad)):
            for padding_mode in ('replicate', 'reflect', 'circular', 'constant'):
                for padding in (0, 1, 2, 5):
                    if padding_mode == 'reflect' and padding == 5:
                        continue
                    with self.subTest(mode=mode, padding_mode=padding_mode, padding=padding), context():
                        layer = Converse2D(3, 3, 2, scale=2, padding=padding,
                                           padding_mode=padding_mode, backend='cuda').cuda()
                        layer.requires_grad_(mode != 'frozen')
                        x = data()[0].transpose(-1, -2).contiguous().transpose(-1, -2)
                        actual, counts = traced(lambda: layer(x))
                        padded = F.pad(x, (padding,) * 4, mode=padding_mode, value=0) if padding else x
                        control = production((padded, layer.weight, layer.bias))
                        if padding:
                            control = control[..., 2*padding:-2*padding, 2*padding:-2*padding]
                        self.assertTrue(torch.equal(actual, control))
                        self.assertTrue(actual.is_contiguous())
                        self.assertEqual(actual.storage_offset(), 0)
                        self.assertEqual(counts.get(NEAREST_OP, 0), 1)
                        self.assertEqual(counts.get(OP, 0), 0)
                        self.assertNotIn('aten::pad', counts)
                        self.assertNotIn('aten::slice', counts)

    def test_invalid_padding_keeps_native_errors_and_large_padding_falls_back(self):
        from models.util_converse import Converse2D
        x = data()[0]
        with torch.no_grad():
            for padding, mode in ((5, 'reflect'), (6, 'circular'), (1, 'invalid'), (1.5, 'replicate')):
                with self.subTest(padding=padding, mode=mode):
                    try:
                        F.pad(x, (padding,) * 4, mode=mode, value=0)
                    except Exception as error:
                        expected_type = type(error)
                    else:
                        self.fail('Invalid padding fixture unexpectedly accepted')
                    layer = Converse2D(3, 3, 2, scale=2, padding=padding,
                                       padding_mode=mode, backend='cuda').cuda()
                    with self.assertRaises(expected_type):
                        layer(x)
            for mode in ('replicate', 'constant'):
                layer = Converse2D(3, 3, 2, scale=2, padding=6, padding_mode=mode, backend='cuda').cuda()
                actual, counts = traced(lambda: layer(x))
                self.assertEqual(counts.get('aten::pad'), 1)
                control = production((F.pad(x, (6,) * 4, mode=mode, value=0), layer.weight, layer.bias))
                self.assertTrue(torch.equal(actual, control[..., 12:-12, 12:-12]))

    def test_padding_elision_requires_cuda_build_capability(self):
        from models import util_converse as util
        layer = util.Converse2D(3, 3, 2, scale=2, padding=2, backend='cuda').cuda()
        original_hasattr = hasattr
        def without_cuda_marker(obj, name):
            return False if obj is torch.ops.converse2d and name == '_training_full_spectral' else original_hasattr(obj, name)
        with torch.no_grad(), patch.object(util, 'hasattr', without_cuda_marker, create=True):
            actual, counts = traced(lambda: layer(data()[0]))
        self.assertEqual(counts.get('aten::pad'), 1)
        self.assertFalse(actual.is_contiguous())

    def test_public_contracts(self):
        values = data()
        with torch.no_grad():
            for dtype in (torch.float64, torch.float16, torch.bfloat16):
                with self.subTest(dtype=dtype), self.assertRaisesRegex(RuntimeError, 'FP32'):
                    production(tuple(value.to(dtype) for value in values))
            for eps in (0., -1., float('nan'), float('inf')):
                with self.subTest(eps=eps), self.assertRaisesRegex(RuntimeError, 'eps'):
                    production(values, eps)
            with self.assertRaisesRegex(RuntimeError, 'v7'):
                production(values, variant='v6')
            with torch.autocast('cuda'), self.assertRaisesRegex(RuntimeError, 'autocast'):
                production(values)

    def test_eps_outside_normal_fp32_keeps_padded_fft_fallback(self):
        from models.util_converse import Converse2D
        with torch.no_grad():
            for eps in (1e-50, 1e-39, 1e39):
                with self.subTest(eps=eps):
                    values = data()
                    actual, counts = traced(lambda: production(values, eps))
                    control = solve(torch.ops.converse2d.forward, values, eps)
                    self.assertTrue(torch.isfinite(control).all())
                    self.assertTrue(torch.equal(actual, control))
                    self.assertIn('aten::fft_rfft2', counts)
                    layer = Converse2D(3, 3, 2, scale=2, padding=2, eps=eps, backend='cuda').cuda()
                    actual, counts = traced(lambda: layer(values[0]))
                    padded = F.pad(values[0], (2,) * 4, mode='circular')
                    control = solve(torch.ops.converse2d.forward, (padded, layer.weight, layer.bias), eps)
                    self.assertTrue(torch.equal(actual, control[..., 4:-4, 4:-4]))
                    self.assertEqual(counts.get('aten::pad'), 1)

    def test_finite_extreme_weights_do_not_create_nan(self):
        fixtures = [(1., [scale] * 4) for scale in (8e18, 9e18, 1e19, 1e20)]
        fixtures += [(value, [1e20, -1e20, -1e20, 1e20]) for value in (1., 1e20)]
        with torch.no_grad():
            for value, weights in fixtures:
                with self.subTest(value=value, weights=weights):
                    values = (torch.full((1, 1, 1, 1), value, device='cuda'),
                              torch.tensor(weights, device='cuda').reshape(1, 1, 2, 2),
                              torch.zeros(1, 1, 1, 1, device='cuda'))
                    baseline = solve(frozen_half, values)
                    high = solve(reference64, tuple(t.double() for t in values))
                    self.assertTrue(torch.isfinite(baseline).all())
                    actual = production(values)
                    check = comparison(actual, baseline, high)
                    self.assertTrue(check['passed'], check)

    def test_graph_replay_observes_input_weight_and_bias_updates(self):
        values = data()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):
                production(values)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
                actual = production(values)
            with torch.no_grad():
                for _ in range(2):
                    values[0].add_(.02)
                    values[1].mul_(.9)
                    values[2].add_(.1)
                    graph.replay()
                    torch.cuda.synchronize()
                    check_budget(self, actual, values)
                    self.assertTrue(torch.equal(actual, production(values)))
        finally:
            graph.reset()

    def test_pretrained_srresnet_selects_exactly_two_nearest_calls(self):
        from models.converse_srresnet import ConverseMSRResNet
        model = ConverseMSRResNet().cuda().eval()
        model.load_state_dict(torch.load(ROOT / 'model_zoo/converse_srresnet.pth',
                                         map_location='cuda', weights_only=True), strict=True)
        generator = torch.Generator(device='cuda').manual_seed(43043)
        x = torch.rand(1, 3, 24, 28, generator=generator, device='cuda')
        with torch.inference_mode():
            for module in model.modules():
                if hasattr(module, 'backend'):
                    module.backend = 'pytorch'
            with patch('models.util_converse.converse2d_reference', frozen_full):
                baseline = model(x)
            for module in model.modules():
                if hasattr(module, 'backend'):
                    module.backend = 'cuda'
            actual, counts = traced(lambda: model(x))
        self.assertEqual(counts.get(NEAREST_OP, 0), 2)
        self.assertEqual(counts.get(OP, 0), 0)
        torch.testing.assert_close(actual, baseline, atol=1e-5, rtol=1e-5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
