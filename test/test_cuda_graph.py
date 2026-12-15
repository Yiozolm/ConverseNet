"""Graph lifetime, invalidation, input changes and stream regression tests."""
import os
import unittest
from unittest.mock import Mock, patch

import torch
from support import CUDATestCase


class CUDAGraphSignatureCPU(unittest.TestCase):
    """Signature checks do not require a graph, a compiler or a CUDA device."""

    def setUp(self):
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph

        self.model = ConverseUSRNet(num_iterations=1, num_blocks=1, backend='pytorch').eval()
        self.runner = USRNetCUDAGraph(self.model)
        self.device = torch.device('cpu')

    def tearDown(self):
        self.runner.clear()

    def signature(self):
        return self.runner._model_signature(self.device)[0]

    def test_zero_warmup_is_rejected(self):
        from models.cuda_graph import USRNetCUDAGraph

        with self.assertRaisesRegex(ValueError, 'warmup must be a positive integer'):
            USRNetCUDAGraph(self.model, warmup=0)

    def test_shared_parameters_and_buffers_keep_module_collection_order(self):
        self.model.register_parameter('_shared_parameter', self.model.conv1.weight)
        self.model.register_parameter('_empty_parameter', None)
        self.model.register_buffer('_shared_buffer', self.model.conv2.bias)
        self.model.register_buffer('_buffer_alias', self.model.conv2.bias)
        self.model.register_buffer('_empty_buffer', None)
        expected = tuple(self.model.parameters()) + tuple(self.model.buffers())
        _, actual = self.runner._model_signature(self.device)
        self.assertEqual(tuple(map(id, actual)), tuple(map(id, expected)))
        # Parameter and buffer deduplication are independent in nn.Module.
        self.assertEqual(sum(t is self.model.conv2.bias for t in actual), 2)

    def test_shared_registration_changes_invalidate_unique_module_signature(self):
        self.model.add_module('_module_alias', self.model.conv1)
        holder = torch.nn.Module().eval()
        holder.register_parameter('weight_alias', self.model.conv1.weight)
        self.model.add_module('_parameter_alias_holder', holder)
        modules = tuple(map(id, self.model.modules()))
        tensors = tuple(map(id, self.model.parameters()))
        initial = self.signature()
        self.model._module_alias = self.model.conv2
        self.assertEqual(tuple(map(id, self.model.modules())), modules)
        changed_module = self.signature()
        self.assertNotEqual(initial, changed_module)
        holder.weight_alias = self.model.conv2.weight
        self.assertEqual(tuple(map(id, self.model.parameters())), tensors)
        self.assertNotEqual(changed_module, self.signature())

    def test_configuration_layout_versions_and_backend_are_read_every_call(self):
        initial = self.signature()
        self.model.d.extra_config = (1, 2)
        changed_config = self.signature()
        self.assertNotEqual(initial, changed_config)
        layer = next(m for m in self.model.modules() if type(m).__name__ == 'Converse2D')
        pointer, version = layer.weight.data_ptr(), layer.weight._version
        layer.weight.data = layer.weight.data.transpose(-1, -2)
        self.assertEqual(layer.weight.data_ptr(), pointer)
        self.assertEqual(layer.weight._version, version)
        changed_layout = self.signature()
        self.assertNotEqual(changed_config, changed_layout)
        with torch.no_grad():
            layer.weight.add_(.01)
        changed_version = self.signature()
        self.assertNotEqual(changed_layout, changed_version)
        self.model.register_buffer('_state', torch.zeros(2))
        added_buffer = self.signature()
        self.model._state.add_(1)
        self.assertNotEqual(added_buffer, self.signature())
        with patch.dict(os.environ, {'CONVERSE2D_BACKEND': 'pytorch'}):
            self.assertNotEqual(self.signature(), self._signature_with_cuda_backend())
        with patch.dict(os.environ, {'CONVERSE2D_L2_SLAB_BUDGET': '0'}):
            sig_disabled = self.signature()
        with patch.dict(os.environ, {'CONVERSE2D_L2_SLAB_BUDGET': '0.5'}):
            self.assertNotEqual(sig_disabled, self.signature())
        for env_key, val_a, val_b in (
            ('CONVERSE2D_CUBLASLT', '0', '1'),
            ('CONVERSE2D_TMA', '0', '1'),
            ('CONVERSE2D_PDL', '0', '1'),
            ('CONVERSE2D_ROW_CUFFTDX', '0', 'portable'),
            ('CONVERSE2D_TMA_PIPE2', '0', 'force'),
            ('CONVERSE2D_POLYPHASE', '0', 'auto'),
            ('CONVERSE2D_POLYPHASE', 'form1_hot', 'form2b'),
            ('CONVERSE2D_POLYPHASE_CHUNK', '0', '16'),
            ('CONVERSE2D_OTF_PRECISION', 'fp32', 'df64'),
        ):
            with self.subTest(env_key=env_key):
                with patch.dict(os.environ, {env_key: val_a}):
                    sig_a = self.signature()
                with patch.dict(os.environ, {env_key: val_b}):
                    self.assertNotEqual(sig_a, self.signature())

    def _signature_with_cuda_backend(self):
        with patch.dict(os.environ, {'CONVERSE2D_BACKEND': 'cuda'}):
            return self.signature()

    def test_lazy_negative_and_conjugate_metadata_changes_invalidate_signature(self):
        # The complex buffer is a metadata-only fixture: this CPU test never
        # executes the FP32 public model or captures a CUDA graph.
        self.model.register_buffer('_complex_signature_probe',
                                   torch.tensor([1 + 2j, 3 - 4j], dtype=torch.complex64))
        def old_fields(tensor):
            return (id(tensor), tensor.data_ptr(), tensor._version, tensor.shape,
                    tensor.stride(), tensor.dtype, tensor.device)
        for name, tensor, flip in (
                ('parameter_negative', self.model.conv1.weight, torch._neg_view),
                ('buffer_conjugate', self.model._complex_signature_probe, lambda value: value.conj())):
            with self.subTest(name=name):
                initial = self.signature()
                fields = old_fields(tensor)
                flags = (tensor.is_neg(), tensor.is_conj())
                logical = tensor.detach().clone()
                tensor.data = flip(tensor.data)
                self.assertEqual(old_fields(tensor), fields)
                self.assertNotEqual((tensor.is_neg(), tensor.is_conj()), flags)
                self.assertFalse(torch.equal(tensor, logical))
                self.assertNotEqual(self.signature(), initial)
                tensor.data = flip(tensor.data)
                self.assertEqual(old_fields(tensor), fields)
                self.assertEqual((tensor.is_neg(), tensor.is_conj()), flags)
                self.assertTrue(torch.equal(tensor, logical))
                self.assertEqual(self.signature(), initial)

    def test_training_and_hooks_still_clear_entries(self):
        entry = Mock()
        self.runner._entries['sentinel'] = entry
        self.model.d.train()
        with self.assertRaisesRegex(RuntimeError, 'eval'):
            self.signature()
        entry.close.assert_called_once()
        self.assertEqual(self.runner.cached_graphs, 0)
        self.model.eval()
        for register in (torch.nn.modules.module.register_module_forward_hook,
                         torch.nn.modules.module.register_module_forward_pre_hook):
            entry = Mock()
            self.runner._entries['sentinel'] = entry
            with register(lambda *args: None):
                with self.assertRaisesRegex(RuntimeError, 'hooks'):
                    self.signature()
            entry.close.assert_called_once()
            self.assertEqual(self.runner.cached_graphs, 0)
        self.model.eval()
        entry = Mock()
        self.runner._entries['sentinel'] = entry
        with self.model.d.register_forward_pre_hook(lambda m, args: args):
            with self.assertRaisesRegex(RuntimeError, 'hooks'):
                self.signature()
        entry.close.assert_called_once()
        self.assertEqual(self.runner.cached_graphs, 0)


class CUDAGraphTests(CUDATestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from models.converse_usrnet import ConverseUSRNet
        from models.cuda_graph import USRNetCUDAGraph
        cls.model_type = ConverseUSRNet
        cls.runner_type = USRNetCUDAGraph

    def setUp(self):
        torch.manual_seed(781)
        self.model = self.model_type(num_iterations=2, num_blocks=1, backend='cuda').cuda().eval()
        self.runner = self.runner_type(self.model, warmup=2)
        self.x = torch.rand(1, 3, 8, 10, device='cuda')
        self.k = torch.rand(1, 1, 7, 7, device='cuda')
        self.k /= self.k.sum()

    def tearDown(self):
        self.runner.clear()
        torch.ops.converse2d.clear_cache()

    def compare(self, x=None, k=None, scale=2):
        x = self.x if x is None else x
        k = self.k if k is None else k
        with torch.inference_mode():
            expected = self.model(x, k, scale)
            actual = self.runner(x, k, scale)
        tol = 3e-5
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        return actual

    def test_changed_inputs_and_independent_outputs(self):
        first = self.compare()
        saved = first.clone()
        self.compare(self.x + .1, self.k.flip(-1))
        # Contiguous static buffers also accept noncontiguous caller tensors.
        wide = torch.rand(1, 3, 8, 20, device='cuda')
        self.compare(wide[..., ::2], self.k.transpose(-1, -2))
        torch.testing.assert_close(first, saved, atol=0, rtol=0)
        self.assertEqual(self.runner.captures, 1)
        torch.ops.converse2d.clear_cache()
        churn = torch.empty(8 * 1024 * 1024, device='cuda').fill_(123)
        self.compare()
        del churn

    def test_optional_switch_releases_and_recaptures(self):
        self.compare()
        self.assertEqual(self.runner.cached_graphs, 1)
        self.runner.enabled = False
        self.assertEqual(self.runner.cached_graphs, 0)
        with patch.object(self.runner, '_capture', side_effect=AssertionError('unexpected capture')):
            self.compare(self.x + .1)
        self.assertEqual(self.runner.captures, 1)
        self.runner.enabled = True
        self.compare(self.x + .2)
        self.assertEqual(self.runner.captures, 2)

    def test_disabled_runner_preserves_training(self):
        self.runner.enabled = False
        self.model.train()
        x = self.x.detach().requires_grad_()
        expected = self.model(x, self.k, 2)
        actual = self.runner(x, self.k, 2)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        parameters = (x, self.model.kernelnet.fc1.weight, self.model.d.alpha)
        reference_grads = torch.autograd.grad(expected.square().mean(), parameters)
        grads = torch.autograd.grad(actual.square().mean(), parameters)
        for grad, reference in zip(grads, reference_grads):
            torch.testing.assert_close(grad, reference, atol=0, rtol=0)
        self.assertEqual(self.runner.captures, 0)

    def test_disabled_constructor_runs_on_cpu(self):
        model = self.model_type(num_iterations=1, num_blocks=1, backend='pytorch').eval()
        runner = self.runner_type(model, enabled=False)
        x, kernel = self.x.cpu(), self.k.cpu()
        with patch.object(runner, '_validate', side_effect=AssertionError('graph-only validation')):
            actual = runner(x, kernel, 2)
        torch.testing.assert_close(actual, model(x, kernel, 2), atol=0, rtol=0)
        self.assertEqual(runner.cached_graphs, 0)
        self.assertEqual(runner.captures, 0)
        with self.assertRaises(TypeError):
            runner.enabled = 'false'

    def test_parameter_updates_and_configuration(self):
        self.compare()
        with torch.no_grad():
            self.model.conv2.bias.add_(.2)
        self.compare()
        self.assertEqual(self.runner.captures, 2)
        state = {k: v.clone() for k, v in self.model.state_dict().items()}
        state['conv2.bias'].add_(.1)
        self.model.load_state_dict(state)
        self.compare()
        self.assertEqual(self.runner.captures, 3)
        self.model.conv2.bias = torch.nn.Parameter(self.model.conv2.bias.detach().clone() + .1)
        self.compare()
        self.assertEqual(self.runner.captures, 4)
        self.model.conv2.bias.data = self.model.conv2.bias.detach().clone() + .1
        self.compare()
        self.assertEqual(self.runner.captures, 5)
        self.model.d.eps *= 2
        self.compare()
        self.assertEqual(self.runner.captures, 6)
        layer = next(m for m in self.model.modules() if type(m).__name__ == 'Converse2D')
        with torch.no_grad():
            layer.weight.mul_(.95)
        self.compare()
        self.assertEqual(self.runner.captures, 7)
        with patch.dict(os.environ, {'CONVERSE2D_BACKEND': 'pytorch'}):
            self.compare()
        self.assertEqual(self.runner.captures, 8)

    def test_polyphase_env_toggle_recaptures_and_matches_eager(self):
        x = torch.rand(1, 3, 32, 32, device='cuda')
        with torch.inference_mode():
            with patch.dict(os.environ, {'CONVERSE2D_POLYPHASE': '0'}):
                eager_off = self.model(x, self.k, 3)
                graph_off = self.runner(x, self.k, 3)
                self.assertEqual(self.runner.captures, 1)
                self.assertTrue(torch.equal(graph_off, eager_off))
            with patch.dict(os.environ, {'CONVERSE2D_POLYPHASE': 'auto'}):
                eager_auto = self.model(x, self.k, 3)
                graph_auto = self.runner(x, self.k, 3)
                self.assertEqual(self.runner.captures, 2)
                self.assertTrue(torch.equal(graph_auto, eager_auto))
            with patch.dict(os.environ, {'CONVERSE2D_POLYPHASE': '0'}):
                graph_off_again = self.runner(x, self.k, 3)
                self.assertEqual(self.runner.captures, 3)
                self.assertTrue(torch.equal(graph_off_again, eager_off))

    def test_lru_shape_scale_batch_dtype(self):
        self.runner.max_graphs = 2
        self.compare(scale=1)
        self.compare(scale=2)
        self.compare(scale=1)
        self.assertEqual(self.runner.captures, 2)
        self.compare(scale=3)
        self.assertEqual(self.runner.cached_graphs, 2)
        self.compare(scale=2)
        self.assertEqual(self.runner.captures, 4)
        self.compare(self.x.repeat(2, 1, 1, 1), self.k.repeat(2, 1, 1, 1))
        self.compare(self.x.repeat(2, 1, 1, 1))  # shared kernel
        self.runner.clear()
        self.assertEqual(self.runner.cached_graphs, 0)

    def test_sequential_calls_on_different_streams(self):
        self.compare()
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        outputs = []
        for i, stream in enumerate(streams):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.inference_mode():
                x = self.x + i * .1
                outputs.append((self.runner(x, self.k, 2), self.model(x, self.k, 2)))
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        for actual, expected in outputs:
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
        self.assertEqual(self.runner.captures, 1)
        # Clear also waits for queued copies/replays before releasing their pool.
        self.runner.clear()

    def test_invalid_modes_and_training_after_inference(self):
        with self.assertRaisesRegex(RuntimeError, 'no_grad'):
            self.runner(self.x, self.k, 2)
        self.compare()
        with torch.no_grad(), torch.autocast('cuda'):
            with self.assertRaisesRegex(RuntimeError, 'autocast'):
                self.runner(self.x, self.k, 2)
        self.model.train()
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, 'eval'):
            self.runner(self.x, self.k, 2)
        self.assertEqual(self.runner.cached_graphs, 0)
        self.model(self.x, self.k, 2).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()))
        self.model.eval()
        with self.model.register_forward_hook(lambda m, a, o: o):
            with torch.no_grad(), self.assertRaisesRegex(RuntimeError, 'hooks'):
                self.runner(self.x, self.k, 2)
        with torch.no_grad(), self.assertRaisesRegex(ValueError, 'CUDA device'):
            self.runner(self.x.cpu(), self.k.cpu(), 2)

    def test_operator_capture_ignores_warm_cache(self):
        # A warm eager cache on the SAME capture stream must not supply graph
        # spectra. Mutating weights after capture exposes stale cached values.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        for scale in (1, 2, 3):
            with self.subTest(scale=scale):
                w = torch.rand(1, 2, 3, 3, device='cuda')
                b = torch.zeros(1, 2, 1, 1, device='cuda')
                x = torch.rand(1, 2, 8, 10, device='cuda')
                x0 = torch.nn.functional.interpolate(x, scale_factor=scale)
                stream.wait_stream(torch.cuda.current_stream())
                def forward():
                    return torch.ops.converse2d.forward(x, x0, w, b, scale, 1e-5)
                with torch.cuda.stream(stream), torch.no_grad():
                    for _ in range(3): forward()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
                    output = forward()
                with torch.no_grad():
                    w.mul_(.9)
                    torch.ops.converse2d.clear_cache()
                    expected = forward()
                    graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(output, expected, atol=3e-5, rtol=3e-5)
                graph.reset()

    def test_failed_capture_releases_spectrum_scope(self):
        forward = self.model.forward
        calls = 0

        def fail_during_capture(*args):
            nonlocal calls
            calls += 1
            result = forward(*args)
            if calls > self.runner.warmup:
                raise RuntimeError('intentional capture failure')
            return result

        with patch.object(self.model, 'forward', side_effect=fail_during_capture):
            with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, 'intentional'):
                self.runner(self.x, self.k, 2)
        self.assertEqual(self.runner.cached_graphs, 0)
        self.compare()
        self.assertEqual(self.runner.captures, 1)

    def test_runtime_plan_cache_bounded_and_graph_survives_clear_cache(self):
        ops = torch.ops.converse2d
        ops.clear_cache()
        self.assertEqual(ops._plan_cache_sizes(), [0, 0])

        # Capture a USRNetCUDAGraph on a shape that creates runtime cuFFT plans,
        # clear the global plan cache, and verify the live graph still replays
        # bit-for-bit identically (retained via graph-owned plan tokens).
        with torch.inference_mode():
            x = torch.rand((1, 3, 20, 22), device='cuda')
            first = self.runner(x, self.k, 2)
            self.assertGreater(ops._plan_cache_sizes()[0], 0)
            ops.clear_cache()
            self.assertEqual(ops._plan_cache_sizes(), [0, 0])
            changed = x.mul(0.5)
            replayed = self.runner(changed, self.k, 2)
            self.assert_bytes_equal(first, self.model(x, self.k, 2), 'captured before clear')
            self.assert_bytes_equal(replayed, self.model(changed, self.k, 2), 'replay after clear')

        # Exercise > kMaxRuntimePlans (256) distinct shapes to trigger LRU eviction.
        w = torch.full((1, 1, 3, 3), 1.0 / 9.0, device='cuda', requires_grad=True)
        b = torch.zeros((1, 1, 1, 1), device='cuda', requires_grad=True)
        with torch.no_grad():
            for i in range(270):
                h = 17 + i
                inp = torch.randn((1, 1, h, 17), device='cuda')
                out = ops.forward(inp, inp, w, b, 1, 1e-5)
                self.assertEqual(out.shape, inp.shape)
                self.assertLessEqual(ops._plan_cache_sizes()[0], 256)
        self.assertEqual(ops._plan_cache_sizes()[0], 256)
        ops.clear_cache()
        self.assertEqual(ops._plan_cache_sizes(), [0, 0])


if __name__ == '__main__':
    unittest.main(verbosity=2)
