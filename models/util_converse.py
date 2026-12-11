import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from models.converse_core import converse2d_reference, converse2d_fp32
from models.pointwise import PointwiseConv2d


_HAS_CONVERSE2D_EXT = False

def _try_import_converse2d_ext():
    global _HAS_CONVERSE2D_EXT
    if _HAS_CONVERSE2D_EXT:
        return
    if hasattr(torch.ops.converse2d, "forward"):
        _HAS_CONVERSE2D_EXT = True
        return

    candidates = [
        "converse2d_ext",                        
        "torch_converse2d.converse2d_ext",       
        "torch_converse2d",                     
    ]
    for mod in candidates:
        try:
            __import__(mod)
        except Exception:
            continue
        if hasattr(torch.ops, "converse2d") and hasattr(torch.ops.converse2d, "forward"):
            _HAS_CONVERSE2D_EXT = True
            break

_try_import_converse2d_ext()

converse2d_CUDA = torch.ops.converse2d.forward if (
    hasattr(torch.ops, "converse2d") and hasattr(torch.ops.converse2d, "forward")
) else None


def _alpha_residual(alpha, branch, residual, backend="auto"):
    """Preserve the Python expression outside the checked FP32 CUDA helper."""
    if any(value.dtype != torch.float32 for value in (alpha, branch, residual)):
        raise ValueError("Converse2D alpha residual requires FP32 tensors")
    backend = (os.environ.get("CONVERSE2D_BACKEND", "") or backend).lower()
    if branch.is_cuda and backend != "pytorch":
        _try_import_converse2d_ext()
        if hasattr(torch.ops.converse2d, "_alpha_residual"):
            return torch.ops.converse2d._alpha_residual(alpha, branch, residual)
    return alpha * branch + residual


def _channel_affine(scale, value, bias, backend="auto"):
    backend = (os.environ.get("CONVERSE2D_BACKEND", "") or backend).lower()
    if value.is_cuda and backend != "pytorch" and all(t.dtype == torch.float32 for t in (scale, value, bias)):
        _try_import_converse2d_ext()
        if hasattr(torch.ops.converse2d, "_channel_affine"):
            return torch.ops.converse2d._channel_affine(scale, value, bias)
    return scale * value + bias


def _channel_layernorm(value, weight, bias, eps, backend="auto"):
    """Return a fused inference result only inside the verified CUDA domain."""
    if torch.is_grad_enabled() or not value.is_cuda or torch.is_autocast_enabled("cuda"):
        return None
    backend = os.environ.get("CONVERSE2D_BACKEND", "") or backend
    if not isinstance(backend, str) or backend.lower() == "pytorch":
        return None
    tensors = (value, weight, bias)
    if (any(t.dtype != torch.float32 or t.layout != torch.strided for t in tensors)
            or value.ndim != 4 or value.shape[1] not in (32, 48, 64, 96, 128, 192)
            or weight.shape != (value.shape[1],) or bias.shape != weight.shape
            or weight.device != value.device or bias.device != value.device
            or value.shape[2] * value.shape[3] <= 1
            or not 0 < value.numel() * 4 <= 2**31 - 1
            or not all(t.is_contiguous() for t in tensors)
            or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0):
        return None
    # Check lazy flags before the custom-op dispatcher: InferenceMode can
    # materialize negative arguments and hide their original flags from C++.
    if any(t.is_neg() or t.is_conj() for t in tensors):
        return None
    _try_import_converse2d_ext()
    if hasattr(torch.ops.converse2d, "_channel_layernorm"):
        return torch.ops.converse2d._channel_layernorm(value, weight, bias, eps)
    return None


def _channel_layernorm_domain(value, weight, bias, eps, allow_mixed=False):
    """Shape/layout/dtype domain shared by the fused inference and training paths."""
    if (weight.dtype != torch.float32 or bias.dtype != torch.float32
            or (value.dtype != torch.float32
                and not (allow_mixed and value.dtype in (torch.float16, torch.bfloat16)))):
        return False
    tensors = (value, weight, bias)
    if (any(t.layout != torch.strided for t in tensors)
            or value.ndim != 4 or value.shape[1] not in (32, 48, 64, 96, 128, 192)
            or weight.shape != (value.shape[1],) or bias.shape != weight.shape
            or weight.device != value.device or bias.device != value.device
            or value.shape[2] * value.shape[3] <= 1
            or not 0 < value.numel() * 4 <= 2**31 - 1
            or not all(t.is_contiguous() for t in tensors)
            or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0):
        return False
    return not any(t.is_neg() or t.is_conj() for t in tensors)


class _ChannelLayerNormTraining(torch.autograd.Function):
    """Fused channels-first LayerNorm with a first-order fused VJP.

    The forward reuses the exact inference kernel (byte-identical to the ATen
    statistics) and keeps each pixel's mean and denominator. The first-order
    backward is one fused CUDA kernel plus a fixed-order ATen reduction for the
    channel vectors. Whenever a higher-order graph is requested the backward
    recomputes the original ATen expression and differentiates it, so second
    and third derivatives keep the native ATen path.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        output, mean, denominator = torch.ops.converse2d._channel_layernorm_forward_stats(
            x, weight, bias, eps)
        ctx.save_for_backward(x, weight, bias, mean, denominator)
        ctx.eps = eps
        ctx.set_materialize_grads(False)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None, None
        x, weight, bias, mean, denominator = ctx.saved_tensors
        needs = ctx.needs_input_grad[:3]
        if torch.is_grad_enabled():
            # Higher-order fallback: the native ATen graph of the original expression.
            with torch.enable_grad():
                leaves = [t for t, need in zip((x, weight, bias), needs) if need]
                u = x.mean(1, keepdim=True)
                s = (x - u).pow(2).mean(1, keepdim=True)
                output = weight[:, None, None] * ((x - u) / torch.sqrt(s + ctx.eps)) + bias[:, None, None]
                grads = iter(torch.autograd.grad(output, leaves, grad_output, create_graph=True))
            return (*(next(grads) if need else None for need in needs), None)
        if grad_output.is_neg() or grad_output.is_conj():
            grad_output = grad_output.resolve_neg().resolve_conj()
        dx, dw, db = torch.ops.converse2d._channel_layernorm_backward(
            grad_output.contiguous(), x, mean, denominator, weight, *needs)
        return dx, dw, db, None


def _channel_layernorm_training(value, weight, bias, eps, backend="auto"):
    """Return the fused training result only inside the verified CUDA domain."""
    if (not torch.is_grad_enabled() or not value.is_cuda or torch.is_autocast_enabled("cuda")
            or not (value.requires_grad or weight.requires_grad or bias.requires_grad)):
        return None
    backend = os.environ.get("CONVERSE2D_BACKEND", "") or backend
    if not isinstance(backend, str) or backend.lower() == "pytorch":
        return None
    if not _channel_layernorm_domain(value, weight, bias, eps):
        return None
    _try_import_converse2d_ext()
    if (hasattr(torch.ops.converse2d, "_channel_layernorm_forward_stats")
            and hasattr(torch.ops.converse2d, "_channel_layernorm_backward")):
        return _ChannelLayerNormTraining.apply(value, weight, bias, float(eps))
    return None


"""
# --------------------------------------------
# LayerNorm for Vision Normalization
# --------------------------------------------
"""
class LayerNorm(nn.Module):
    '''
    LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    '''

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.backend = "auto"
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            fused = _channel_layernorm(x, self.weight, self.bias, self.eps, self.backend)
            if fused is not None:
                return fused
            fused = _channel_layernorm_training(x, self.weight, self.bias, self.eps, self.backend)
            if fused is not None:
                return fused
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            if torch.is_grad_enabled() or x.numel() < 2**21:
                # The fused training prototype preserves first-order values,
                # but only large inference tensors showed repeatable gains.
                x = self.weight[:, None, None] * x + self.bias[:, None, None]
            else:
                x = _channel_affine(self.weight[:, None, None], x, self.bias[:, None, None], self.backend)
            return x


def sequential(*args):
    """Advanced nn.Sequential.

    Args:
        nn.Sequential, nn.Module

    Returns:
        nn.Sequential
    """
    if len(args) == 1:
        if isinstance(args[0], OrderedDict):
            raise NotImplementedError('sequential does not support OrderedDict input.')
        return args[0]  # No sequential is needed.
    modules = []
    for module in args:
        if isinstance(module, nn.Sequential):
            for submodule in module.children():
                modules.append(submodule)
        elif isinstance(module, nn.Module):
            modules.append(module)
    return nn.Sequential(*modules)

"""
# --------------------------------------------
# implementation of Converse2d operator ^_^
# --------------------------------------------
"""
class Converse2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale=1, padding=2, padding_mode='circular', eps=1e-5, backend: str = "auto", variant: str = "v7"):
        super(Converse2D, self).__init__()
        """
        Converse2D Operator for Image Restoration Tasks.

        Args:
            x (Tensor): Input tensor of shape (N, in_channels, H, W), where
                        N is the batch size, H and W are spatial dimensions.
            in_channels (int): Number of channels in the input tensor.
            out_channels (int): Number of channels produced by the operation.
            kernel_size (int): Size of the kernel.
            scale (int): Upsampling factor. For example, `scale=2` doubles the resolution.
            padding (int): Padding size. Recommended value is `kernel_size - 1`.
            padding_mode (str, optional): Padding method. One of {'reflect', 'replicate', 'circular', 'constant'}.
                                        Default is `circular`.
            eps (float, optional): Small value added to denominators for numerical stability.
                                Default is a small value like 1e-5.
            backend (str, optional): Backend for computing the convolution. One of {'auto', 'cuda', 'pytorch'}.
                                        Default is 'auto'.
            variant (str, optional): Only v7: full-spectrum training and half-spectrum inference.

        Returns:
            Tensor: Output tensor of shape (N, out_channels, H * scale, W * scale), where spatial dimensions
                    are upsampled by the given scale factor.
        """
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size =  kernel_size
        self.scale = scale
        self.padding = padding
        self.padding_mode = padding_mode
        self.eps = eps
        self.backend = backend.lower()
        self.variant = variant.lower()
        if self.variant != "v7":
            raise ValueError("FP32 release supports only variant v7")
        if self.backend not in ("auto", "cuda", "pytorch"):
            raise ValueError(f"backend must be 'auto' | 'cuda' | 'pytorch', got: {self.backend}")    

        # ensure depthwise
        assert self.out_channels == self.in_channels
        self.weight = nn.Parameter(torch.randn(1, self.in_channels, self.kernel_size, self.kernel_size))
        self.bias = nn.Parameter(torch.zeros(1, self.in_channels, 1, 1))
        self.weight.data = nn.functional.softmax(self.weight.data.view(1,self.in_channels,-1), dim=-1).view(1, self.in_channels, self.kernel_size, self.kernel_size)

        
    def forward(self, x):
        allow_mixed = _mixed_io_allowed()
        if self.weight.dtype != torch.float32 or self.bias.dtype != torch.float32:
            raise ValueError("Converse2D requires FP32 tensors")
        if x.dtype != torch.float32 and not (allow_mixed and x.dtype in (torch.float16, torch.bfloat16)):
            raise ValueError("Converse2D requires FP32 tensors")
        if x.is_cuda and x.dtype != torch.float32:
            _check_sm_mixed_dtype(x.dtype, x.device)

        differentiable = torch.is_grad_enabled() and any(
            t.requires_grad for t in (x, self.weight, self.bias))
        backend = (os.environ.get("CONVERSE2D_BACKEND", "") or self.backend).lower()
        if (x.dtype == torch.float32
                and type(self.scale) is int and self.scale == 2 and self.variant == "v7"
                and type(self.padding) is int and self.padding >= 0
                and isinstance(self.eps, (int, float))
                and 1.1754943508222875e-38 <= self.eps <= 3.4028234663852886e38
                and x.ndim == 4 and x.is_cuda and backend in ("auto", "cuda")
                and self.weight.ndim == 4 and self.weight.shape[-2:] == (2, 2)
                and not differentiable
                and (self.padding == 0 or (
                    self.padding_mode in ("replicate", "reflect", "circular", "constant")
                    and self.padding <= min(x.shape[-2:])
                    and (self.padding_mode != "reflect" or self.padding < min(x.shape[-2:]))))):
            _try_import_converse2d_ext()
            # The training schema is registered only in CUDA builds. A CPU-only
            # extension's nearest fallback still uses FFTs and cannot skip pad.
            if (_HAS_CONVERSE2D_EXT and hasattr(torch.ops.converse2d, "_training_full_spectral")
                    and hasattr(torch.ops.converse2d, "_nearest_k2_s2")):
                # Each LR pixel independently produces its own 2x2 block.
                # Padding followed by cropping whole blocks cancels exactly.
                # The inference result is now contiguous instead of a crop view.
                return torch.ops.converse2d._nearest_k2_s2(
                    x, self.weight, self.bias, float(self.eps), self.variant)
        if (type(self.scale) is int and self.scale == 1 and self.variant == "v7"
                and type(self.padding) is int and x.ndim == 4
                and 0 < self.padding <= min(x.shape[-2:]) and x.is_cuda
                and x.is_contiguous() and not x.is_neg() and not x.is_conj()
                and backend in ("auto", "cuda")):
            _try_import_converse2d_ext()
            if _HAS_CONVERSE2D_EXT:
                if (not differentiable and not torch.is_grad_enabled()
                        and (allow_mixed or x.dtype == torch.float32)
                        and self.padding_mode in ("circular", "replicate", "reflect", "constant")
                        and (self.padding_mode != "reflect" or self.padding < min(x.shape[-2:]))
                        and hasattr(torch.ops.converse2d, "_inference_padded_s1")):
                    return torch.ops.converse2d._inference_padded_s1(
                        x, self.weight, self.bias, int(self.padding), self.padding_mode, float(self.eps))
                if differentiable:
                    if self.padding_mode == "circular" and hasattr(torch.ops.converse2d, "_training_circular_s1"):
                        return torch.ops.converse2d._training_circular_s1(
                            x, self.weight, self.bias, int(self.padding), float(self.eps))
                    if (self.padding_mode in ("replicate", "reflect", "constant")
                            and (self.padding_mode != "reflect" or self.padding < min(x.shape[-2:]))
                            and hasattr(torch.ops.converse2d, "_training_padded_s1")
                            and hasattr(torch.ops.converse2d, "_training_path")
                            and torch.ops.converse2d._training_path() != "full"):
                        return torch.ops.converse2d._training_padded_s1(
                            x, self.weight, self.bias, int(self.padding), self.padding_mode, float(self.eps))

        if self.padding > 0:
            x = nn.functional.pad(x, pad=[self.padding, self.padding, self.padding, self.padding], mode=self.padding_mode, value=0)

        backend = (os.environ.get("CONVERSE2D_BACKEND", "") or self.backend).lower()
        if backend not in ("auto", "cuda", "pytorch"):
            raise ValueError("backend must be auto, cuda or pytorch")

        def _can_use_cuda_backend():
            _try_import_converse2d_ext()
            return (_HAS_CONVERSE2D_EXT and x.is_cuda)

        use_cuda_backend = False
        if backend == "cuda":
            if not _can_use_cuda_backend():
                raise RuntimeError("Converse2D backend='cuda' but CUDA extension is unavailable.")
            use_cuda_backend = True
        elif backend == "pytorch":
            use_cuda_backend = False
        else:  # "auto"
            use_cuda_backend = _can_use_cuda_backend()

        if use_cuda_backend:
            explicit_nearest = (x.dtype == torch.float32
                and type(self.scale) is int and self.scale == 2 and self.variant == "v7"
                and self.weight.ndim == 4 and self.weight.shape[-2:] == (2, 2)
                and not differentiable
                and hasattr(torch.ops.converse2d, "_nearest_k2_s2"))
            if explicit_nearest:
                # Padding was applied above. Preserve the existing crop below;
                # only this caller establishes the exact nearest-prior contract.
                out = torch.ops.converse2d._nearest_k2_s2(
                    x, self.weight, self.bias, float(self.eps), self.variant)
            elif (type(self.scale) is int and self.scale in (2, 3) and self.variant == "v7"
                  and hasattr(torch.ops.converse2d, "_nearest_forward")
                  and (not differentiable
                       or (hasattr(torch.ops.converse2d, "_training_path")
                           and torch.ops.converse2d._training_path() != "full"))):
                out = torch.ops.converse2d._nearest_forward(
                    x, self.weight, self.bias, int(self.scale), float(self.eps), self.variant)
            else:
                x0 = x if self.scale == 1 else F.interpolate(x, scale_factor=self.scale, mode='nearest')
                out = torch.ops.converse2d.forward(
                    x, x0, self.weight, self.bias, int(self.scale), float(self.eps), self.variant
                )
        else:
            orig_dtype = x.dtype
            x_work = x.float() if orig_dtype != torch.float32 else x
            x0 = x_work if self.scale == 1 else F.interpolate(x_work, scale_factor=self.scale, mode='nearest')
            solver = converse2d_reference if backend == "pytorch" else converse2d_fp32
            out = solver(x_work, x0, self.weight, self.bias, self.scale, self.eps)
            if orig_dtype != torch.float32:
                out = out.to(orig_dtype)

        if self.padding > 0:
            out = out[..., self.padding*self.scale:-self.padding*self.scale, self.padding*self.scale:-self.padding*self.scale]

        return out

    def splits(self, a, scale):
        '''
        Split tensor `a` into `scale x scale` distinct blocks.
        Args:
            a: Tensor of shape (..., W, H)
            scale: Split factor
        Returns:
            b: Tensor of shape (..., W/scale, H/scale, scale^2)
        '''
        *leading_dims, W, H = a.size()
        W_s, H_s = W // scale, H // scale

        # Reshape to separate the scale factors
        b = a.view(*leading_dims, scale, W_s, scale, H_s)

        # Generate the permutation order
        permute_order = list(range(len(leading_dims))) + [len(leading_dims) + 1, len(leading_dims) + 3, len(leading_dims), len(leading_dims) + 2]
        b = b.permute(*permute_order).contiguous()

        # Combine the scale dimensions
        b = b.view(*leading_dims, W_s, H_s, scale * scale)
        return b


    def p2o(self, psf, shape):
        '''
        Convert point-spread function to optical transfer function.
        otf = p2o(psf) computes the Fast Fourier Transform (FFT) of the
        point-spread function (PSF) array and creates the optical transfer
        function (OTF) array that is not influenced by the PSF off-centering.
        Args:
            psf: NxCxhxw
            shape: [H, W]
        Returns:
            otf: NxCxHxWx2
        '''
        otf = torch.zeros(psf.shape[:-2] + shape).type_as(psf)
        otf[...,:psf.shape[-2],:psf.shape[-1]].copy_(psf)
        otf = torch.roll(otf, (-int(psf.shape[-2]/2), -int(psf.shape[-1]/2)), dims=(-2, -1))
        otf = torch.fft.fftn(otf, dim=(-2,-1))

        return otf

    def upsample(self, x, scale=3):
        '''s-fold upsampler
        Upsampling the spatial size by filling the new entries with zeros
        x: tensor image, NxCxWxH
        '''
        st = 0
        z = torch.zeros((x.shape[0], x.shape[1], x.shape[2]*scale, x.shape[3]*scale)).type_as(x)
        z[..., st::scale, st::scale].copy_(x)
        return z


"""
# --------------------------------------------
# implementation of Converse Block
# --------------------------------------------
"""
class ConverseBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, scale=1, padding=2, padding_mode='replicate', eps=1e-5):
        super(ConverseBlock, self).__init__()
        """
        ConverseBlock: A Convolutional Block for Image Restoration using Converse2D Operations.

        This block consists of two main sub-blocks, each incorporating normalization, pointwise convolution,
        non-linearity, and (optionally) a custom reverse convolution (`Converse2D`) for learnable upsampling.
        It also includes residual connections to preserve information and improve gradient flow.

        Args:
            in_channels (int): Number of channels in the input tensor.
            out_channels (int): Number of channels to be produced by the block.
            kernel_size (int, optional): Kernel size used in the `Converse2D` operation. Default: 3.
            scale (int, optional): Upsampling scale factor. Default: 1 (no upsampling).
            padding (int, optional): Padding size for `Converse2D`. Default: 2.
            padding_mode (str, optional): Padding mode to use in `Converse2D`. One of {'reflect', 'replicate', 'circular', 'constant'}. Default: 'circular'.
            eps (float, optional): A small epsilon value for numerical stability in normalization layers. Default: 1e-6.

        Forward:
            x (Tensor): Input tensor of shape (N, in_channels, H, W)
            Returns:
                Tensor: Output tensor of shape (N, out_channels, H * scale, W * scale)
        """

        self.conv1 = nn.Sequential(LayerNorm(in_channels, eps=1e-5, data_format="channels_first"),
                                   nn.Conv2d(in_channels, 2*out_channels, 1, 1, 0),
                                   nn.GELU(),
                                   Converse2D(2*out_channels, 2*out_channels, kernel_size, scale=scale, padding=padding, padding_mode=padding_mode, eps=eps), 
                                   nn.GELU(),
                                   nn.Conv2d(2*out_channels, out_channels, 1, 1, 0))
                                  
        self.conv2 = nn.Sequential(LayerNorm(in_channels, eps=1e-5, data_format="channels_first"),
                                   nn.Conv2d(out_channels, 2*out_channels, 1, 1, 0),
                                   nn.GELU(),
                                   nn.Conv2d(2*out_channels, out_channels, 1, 1, 0))
                                  
    def forward(self, x):
        x = self.conv1(x) + x
        x = self.conv2(x) + x
        return x


def _periph_fusion_enabled():
    val = os.environ.get("CONVERSE2D_PERIPHERAL_FUSION", "1").strip().lower()
    return val not in ("0", "false", "off", "no")


def _periph_recompute_mode(block):
    mode = getattr(block, "recompute_peripheral", None)
    if mode is None:
        mode = os.environ.get("CONVERSE2D_PERIPHERAL_RECOMPUTE", "none")
    return str(mode).strip().lower()


_SM_CC_CACHE = {}


def amp_mode():
    """Return normalized CONVERSE2D_AMP_MODE: 'off' (default), 'io', 'branch', or 'full'."""
    raw = os.environ.get("CONVERSE2D_AMP_MODE", "off").strip().lower()
    if raw in ("", "0", "false", "off", "none"):
        return "off"
    if raw in ("io", "branch", "full"):
        return raw
    raise ValueError(f"CONVERSE2D_AMP_MODE must be off, io, branch, or full; got {raw!r}")


def amp_dtype_setting():
    """Return normalized CONVERSE2D_AMP_DTYPE: 'auto' (default), 'fp16', or 'bf16'."""
    raw = os.environ.get("CONVERSE2D_AMP_DTYPE", "auto").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in ("fp16", "float16", "half"):
        return "fp16"
    if raw in ("bf16", "bfloat16"):
        return "bf16"
    raise ValueError(f"CONVERSE2D_AMP_DTYPE must be auto, fp16, or bf16; got {raw!r}")


def _mixed_io_allowed():
    if amp_mode() != "off":
        return True
    _try_import_converse2d_ext()
    if _HAS_CONVERSE2D_EXT and hasattr(torch.ops.converse2d, "_mixed_io"):
        return bool(torch.ops.converse2d._mixed_io())
    return False


def _device_cc_int(device):
    idx = 0 if device is None else (device.index if device.index is not None else torch.cuda.current_device())
    val = _SM_CC_CACHE.get(idx)
    if val is None:
        major, minor = torch.cuda.get_device_capability(idx)
        val = major * 10 + minor
        _SM_CC_CACHE[idx] = val
    return val


def sm_supports_mixed_dtype(cc, dtype):
    if dtype == torch.float32:
        return True
    if dtype == torch.float16:
        return cc >= 75
    if dtype == torch.bfloat16:
        return cc >= 80
    return False


def _check_sm_mixed_dtype(dtype, device, cc_override=None):
    if dtype == torch.float32:
        return
    cc = _device_cc_int(device) if cc_override is None else int(cc_override)
    if not sm_supports_mixed_dtype(cc, dtype):
        req = "8.0 (sm_80+)" if dtype == torch.bfloat16 else "7.5 (sm_75+)"
        label = "BF16" if dtype == torch.bfloat16 else "FP16"
        raise ValueError(
            f"{label} mixed precision requires Compute Capability >= {req}; "
            f"device sm_{cc} does not natively support {label} Tensor Cores"
        )


def resolve_amp_dtype(device=None, is_training=False, mode=None, dtype=None, cc_override=None):
    """Hardware SM-capability precision policy:
    - cc < 75: FP32 only.
    - 75 <= cc < 80 (Turing sm_75, e.g. T4): FP16 for both inference and training; BF16 rejected.
    - cc >= 80 (Ampere/Ada/Blackwell sm_80+): under 'auto', FP16 for inference (10-bit mantissa)
      and BF16 for training (8-bit FP32 exponent, no GradScaler needed).
    """
    m = amp_mode() if mode is None else str(mode).strip().lower()
    if m not in ("branch", "full"):
        return torch.float32
    dt_setting = amp_dtype_setting() if dtype is None else str(dtype).strip().lower()
    if dt_setting in ("", "auto"):
        dt_setting = "auto"
    elif dt_setting in ("fp16", "float16", "half"):
        dt_setting = "fp16"
    elif dt_setting in ("bf16", "bfloat16"):
        dt_setting = "bf16"
    else:
        raise ValueError(f"AMP dtype must be auto, fp16, or bf16; got {dt_setting!r}")
    cc = _device_cc_int(device) if cc_override is None else int(cc_override)
    if dt_setting == "auto":
        if cc < 75:
            return torch.float32
        if cc < 80:
            return torch.float16
        return torch.bfloat16 if is_training else torch.float16
    target = torch.bfloat16 if dt_setting == "bf16" else torch.float16
    _check_sm_mixed_dtype(target, device, cc_override=cc)
    return target


def needs_grad_scaler(device=None, mode=None, dtype=None, cc_override=None):
    return resolve_amp_dtype(
        device=device, is_training=True, mode=mode, dtype=dtype, cc_override=cc_override
    ) == torch.float16


def _resolve_block_branch_dtype(x, mode=None, dtype=None):
    if x.dtype in (torch.float16, torch.bfloat16):
        if x.is_cuda:
            _check_sm_mixed_dtype(x.dtype, x.device)
        return x.dtype
    m = amp_mode() if mode is None else mode
    if m in ("branch", "full"):
        return resolve_amp_dtype(
            x.device if x.is_cuda else None,
            is_training=torch.is_grad_enabled(),
            mode=m,
            dtype=dtype,
        )
    return torch.float32


def _plain_fp32_cuda(t):
    return (isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.float32
            and t.layout == torch.strided and t.is_contiguous()
            and not t.is_neg() and not t.is_conj())


def _plain_low_cuda(t):
    return (isinstance(t, torch.Tensor) and t.is_cuda
            and t.dtype in (torch.float16, torch.bfloat16)
            and sm_supports_mixed_dtype(_device_cc_int(t.device), t.dtype)
            and t.layout == torch.strided and t.is_contiguous()
            and not t.is_neg() and not t.is_conj())


def _is_standard_pw1x1(mod, cin, cout, device):
    return (isinstance(mod, nn.Conv2d)
            and mod.stride == (1, 1) and mod.padding == (0, 0)
            and mod.dilation == (1, 1) and mod.groups == 1
            and mod.padding_mode == "zeros"
            and mod.bias is not None
            and tuple(mod.weight.shape) == (cout, cin, 1, 1)
            and tuple(mod.bias.shape) == (cout,)
            and _plain_fp32_cuda(mod.weight) and _plain_fp32_cuda(mod.bias)
            and mod.weight.device == device and mod.bias.device == device)


def _nhwc_block_eligible(x, block, mode=None):
    if not isinstance(x, torch.Tensor) or not _periph_fusion_enabled():
        return False
    m = amp_mode() if mode is None else mode
    allow_low_x = _mixed_io_allowed() and (m in ("io", "full") or (m == "off" and x.dtype != torch.float32))
    if x.ndim != 4 or not (_plain_fp32_cuda(x) or (allow_low_x and _plain_low_cuda(x))):
        return False
    if torch.is_autocast_enabled("cuda"):
        return False
    branch_dt = _resolve_block_branch_dtype(x, mode=m)
    if branch_dt == torch.float32 and (
            torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
        return False
    if torch.are_deterministic_algorithms_enabled() and not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        return False
    if os.environ.get("CONVERSE2D_BACKEND", "").lower() == "pytorch":
        return False
    if not (isinstance(block.conv1, nn.Sequential) and len(block.conv1) == 6
            and isinstance(block.conv2, nn.Sequential) and len(block.conv2) == 4):
        return False
    ln1, pw1_1, gelu1_1, conv2d_op, gelu1_2, pw1_2 = block.conv1
    ln2, pw2_1, gelu2_1, pw2_2 = block.conv2
    if not (isinstance(ln1, LayerNorm) and isinstance(ln2, LayerNorm)
            and isinstance(gelu1_1, nn.GELU) and isinstance(gelu1_2, nn.GELU)
            and isinstance(gelu2_1, nn.GELU)):
        return False
    if any(getattr(m_op, "backend", "auto").lower() == "pytorch"
           for m_op in (ln1, pw1_1, conv2d_op, pw1_2, ln2, pw2_1, pw2_2)):
        return False
    if any(getattr(g, "approximate", "none") != "none" for g in (gelu1_1, gelu1_2, gelu2_1)):
        return False
    B, C, H, W = x.shape
    if C not in (32, 48, 64, 96, 128, 192) or H * W <= 1 or not (0 < x.numel() * 4 <= 2**31 - 1):
        return False
    dev = x.device
    if not (_channel_layernorm_domain(x, ln1.weight, ln1.bias, ln1.eps, allow_mixed=allow_low_x)
            and _channel_layernorm_domain(x, ln2.weight, ln2.bias, ln2.eps, allow_mixed=allow_low_x)
            and ln1.data_format == "channels_first" and ln2.data_format == "channels_first"):
        return False
    if not (_is_standard_pw1x1(pw1_1, C, 2 * C, dev)
            and _is_standard_pw1x1(pw1_2, 2 * C, C, dev)
            and _is_standard_pw1x1(pw2_1, C, 2 * C, dev)
            and _is_standard_pw1x1(pw2_2, 2 * C, C, dev)):
        return False
    if not (_plain_fp32_cuda(block.alpha1) and _plain_fp32_cuda(block.alpha2)
            and tuple(block.alpha1.shape) == (1, C, 1, 1)
            and tuple(block.alpha2.shape) == (1, C, 1, 1)
            and block.alpha1.device == dev and block.alpha2.device == dev):
        return False
    _try_import_converse2d_ext()
    ops = torch.ops.converse2d
    return (_HAS_CONVERSE2D_EXT
            and hasattr(ops, "_channel_layernorm_nhwc_forward_stats")
            and hasattr(ops, "_channel_layernorm_nhwc_backward")
            and hasattr(ops, "_alpha_residual_nhwc_forward")
            and hasattr(ops, "_alpha_residual_nhwc_backward")
            and hasattr(ops, "_fused_gelu_nhwc_bwd_bias")
            and hasattr(ops, "_fused_gelu_nhwc_to_nchw_fwd")
            and hasattr(ops, "_fused_gelu_nhwc_to_nchw_bwd")
            and hasattr(ops, "_fused_gelu_nchw_to_nhwc_fwd")
            and hasattr(ops, "_fused_gelu_nchw_to_nhwc_bwd"))


def _aten_channels_first_ln(x, w, b, eps):
    u = x.mean(1, keepdim=True)
    s = (x - u).pow(2).mean(1, keepdim=True)
    return w[:, None, None] * ((x - u) / torch.sqrt(s + eps)) + b[:, None, None]


_AMPERE_NN_CAP_CACHE = {}
_L2_CACHE_BYTES_CACHE = {}
_SM_COUNT_CACHE = {}
_RIDGE_POINT_CACHE = {}


def _is_ampere_device(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    flag = _AMPERE_NN_CAP_CACHE.get(idx)
    if flag is None:
        major, minor = torch.cuda.get_device_capability(idx)
        flag = major == 8 and minor < 9
        _AMPERE_NN_CAP_CACHE[idx] = flag
    return flag


def _device_l2_bytes(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    val = _L2_CACHE_BYTES_CACHE.get(idx)
    if val is None:
        val = int(torch.cuda.get_device_properties(idx).L2_cache_size)
        _L2_CACHE_BYTES_CACHE[idx] = val
    return val


def _device_sm_count(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    val = _SM_COUNT_CACHE.get(idx)
    if val is None:
        val = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = val
    return val


def _device_l2_per_sm(device):
    return _device_l2_bytes(device) // max(_device_sm_count(device), 1)


def _sm_tc_fp32_mult(major, minor):
    """Dense FP16/BF16 Tensor Core throughput with FP32 accumulation vs FP32."""
    if (major, minor) == (7, 5):
        return 8.0
    if (major, minor) == (8, 0) or 10 <= major < 12:
        return 16.0
    if (major, minor) == (9, 0):
        return 15.0
    if major == 12 or (major, minor) == (8, 6):
        return 2.0
    return 4.0


def _device_fp32_ridge_point(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    val = _RIDGE_POINT_CACHE.get(idx)
    if val is None:
        ops = torch.ops.converse2d
        val = float(ops._device_fp32_ridge_point(idx)) if hasattr(ops, "_device_fp32_ridge_point") else 0.0
        _RIDGE_POINT_CACHE[idx] = val
    return val


def _batch_slab_ranges(B, C, H, W, device, live_planes=3,
                       branch_dtype=torch.float32, res_dtype=torch.float32):
    """Derive balanced L2-resident batch slabs via Roofline bandwidth gating + hardware L2 size.

    A minimum L2 capacity per SM keeps slabs large enough to fill the GPU.
    The DRAM ridge point must also exceed pointwise 1x1 arithmetic intensity.
    Override via CONVERSE2D_L2_SLAB_BUDGET (default 0.85; <= 0 disables).

    `live_planes` is the number of C-channel planes simultaneously live in L2:
      - Training sub-blocks (Pre/Post/FFN): 3 planes (1 residual + 2C expanded branch).
      - Inference full block (Conv1+Converse2D+FFN): 5 planes (1 residual + 2C + 2C branch).
    """
    if B <= 1:
        return ((0, B),)
    env_budget = os.environ.get("CONVERSE2D_L2_SLAB_BUDGET")
    explicit_budget = env_budget is not None and env_budget.strip() != ""
    if explicit_budget:
        budget_frac = float(env_budget)
        if budget_frac <= 0.0:
            return ((0, B),)
    else:
        # Match the C++ high-L2-per-SM threshold in core/runtime.h.
        if 0 < _device_l2_per_sm(device) < 512 * 1024:
            return ((0, B),)
        ridge = _device_fp32_ridge_point(device)
        if branch_dtype == torch.float32:
            # Pointwise 1x1 (C <-> 2C) arithmetic intensity: (2*C*2C) / (3*C*4) = C / 3 FLOP/Byte.
            if ridge > 0.0 and ridge <= (C / 3.0):
                return ((0, B),)
        else:
            major, minor = divmod(_device_cc_int(device), 10)
            tc_mult = _sm_tc_fp32_mult(major, minor)
            if ridge > 0.0 and (ridge * tc_mult) <= ((2.0 * C) / 3.0):
                return ((0, B),)
        budget_frac = 0.85
    ops = torch.ops.converse2d
    if not (hasattr(ops, "_alpha_residual_nhwc_forward_into")
            and hasattr(ops, "_fused_gelu_nhwc_to_nchw_fwd_into")
            and hasattr(ops, "_fused_gelu_nchw_to_nhwc_bwd_into")
            and hasattr(ops, "_channel_layernorm_nhwc_backward_into")):
        return ((0, B),)
    l2_bytes = _device_l2_bytes(device)
    if l2_bytes <= 0:
        return ((0, B),)
    res_b = 4 if res_dtype == torch.float32 else 2
    branch_b = 4 if branch_dtype == torch.float32 else 2
    sample_working_bytes = C * H * W * (res_b + (live_planes - 1) * branch_b)
    if not explicit_budget and sample_working_bytes > budget_frac * l2_bytes:
        return ((0, B),)
    max_slab = max(1, int((budget_frac * l2_bytes) // sample_working_bytes))
    if B <= max_slab:
        return ((0, B),)
    n_slabs = (B + max_slab - 1) // max_slab
    base, rem = divmod(B, n_slabs)
    ranges = []
    pos = 0
    for i in range(n_slabs):
        sz = base + (1 if i < rem else 0)
        ranges.append((pos, pos + sz))
        pos += sz
    return tuple(ranges)


def _use_cublaslt():
    val = os.environ.get("CONVERSE2D_CUBLASLT", "1").strip().lower()
    if val in ("0", "false", "off", "no"):
        return False
    return _HAS_CONVERSE2D_EXT and hasattr(torch.ops.converse2d, "_pointwise_lt_linear")


def _want_lt_nn(x, w2):
    # On sm_120 (and sm_8x/9x), tall-skinny FP32 expansion (N > K, e.g. 64->128)
    # achieves ~12-15% higher bandwidth via cuBLASLt NN than TN.
    return (x.dtype == torch.float32 and w2.shape[0] > w2.shape[1]
            and x.shape[0] >= 8192 and _use_cublaslt())


def _use_nn_weight_transpose(x):
    # On Ampere with large M (>= 16384), cuBLAS's TN heuristic for tall-skinny
    # FP32 F.linear selects ampere_sgemm_32x128_tn (~3.1x slower than NN dgrad).
    # For FP16/BF16 Tensor Cores, TN (F.linear) is the native unit-K-stride MMA layout.
    return x.dtype == torch.float32 and x.shape[0] >= 16384 and _is_ampere_device(x.device)


def _prep_nn_weight(w2, m_rows, device):
    if w2.dtype == torch.float32 and (
            (m_rows >= 16384 and _is_ampere_device(device))
            or (w2.shape[0] > w2.shape[1] and m_rows >= 8192 and _use_cublaslt())):
        return w2.t().contiguous()
    return None


def _ln_nhwc_fwd(ops, x, ln_w, ln_b, eps, branch_dtype):
    if branch_dtype == x.dtype:
        return ops._channel_layernorm_nhwc_forward_stats(x, ln_w, ln_b, eps)
    return ops._channel_layernorm_nhwc_forward_stats(x, ln_w, ln_b, eps, branch_dtype)


def _ln_pure_nhwc_fwd(ops, x_nhwc, ln_w, ln_b, eps, branch_dtype, return_stats=True):
    out_dt = None if branch_dtype == x_nhwc.dtype else branch_dtype
    return ops._channel_layernorm_pure_nhwc_forward_stats(
        x_nhwc, ln_w, ln_b, eps, out_dt, return_stats)


def _infer_pw_params(pw_mod, cout, cin, branch_dtype):
    w = pw_mod.weight
    b = pw_mod.bias
    if branch_dtype == torch.float32:
        return w.view(cout, cin), b
    key = (
        branch_dtype,
        w.data_ptr(), w._version, w.stride(), w.is_neg(), w.is_conj(),
        b.data_ptr(), b._version, b.stride(), b.is_neg(), b.is_conj(),
    )
    cache = getattr(pw_mod, "_amp_infer_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    w_low = w.view(cout, cin).to(branch_dtype)
    b_low = b.to(branch_dtype)
    if not torch.cuda.is_current_stream_capturing():
        pw_mod._amp_infer_cache = (key, w_low, b_low)
    return w_low, b_low


def _infer_pw_tc_params(pw_mod, cout, cin, branch_dtype):
    """Cached (w_low [cout, cin], b_fp32 [cout]) for fused Tensor Core inference ops."""
    w = pw_mod.weight
    b = pw_mod.bias
    key = (
        branch_dtype,
        w.data_ptr(), w._version, w.stride(), w.is_neg(), w.is_conj(),
        b.data_ptr(), b._version, b.stride(), b.is_neg(), b.is_conj(),
    )
    cache = getattr(pw_mod, "_tc_infer_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1], cache[2]
    w_low = w.view(cout, cin).to(branch_dtype).contiguous()
    b_fp32 = b.view(cout).contiguous()
    if not torch.cuda.is_current_stream_capturing():
        pw_mod._tc_infer_cache = (key, w_low, b_fp32)
    return w_low, b_fp32


def _infer_pw_params_wt(pw_mod, cout, cin, branch_dtype, slab_m, device):
    w2, b = _infer_pw_params(pw_mod, cout, cin, branch_dtype)
    want_wt = (branch_dtype == torch.float32 and (
        (slab_m >= 16384 and _is_ampere_device(device))
        or (cout > cin and slab_m >= 8192 and _use_cublaslt())))
    if not want_wt:
        return w2, b, None
    w = pw_mod.weight
    key = (w.data_ptr(), w._version, w.stride(), w.is_neg(), w.is_conj())
    cache = getattr(pw_mod, "_nn_wt_cache", None)
    if cache is not None and cache[0] == key:
        return w2, b, cache[1]
    wt = w2.t().contiguous()
    if not torch.cuda.is_current_stream_capturing():
        pw_mod._nn_wt_cache = (key, wt)
    return w2, b, wt


def _nhwc_linear(x, w2, bias, wt=None, fuse_gelu=False):
    if _use_cublaslt():
        ops = torch.ops.converse2d
        if wt is not None:
            return ops._pointwise_lt_mm(x, wt, bias, fuse_gelu)
        if _use_nn_weight_transpose(x) or _want_lt_nn(x, w2):
            return ops._pointwise_lt_mm(x, w2.t().contiguous(), bias, fuse_gelu)
        return ops._pointwise_lt_linear(x, w2, bias, fuse_gelu)
    # On Ampere, torch.addmm(bias, x, wt) with beta=1 triggers ampere_sgemm_64x64_nn
    # (~3.1x slower on [M, 128] @ [128, 64]) whereas beta=0 torch.mm selects ampere_sgemm_32x128_nn.
    if wt is not None:
        out = torch.mm(x, wt)
        if bias is not None:
            out.add_(bias)
        return F.gelu(out) if fuse_gelu else out
    if _use_nn_weight_transpose(x):
        out = torch.mm(x, w2.t().contiguous())
        if bias is not None:
            out.add_(bias)
        return F.gelu(out) if fuse_gelu else out
    out = F.linear(x, w2, bias)
    return F.gelu(out) if fuse_gelu else out


def _nhwc_dgrad(dy_nhwc, w2):
    if _use_cublaslt() and hasattr(torch.ops.converse2d, "_pointwise_lt_mm"):
        return torch.ops.converse2d._pointwise_lt_mm(dy_nhwc, w2, None, False)
    return torch.matmul(dy_nhwc, w2)


def _acc_param(acc, val):
    if acc is None:
        return val
    acc.add_(val)
    return acc


def _can_use_lt_wgrad(dy, x):
    return (dy.is_cuda and x.device == dy.device and dy.dtype == x.dtype
            and dy.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and dy.is_contiguous() and x.is_contiguous()
            and not (dy.is_neg() or x.is_neg())
            and _use_cublaslt())


def _wgrad_mm(dy_nhwc, x_nhwc):
    ops = torch.ops.converse2d
    if _can_use_lt_wgrad(dy_nhwc, x_nhwc) and hasattr(ops, "_pointwise_lt_wgrad"):
        return ops._pointwise_lt_wgrad(dy_nhwc, x_nhwc)
    if dy_nhwc.dtype == torch.float32:
        return torch.matmul(dy_nhwc.t(), x_nhwc)
    return torch.mm(dy_nhwc.t(), x_nhwc, out_dtype=torch.float32)


def _acc_wgrad(acc, dy_nhwc, x_nhwc):
    if acc is None:
        return _wgrad_mm(dy_nhwc, x_nhwc)
    ops = torch.ops.converse2d
    if (acc.device == dy_nhwc.device and acc.dtype == torch.float32
            and acc.is_contiguous() and not acc.is_neg()
            and _can_use_lt_wgrad(dy_nhwc, x_nhwc) and hasattr(ops, "_pointwise_lt_wgrad_acc")):
        ops._pointwise_lt_wgrad_acc(dy_nhwc, x_nhwc, acc)
        return acc
    if dy_nhwc.dtype == torch.float32:
        acc.addmm_(dy_nhwc.t(), x_nhwc)
        return acc
    return torch.addmm(acc, dy_nhwc.t(), x_nhwc, out_dtype=torch.float32)


class _NHWCConv1Pre(torch.autograd.Function):
    """Fused LN1 -> PW1_1 (NHWC cuBLAS GEMM) -> GELU1_1 (NHWC->NCHW) with L2 slabbing & optional recompute."""

    @staticmethod
    def forward(ctx, x, ln_w, ln_b, pw_w, pw_b, eps, recompute, branch_dtype=torch.float32,
                res_box=None):
        B, C, H, W = x.shape
        ops = torch.ops.converse2d
        w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
        w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
        pw_bb = pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)
        ranges = _batch_slab_ranges(B, C, H, W, x.device, live_planes=3,
                                    branch_dtype=branch_dtype, res_dtype=x.dtype)
        if len(ranges) == 1:
            ln_nhwc, mean, den = _ln_nhwc_fwd(ops, x, ln_w, ln_b, eps, branch_dtype)
            pw_nhwc = _nhwc_linear(ln_nhwc, w2_b, pw_bb)
            out_nchw = ops._fused_gelu_nhwc_to_nchw_fwd(pw_nhwc, B, H, W)
            if recompute:
                ctx.save_for_backward(x, ln_w, ln_b, pw_w, pw_b)
            else:
                ctx.save_for_backward(x, ln_w, ln_b, pw_w, pw_b, mean, den, ln_nhwc, pw_nhwc)
        else:
            out_nchw = torch.empty((B, pw_w.shape[0], H, W), device=x.device, dtype=branch_dtype)
            max_bs = max(b1 - b0 for b0, b1 in ranges)
            wt = _prep_nn_weight(w2_b, max_bs * H * W, x.device)
            saved = []
            for b0, b1 in ranges:
                xs = x[b0:b1]
                ln_s, mean_s, den_s = _ln_nhwc_fwd(ops, xs, ln_w, ln_b, eps, branch_dtype)
                pw_s = _nhwc_linear(ln_s, w2_b, pw_bb, wt)
                ops._fused_gelu_nhwc_to_nchw_fwd_into(pw_s, b1 - b0, H, W, out_nchw[b0:b1])
                if not recompute:
                    saved.extend((mean_s, den_s, ln_s, pw_s))
            if recompute:
                ctx.save_for_backward(x, ln_w, ln_b, pw_w, pw_b)
            else:
                ctx.save_for_backward(x, ln_w, ln_b, pw_w, pw_b, *saved)
        ctx.eps = eps
        ctx.recompute = recompute
        ctx.ranges = ranges
        ctx.branch_dtype = branch_dtype
        ctx.res_box = res_box
        ctx.set_materialize_grads(False)
        return out_nchw

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None, None, None, None, None, None, None, None, None
        needs = ctx.needs_input_grad[:5]
        if torch.is_grad_enabled():
            x, ln_w, ln_b, pw_w, pw_b = ctx.saved_tensors[:5]
            with torch.enable_grad():
                inputs = (x, ln_w, ln_b, pw_w, pw_b)
                leaves = [t for t, n in zip(inputs, needs) if n]
                xf = x.float() if x.dtype != torch.float32 else x
                out = F.gelu(F.conv2d(_aten_channels_first_ln(xf, ln_w, ln_b, ctx.eps), pw_w, pw_b))
                if ctx.branch_dtype != torch.float32:
                    out = out.to(ctx.branch_dtype)
                grads = iter(torch.autograd.grad(out, leaves, grad_out, create_graph=True))
            return (*(next(grads) if n else None for n in needs), None, None, None, None)

        grad_out = grad_out.resolve_neg().resolve_conj().contiguous()
        need_x, need_lnw, need_lnb, need_pww, need_pwb = needs
        need_ln_any = need_x or need_lnw or need_lnb
        res_grad = None
        if ctx.res_box is not None:
            if need_x:
                res_grad = ctx.res_box[0]
            ctx.res_box[0] = None
        ops = torch.ops.converse2d
        ranges = ctx.ranges
        branch_dtype = ctx.branch_dtype
        if len(ranges) == 1:
            if ctx.recompute:
                x, ln_w, ln_b, pw_w, pw_b = ctx.saved_tensors
                w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
                w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
                pw_bb = pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)
                ln_nhwc, mean, den = _ln_nhwc_fwd(ops, x, ln_w, ln_b, ctx.eps, branch_dtype)
                pw_nhwc = _nhwc_linear(ln_nhwc, w2_b, pw_bb)
            else:
                x, ln_w, ln_b, pw_w, pw_b, mean, den, ln_nhwc, pw_nhwc = ctx.saved_tensors
                w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if need_ln_any else None

            dpw_nhwc, dpw_b = ops._fused_gelu_nhwc_to_nchw_bwd(grad_out, pw_nhwc, need_pwb)
            if not need_pwb:
                dpw_b = None
            dpw_w = _wgrad_mm(dpw_nhwc, ln_nhwc).view_as(pw_w) if need_pww else None
            dln_nhwc = _nhwc_dgrad(dpw_nhwc, w2_b) if need_ln_any else None
            if need_ln_any:
                dx, dln_w, dln_b = ops._channel_layernorm_nhwc_backward(
                    dln_nhwc, x, mean, den, ln_w, res_grad, need_x, need_lnw, need_lnb)
                if not need_x:
                    dx = None
                if not need_lnw:
                    dln_w = None
                if not need_lnb:
                    dln_b = None
            else:
                dx = dln_w = dln_b = None
            return dx, dln_w, dln_b, dpw_w, dpw_b, None, None, None, None

        x, ln_w, ln_b, pw_w, pw_b = ctx.saved_tensors[:5]
        saved_slabs = ctx.saved_tensors[5:]
        w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
        w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
        pw_bb = (pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)) if ctx.recompute else None
        H, W = x.shape[2], x.shape[3]
        max_bs = max(b1 - b0 for b0, b1 in ranges)
        wt = _prep_nn_weight(w2_b, max_bs * H * W, x.device) if ctx.recompute else None
        dx = torch.empty_like(x) if need_x else None
        dln_w = dln_b = dpw_w2 = dpw_b = None

        for idx, (b0, b1) in enumerate(ranges):
            xs = x[b0:b1]
            gs = grad_out[b0:b1]
            if ctx.recompute:
                ln_s, mean_s, den_s = _ln_nhwc_fwd(ops, xs, ln_w, ln_b, ctx.eps, branch_dtype)
                pw_s = _nhwc_linear(ln_s, w2_b, pw_bb, wt)
            else:
                off = idx * 4
                mean_s, den_s, ln_s, pw_s = saved_slabs[off:off + 4]
            dpw_s, dpw_bs = ops._fused_gelu_nhwc_to_nchw_bwd(gs, pw_s, need_pwb)
            if need_pwb:
                dpw_b = _acc_param(dpw_b, dpw_bs)
            if need_pww:
                dpw_w2 = _acc_wgrad(dpw_w2, dpw_s, ln_s)
            if need_ln_any:
                dln_s = _nhwc_dgrad(dpw_s, w2_b)
                dln_ws, dln_bs = ops._channel_layernorm_nhwc_backward_into(
                    dln_s, xs, mean_s, den_s, ln_w,
                    res_grad[b0:b1] if res_grad is not None else None,
                    dx[b0:b1] if need_x else None, need_x, need_lnw, need_lnb)
                if need_lnw:
                    dln_w = _acc_param(dln_w, dln_ws)
                if need_lnb:
                    dln_b = _acc_param(dln_b, dln_bs)

        dpw_w = dpw_w2.view_as(pw_w) if need_pww else None
        return dx, dln_w, dln_b, dpw_w, dpw_b, None, None, None, None


class _NHWCConv1Post(torch.autograd.Function):
    """Fused GELU1_2 (NCHW->NHWC) -> PW1_2 (NHWC cuBLAS GEMM) -> alpha1 * out + residual."""

    @staticmethod
    def forward(ctx, c_out, residual, alpha, pw_w, pw_b, recompute, branch_dtype=torch.float32,
                res_box=None):
        c_out_c = c_out.resolve_neg().resolve_conj().contiguous()
        B, C, H, W = residual.shape
        ops = torch.ops.converse2d
        w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
        w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
        pw_bb = pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)
        ranges = _batch_slab_ranges(B, C, H, W, residual.device, live_planes=3,
                                    branch_dtype=branch_dtype, res_dtype=residual.dtype)
        if len(ranges) == 1:
            gelu_nhwc = ops._fused_gelu_nchw_to_nhwc_fwd(c_out_c)
            pw_nhwc = _nhwc_linear(gelu_nhwc, w2_b, pw_bb)
            out = ops._alpha_residual_nhwc_forward(alpha, pw_nhwc, residual)
            if recompute:
                ctx.save_for_backward(c_out, alpha, pw_w, pw_b)
            else:
                ctx.save_for_backward(c_out, alpha, pw_w, pw_b, gelu_nhwc, pw_nhwc)
        else:
            out = torch.empty_like(residual)
            max_bs = max(b1 - b0 for b0, b1 in ranges)
            wt = _prep_nn_weight(w2_b, max_bs * H * W, residual.device)
            saved = []
            for b0, b1 in ranges:
                gelu_s = ops._fused_gelu_nchw_to_nhwc_fwd(c_out_c[b0:b1])
                pw_s = _nhwc_linear(gelu_s, w2_b, pw_bb, wt)
                ops._alpha_residual_nhwc_forward_into(alpha, pw_s, residual[b0:b1], out[b0:b1])
                if not recompute:
                    saved.extend((gelu_s, pw_s))
            if recompute:
                ctx.save_for_backward(c_out, alpha, pw_w, pw_b)
            else:
                ctx.save_for_backward(c_out, alpha, pw_w, pw_b, *saved)
        ctx.recompute = recompute
        ctx.ranges = ranges
        ctx.branch_dtype = branch_dtype
        ctx.res_box = res_box
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None, None, None, None, None, None, None, None
        need_c, need_res, need_a, need_pww, need_pwb = ctx.needs_input_grad[:5]
        if torch.is_grad_enabled():
            c_out, alpha, pw_w, pw_b = ctx.saved_tensors[:4]
            d_res = grad_out if need_res else None
            with torch.enable_grad():
                inputs = (c_out, alpha, pw_w, pw_b)
                need_sub = (need_c, need_a, need_pww, need_pwb)
                leaves = [t for t, n in zip(inputs, need_sub) if n]
                if leaves:
                    cf = c_out.float() if c_out.dtype != torch.float32 else c_out
                    out = (alpha * F.conv2d(F.gelu(cf), pw_w, pw_b)).to(grad_out.dtype)
                    grads = iter(torch.autograd.grad(out, leaves, grad_out, create_graph=True))
                    dc, da, dw, db = (next(grads) if n else None for n in need_sub)
                else:
                    dc = da = dw = db = None
            return dc, d_res, da, dw, db, None, None, None

        grad_out = grad_out.resolve_neg().resolve_conj().contiguous()
        if ctx.res_box is not None and need_res and need_c:
            ctx.res_box[0] = grad_out
            d_res = None
        else:
            d_res = grad_out if need_res else None
        if not (need_c or need_a or need_pww or need_pwb):
            return None, d_res, None, None, None, None, None, None

        ops = torch.ops.converse2d
        ranges = ctx.ranges
        branch_dtype = ctx.branch_dtype
        need_branch = need_c or need_pww
        if len(ranges) == 1:
            if ctx.recompute:
                c_out, alpha, pw_w, pw_b = ctx.saved_tensors
                c_out_c = c_out.resolve_neg().resolve_conj().contiguous()
                w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if (need_a or need_c) else None
                pw_bb = (pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)) if need_a else None
                gelu_nhwc = ops._fused_gelu_nchw_to_nhwc_fwd(c_out_c) if (need_a or need_pww) else None
                pw_nhwc = _nhwc_linear(gelu_nhwc, w2_b, pw_bb) if need_a else torch.empty(
                    (0, 0), device=c_out.device, dtype=branch_dtype)
            else:
                c_out, alpha, pw_w, pw_b, gelu_nhwc, pw_nhwc = ctx.saved_tensors
                c_out_c = c_out.resolve_neg().resolve_conj().contiguous()
                w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if need_c else None

            d_alpha, dpw_nhwc, dpw_b = ops._alpha_residual_nhwc_backward(
                grad_out, alpha, pw_nhwc, need_a, need_branch, need_pwb)
            if not need_a:
                d_alpha = None
            if not need_pwb:
                dpw_b = None
            dpw_w = _wgrad_mm(dpw_nhwc, gelu_nhwc).view_as(pw_w) if need_pww else None
            dgelu_nhwc = _nhwc_dgrad(dpw_nhwc, w2_b) if need_c else None
            dc_out = ops._fused_gelu_nchw_to_nhwc_bwd(dgelu_nhwc, c_out_c) if need_c else None
            return dc_out, d_res, d_alpha, dpw_w, dpw_b, None, None, None

        c_out, alpha, pw_w, pw_b = ctx.saved_tensors[:4]
        saved_slabs = ctx.saved_tensors[4:]
        c_out_c = c_out.resolve_neg().resolve_conj().contiguous()
        w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
        w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if (need_c or (ctx.recompute and need_a)) else None
        pw_bb = (pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)) if (ctx.recompute and need_a) else None
        H, W = c_out_c.shape[2], c_out_c.shape[3]
        max_bs = max(b1 - b0 for b0, b1 in ranges)
        wt = _prep_nn_weight(w2_b, max_bs * H * W, c_out_c.device) if (ctx.recompute and need_a) else None
        empty_00 = torch.empty((0, 0), device=c_out_c.device, dtype=branch_dtype) if (ctx.recompute and not need_a) else None
        dc_out = torch.empty_like(c_out_c) if need_c else None
        d_alpha = dpw_w2 = dpw_b = None

        for idx, (b0, b1) in enumerate(ranges):
            cs = c_out_c[b0:b1]
            gs = grad_out[b0:b1]
            if ctx.recompute:
                gelu_s = ops._fused_gelu_nchw_to_nhwc_fwd(cs) if (need_a or need_pww) else None
                pw_s = _nhwc_linear(gelu_s, w2_b, pw_bb, wt) if need_a else empty_00
            else:
                off = idx * 2
                gelu_s, pw_s = saved_slabs[off:off + 2]
            da_s, dpw_s, db_s = ops._alpha_residual_nhwc_backward(
                gs, alpha, pw_s, need_a, need_branch, need_pwb)
            if need_a:
                d_alpha = _acc_param(d_alpha, da_s)
            if need_pwb:
                dpw_b = _acc_param(dpw_b, db_s)
            if need_pww:
                dpw_w2 = _acc_wgrad(dpw_w2, dpw_s, gelu_s)
            if need_c:
                dgelu_s = _nhwc_dgrad(dpw_s, w2_b)
                ops._fused_gelu_nchw_to_nhwc_bwd_into(dgelu_s, cs, dc_out[b0:b1])

        dpw_w = dpw_w2.view_as(pw_w) if need_pww else None
        return dc_out, d_res, d_alpha, dpw_w, dpw_b, None, None, None


class _NHWCConv2FFN(torch.autograd.Function):
    """Pure-channel FFN: LN2 -> PW2_1 -> GELU2_1 -> PW2_2 -> alpha2 * out + x1.

    Executes entirely in contiguous NHWC cuBLAS GEMM with L2-resident batch slabbing,
    fused residual gradient accumulation in LN2 backward, and optional recomputation.
    """

    @staticmethod
    def forward(ctx, x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b, eps, recompute,
                branch_dtype=torch.float32):
        B, C, H, W = x1.shape
        ops = torch.ops.converse2d
        w1 = pw1_w.view(pw1_w.shape[0], pw1_w.shape[1])
        w2 = pw2_w.view(pw2_w.shape[0], pw2_w.shape[1])
        w1_b = w1 if branch_dtype == torch.float32 else w1.to(branch_dtype)
        b1_b = pw1_b if branch_dtype == torch.float32 else pw1_b.to(branch_dtype)
        w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
        b2_b = pw2_b if branch_dtype == torch.float32 else pw2_b.to(branch_dtype)
        ranges = _batch_slab_ranges(B, C, H, W, x1.device, live_planes=3,
                                    branch_dtype=branch_dtype, res_dtype=x1.dtype)
        if len(ranges) == 1:
            ln_nhwc, mean, den = _ln_nhwc_fwd(ops, x1, ln_w, ln_b, eps, branch_dtype)
            h1_nhwc = _nhwc_linear(ln_nhwc, w1_b, b1_b)
            g1_nhwc = F.gelu(h1_nhwc)
            h2_nhwc = _nhwc_linear(g1_nhwc, w2_b, b2_b)
            out = ops._alpha_residual_nhwc_forward(alpha, h2_nhwc, x1)
            if recompute:
                ctx.save_for_backward(x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b)
            else:
                ctx.save_for_backward(x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b,
                                      mean, den, ln_nhwc, h1_nhwc, g1_nhwc, h2_nhwc)
        else:
            out = torch.empty_like(x1)
            max_bs = max(b1 - b0 for b0, b1 in ranges)
            wt1 = _prep_nn_weight(w1_b, max_bs * H * W, x1.device)
            wt2 = _prep_nn_weight(w2_b, max_bs * H * W, x1.device)
            saved = []
            for b0, b1 in ranges:
                xs = x1[b0:b1]
                ln_s, mean_s, den_s = _ln_nhwc_fwd(ops, xs, ln_w, ln_b, eps, branch_dtype)
                h1_s = _nhwc_linear(ln_s, w1_b, b1_b, wt1)
                g1_s = F.gelu(h1_s)
                h2_s = _nhwc_linear(g1_s, w2_b, b2_b, wt2)
                ops._alpha_residual_nhwc_forward_into(alpha, h2_s, xs, out[b0:b1])
                if not recompute:
                    saved.extend((mean_s, den_s, ln_s, h1_s, g1_s, h2_s))
            if recompute:
                ctx.save_for_backward(x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b)
            else:
                ctx.save_for_backward(x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b, *saved)
        ctx.eps = eps
        ctx.recompute = recompute
        ctx.ranges = ranges
        ctx.branch_dtype = branch_dtype
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 11
        needs = ctx.needs_input_grad[:8]
        if torch.is_grad_enabled():
            x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b = ctx.saved_tensors[:8]
            with torch.enable_grad():
                inputs = (x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b)
                leaves = [t for t, n in zip(inputs, needs) if n]
                x1f = x1.float() if x1.dtype != torch.float32 else x1
                h = _aten_channels_first_ln(x1f, ln_w, ln_b, ctx.eps)
                h = F.conv2d(F.gelu(F.conv2d(h, pw1_w, pw1_b)), pw2_w, pw2_b)
                out = (alpha * h + x1f).to(grad_out.dtype)
                grads = iter(torch.autograd.grad(out, leaves, grad_out, create_graph=True))
            return (*(next(grads) if n else None for n in needs), None, None, None)

        grad_out = grad_out.resolve_neg().resolve_conj().contiguous()
        need_x, need_a, need_lnw, need_lnb, need_w1, need_b1, need_w2, need_b2 = needs
        need_ln_any = need_x or need_lnw or need_lnb
        need_pw1_any = need_ln_any or need_w1 or need_b1
        need_pw2_branch = need_pw1_any or need_w2
        if not (need_pw2_branch or need_a or need_b2):
            return (None,) * 11

        ops = torch.ops.converse2d
        ranges = ctx.ranges
        branch_dtype = ctx.branch_dtype
        if len(ranges) == 1:
            if ctx.recompute:
                x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b = ctx.saved_tensors
                w1 = pw1_w.view(pw1_w.shape[0], pw1_w.shape[1])
                w2 = pw2_w.view(pw2_w.shape[0], pw2_w.shape[1])
                w1_b = w1 if branch_dtype == torch.float32 else w1.to(branch_dtype)
                b1_b = pw1_b if branch_dtype == torch.float32 else pw1_b.to(branch_dtype)
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if (need_a or need_pw1_any) else None
                b2_b = (pw2_b if branch_dtype == torch.float32 else pw2_b.to(branch_dtype)) if need_a else None
                ln_nhwc, mean, den = _ln_nhwc_fwd(ops, x1, ln_w, ln_b, ctx.eps, branch_dtype)
                h1_nhwc = _nhwc_linear(ln_nhwc, w1_b, b1_b)
                g1_nhwc = F.gelu(h1_nhwc) if (need_a or need_w2) else None
                h2_nhwc = _nhwc_linear(g1_nhwc, w2_b, b2_b) if need_a else torch.empty(
                    (0, 0), device=x1.device, dtype=branch_dtype)
            else:
                (x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b,
                 mean, den, ln_nhwc, h1_nhwc, g1_nhwc, h2_nhwc) = ctx.saved_tensors
                w1 = pw1_w.view(pw1_w.shape[0], pw1_w.shape[1])
                w2 = pw2_w.view(pw2_w.shape[0], pw2_w.shape[1])
                w1_b = (w1 if branch_dtype == torch.float32 else w1.to(branch_dtype)) if need_ln_any else None
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if need_pw1_any else None

            d_alpha, dh2_nhwc, db2 = ops._alpha_residual_nhwc_backward(
                grad_out, alpha, h2_nhwc, need_a, need_pw2_branch, need_b2)
            if not need_a:
                d_alpha = None
            if not need_b2:
                db2 = None
            dw2 = _wgrad_mm(dh2_nhwc, g1_nhwc).view_as(pw2_w) if need_w2 else None
            dg1_nhwc = _nhwc_dgrad(dh2_nhwc, w2_b) if need_pw1_any else None
            if need_pw1_any:
                dh1_nhwc, db1 = ops._fused_gelu_nhwc_bwd_bias(dg1_nhwc, h1_nhwc, need_b1)
                if not need_b1:
                    db1 = None
            else:
                dh1_nhwc = db1 = None
            dw1 = _wgrad_mm(dh1_nhwc, ln_nhwc).view_as(pw1_w) if need_w1 else None
            dln_nhwc = _nhwc_dgrad(dh1_nhwc, w1_b) if need_ln_any else None
            if need_ln_any:
                dx1, dln_w, dln_b = ops._channel_layernorm_nhwc_backward(
                    dln_nhwc, x1, mean, den, ln_w, grad_out if need_x else None,
                    need_x, need_lnw, need_lnb)
                if not need_x:
                    dx1 = None
                if not need_lnw:
                    dln_w = None
                if not need_lnb:
                    dln_b = None
            else:
                dx1 = dln_w = dln_b = None
            return dx1, d_alpha, dln_w, dln_b, dw1, db1, dw2, db2, None, None, None

        x1, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b = ctx.saved_tensors[:8]
        saved_slabs = ctx.saved_tensors[8:]
        w1 = pw1_w.view(pw1_w.shape[0], pw1_w.shape[1])
        w2 = pw2_w.view(pw2_w.shape[0], pw2_w.shape[1])
        w1_b = (w1 if branch_dtype == torch.float32 else w1.to(branch_dtype)) if (need_ln_any or ctx.recompute) else None
        b1_b = (pw1_b if branch_dtype == torch.float32 else pw1_b.to(branch_dtype)) if ctx.recompute else None
        w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if (need_pw1_any or (ctx.recompute and need_a)) else None
        b2_b = (pw2_b if branch_dtype == torch.float32 else pw2_b.to(branch_dtype)) if (ctx.recompute and need_a) else None
        H, W = x1.shape[2], x1.shape[3]
        max_bs = max(b1 - b0 for b0, b1 in ranges)
        wt1 = _prep_nn_weight(w1_b, max_bs * H * W, x1.device) if ctx.recompute else None
        wt2 = _prep_nn_weight(w2_b, max_bs * H * W, x1.device) if (ctx.recompute and need_a) else None
        empty_00 = torch.empty((0, 0), device=x1.device, dtype=branch_dtype) if (ctx.recompute and not need_a) else None
        dx1 = torch.empty_like(x1) if need_x else None
        d_alpha = dln_w = dln_b = dw1_2 = db1 = dw2_2 = db2 = None

        for idx, (b0, b1) in enumerate(ranges):
            xs = x1[b0:b1]
            gs = grad_out[b0:b1]
            if ctx.recompute:
                ln_s, mean_s, den_s = _ln_nhwc_fwd(ops, xs, ln_w, ln_b, ctx.eps, branch_dtype)
                h1_s = _nhwc_linear(ln_s, w1_b, b1_b, wt1)
                g1_s = F.gelu(h1_s) if (need_a or need_w2) else None
                h2_s = _nhwc_linear(g1_s, w2_b, b2_b, wt2) if need_a else empty_00
            else:
                off = idx * 6
                mean_s, den_s, ln_s, h1_s, g1_s, h2_s = saved_slabs[off:off + 6]
            da_s, dh2_s, db2_s = ops._alpha_residual_nhwc_backward(
                gs, alpha, h2_s, need_a, need_pw2_branch, need_b2)
            if need_a:
                d_alpha = _acc_param(d_alpha, da_s)
            if need_b2:
                db2 = _acc_param(db2, db2_s)
            if need_w2:
                dw2_2 = _acc_wgrad(dw2_2, dh2_s, g1_s)
            if need_pw1_any:
                dg1_s = _nhwc_dgrad(dh2_s, w2_b)
                dh1_s, db1_s = ops._fused_gelu_nhwc_bwd_bias(dg1_s, h1_s, need_b1)
                if need_b1:
                    db1 = _acc_param(db1, db1_s)
                if need_w1:
                    dw1_2 = _acc_wgrad(dw1_2, dh1_s, ln_s)
                if need_ln_any:
                    dln_s = _nhwc_dgrad(dh1_s, w1_b)
                    dln_ws, dln_bs = ops._channel_layernorm_nhwc_backward_into(
                        dln_s, xs, mean_s, den_s, ln_w, gs if need_x else None,
                        dx1[b0:b1] if need_x else None, need_x, need_lnw, need_lnb)
                    if need_lnw:
                        dln_w = _acc_param(dln_w, dln_ws)
                    if need_lnb:
                        dln_b = _acc_param(dln_b, dln_bs)

        dw1 = dw1_2.view_as(pw1_w) if need_w1 else None
        dw2 = dw2_2.view_as(pw2_w) if need_w2 else None
        return dx1, d_alpha, dln_w, dln_b, dw1, db1, dw2, db2, None, None, None


class _NCHWToNHWC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.shape = (x.shape[0], x.shape[2], x.shape[3])
        ctx.set_materialize_grads(False)
        return torch.ops.converse2d._layout_nchw_to_nhwc(x)

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None
        B, H, W = ctx.shape
        if torch.is_grad_enabled():
            return grad_out.view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return torch.ops.converse2d._layout_nhwc_to_nchw(
            grad_out.resolve_neg().resolve_conj().contiguous(), B, H, W)


class _NHWCToNCHW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_nhwc, B, H, W):
        ctx.shape = (B, H, W)
        ctx.set_materialize_grads(False)
        return torch.ops.converse2d._layout_nhwc_to_nchw(x_nhwc, B, H, W)

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None, None, None, None
        if torch.is_grad_enabled():
            return grad_out.permute(0, 2, 3, 1).contiguous().view(-1, grad_out.shape[1]), None, None, None
        return torch.ops.converse2d._layout_nchw_to_nhwc(
            grad_out.resolve_neg().resolve_conj().contiguous()), None, None, None


class _PureNHWCConv1Pre(torch.autograd.Function):
    """Pure-NHWC LN1 -> PW1_1 -> GELU1_1 (NHWC->NCHW) on contiguous [B*H*W, C] residual highway."""

    @staticmethod
    def forward(ctx, x_nhwc, B, H, W, ln_w, ln_b, pw_w, pw_b, eps, recompute,
                branch_dtype=torch.float32, res_box=None):
        C = x_nhwc.shape[1]
        hw = H * W
        ops = torch.ops.converse2d
        w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
        w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
        pw_bb = pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)
        ranges = _batch_slab_ranges(B, C, H, W, x_nhwc.device, live_planes=3,
                                    branch_dtype=branch_dtype, res_dtype=x_nhwc.dtype)
        if len(ranges) == 1:
            ln_nhwc, mean, den = _ln_pure_nhwc_fwd(ops, x_nhwc, ln_w, ln_b, eps, branch_dtype)
            pw_nhwc = _nhwc_linear(ln_nhwc, w2_b, pw_bb)
            out_nchw = ops._fused_gelu_nhwc_to_nchw_fwd(pw_nhwc, B, H, W)
            if recompute:
                ctx.save_for_backward(x_nhwc, ln_w, ln_b, pw_w, pw_b)
            else:
                ctx.save_for_backward(x_nhwc, ln_w, ln_b, pw_w, pw_b, mean, den, ln_nhwc, pw_nhwc)
        else:
            out_nchw = torch.empty((B, pw_w.shape[0], H, W), device=x_nhwc.device, dtype=branch_dtype)
            max_bs = max(b1 - b0 for b0, b1 in ranges)
            wt = _prep_nn_weight(w2_b, max_bs * hw, x_nhwc.device)
            saved = []
            for b0, b1 in ranges:
                xs = x_nhwc[b0 * hw:b1 * hw]
                ln_s, mean_s, den_s = _ln_pure_nhwc_fwd(ops, xs, ln_w, ln_b, eps, branch_dtype)
                pw_s = _nhwc_linear(ln_s, w2_b, pw_bb, wt)
                ops._fused_gelu_nhwc_to_nchw_fwd_into(pw_s, b1 - b0, H, W, out_nchw[b0:b1])
                if not recompute:
                    saved.extend((mean_s, den_s, ln_s, pw_s))
            if recompute:
                ctx.save_for_backward(x_nhwc, ln_w, ln_b, pw_w, pw_b)
            else:
                ctx.save_for_backward(x_nhwc, ln_w, ln_b, pw_w, pw_b, *saved)
        ctx.B = B
        ctx.H = H
        ctx.W = W
        ctx.eps = eps
        ctx.recompute = recompute
        ctx.ranges = ranges
        ctx.branch_dtype = branch_dtype
        ctx.res_box = res_box
        ctx.set_materialize_grads(False)
        return out_nchw

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 12
        need_x = ctx.needs_input_grad[0]
        need_lnw, need_lnb, need_pww, need_pwb = ctx.needs_input_grad[4:8]
        needs = (need_x, need_lnw, need_lnb, need_pww, need_pwb)
        if torch.is_grad_enabled():
            x_nhwc, ln_w, ln_b, pw_w, pw_b = ctx.saved_tensors[:5]
            with torch.enable_grad():
                inputs = (x_nhwc, ln_w, ln_b, pw_w, pw_b)
                leaves = [t for t, n in zip(inputs, needs) if n]
                x4 = x_nhwc.view(ctx.B, ctx.H, ctx.W, -1).permute(0, 3, 1, 2)
                xf = x4.float() if x4.dtype != torch.float32 else x4
                out = F.gelu(F.conv2d(_aten_channels_first_ln(xf, ln_w, ln_b, ctx.eps), pw_w, pw_b))
                if ctx.branch_dtype != torch.float32:
                    out = out.to(ctx.branch_dtype)
                grads = iter(torch.autograd.grad(out, leaves, grad_out, create_graph=True))
                dx, dln_w, dln_b, dpw_w, dpw_b = (next(grads) if n else None for n in needs)
            return dx, None, None, None, dln_w, dln_b, dpw_w, dpw_b, None, None, None, None

        grad_out = grad_out.resolve_neg().resolve_conj().contiguous()
        need_ln_any = need_x or need_lnw or need_lnb
        res_grad = None
        if ctx.res_box is not None:
            if need_x:
                res_grad = ctx.res_box[0]
            ctx.res_box[0] = None
        ops = torch.ops.converse2d
        ranges = ctx.ranges
        branch_dtype = ctx.branch_dtype
        hw = ctx.H * ctx.W
        if len(ranges) == 1:
            if ctx.recompute:
                x_nhwc, ln_w, ln_b, pw_w, pw_b = ctx.saved_tensors
                w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
                w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
                pw_bb = pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)
                ln_nhwc, mean, den = _ln_pure_nhwc_fwd(ops, x_nhwc, ln_w, ln_b, ctx.eps, branch_dtype)
                pw_nhwc = _nhwc_linear(ln_nhwc, w2_b, pw_bb)
            else:
                x_nhwc, ln_w, ln_b, pw_w, pw_b, mean, den, ln_nhwc, pw_nhwc = ctx.saved_tensors
                w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if need_ln_any else None

            dpw_nhwc, dpw_b = ops._fused_gelu_nhwc_to_nchw_bwd(grad_out, pw_nhwc, need_pwb)
            if not need_pwb:
                dpw_b = None
            dpw_w = _wgrad_mm(dpw_nhwc, ln_nhwc).view_as(pw_w) if need_pww else None
            dln_nhwc = _nhwc_dgrad(dpw_nhwc, w2_b) if need_ln_any else None
            if need_ln_any:
                dx, dln_w, dln_b = ops._channel_layernorm_pure_nhwc_backward(
                    dln_nhwc, x_nhwc, mean, den, ln_w, res_grad, need_x, need_lnw, need_lnb)
                if not need_x:
                    dx = None
                if not need_lnw:
                    dln_w = None
                if not need_lnb:
                    dln_b = None
            else:
                dx = dln_w = dln_b = None
            return dx, None, None, None, dln_w, dln_b, dpw_w, dpw_b, None, None, None, None

        x_nhwc, ln_w, ln_b, pw_w, pw_b = ctx.saved_tensors[:5]
        saved_slabs = ctx.saved_tensors[5:]
        w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
        w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
        pw_bb = (pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)) if ctx.recompute else None
        max_bs = max(b1 - b0 for b0, b1 in ranges)
        wt = _prep_nn_weight(w2_b, max_bs * hw, x_nhwc.device) if ctx.recompute else None
        dx = torch.empty_like(x_nhwc) if need_x else None
        dln_w = dln_b = dpw_w2 = dpw_b = None

        for idx, (b0, b1) in enumerate(ranges):
            p0, p1 = b0 * hw, b1 * hw
            xs = x_nhwc[p0:p1]
            gs = grad_out[b0:b1]
            if ctx.recompute:
                ln_s, mean_s, den_s = _ln_pure_nhwc_fwd(ops, xs, ln_w, ln_b, ctx.eps, branch_dtype)
                pw_s = _nhwc_linear(ln_s, w2_b, pw_bb, wt)
            else:
                off = idx * 4
                mean_s, den_s, ln_s, pw_s = saved_slabs[off:off + 4]
            dpw_s, dpw_bs = ops._fused_gelu_nhwc_to_nchw_bwd(gs, pw_s, need_pwb)
            if need_pwb:
                dpw_b = _acc_param(dpw_b, dpw_bs)
            if need_pww:
                dpw_w2 = _acc_wgrad(dpw_w2, dpw_s, ln_s)
            if need_ln_any:
                dln_s = _nhwc_dgrad(dpw_s, w2_b)
                dln_ws, dln_bs = ops._channel_layernorm_pure_nhwc_backward_into(
                    dln_s, xs, mean_s, den_s, ln_w,
                    res_grad[p0:p1] if res_grad is not None else None,
                    dx[p0:p1] if need_x else None, need_x, need_lnw, need_lnb)
                if need_lnw:
                    dln_w = _acc_param(dln_w, dln_ws)
                if need_lnb:
                    dln_b = _acc_param(dln_b, dln_bs)

        dpw_w = dpw_w2.view_as(pw_w) if need_pww else None
        return dx, None, None, None, dln_w, dln_b, dpw_w, dpw_b, None, None, None, None


class _PureNHWCConv1Post(torch.autograd.Function):
    """Pure-NHWC GELU1_2 (NCHW->NHWC) -> PW1_2 -> alpha1 * branch + residual_nhwc."""

    @staticmethod
    def forward(ctx, c_out, residual_nhwc, alpha, pw_w, pw_b, recompute,
                branch_dtype=torch.float32, res_box=None):
        c_out_c = c_out.resolve_neg().resolve_conj().contiguous()
        B, _, H, W = c_out_c.shape
        C = residual_nhwc.shape[1]
        hw = H * W
        ops = torch.ops.converse2d
        w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
        w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
        pw_bb = pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)
        ranges = _batch_slab_ranges(B, C, H, W, residual_nhwc.device, live_planes=3,
                                    branch_dtype=branch_dtype, res_dtype=residual_nhwc.dtype)
        if len(ranges) == 1:
            gelu_nhwc = ops._fused_gelu_nchw_to_nhwc_fwd(c_out_c)
            pw_nhwc = _nhwc_linear(gelu_nhwc, w2_b, pw_bb)
            out = ops._alpha_residual_pure_nhwc_forward(alpha, pw_nhwc, residual_nhwc)
            if recompute:
                ctx.save_for_backward(c_out, alpha, pw_w, pw_b)
            else:
                ctx.save_for_backward(c_out, alpha, pw_w, pw_b, gelu_nhwc, pw_nhwc)
        else:
            out = torch.empty_like(residual_nhwc)
            max_bs = max(b1 - b0 for b0, b1 in ranges)
            wt = _prep_nn_weight(w2_b, max_bs * hw, residual_nhwc.device)
            saved = []
            for b0, b1 in ranges:
                p0, p1 = b0 * hw, b1 * hw
                gelu_s = ops._fused_gelu_nchw_to_nhwc_fwd(c_out_c[b0:b1])
                pw_s = _nhwc_linear(gelu_s, w2_b, pw_bb, wt)
                ops._alpha_residual_pure_nhwc_forward_into(
                    alpha, pw_s, residual_nhwc[p0:p1], out[p0:p1])
                if not recompute:
                    saved.extend((gelu_s, pw_s))
            if recompute:
                ctx.save_for_backward(c_out, alpha, pw_w, pw_b)
            else:
                ctx.save_for_backward(c_out, alpha, pw_w, pw_b, *saved)
        ctx.recompute = recompute
        ctx.ranges = ranges
        ctx.branch_dtype = branch_dtype
        ctx.res_box = res_box
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 8
        need_c, need_res, need_a, need_pww, need_pwb = ctx.needs_input_grad[:5]
        if torch.is_grad_enabled():
            c_out, alpha, pw_w, pw_b = ctx.saved_tensors[:4]
            d_res = grad_out if need_res else None
            with torch.enable_grad():
                inputs = (c_out, alpha, pw_w, pw_b)
                need_sub = (need_c, need_a, need_pww, need_pwb)
                leaves = [t for t, n in zip(inputs, need_sub) if n]
                if leaves:
                    cf = c_out.float() if c_out.dtype != torch.float32 else c_out
                    out4 = (alpha * F.conv2d(F.gelu(cf), pw_w, pw_b)).to(grad_out.dtype)
                    out_nhwc = out4.permute(0, 2, 3, 1).contiguous().view(-1, alpha.shape[1])
                    grads = iter(torch.autograd.grad(out_nhwc, leaves, grad_out, create_graph=True))
                    dc, da, dw, db = (next(grads) if n else None for n in need_sub)
                else:
                    dc = da = dw = db = None
            return dc, d_res, da, dw, db, None, None, None

        grad_out = grad_out.resolve_neg().resolve_conj().contiguous()
        if ctx.res_box is not None and need_res and need_c:
            ctx.res_box[0] = grad_out
            d_res = None
        else:
            d_res = grad_out if need_res else None
        if not (need_c or need_a or need_pww or need_pwb):
            return None, d_res, None, None, None, None, None, None

        ops = torch.ops.converse2d
        ranges = ctx.ranges
        branch_dtype = ctx.branch_dtype
        need_branch = need_c or need_pww
        if len(ranges) == 1:
            if ctx.recompute:
                c_out, alpha, pw_w, pw_b = ctx.saved_tensors
                c_out_c = c_out.resolve_neg().resolve_conj().contiguous()
                w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if (need_a or need_c) else None
                pw_bb = (pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)) if need_a else None
                gelu_nhwc = ops._fused_gelu_nchw_to_nhwc_fwd(c_out_c) if (need_a or need_pww) else None
                pw_nhwc = _nhwc_linear(gelu_nhwc, w2_b, pw_bb) if need_a else torch.empty(
                    (0, 0), device=c_out.device, dtype=branch_dtype)
            else:
                c_out, alpha, pw_w, pw_b, gelu_nhwc, pw_nhwc = ctx.saved_tensors
                c_out_c = c_out.resolve_neg().resolve_conj().contiguous()
                w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if need_c else None

            d_alpha, dpw_nhwc, dpw_b = ops._alpha_residual_pure_nhwc_backward(
                grad_out, alpha, pw_nhwc, need_a, need_branch, need_pwb)
            if not need_a:
                d_alpha = None
            if not need_pwb:
                dpw_b = None
            dpw_w = _wgrad_mm(dpw_nhwc, gelu_nhwc).view_as(pw_w) if need_pww else None
            dgelu_nhwc = _nhwc_dgrad(dpw_nhwc, w2_b) if need_c else None
            dc_out = ops._fused_gelu_nchw_to_nhwc_bwd(dgelu_nhwc, c_out_c) if need_c else None
            return dc_out, d_res, d_alpha, dpw_w, dpw_b, None, None, None

        c_out, alpha, pw_w, pw_b = ctx.saved_tensors[:4]
        saved_slabs = ctx.saved_tensors[4:]
        c_out_c = c_out.resolve_neg().resolve_conj().contiguous()
        w2 = pw_w.view(pw_w.shape[0], pw_w.shape[1])
        w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if (need_c or (ctx.recompute and need_a)) else None
        pw_bb = (pw_b if branch_dtype == torch.float32 else pw_b.to(branch_dtype)) if (ctx.recompute and need_a) else None
        H, W = c_out_c.shape[2], c_out_c.shape[3]
        hw = H * W
        max_bs = max(b1 - b0 for b0, b1 in ranges)
        wt = _prep_nn_weight(w2_b, max_bs * hw, c_out_c.device) if (ctx.recompute and need_a) else None
        empty_00 = torch.empty((0, 0), device=c_out_c.device, dtype=branch_dtype) if (ctx.recompute and not need_a) else None
        dc_out = torch.empty_like(c_out_c) if need_c else None
        d_alpha = dpw_w2 = dpw_b = None

        for idx, (b0, b1) in enumerate(ranges):
            p0, p1 = b0 * hw, b1 * hw
            cs = c_out_c[b0:b1]
            gs = grad_out[p0:p1]
            if ctx.recompute:
                gelu_s = ops._fused_gelu_nchw_to_nhwc_fwd(cs) if (need_a or need_pww) else None
                pw_s = _nhwc_linear(gelu_s, w2_b, pw_bb, wt) if need_a else empty_00
            else:
                off = idx * 2
                gelu_s, pw_s = saved_slabs[off:off + 2]
            da_s, dpw_s, db_s = ops._alpha_residual_pure_nhwc_backward(
                gs, alpha, pw_s, need_a, need_branch, need_pwb)
            if need_a:
                d_alpha = _acc_param(d_alpha, da_s)
            if need_pwb:
                dpw_b = _acc_param(dpw_b, db_s)
            if need_pww:
                dpw_w2 = _acc_wgrad(dpw_w2, dpw_s, gelu_s)
            if need_c:
                dgelu_s = _nhwc_dgrad(dpw_s, w2_b)
                ops._fused_gelu_nchw_to_nhwc_bwd_into(dgelu_s, cs, dc_out[b0:b1])

        dpw_w = dpw_w2.view_as(pw_w) if need_pww else None
        return dc_out, d_res, d_alpha, dpw_w, dpw_b, None, None, None


class _PureNHWCConv2FFN(torch.autograd.Function):
    """Pure-NHWC FFN: LN2 -> PW2_1 -> GELU2_1 -> PW2_2 -> alpha2 * out + x1_nhwc."""

    @staticmethod
    def forward(ctx, x1_nhwc, B, H, W, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b,
                eps, recompute, branch_dtype=torch.float32):
        C = x1_nhwc.shape[1]
        hw = H * W
        ops = torch.ops.converse2d
        w1 = pw1_w.view(pw1_w.shape[0], pw1_w.shape[1])
        w2 = pw2_w.view(pw2_w.shape[0], pw2_w.shape[1])
        w1_b = w1 if branch_dtype == torch.float32 else w1.to(branch_dtype)
        b1_b = pw1_b if branch_dtype == torch.float32 else pw1_b.to(branch_dtype)
        w2_b = w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)
        b2_b = pw2_b if branch_dtype == torch.float32 else pw2_b.to(branch_dtype)
        ranges = _batch_slab_ranges(B, C, H, W, x1_nhwc.device, live_planes=3,
                                    branch_dtype=branch_dtype, res_dtype=x1_nhwc.dtype)
        if len(ranges) == 1:
            ln_nhwc, mean, den = _ln_pure_nhwc_fwd(ops, x1_nhwc, ln_w, ln_b, eps, branch_dtype)
            h1_nhwc = _nhwc_linear(ln_nhwc, w1_b, b1_b)
            g1_nhwc = F.gelu(h1_nhwc)
            h2_nhwc = _nhwc_linear(g1_nhwc, w2_b, b2_b)
            out = ops._alpha_residual_pure_nhwc_forward(alpha, h2_nhwc, x1_nhwc)
            if recompute:
                ctx.save_for_backward(x1_nhwc, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b)
            else:
                ctx.save_for_backward(x1_nhwc, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b,
                                      mean, den, ln_nhwc, h1_nhwc, g1_nhwc, h2_nhwc)
        else:
            out = torch.empty_like(x1_nhwc)
            max_bs = max(b1 - b0 for b0, b1 in ranges)
            wt1 = _prep_nn_weight(w1_b, max_bs * hw, x1_nhwc.device)
            wt2 = _prep_nn_weight(w2_b, max_bs * hw, x1_nhwc.device)
            saved = []
            for b0, b1 in ranges:
                p0, p1 = b0 * hw, b1 * hw
                xs = x1_nhwc[p0:p1]
                ln_s, mean_s, den_s = _ln_pure_nhwc_fwd(ops, xs, ln_w, ln_b, eps, branch_dtype)
                h1_s = _nhwc_linear(ln_s, w1_b, b1_b, wt1)
                g1_s = F.gelu(h1_s)
                h2_s = _nhwc_linear(g1_s, w2_b, b2_b, wt2)
                ops._alpha_residual_pure_nhwc_forward_into(alpha, h2_s, xs, out[p0:p1])
                if not recompute:
                    saved.extend((mean_s, den_s, ln_s, h1_s, g1_s, h2_s))
            if recompute:
                ctx.save_for_backward(x1_nhwc, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b)
            else:
                ctx.save_for_backward(x1_nhwc, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b, *saved)
        ctx.B = B
        ctx.H = H
        ctx.W = W
        ctx.eps = eps
        ctx.recompute = recompute
        ctx.ranges = ranges
        ctx.branch_dtype = branch_dtype
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return (None,) * 14
        need_x = ctx.needs_input_grad[0]
        need_a, need_lnw, need_lnb, need_w1, need_b1, need_w2, need_b2 = ctx.needs_input_grad[4:11]
        needs = (need_x, need_a, need_lnw, need_lnb, need_w1, need_b1, need_w2, need_b2)
        if torch.is_grad_enabled():
            x1_nhwc, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b = ctx.saved_tensors[:8]
            with torch.enable_grad():
                inputs = (x1_nhwc, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b)
                leaves = [t for t, n in zip(inputs, needs) if n]
                x1_4 = x1_nhwc.view(ctx.B, ctx.H, ctx.W, -1).permute(0, 3, 1, 2)
                x1f = x1_4.float() if x1_4.dtype != torch.float32 else x1_4
                h = _aten_channels_first_ln(x1f, ln_w, ln_b, ctx.eps)
                h = F.conv2d(F.gelu(F.conv2d(h, pw1_w, pw1_b)), pw2_w, pw2_b)
                out4 = (alpha * h + x1f).to(grad_out.dtype)
                out_nhwc = out4.permute(0, 2, 3, 1).contiguous().view(-1, x1_nhwc.shape[1])
                grads = iter(torch.autograd.grad(out_nhwc, leaves, grad_out, create_graph=True))
                dx1, da, dln_w, dln_b, dw1, db1, dw2, db2 = (next(grads) if n else None for n in needs)
            return dx1, None, None, None, da, dln_w, dln_b, dw1, db1, dw2, db2, None, None, None

        grad_out = grad_out.resolve_neg().resolve_conj().contiguous()
        need_ln_any = need_x or need_lnw or need_lnb
        need_pw1_any = need_ln_any or need_w1 or need_b1
        need_pw2_branch = need_pw1_any or need_w2
        if not (need_pw2_branch or need_a or need_b2):
            return (None,) * 14

        ops = torch.ops.converse2d
        ranges = ctx.ranges
        branch_dtype = ctx.branch_dtype
        hw = ctx.H * ctx.W
        if len(ranges) == 1:
            if ctx.recompute:
                x1_nhwc, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b = ctx.saved_tensors
                w1 = pw1_w.view(pw1_w.shape[0], pw1_w.shape[1])
                w2 = pw2_w.view(pw2_w.shape[0], pw2_w.shape[1])
                w1_b = w1 if branch_dtype == torch.float32 else w1.to(branch_dtype)
                b1_b = pw1_b if branch_dtype == torch.float32 else pw1_b.to(branch_dtype)
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if (need_a or need_pw1_any) else None
                b2_b = (pw2_b if branch_dtype == torch.float32 else pw2_b.to(branch_dtype)) if need_a else None
                ln_nhwc, mean, den = _ln_pure_nhwc_fwd(ops, x1_nhwc, ln_w, ln_b, ctx.eps, branch_dtype)
                h1_nhwc = _nhwc_linear(ln_nhwc, w1_b, b1_b)
                g1_nhwc = F.gelu(h1_nhwc) if (need_a or need_w2) else None
                h2_nhwc = _nhwc_linear(g1_nhwc, w2_b, b2_b) if need_a else torch.empty(
                    (0, 0), device=x1_nhwc.device, dtype=branch_dtype)
            else:
                (x1_nhwc, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b,
                 mean, den, ln_nhwc, h1_nhwc, g1_nhwc, h2_nhwc) = ctx.saved_tensors
                w1 = pw1_w.view(pw1_w.shape[0], pw1_w.shape[1])
                w2 = pw2_w.view(pw2_w.shape[0], pw2_w.shape[1])
                w1_b = (w1 if branch_dtype == torch.float32 else w1.to(branch_dtype)) if need_ln_any else None
                w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if need_pw1_any else None

            d_alpha, dh2_nhwc, db2 = ops._alpha_residual_pure_nhwc_backward(
                grad_out, alpha, h2_nhwc, need_a, need_pw2_branch, need_b2)
            if not need_a:
                d_alpha = None
            if not need_b2:
                db2 = None
            dw2 = _wgrad_mm(dh2_nhwc, g1_nhwc).view_as(pw2_w) if need_w2 else None
            dg1_nhwc = _nhwc_dgrad(dh2_nhwc, w2_b) if need_pw1_any else None
            if need_pw1_any:
                dh1_nhwc, db1 = ops._fused_gelu_nhwc_bwd_bias(dg1_nhwc, h1_nhwc, need_b1)
                if not need_b1:
                    db1 = None
            else:
                dh1_nhwc = db1 = None
            dw1 = _wgrad_mm(dh1_nhwc, ln_nhwc).view_as(pw1_w) if need_w1 else None
            dln_nhwc = _nhwc_dgrad(dh1_nhwc, w1_b) if need_ln_any else None
            if need_ln_any:
                dx1, dln_w, dln_b = ops._channel_layernorm_pure_nhwc_backward(
                    dln_nhwc, x1_nhwc, mean, den, ln_w, grad_out if need_x else None,
                    need_x, need_lnw, need_lnb)
                if not need_x:
                    dx1 = None
                if not need_lnw:
                    dln_w = None
                if not need_lnb:
                    dln_b = None
            else:
                dx1 = dln_w = dln_b = None
            return dx1, None, None, None, d_alpha, dln_w, dln_b, dw1, db1, dw2, db2, None, None, None

        x1_nhwc, alpha, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b = ctx.saved_tensors[:8]
        saved_slabs = ctx.saved_tensors[8:]
        w1 = pw1_w.view(pw1_w.shape[0], pw1_w.shape[1])
        w2 = pw2_w.view(pw2_w.shape[0], pw2_w.shape[1])
        w1_b = (w1 if branch_dtype == torch.float32 else w1.to(branch_dtype)) if (need_ln_any or ctx.recompute) else None
        b1_b = (pw1_b if branch_dtype == torch.float32 else pw1_b.to(branch_dtype)) if ctx.recompute else None
        w2_b = (w2 if branch_dtype == torch.float32 else w2.to(branch_dtype)) if (need_pw1_any or (ctx.recompute and need_a)) else None
        b2_b = (pw2_b if branch_dtype == torch.float32 else pw2_b.to(branch_dtype)) if (ctx.recompute and need_a) else None
        max_bs = max(b1 - b0 for b0, b1 in ranges)
        wt1 = _prep_nn_weight(w1_b, max_bs * hw, x1_nhwc.device) if ctx.recompute else None
        wt2 = _prep_nn_weight(w2_b, max_bs * hw, x1_nhwc.device) if (ctx.recompute and need_a) else None
        empty_00 = torch.empty((0, 0), device=x1_nhwc.device, dtype=branch_dtype) if (ctx.recompute and not need_a) else None
        dx1 = torch.empty_like(x1_nhwc) if need_x else None
        d_alpha = dln_w = dln_b = dw1_2 = db1 = dw2_2 = db2 = None

        for idx, (b0, b1) in enumerate(ranges):
            p0, p1 = b0 * hw, b1 * hw
            xs = x1_nhwc[p0:p1]
            gs = grad_out[p0:p1]
            if ctx.recompute:
                ln_s, mean_s, den_s = _ln_pure_nhwc_fwd(ops, xs, ln_w, ln_b, ctx.eps, branch_dtype)
                h1_s = _nhwc_linear(ln_s, w1_b, b1_b, wt1)
                g1_s = F.gelu(h1_s) if (need_a or need_w2) else None
                h2_s = _nhwc_linear(g1_s, w2_b, b2_b, wt2) if need_a else empty_00
            else:
                off = idx * 6
                mean_s, den_s, ln_s, h1_s, g1_s, h2_s = saved_slabs[off:off + 6]
            da_s, dh2_s, db2_s = ops._alpha_residual_pure_nhwc_backward(
                gs, alpha, h2_s, need_a, need_pw2_branch, need_b2)
            if need_a:
                d_alpha = _acc_param(d_alpha, da_s)
            if need_b2:
                db2 = _acc_param(db2, db2_s)
            if need_w2:
                dw2_2 = _acc_wgrad(dw2_2, dh2_s, g1_s)
            if need_pw1_any:
                dg1_s = _nhwc_dgrad(dh2_s, w2_b)
                dh1_s, db1_s = ops._fused_gelu_nhwc_bwd_bias(dg1_s, h1_s, need_b1)
                if need_b1:
                    db1 = _acc_param(db1, db1_s)
                if need_w1:
                    dw1_2 = _acc_wgrad(dw1_2, dh1_s, ln_s)
                if need_ln_any:
                    dln_s = _nhwc_dgrad(dh1_s, w1_b)
                    dln_ws, dln_bs = ops._channel_layernorm_pure_nhwc_backward_into(
                        dln_s, xs, mean_s, den_s, ln_w, gs if need_x else None,
                        dx1[p0:p1] if need_x else None, need_x, need_lnw, need_lnb)
                    if need_lnw:
                        dln_w = _acc_param(dln_w, dln_ws)
                    if need_lnb:
                        dln_b = _acc_param(dln_b, dln_bs)

        dw1 = dw1_2.view_as(pw1_w) if need_w1 else None
        dw2 = dw2_2.view_as(pw2_w) if need_w2 else None
        return dx1, None, None, None, d_alpha, dln_w, dln_b, dw1, db1, dw2, db2, None, None, None


def _has_module_hooks(mod):
    global_hooks = torch.nn.modules.module
    if (global_hooks._global_forward_hooks or global_hooks._global_forward_pre_hooks
            or global_hooks._global_backward_hooks or global_hooks._global_backward_pre_hooks):
        return True
    for m in mod.modules():
        if (m._forward_hooks or m._forward_pre_hooks
                or m._backward_hooks or m._backward_pre_hooks):
            return True
    return False


def _multi_nhwc_highway_eligible(x, blocks, mode=None):
    if not blocks:
        return False
    _try_import_converse2d_ext()
    ops = torch.ops.converse2d
    if not (_HAS_CONVERSE2D_EXT
            and hasattr(ops, "_layout_nchw_to_nhwc")
            and hasattr(ops, "_layout_nhwc_to_nchw")
            and hasattr(ops, "_channel_layernorm_pure_nhwc_forward_stats")
            and hasattr(ops, "_channel_layernorm_pure_nhwc_backward")
            and hasattr(ops, "_channel_layernorm_pure_nhwc_backward_into")
            and hasattr(ops, "_alpha_residual_layernorm_pure_nhwc_forward")
            and hasattr(ops, "_alpha_residual_pure_nhwc_forward")
            and hasattr(ops, "_alpha_residual_pure_nhwc_forward_into")
            and hasattr(ops, "_alpha_residual_pure_nhwc_to_nchw_into")
            and hasattr(ops, "_alpha_residual_pure_nhwc_backward")):
        return False
    for blk in blocks:
        if not isinstance(blk, ConverseBlockAlphaVariant):
            return False
        if not _nhwc_block_eligible(x, blk, mode=mode) or _has_module_hooks(blk):
            return False
    return True


def _fused_tc_block_policy():
    val = os.environ.get("CONVERSE2D_FUSED_TC_BLOCK", "auto").strip().lower()
    if val in ("", "auto"):
        return "auto"
    if val in ("1", "on", "true", "yes"):
        return "on"
    if val in ("0", "off", "false", "no"):
        return "off"
    raise ValueError(
        f"CONVERSE2D_FUSED_TC_BLOCK must be auto|on|off (or 1|0), got: {val!r}"
    )


def _use_fused_tc_block(x, branch_dtype):
    if branch_dtype not in (torch.float16, torch.bfloat16):
        return False
    policy = _fused_tc_block_policy()
    if policy == "off":
        return False
    ops = torch.ops.converse2d
    if not (hasattr(ops, "_fused_conv1_pre_tc_fwd")
            and hasattr(ops, "_fused_conv1_post_tc_fwd")
            and hasattr(ops, "_fused_ffn_tc_fwd")):
        return False
    C = x.shape[1]
    if C not in (64, 128, 192):
        return False
    if policy == "on":
        return True
    # Analytical Roofline gate for auto mode: only fuse weight-resident
    # memory-bound pointwise 1x1 regime (C == 64 and AI = 2C/3 < 0.60 * R_TC).
    if C != 64:
        return False
    ridge = _device_fp32_ridge_point(x.device)
    if ridge <= 0.0:
        return True
    major, minor = divmod(_device_cc_int(x.device), 10)
    tc_ridge = ridge * _sm_tc_fp32_mult(major, minor)
    return ((2.0 * C) / 3.0) < (0.60 * tc_ridge)


def _should_fuse_lt_gelu(branch_dtype, device):
    # Turing (sm_75) lacks a native Tensor Core GELU_BIAS epilogue in cuBLASLt
    # (2.2-3.4x slower than separate GEMM + F.gelu on T4).
    return (branch_dtype in (torch.float16, torch.bfloat16)
            and _device_cc_int(device) >= 80 and _use_cublaslt())


def _multi_block_nhwc_inference(x, blocks, mode):
    B, C, H, W = x.shape
    ops = torch.ops.converse2d
    branch_dtype = _resolve_block_branch_dtype(x, mode=mode)
    can_slab_conv = all(
        isinstance(blk.conv1[3], Converse2D) and blk.conv1[3].weight.shape[0] == 1
        for blk in blocks
    )
    ranges = (_batch_slab_ranges(B, C, H, W, x.device, live_planes=5,
                                 branch_dtype=branch_dtype, res_dtype=x.dtype)
              if can_slab_conv else ((0, B),))

    if _use_fused_tc_block(x, branch_dtype):
        tc_params = []
        for blk in blocks:
            ln1, pw1_1, _, conv2d_op, _, pw1_2 = blk.conv1
            ln2, pw2_1, _, pw2_2 = blk.conv2
            w1_1, b1_1 = _infer_pw_tc_params(pw1_1, 2 * C, C, branch_dtype)
            w1_2, b1_2 = _infer_pw_tc_params(pw1_2, C, 2 * C, branch_dtype)
            w2_1, b2_1 = _infer_pw_tc_params(pw2_1, 2 * C, C, branch_dtype)
            w2_2, b2_2 = _infer_pw_tc_params(pw2_2, C, 2 * C, branch_dtype)
            tc_params.append((
                blk, ln1, ln2, conv2d_op,
                w1_1, b1_1, w1_2, b1_2, w2_1, b2_1, w2_2, b2_2,
            ))
        num_blocks = len(tc_params)
        out = torch.empty_like(x)
        for b0, b1 in ranges:
            xs = x[b0:b1]
            bs = b1 - b0
            x_nhwc = ops._layout_nchw_to_nhwc(xs)
            for bi, (blk, ln1, ln2, conv2d_op,
                     w1_1, b1_1, w1_2, b1_2, w2_1, b2_1, w2_2, b2_2) in enumerate(tc_params):
                h = ops._fused_conv1_pre_tc_fwd(
                    x_nhwc, ln1.weight.contiguous(), ln1.bias.contiguous(),
                    w1_1, b1_1, bs, H, W, float(ln1.eps), branch_dtype, True)
                h = conv2d_op(h)
                x_mid = ops._fused_conv1_post_tc_fwd(
                    h.resolve_neg().resolve_conj().contiguous(), x_nhwc,
                    w1_2, b1_2, blk.alpha1.contiguous(), bs, H, W)
                out_opt = out[b0:b1] if bi + 1 == num_blocks else None
                x_nhwc = ops._fused_ffn_tc_fwd(
                    x_mid, ln2.weight.contiguous(), ln2.bias.contiguous(),
                    w2_1, b2_1, w2_2, b2_2, blk.alpha2.contiguous(),
                    float(ln2.eps), branch_dtype, out_opt, bs, H, W, -1)
        return out

    fuse_ffn_gelu = _should_fuse_lt_gelu(branch_dtype, x.device)
    max_bs = max(b1 - b0 for b0, b1 in ranges)
    slab_m = max_bs * H * W
    dev = x.device

    block_params = []
    for blk in blocks:
        ln1, pw1_1, _, conv2d_op, _, pw1_2 = blk.conv1
        ln2, pw2_1, _, pw2_2 = blk.conv2
        w1_1, b1_1, wt1_1 = _infer_pw_params_wt(pw1_1, 2 * C, C, branch_dtype, slab_m, dev)
        w1_2, b1_2, wt1_2 = _infer_pw_params_wt(pw1_2, C, 2 * C, branch_dtype, slab_m, dev)
        w2_1, b2_1, wt2_1 = _infer_pw_params_wt(pw2_1, 2 * C, C, branch_dtype, slab_m, dev)
        w2_2, b2_2, wt2_2 = _infer_pw_params_wt(pw2_2, C, 2 * C, branch_dtype, slab_m, dev)
        block_params.append((
            blk, ln1, ln2, conv2d_op,
            w1_1, b1_1, wt1_1, w1_2, b1_2, wt1_2,
            w2_1, b2_1, wt2_1, w2_2, b2_2, wt2_2,
        ))

    num_blocks = len(block_params)
    out = torch.empty_like(x)
    ln1_0 = block_params[0][1]
    for b0, b1 in ranges:
        xs = x[b0:b1]
        bs = b1 - b0
        x_nhwc = ops._layout_nchw_to_nhwc(xs)
        ln_in, _, _ = _ln_pure_nhwc_fwd(
            ops, x_nhwc, ln1_0.weight, ln1_0.bias, float(ln1_0.eps), branch_dtype, return_stats=False)
        for bi, (blk, _, ln2, conv2d_op,
                 w1_1, b1_1, wt1_1, w1_2, b1_2, wt1_2,
                 w2_1, b2_1, wt2_1, w2_2, b2_2, wt2_2) in enumerate(block_params):
            h = _nhwc_linear(ln_in, w1_1, b1_1, wt1_1)
            h = ops._fused_gelu_nhwc_to_nchw_fwd(h, bs, H, W)
            h = conv2d_op(h)
            h = ops._fused_gelu_nchw_to_nhwc_fwd(h.resolve_neg().resolve_conj().contiguous())
            h = _nhwc_linear(h, w1_2, b1_2, wt1_2)
            x_nhwc, ln_in, _, _ = ops._alpha_residual_layernorm_pure_nhwc_forward(
                blk.alpha1, h, x_nhwc, ln2.weight, ln2.bias, float(ln2.eps), branch_dtype, False)
            if fuse_ffn_gelu:
                h = _nhwc_linear(ln_in, w2_1, b2_1, wt2_1, fuse_gelu=True)
            else:
                h = _nhwc_linear(ln_in, w2_1, b2_1, wt2_1)
                h = F.gelu(h)
            h = _nhwc_linear(h, w2_2, b2_2, wt2_2)
            if bi + 1 < num_blocks:
                nxt_ln1 = block_params[bi + 1][1]
                x_nhwc, ln_in, _, _ = ops._alpha_residual_layernorm_pure_nhwc_forward(
                    blk.alpha2, h, x_nhwc, nxt_ln1.weight, nxt_ln1.bias, float(nxt_ln1.eps),
                    branch_dtype, False)
            else:
                ops._alpha_residual_pure_nhwc_to_nchw_into(blk.alpha2, h, x_nhwc, out[b0:b1])
    return out


def _multi_block_nhwc_training(x, blocks, mode):
    B, _, H, W = x.shape
    branch_dtype = _resolve_block_branch_dtype(x, mode=mode)
    x_nhwc = _NCHWToNHWC.apply(x)
    for blk in blocks:
        ln1, pw1_1, _, conv2d_op, _, pw1_2 = blk.conv1
        ln2, pw2_1, _, pw2_2 = blk.conv2
        recompute_mode = _periph_recompute_mode(blk)
        recompute_pre_post = recompute_mode == "full"
        recompute_ffn = recompute_mode in ("ffn", "full")
        res_box = [None] if x_nhwc.requires_grad else None
        h = _PureNHWCConv1Pre.apply(
            x_nhwc, B, H, W, ln1.weight, ln1.bias, pw1_1.weight, pw1_1.bias,
            float(ln1.eps), recompute_pre_post, branch_dtype, res_box)
        h = conv2d_op(h)
        x1_nhwc = _PureNHWCConv1Post.apply(
            h, x_nhwc, blk.alpha1, pw1_2.weight, pw1_2.bias,
            recompute_pre_post, branch_dtype, res_box)
        x_nhwc = _PureNHWCConv2FFN.apply(
            x1_nhwc, B, H, W, blk.alpha2, ln2.weight, ln2.bias,
            pw2_1.weight, pw2_1.bias, pw2_2.weight, pw2_2.bias,
            float(ln2.eps), recompute_ffn, branch_dtype)
    return _NHWCToNCHW.apply(x_nhwc, B, H, W)


def _multi_block_nhwc_forward(x, m_body):
    if not isinstance(m_body, nn.Sequential):
        return None
    blocks = tuple(m_body)
    mode = amp_mode()
    if isinstance(x, torch.Tensor) and x.is_cuda and _mixed_io_allowed():
        if x.dtype != torch.float32:
            _check_sm_mixed_dtype(x.dtype, x.device)
        elif mode in ("branch", "full"):
            _ = resolve_amp_dtype(x.device, is_training=torch.is_grad_enabled(), mode=mode)
    if not _multi_nhwc_highway_eligible(x, blocks, mode=mode):
        return None
    if not torch.is_grad_enabled():
        return _multi_block_nhwc_inference(x, blocks, mode)
    return _multi_block_nhwc_training(x, blocks, mode)


class ConverseBlockAlphaVariant(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, scale=1, padding=2, padding_mode='replicate', eps=1e-5):
        super(ConverseBlockAlphaVariant, self).__init__()
        """
        ConverseBlockAlphaVariant: Only difference is the addition of alpha parameters to the convolution blocks.
        """
        
        self.alpha1 = nn.Parameter(torch.zeros((1, out_channels, 1, 1)), requires_grad=True)
        self.alpha2 = nn.Parameter(torch.zeros((1, out_channels, 1, 1)), requires_grad=True)


        self.conv1 = nn.Sequential(LayerNorm(in_channels, eps=1e-5, data_format="channels_first"),
                                   PointwiseConv2d(in_channels, 2*out_channels, 1, 1, 0),
                                   nn.GELU(),
                                   Converse2D(2*out_channels, 2*out_channels, kernel_size, scale=scale, padding=padding, padding_mode=padding_mode, eps=eps), 
                                   nn.GELU(),
                                   PointwiseConv2d(2*out_channels, out_channels, 1, 1, 0))
                                  
        self.conv2 = nn.Sequential(LayerNorm(in_channels, eps=1e-5, data_format="channels_first"),
                                   PointwiseConv2d(out_channels, 2*out_channels, 1, 1, 0),
                                   nn.GELU(),
                                   PointwiseConv2d(2*out_channels, out_channels, 1, 1, 0))
        
                                  
    def forward(self, x):
        mode = amp_mode()
        if isinstance(x, torch.Tensor) and x.is_cuda and _mixed_io_allowed():
            if x.dtype != torch.float32:
                _check_sm_mixed_dtype(x.dtype, x.device)
            elif mode in ("branch", "full"):
                _ = resolve_amp_dtype(x.device, is_training=torch.is_grad_enabled(), mode=mode)
        if _nhwc_block_eligible(x, self, mode=mode):
            ln1, pw1_1, _, conv2d_op, _, pw1_2 = self.conv1
            ln2, pw2_1, _, pw2_2 = self.conv2
            branch_dtype = _resolve_block_branch_dtype(x, mode=mode)
            if not torch.is_grad_enabled():
                if _multi_nhwc_highway_eligible(x, (self,), mode=mode):
                    return _multi_block_nhwc_inference(x, (self,), mode)
                B, C, H, W = x.shape
                ops = torch.ops.converse2d
                w1_1, b1_1 = _infer_pw_params(pw1_1, 2 * C, C, branch_dtype)
                w1_2, b1_2 = _infer_pw_params(pw1_2, C, 2 * C, branch_dtype)
                w2_1, b2_1 = _infer_pw_params(pw2_1, 2 * C, C, branch_dtype)
                w2_2, b2_2 = _infer_pw_params(pw2_2, C, 2 * C, branch_dtype)
                can_slab_conv = isinstance(conv2d_op, Converse2D) and conv2d_op.weight.shape[0] == 1
                ranges = (_batch_slab_ranges(B, C, H, W, x.device, live_planes=5,
                                             branch_dtype=branch_dtype, res_dtype=x.dtype)
                          if can_slab_conv else ((0, B),))
                if len(ranges) == 1:
                    h, _, _ = _ln_nhwc_fwd(ops, x, ln1.weight, ln1.bias, float(ln1.eps), branch_dtype)
                    h = _nhwc_linear(h, w1_1, b1_1)
                    h = ops._fused_gelu_nhwc_to_nchw_fwd(h, B, H, W)
                    h = conv2d_op(h)
                    h = ops._fused_gelu_nchw_to_nhwc_fwd(
                        h.resolve_neg().resolve_conj().contiguous())
                    h = _nhwc_linear(h, w1_2, b1_2)
                    x = ops._alpha_residual_nhwc_forward(self.alpha1, h, x)
                    h, _, _ = _ln_nhwc_fwd(ops, x, ln2.weight, ln2.bias, float(ln2.eps), branch_dtype)
                    h = _nhwc_linear(h, w2_1, b2_1)
                    h = F.gelu(h)
                    h = _nhwc_linear(h, w2_2, b2_2)
                    return ops._alpha_residual_nhwc_forward(self.alpha2, h, x)

                out = torch.empty_like(x)
                max_bs = max(b1 - b0 for b0, b1 in ranges)
                slab_m = max_bs * H * W
                wt1_1 = _prep_nn_weight(w1_1, slab_m, x.device)
                wt1_2 = _prep_nn_weight(w1_2, slab_m, x.device)
                wt2_1 = _prep_nn_weight(w2_1, slab_m, x.device)
                wt2_2 = _prep_nn_weight(w2_2, slab_m, x.device)
                for b0, b1 in ranges:
                    xs = x[b0:b1]
                    bs = b1 - b0
                    h, _, _ = _ln_nhwc_fwd(ops, xs, ln1.weight, ln1.bias, float(ln1.eps), branch_dtype)
                    h = _nhwc_linear(h, w1_1, b1_1, wt1_1)
                    h = ops._fused_gelu_nhwc_to_nchw_fwd(h, bs, H, W)
                    h = conv2d_op(h)
                    h = ops._fused_gelu_nchw_to_nhwc_fwd(
                        h.resolve_neg().resolve_conj().contiguous())
                    h = _nhwc_linear(h, w1_2, b1_2, wt1_2)
                    x1s = ops._alpha_residual_nhwc_forward(self.alpha1, h, xs)
                    h, _, _ = _ln_nhwc_fwd(ops, x1s, ln2.weight, ln2.bias, float(ln2.eps), branch_dtype)
                    h = _nhwc_linear(h, w2_1, b2_1, wt2_1)
                    h = F.gelu(h)
                    h = _nhwc_linear(h, w2_2, b2_2, wt2_2)
                    ops._alpha_residual_nhwc_forward_into(self.alpha2, h, x1s, out[b0:b1])
                return out

            recompute_mode = _periph_recompute_mode(self)
            recompute_pre_post = recompute_mode == "full"
            recompute_ffn = recompute_mode in ("ffn", "full")
            res_box = [None] if x.requires_grad else None
            h = _NHWCConv1Pre.apply(
                x, ln1.weight, ln1.bias, pw1_1.weight, pw1_1.bias, float(ln1.eps),
                recompute_pre_post, branch_dtype, res_box)
            h = conv2d_op(h)
            x1 = _NHWCConv1Post.apply(
                h, x, self.alpha1, pw1_2.weight, pw1_2.bias, recompute_pre_post, branch_dtype,
                res_box)
            return _NHWCConv2FFN.apply(
                x1, self.alpha2, ln2.weight, ln2.bias,
                pw2_1.weight, pw2_1.bias, pw2_2.weight, pw2_2.bias,
                float(ln2.eps), recompute_ffn, branch_dtype)

        if torch.is_grad_enabled() or x.numel() < 2**21 or x.dtype != torch.float32:
            x = self.alpha1 * self.conv1(x) + x
            return self.alpha2 * self.conv2(x) + x
        backend = self.conv1[3].backend
        x = _alpha_residual(self.alpha1, self.conv1(x), x, backend)
        x = _alpha_residual(self.alpha2, self.conv2(x), x, backend)
        return x




class ResidualBlock(nn.Module):
    """Residual block
    ---Conv-ReLU-Conv-+-
     |________________|
    """

    def __init__(self, num_features=64):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)

    def forward(self, x):
        out = F.relu(self.conv1(x), inplace=True)
        out = self.conv2(out)
        return x + out
