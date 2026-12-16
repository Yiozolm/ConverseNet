"""Explicit production build inputs; no torch import or candidate discovery.

Only production FP32 sources are compiled. Historical experiments live in Git history.
"""
from pathlib import Path
import hashlib
import os
import re
import shutil

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / 'torch_converse2d'
HOST_SOURCES = (
    'converse2d.cpp',
    'dispatch.cpp',
    'runtime/runtime.cpp',
    'runtime/cache.cpp',
    'runtime/config.cpp',
    'reference/cpu_reference.cpp',
    'solvers/spectral/otf_cache.cpp',
    'planner/cost_model.cpp',
    'solvers/spectral/cufftdx_inference.cpp',
    'solvers/polyphase/polyphase_inference.cpp',
    'solvers/spectral/half_training.cpp',
    'solvers/polyphase/polyphase_train.cpp',
    'solvers/legacy_full/full_training.cpp',
    'solvers/legacy_full/fft_callbacks.cpp',
    'peripheral/alpha_residual.cpp',
    'peripheral/fused_block_tc.cpp',
    'peripheral/fused_gelu.cpp',
    'peripheral/layernorm.cpp',
    'peripheral/pointwise_lt.cpp',
    'peripheral/pointwise_wgrad.cpp',
)
CUDA_SOURCES = (
    'math/fp32_math.cu',
    'math/otf_df64.cu',
    'runtime/mixed_io.cu',
    'solvers/polyphase/polyphase_shared.cu',
    'runtime/cufftdx_row_tma.cu',
    'solvers/spectral/spectral_inference.cu',
    'solvers/spectral/psf_tables.cu',
    'solvers/polyphase/polyphase_kernels.cu',
    'solvers/spectral/cufftdx_infer_s1_fused.cu',
    'solvers/spectral/cufftdx_infer_s1_fused_mixed.cu',
    'solvers/spectral/cufftdx_infer_s1_padded_large.cu',
    'solvers/spectral/cufftdx_infer_s1_column.cu',
    'solvers/spectral/cufftdx_infer_alias_column.cu',
    'solvers/spectral/half_psf_kernels.cu',
    'solvers/spectral/half_spectral_kernels.cu',
    'solvers/spectral/cufftdx_train_s1_fused.cu',
    'solvers/spectral/cufftdx_train_s1_fused_mixed_fp16.cu',
    'solvers/spectral/cufftdx_train_s1_fused_mixed_bf16.cu',
    'solvers/spectral/cufftdx_train_s1_column.cu',
    'solvers/spectral/cufftdx_train_alias_column.cu',
    'solvers/polyphase/polyphase_train_kernels.cu',
    'solvers/legacy_full/full_kernels.cu',
    'peripheral/alpha_residual.cu',
    'peripheral/fused_block_tc.cu',
    'peripheral/fused_gelu.cu',
    'peripheral/layernorm.cu',
    'peripheral/pointwise_wgrad.cu',
)
_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+)"\s*$', re.M)

def source_names(cuda=True):
    return HOST_SOURCES + (CUDA_SOURCES if cuda else ())

def dependency_names(cuda=True):
    """Conservative quoted-include closure, including conditionally used headers."""
    found = set()
    def visit(name):
        if name in found:
            return
        found.add(name)
        path = PACKAGE / name
        for target in _INCLUDE.findall(path.read_text(encoding='utf-8')):
            child = (path.parent / target).resolve()
            visit(child.relative_to(PACKAGE.resolve()).as_posix())
    for name in source_names(cuda):
        visit(name)
    return tuple(sorted(found))

def source_hashes(cuda=True):
    paths = [(name, PACKAGE / name) for name in dependency_names(cuda)]
    paths += [('../build_config.py', Path(__file__)), ('../setup.py', ROOT / 'setup.py')]
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths}

def link_libraries(cuda=True):
    # Training FFT callbacks: cuFFT plans plus NVRTC for their LTO-IR, plus
    # cuBLASLt for strict-FP32 / Tensor-Core autotuned 1x1 pointwise GEMM.
    return ['cufft', 'nvrtc', 'cublasLt'] if cuda else []

def cufftdx_include():
    """Optional header-only cuFFTDx for the s=1 fixed filter: the nvidia-mathdx
    wheel of this interpreter, or CONVERSE2D_MATHDX_INCLUDE. Without it (or
    with CONVERSE2D_CUFFTDX=0) those planes keep the folded s=1 path."""
    if os.environ.get('CONVERSE2D_CUFFTDX') == '0':
        return None
    explicit = os.environ.get('CONVERSE2D_MATHDX_INCLUDE')
    if explicit:
        if not (Path(explicit) / 'cufftdx.hpp').is_file():
            raise RuntimeError(f'CONVERSE2D_MATHDX_INCLUDE has no cufftdx.hpp: {explicit}')
        return Path(explicit)
    import sysconfig
    for key in ('purelib', 'platlib'):
        candidate = Path(sysconfig.get_paths()[key]) / 'nvidia' / 'mathdx' / 'include'
        if (candidate / 'cufftdx.hpp').is_file():
            return candidate
    return None

def fixed_filter_sm():
    """cuFFTDx SM<> tuning target: the lowest TORCH_CUDA_ARCH_LIST entry it
    supports (code for it runs on later architectures), else sm_80."""
    supported = (700, 720, 750, 800, 860, 870, 890, 900, 1000, 1010, 1030, 1200, 1210)
    listed = [round(float(v) * 100) for v in
              re.findall(r'\d+\.\d+', os.environ.get('TORCH_CUDA_ARCH_LIST', ''))]
    target = min(listed) if listed else 800
    eligible = [sm for sm in supported if sm <= target]
    return max(eligible) if eligible else supported[0]

def _cxx_standard():
    # Newer torch releases (e.g. 2.14 on Colab) require C++20 in ATen.h.
    try:
        import torch
        aten = Path(torch.__file__).parent / 'include' / 'ATen' / 'ATen.h'
        if aten.exists() and '202002L' in aten.read_text(errors='ignore'):
            return 'c++20'
    except ImportError:
        pass
    return 'c++17'

def compile_flags():
    std = _cxx_standard()
    cxx = ['/O2', '/std:' + std] if os.name == 'nt' else ['-O3', '-std=' + std]
    nvcc = ['-O3', '-lineinfo']
    if std != 'c++17':
        nvcc.append('-std=' + std)
    include = cufftdx_include()
    if include is not None:
        version = re.search(r'#define\s+CUFFTDX_VERSION\s+(\d+)',
                            (include / 'cufftdx' / 'cufftdx_version.hpp').read_text())
        sm = fixed_filter_sm()
        nvcc += ['-DCONVERSE2D_WITH_CUFFTDX=1', '-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY',
                 '-DCONVERSE2D_CUFFTDX_VERSION=' + (version.group(1) if version else '0'),
                 f'-DCONVERSE2D_DX_ARCH={sm}',
                 '-I' + str(include)]
    return cxx, nvcc

def toolchain_identity(cuda):
    names = ['cl' if os.name == 'nt' else os.environ.get('CXX', 'c++')]
    if cuda:
        names.append('nvcc')
    result = {}
    for name in names:
        executable = shutil.which(name)
        if executable:
            path = Path(executable).resolve()
            stat = path.stat()
            result[name] = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        else:
            result[name] = None
    result['environment'] = {key: os.environ.get(key, '') for key in (
        'CUDA_HOME', 'CUDA_PATH', 'TORCH_CUDA_ARCH_LIST', 'CXX', 'CC',
        'CL', '_CL_', 'NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS', 'INCLUDE', 'LIB')}
    return result
