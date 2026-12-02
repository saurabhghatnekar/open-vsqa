"""
Build script for `open-vsqa` Blackwell (sm_120a) NVFP4 CUDA/PTX extensions.

Usage:
  pip install --no-build-isolation -e .
  # Or on a CPU-only / non-Blackwell dev machine (JIT fallback at runtime):
  OPEN_VSQA_SKIP_CUDA_BUILD=1 pip install --no-build-isolation -e .
"""

import os
from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
ext_modules = []
cmdclass = {}

if os.environ.get("OPEN_VSQA_SKIP_CUDA_BUILD", "0") != "1":
    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension

        if torch.cuda.is_available() or os.environ.get("TORCH_CUDA_ARCH_LIST"):
            cuda_flags = ["-O3", "-arch=sm_120a", "--use_fast_math"]
            ext_modules = [
                CUDAExtension(
                    name="open_vsqa._C",
                    sources=["kernels/vsqa_sm120.cu"],
                    extra_compile_args={"cxx": ["-O3"], "nvcc": cuda_flags},
                ),
                CUDAExtension(
                    name="open_vsqa._dit_ops",
                    sources=["kernels/dit_ops_sm120.cu"],
                    extra_compile_args={"cxx": ["-O3"], "nvcc": cuda_flags},
                ),
            ]
            cmdclass = {"build_ext": BuildExtension}
    except Exception as e:
        print(f"[open-vsqa] Skipping AOT CUDA extension build ({e}); runtime JIT fallback enabled.")

setup(
    name="open-vsqa",
    version="0.2.0",
    packages=find_packages(include=["open_vsqa*"]),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
