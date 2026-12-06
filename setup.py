"""
Build script for `open-vsqa` Blackwell (sm_120a) NVFP4 CUDA/PTX extensions.

Usage:
  pip install --no-build-isolation -e .
  # Or on a CPU-only / non-Blackwell dev machine (JIT fallback at runtime):
  OPEN_VSQA_SKIP_CUDA_BUILD=1 pip install --no-build-isolation -e .
"""

import os
import shutil
import sys
import sysconfig
from pathlib import Path
from setuptools import find_packages, setup
from setuptools.command.build_py import build_py as _build_py

# On Linux (e.g. python-build-standalone / Modal / uv images), sysconfig may advertise
# `clang++` even when only `gcc`/`g++` is installed. Fall back cleanly to `g++` so
# `pip install --no-build-isolation -e .` works out of the box.
if sys.platform.startswith("linux") and "CXX" not in os.environ:
    cfg_cxx = (sysconfig.get_config_var("CXX") or "").split()
    if cfg_cxx and shutil.which(cfg_cxx[0]) is None and shutil.which("g++") is not None:
        os.environ.setdefault("CC", "gcc")
        os.environ["CXX"] = "g++"
        os.environ.setdefault("LDSHARED", "g++ -pthread -shared")
        os.environ.setdefault("LDCXXSHARED", "g++ -pthread -shared")

ROOT = Path(__file__).resolve().parent
ext_modules = []
cmdclass = {}

if os.environ.get("OPEN_VSQA_SKIP_CUDA_BUILD", "0") != "1":
    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension

        arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
        force_build = os.environ.get("OPEN_VSQA_FORCE_CUDA_BUILD", "0") == "1"
        has_sm120 = torch.cuda.is_available() and any(
            torch.cuda.get_device_capability(i) == (12, 0)
            for i in range(torch.cuda.device_count())
        )
        want_sm120_arch = "12.0" in arch_list

        if force_build or has_sm120 or want_sm120_arch:
            cuda_flags = ["-O3", "-arch=sm_120a", "--use_fast_math"]
            ext_modules = [
                CUDAExtension(
                    name="open_vsqa._C",
                    sources=["kernels/vsqa_sm120.cu"],
                    extra_compile_args={"cxx": ["-O3"], "nvcc": cuda_flags},
                ),
            ]
            if os.environ.get("OPEN_VSQA_BUILD_DIT_OPS", "1") != "0":
                ext_modules.append(
                    CUDAExtension(
                        name="open_vsqa._dit_ops",
                        sources=["kernels/dit_ops_sm120.cu"],
                        extra_compile_args={"cxx": ["-O3"], "nvcc": cuda_flags},
                    )
                )
            cmdclass = {"build_ext": BuildExtension}
        else:
            print(
                "[open-vsqa] No Blackwell sm_120 GPU detected; skipping AOT sm_120a CUDA build "
                "(set OPEN_VSQA_FORCE_CUDA_BUILD=1 or TORCH_CUDA_ARCH_LIST=12.0a to cross-compile)."
            )
    except Exception as e:
        print(f"[open-vsqa] Skipping AOT CUDA extension build ({e}); runtime JIT fallback enabled.")

class _BuildPyWithKernels(_build_py):
    """Bundle kernels/vsqa_sm120.cu into open_vsqa/_kernels/ for wheel / non-editable JIT fallback."""

    def run(self):
        super().run()
        src = ROOT / "kernels" / "vsqa_sm120.cu"
        if src.exists():
            dst_dir = Path(self.build_lib) / "open_vsqa" / "_kernels"
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_dir / "vsqa_sm120.cu")


cmdclass["build_py"] = _BuildPyWithKernels

setup(
    name="open-vsqa",
    version="0.2.2",
    packages=find_packages(include=["open_vsqa*"]),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
