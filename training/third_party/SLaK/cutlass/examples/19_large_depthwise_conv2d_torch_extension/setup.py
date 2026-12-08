#!/usr/bin/env python3
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

CUTLASS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CUDA_LIBRARY_DIRS = []
if CUDA_HOME:
    for relative_path in (("lib", "x64"), ("Library", "lib"), ("lib",)):
        candidate = os.path.join(CUDA_HOME, *relative_path)
        if os.path.isdir(candidate):
            CUDA_LIBRARY_DIRS.append(candidate)

setup(
    name='depthwise_conv2d_implicit_gemm',
    py_modules=['depthwise_conv2d_implicit_gemm'],
    ext_modules=[
        CUDAExtension(
            name='_depthwise_conv2d_implicit_gemm_C',
            sources=[
                "frontend.cpp",
                "forward_fp32.cu",
                "backward_data_fp32.cu",
                "backward_filter_fp32.cu",
                "forward_fp16.cu",
                "backward_data_fp16.cu",
                "backward_filter_fp16.cu",
            ],
            include_dirs=[
                ".",
                os.path.join(CUTLASS_ROOT, "include"),
                os.path.join(CUTLASS_ROOT, "tools", "library", "include"),
                os.path.join(CUTLASS_ROOT, "tools", "util", "include"),
                os.path.join(CUTLASS_ROOT, "examples", "common"),
            ],
            library_dirs=CUDA_LIBRARY_DIRS,
            extra_compile_args=['-g']),
    ],
    cmdclass={
        'build_ext': BuildExtension
    })
