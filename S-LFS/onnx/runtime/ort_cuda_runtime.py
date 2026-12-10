"""Portable Windows CUDA/cuDNN bootstrap for ONNX Runtime GPU 1.18.

No PyTorch import is required.  DLLs are located from an explicit environment
variable, CUDA_PATH, PATH, or a local torch/lib directory when present.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path


DLL_NAMES = (
    "cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll",
    "cudnn_ops_infer64_8.dll", "cudnn_cnn_infer64_8.dll",
    "cudnn_adv_infer64_8.dll", "cudnn64_8.dll",
)
_PATH_HANDLES, _DLL_HANDLES = [], []


def _candidate_directories(ort):
    values = []
    for variable in ("P66_CUDA_RUNTIME_DIR", "CUDA_PATH", "CUDA_HOME"):
        if os.environ.get(variable):
            value = Path(os.environ[variable])
            values.extend((value, value / "bin"))
    values.append(Path(ort.__file__).resolve().parent / "capi")
    values.append(Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib")
    values.append(Path(r"C:\ProgramData\anaconda3\envs\fiber\Lib\site-packages\torch\lib"))
    values.append(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"))
    values.extend(Path(item) for item in os.environ.get("PATH", "").split(os.pathsep) if item)
    unique=[]; seen=set()
    for value in values:
        try: key=str(value.resolve()).lower()
        except BaseException: key=str(value).lower()
        if key not in seen and value.is_dir(): seen.add(key);unique.append(value)
    return unique


def preload_cuda_runtime(ort):
    global _PATH_HANDLES, _DLL_HANDLES
    if _DLL_HANDLES:
        return {"dlls":[handle._name for handle in _DLL_HANDLES]}
    directories=_candidate_directories(ort)
    _PATH_HANDLES=[os.add_dll_directory(str(path)) for path in directories]
    found={}
    for name in DLL_NAMES:
        for directory in directories:
            candidate=directory/name
            if candidate.is_file(): found[name]=candidate;break
        if name not in found:
            raise FileNotFoundError(f"required CUDA/cuDNN DLL not found: {name}; set P66_CUDA_RUNTIME_DIR")
    _DLL_HANDLES=[ctypes.WinDLL(str(found[name])) for name in DLL_NAMES]
    return {"search_directories":[str(path) for path in directories],"dlls":[handle._name for handle in _DLL_HANDLES]}


def cuda_provider_options(gpu_memory_limit_bytes=10*1024**3):
    return {"device_id":0,"arena_extend_strategy":"kSameAsRequested","cudnn_conv_algo_search":"DEFAULT","do_copy_in_default_stream":1,"use_tf32":0,"gpu_mem_limit":int(gpu_memory_limit_bytes)}


def make_cuda_session(ort, model_path, profile_prefix=None):
    preload_cuda_runtime(ort)
    options=ort.SessionOptions();options.enable_mem_pattern=False;options.enable_mem_reuse=False;options.enable_cpu_mem_arena=False
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL;options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if profile_prefix is not None: options.enable_profiling=True;options.profile_file_prefix=str(profile_prefix)
    return ort.InferenceSession(str(model_path),sess_options=options,providers=[("CUDAExecutionProvider",cuda_provider_options()),"CPUExecutionProvider"])


__all__=["make_cuda_session","preload_cuda_runtime","cuda_provider_options"]
