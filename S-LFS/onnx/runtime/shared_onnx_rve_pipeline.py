"""Unified public entry point for the registered eight-segment Shared pipeline."""
from __future__ import annotations
import sys
from pathlib import Path
P66=Path(r"C:\paper\paperThree\V20\66_dual_model_full_onnx_rve_deployment_20260812")
sys.path.insert(0,str(P66/"14_rve_deployment_package/runtime"))
from onnx_rve_runtime import infer_canonical_npz


def infer_shared_rve(input_path,provider="cuda"):
    return infer_canonical_npz(Path(input_path),"shared",provider)


__all__=["infer_shared_rve"]

