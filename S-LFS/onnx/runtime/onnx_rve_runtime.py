"""Pure NumPy + ONNX Runtime inference for frozen P66 canonical RVE inputs."""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import subprocess
from pathlib import Path
from typing import Mapping

import numpy as np
import onnxruntime as ort


PACKAGE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("P66_PROJECT_ROOT", str(PACKAGE.parent)))
sys.path.insert(0, str(PACKAGE / "assembler"))
sys.path.insert(0, str(PACKAGE / "runtime"))
from physics_assembler_numpy import ScalerContract, assemble_group
from ort_cuda_runtime import make_cuda_session


V60_MODELS = {
    "b3": PACKAGE / "models" / "v60_b3.onnx",
    "s6": PACKAGE / "models" / "v60_s6.onnx",
    "c2": PACKAGE / "models" / "v60_c2.onnx",
}
SHARED_SEGMENTS = (
    ("encoder", PACKAGE / "models" / "shared_encoder.onnx"),
    ("alternating_block_0", PACKAGE / "models" / "shared_alternating_block_0.onnx"),
    ("edge_block_0", PACKAGE / "models" / "shared_edge_block_0.onnx"),
    ("alternating_block_1", PACKAGE / "models" / "shared_alternating_block_1.onnx"),
    ("edge_block_1", PACKAGE / "models" / "shared_edge_block_1.onnx"),
    ("alternating_block_2", PACKAGE / "models" / "shared_alternating_block_2.onnx"),
    ("edge_block_2", PACKAGE / "models" / "shared_edge_block_2.onnx"),
    ("semantic_heads", PACKAGE / "models" / "shared_semantic_heads.onnx"),
)


def _cpu_session(path: Path):
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.enable_mem_reuse = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def _session(path: Path, provider: str):
    return make_cuda_session(ort, path) if provider == "cuda" else _cpu_session(path)


def _run(path: Path, values: Mapping[str, np.ndarray], provider: str):
    session = _session(path, provider)
    feed = {item.name: np.ascontiguousarray(values[item.name]) for item in session.get_inputs()}
    names = [item.name for item in session.get_outputs()]
    outputs = session.run(names, feed)
    result = dict(zip(names, outputs))
    providers = tuple(session.get_providers())
    del session, feed, outputs
    gc.collect()
    return result, providers


def _common(source: Mapping[str, np.ndarray], frame: int):
    return {
        "node_continuous": source["node_continuous"],
        "element_continuous": source["element_continuous"],
        "macro_normalized": source["x_global"][frame],
        "mat_category": source["mat_category"],
        "node_type_category": source["node_type_category"],
        "incidence_node": source["incidence_node"],
        "incidence_element": source["incidence_element"],
        "local_slot": source["local_slot"],
        "incidence_relative": source["incidence_relative"],
        "natural_sign": source["natural_sign"],
        "physical_edges": source["physical_edges"],
        "coordinates": source["coordinates"],
    }


def _run_v60(source: Mapping[str, np.ndarray], provider: str, input_path: Path):
    raw, trace = [], []
    # Branches are session-isolated.  This is essential for bounded CUDA arena
    # usage on fine RVE graphs and does not change the learned computation.
    worker=PACKAGE/"runtime/v60_branch_worker.py"
    with tempfile.TemporaryDirectory(prefix="p66_v60_") as temporary_text:
        temporary=Path(temporary_text)
        for frame in range(3):
            outputs={}
            for branch in ("B3","S6","C2"):
                destination=temporary/f"frame{frame}_{branch.lower()}.npz"
                command=[sys.executable,str(worker),"--branch",branch,"--input",str(input_path),"--frame",str(frame),"--output",str(destination),"--provider",provider]
                if branch=="C2":command.extend(["--b3-input",str(temporary/f"frame{frame}_b3.npz")])
                completed=subprocess.run(command,capture_output=True,text=True,check=False)
                if completed.returncode!=0:raise RuntimeError(f"V60 {branch} worker failed: {completed.stderr or completed.stdout}")
                trace.append(json.loads(completed.stdout.strip().splitlines()[-1]))
                outputs[branch]=destination
            with np.load(outputs["B3"],allow_pickle=False) as b3,np.load(outputs["S6"],allow_pickle=False) as s6,np.load(outputs["C2"],allow_pickle=False) as c2:
                raw.append({"U_norm":np.array(b3["U_norm"],copy=True),"LE_node_norm":np.array(b3["LE_node_norm"],copy=True),"S6_norm":np.array(s6["S6_norm"],copy=True),"sdv14_continuous":np.array(c2["sdv14_continuous"],copy=True),"sdv15_node_active_logit":np.array(c2["sdv15_node_active_logit"],copy=True)})
    return raw, trace


def _run_shared_frame(source: Mapping[str, np.ndarray], frame: int, provider: str):
    macro = source["x_global"][frame]
    persistent = {
        "node_continuous": source["node_continuous"],
        "element_continuous": source["element_continuous"],
        "macro_normalized": macro,
        "mat_category": source["mat_category"],
        "node_type_category": source["node_type_category"],
        "incidence_node": source["incidence_node"],
        "incidence_element": source["incidence_element"],
        "local_slot": source["local_slot"],
        "incidence_relative": source["incidence_relative"],
        "natural_sign": source["natural_sign"],
        "physical_edges": source["physical_edges"],
    }
    trace = []
    current, providers = _run(SHARED_SEGMENTS[0][1], persistent, provider)
    trace.append({"segment": SHARED_SEGMENTS[0][0], "providers": providers})
    node_h, element_h, macro_h = current["node_h"], current["element_h"], current["macro_h"]
    mat_h, node_type_h = current["mat_h"], current["node_type_h"]
    for index in range(3):
        name, path = SHARED_SEGMENTS[1 + 2 * index]
        current, providers = _run(path, {
            "node_h": node_h, "element_h": element_h, "macro_h": macro_h,
            "incidence_node": persistent["incidence_node"], "incidence_element": persistent["incidence_element"],
            "local_slot": persistent["local_slot"], "incidence_relative": persistent["incidence_relative"],
            "natural_sign": persistent["natural_sign"], "element_continuous": persistent["element_continuous"],
        }, provider)
        node_h, element_h = current["node_h_after_alternating"], current["element_h_after_alternating"]
        trace.append({"segment": name, "providers": providers})
        name, path = SHARED_SEGMENTS[2 + 2 * index]
        current, providers = _run(path, {"node_h": node_h, "node_continuous": persistent["node_continuous"], "physical_edges": persistent["physical_edges"]}, provider)
        node_h = current["node_h_after_edge"]
        trace.append({"segment": name, "providers": providers})
    output, providers = _run(SHARED_SEGMENTS[-1][1], {
        "node_h": node_h, "element_h": element_h, "macro_h": macro_h,
        "mat_h": mat_h, "node_type_h": node_type_h,
        "node_continuous": persistent["node_continuous"], "element_continuous": persistent["element_continuous"],
        "mat_category": persistent["mat_category"], "incidence_node": persistent["incidence_node"],
        "incidence_element": persistent["incidence_element"],
    }, provider)
    trace.append({"segment": SHARED_SEGMENTS[-1][0], "providers": providers})
    return output, trace


def _run_shared(source: Mapping[str, np.ndarray], provider: str):
    raw, trace = [], []
    for frame in range(3):
        output, frame_trace = _run_shared_frame(source, frame, provider)
        trace.extend({"frame": frame, **item} for item in frame_trace)
        raw.append({name: output[name] for name in (
            "U_norm", "LE_node_norm", "S6_norm", "sdv14_continuous", "sdv15_node_active_logit"
        )})
    return raw, trace


def validate_canonical_source(source: Mapping[str, np.ndarray]):
    required = {
        "node_continuous", "element_continuous", "x_global", "mat_category",
        "node_type_category", "incidence_node", "incidence_element", "local_slot",
        "incidence_relative", "natural_sign", "physical_edges", "coordinates",
        "node_ids", "graph_indices", "mat_tag_native", "connectivity", "macro_physical",
    }
    missing = sorted(required - set(source.keys()))
    if missing: raise ValueError(f"canonical NPZ missing fields: {missing}")
    n = int(source["node_continuous"].shape[0])
    if source["x_global"].shape != (3, 24) or source["macro_physical"].shape != (3, 24):
        raise ValueError("three-frame macro arrays must be [3,24]")
    if source["physical_edges"].shape[0] != 2 or source["coordinates"].shape != (n, 3):
        raise ValueError("dynamic graph shape contract failed")
    if not np.array_equal(source["graph_indices"], np.arange(n, dtype=np.int64)):
        raise ValueError("GraphIdx order must be contiguous and unchanged")
    for name in required:
        if np.issubdtype(source[name].dtype, np.floating) and not np.isfinite(source[name]).all():
            raise ValueError(f"non-finite canonical field: {name}")


def infer_canonical_npz(path: Path, model: str, provider: str = "cuda"):
    with np.load(path, allow_pickle=False) as archive:
        source = {name: np.ascontiguousarray(archive[name]) for name in archive.files}
    validate_canonical_source(source)
    raw, trace = (_run_v60(source, provider, path) if model == "v60" else _run_shared(source, provider))
    scalers = ScalerContract.from_mapping(json.loads((PACKAGE / "scalers" / "frozen_scaler_arrays.json").read_text(encoding="utf-8")))
    element_phase = source.get("ncs_element_phase_code")
    assembled = assemble_group(raw, scalers, source["macro_physical"], source["connectivity"], source["mat_tag_native"], element_phase)
    return {**assembled, "node_ids": source["node_ids"], "graph_indices": source["graph_indices"], "trace": trace}


__all__ = ["infer_canonical_npz", "validate_canonical_source"]
