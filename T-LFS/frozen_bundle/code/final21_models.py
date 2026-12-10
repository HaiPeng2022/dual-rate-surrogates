from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch

from p0_02_common import CHECKPOINTS, EXPECTED_PARENT_HASHES, PLAN, V60_ROOT, sha256_file


MODULE_DIR = Path(__file__).resolve().parent
VENDOR = MODULE_DIR / "vendor"
if VENDOR.is_dir():
    source_dirs = [VENDOR]
else:
    source_dirs = [
        V60_ROOT / "04_b3",
        V60_ROOT / "05_v8",
        V60_ROOT / "06_stage_c2/model",
    ]
for directory in source_dirs:
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from clean_b3_model import CleanB3ULE  # noqa: E402
from clean_exact_s6_model import CleanExactS6Config, create_clean_exact_s6  # noqa: E402
from clean_stagec2_sdv_model import CleanStageC2SDV  # noqa: E402


EXPECTED_PARAMETERS = {"B3": 980999, "S6": 918854, "C2": 405126}
EXPECTED_FORMATS = {
    "B3": "CLEAN_B3_CHECKPOINT_V1",
    "S6": "V60_CLEAN_S6_CHECKPOINT_V1",
    "C2": "CLEAN_STAGE_C2_CHECKPOINT_V1",
}


@dataclass
class ScalerArrays:
    u_mean: np.ndarray
    u_scale: np.ndarray
    s_mean: np.ndarray
    s_scale: np.ndarray
    le_mean: np.ndarray
    le_scale: np.ndarray

    @classmethod
    def from_factory(cls, factory: Any) -> "ScalerArrays":
        return cls(
            np.asarray(factory.clean.u.mean_, dtype=np.float64),
            np.asarray(factory.clean.u.scale_, dtype=np.float64),
            np.asarray(factory.clean.s.mean_, dtype=np.float64),
            np.asarray(factory.clean.s.scale_, dtype=np.float64),
            np.asarray(factory.clean.le.mean_, dtype=np.float64),
            np.asarray(factory.clean.le.scale_, dtype=np.float64),
        )


@dataclass
class FrozenModelSet:
    b3: CleanB3ULE
    s6: Any
    c2: CleanStageC2SDV
    scalers: ScalerArrays
    device: torch.device
    identity: Dict[str, Any]

    def assert_frozen(self) -> None:
        for name, model in (("B3", self.b3), ("S6", self.s6), ("C2", self.c2)):
            if model.training:
                raise RuntimeError("{} is not in eval mode".format(name))
            if any(parameter.requires_grad for parameter in model.parameters()):
                raise RuntimeError("{} contains a trainable parameter".format(name))


def _read_plan(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError("frozen plan is not a JSON object")
    return value


def _branch(plan: Mapping[str, Any], branch_name: str) -> Mapping[str, Any]:
    matches = [row for row in plan.get("branch_sequence", []) if row.get("branch") == branch_name]
    if len(matches) != 1:
        raise RuntimeError("frozen architecture is not unique: {}".format(branch_name))
    return matches[0]


def _load_payload(path: Path, name: str) -> Mapping[str, Any]:
    expected_hash = EXPECTED_PARENT_HASHES.get(str(path))
    if expected_hash and sha256_file(path) != expected_hash:
        raise RuntimeError("{} checkpoint SHA256 drift".format(name))
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or payload.get("format") != EXPECTED_FORMATS[name]:
        raise RuntimeError("{} checkpoint format mismatch".format(name))
    if int(payload.get("locked_test_access_count", 0)) != 0:
        raise RuntimeError("{} checkpoint records locked-test access".format(name))
    return payload


def load_frozen_models(
    *,
    scalers: ScalerArrays,
    device: str,
    checkpoint_paths: Optional[Mapping[str, Path]] = None,
    plan_path: Optional[Path] = None,
    expected_checkpoint_hashes: Optional[Mapping[str, str]] = None,
) -> FrozenModelSet:
    selected = dict(CHECKPOINTS if checkpoint_paths is None else checkpoint_paths)
    plan_file = PLAN if plan_path is None else Path(plan_path)
    plan = _read_plan(plan_file)
    b3_branch = _branch(plan, "CLEAN_B3_U_LE_V1")
    s6_branch = _branch(plan, "CLEAN_EXACT_S6_V1")
    c2_branch = _branch(plan, "CLEAN_STAGE_C2_SEMANTIC_SDV_V1")
    payloads: Dict[str, Mapping[str, Any]] = {}
    hashes: Dict[str, str] = {}
    for name in ("B3", "S6", "C2"):
        path = Path(selected[name])
        observed = sha256_file(path)
        if expected_checkpoint_hashes is not None:
            expected = str(expected_checkpoint_hashes[name]).upper()
            if observed != expected:
                raise RuntimeError("{} bundle checkpoint SHA256 drift".format(name))
        payloads[name] = _load_payload(path, name) if checkpoint_paths is None else torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(payloads[name], Mapping) or payloads[name].get("format") != EXPECTED_FORMATS[name]:
            raise RuntimeError("{} checkpoint contract invalid".format(name))
        hashes[name] = observed

    b3_arch = b3_branch["architecture"]
    b3 = CleanB3ULE(
        node_continuous_dim=int(b3_arch["node_continuous_dim"]),
        element_continuous_dim=int(b3_arch["element_continuous_dim"]),
        macro_input_dim=24,
        node_dim=int(b3_arch["node_latent_dim"]),
        element_dim=int(b3_arch["element_latent_dim"]),
        macro_dim=int(b3_arch["macro_latent_dim"]),
        blocks=int(b3_arch["alternating_node_element_blocks"]),
        hidden_dim=int(b3_arch["hidden_dim"]),
        use_checkpointing=False,
    )
    b3.load_state_dict(payloads["B3"]["model_state"], strict=True)

    s6_arch = s6_branch["architecture"]
    s6_config = CleanExactS6Config(
        hidden_dim=int(s6_arch["hidden_dim"]),
        processor_blocks=int(s6_arch["physical_edge_blocks"]),
        mat_embedding_dim=int(s6_arch["mat_category_embedding_dim"]),
        node_type_embedding_dim=int(s6_arch["node_type_embedding_dim"]),
    )
    s6 = create_clean_exact_s6(
        seed=int(s6_branch["seed"]),
        s_mean=scalers.s_mean,
        s_scale=scalers.s_scale,
        config=s6_config,
    )
    s6.load_state_dict(payloads["S6"]["model_state"], strict=True)

    c2_arch = c2_branch["architecture"]
    c2 = CleanStageC2SDV(
        b3_node_dim=int(c2_arch["b3_node_latent_dim"]),
        b3_predicted_le_dim=6,
        node_geometry_dim=int(c2_arch["node_geometry_dim"]),
        macro_input_dim=24,
        adapter_dim=int(c2_arch["adapter_dim"]),
        macro_dim=int(c2_arch["macro_latent_dim"]),
        hidden_dim=int(c2_arch["hidden_dim"]),
        physical_edge_blocks=int(c2_arch["physical_edge_blocks"]),
    )
    c2.load_state_dict(payloads["C2"]["model_state"], strict=True)

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    for name, model in (("B3", b3), ("S6", s6), ("C2", c2)):
        count = sum(parameter.numel() for parameter in model.parameters())
        if count != EXPECTED_PARAMETERS[name]:
            raise RuntimeError("{} parameter count mismatch: {}".format(name, count))
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.to(target_device)
    identity = {
        "checkpoint_paths": {name: str(Path(path).resolve()) for name, path in selected.items()},
        "checkpoint_sha256": hashes,
        "plan_path": str(plan_file.resolve()),
        "plan_sha256": sha256_file(plan_file),
        "parameter_counts": dict(EXPECTED_PARAMETERS),
        "device": str(target_device),
        "all_parameters_frozen": True,
        "all_models_eval": True,
        "optimizer_created": False,
        "backward_called": False,
        "amp": False,
    }
    result = FrozenModelSet(b3, s6, c2, scalers, target_device, identity)
    result.assert_frozen()
    return result


__all__ = ["FrozenModelSet", "ScalerArrays", "load_frozen_models"]

