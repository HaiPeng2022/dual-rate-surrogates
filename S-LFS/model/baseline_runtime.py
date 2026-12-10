"""Frozen runtime helpers shared by P1 preflight and formal training."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
V60 = Path(r"C:\paper\paperThree\V20\60_clean_physics_semantic_rebuild")
for directory in (
    V60 / "01_data_contract", V60 / "04_b3", V60 / "05_v8",
    V60 / "06_stage_c2", V60 / "06_stage_c2" / "targets",
    V60 / "06_stage_c2" / "loss", ROOT / "code",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from clean_physical_factory import CleanPhysicalGraphFactory, CleanScalerPaths  # noqa: E402
from clean_v21_factory import CleanV21Factory  # noqa: E402
from clean_b3_loss import AffineInverseSpec, clean_b3_physical_loss  # noqa: E402
from clean_s6_loss import CleanS6GraphLoss  # noqa: E402
from clean_stagec2_data import FormalTrainTargetCache  # noqa: E402
from clean_stagec2_loss import CleanStageC2Loss  # noqa: E402
from clean_sharedtrunk_norouting_model import CleanSharedTrunkNoRouting  # noqa: E402

SEED = 20260727
MANIFEST = V60 / "00_governance" / "clean_dev_manifest.csv"
TARGET_CACHE_REPORT = (
    V60 / "06_stage_c2" / "targets" / "formal_clean_sdv_target_cache_v2"
    / "formal_clean_sdv_target_cache_report.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def load_rows():
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    return train, val


def build_data_runtime():
    scaler_paths = CleanScalerPaths.formal_v60_defaults()
    physical = CleanPhysicalGraphFactory.from_paths(
        clean_scalers=scaler_paths,
        require_pt_metadata=True,
        allow_audited_v20_test_scalers=False,
    )
    bridge = CleanV21Factory(physical)
    target_cache = FormalTrainTargetCache(TARGET_CACHE_REPORT)
    return physical, bridge, target_cache


def build_model(device: torch.device, *, checkpointing: bool = True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = CleanSharedTrunkNoRouting(
            latent_dim=143, hidden_dim=171, c2_adapter_dim=80,
            c2_hidden_dim=112, blocks=3, use_checkpointing=checkpointing,
        )
    return model.to(device)


def build_optimizer(model: torch.nn.Module):
    c2_prefixes = (
        "c2_adapter.", "sdv14_graph_onset_head.", "sdv14_node_active_head.",
        "sdv14_positive_magnitude_head.", "sdv15_graph_onset_head.",
        "sdv15_node_active_head.", "sdv15_severity_hotspot_head.",
    )
    c2, base = [], []
    for name, parameter in model.named_parameters():
        (c2 if name.startswith(c2_prefixes) else base).append(parameter)
    if not c2 or not base or len({id(p) for p in c2 + base}) != len(list(model.parameters())):
        raise RuntimeError("FAIL_P1_OPTIMIZER_PARAMETER_PARTITION")
    optimizer = torch.optim.AdamW(
        [
            {"params": base, "lr": 1.0e-4, "weight_decay": 1.0e-6, "name": "shared_ULE_S6"},
            {"params": c2, "lr": 2.0e-4, "weight_decay": 1.0e-6, "name": "C2_semantic_heads"},
        ]
    )
    return optimizer


def _cosine(epoch: int, maximum: int) -> float:
    if epoch >= maximum:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * float(epoch) / float(maximum)))


def build_scheduler(optimizer):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=[lambda epoch: _cosine(epoch, 80), lambda epoch: _cosine(epoch, 30)],
    )


def build_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler(
            "cuda", enabled=enabled, init_scale=8192.0, growth_interval=2000
        )
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(
            enabled=enabled, init_scale=8192.0, growth_interval=2000
        )


def build_losses(physical, target_cache, device):
    u_inverse = AffineInverseSpec.from_scaler(
        physical.clean.u, source="formal_v60_train_only_U"
    )
    le_inverse = AffineInverseSpec.from_scaler(
        physical.clean.le, source="formal_v60_train_only_LE6"
    )
    s6 = CleanS6GraphLoss(physical.clean.s.scale_).to(device)
    c2 = CleanStageC2Loss(
        pos_weights=target_cache.pos_weights,
        pos_weight_cap=20.0,
        sdv14_log1p_mean=target_cache.sdv14_log1p_mean,
        sdv14_log1p_scale=target_cache.sdv14_log1p_scale,
        eps14=1.0e-8,
        eps15=1.0e-2,
        maximum_ranking_nodes=128,
    ).to(device)
    return u_inverse, le_inverse, s6, c2


def autocast_context(device: torch.device, enabled: bool = True):
    if device.type == "cuda":
        return torch.autocast("cuda", enabled=enabled, dtype=torch.float16)
    return contextlib.nullcontext()


def compute_family_losses(output, sample, c2_target, losses):
    u_inverse, le_inverse, s6_loss_fn, c2_loss_fn = losses
    graph_index = torch.zeros(
        output["U_norm"].shape[0], dtype=torch.long, device=output["U_norm"].device
    )
    ule = clean_b3_physical_loss(
        {"U": output["U_norm"], "LE": output["LE_node_norm"]},
        {"U": sample.target["U"], "LE": sample.target["LE"]},
        u_inverse=u_inverse, le_inverse=le_inverse, graph_index=graph_index,
    )
    # The target's normalized S is already based on the same frozen scaler.
    # The loss helper proves the exact single-transform equivalence.
    s6 = s6_loss_fn.from_normalized(
        output["S6_norm"], sample.target["S"], graph_index,
        s_mean=sample.target["S"].new_tensor(
            sample.meta.get("_unused_s_mean", [0.0] * 6)
        ),
    )
    # ``s_mean`` cancels from prediction-target residual; the explicit zero
    # vector avoids any second transform and is mathematically exact here.
    c2 = c2_loss_fn(output, c2_target)
    return {"ULE": ule["loss"], "S6": s6.loss, "C2": c2["loss_total"]}, {
        "ULE": ule, "S6": s6.report, "C2": c2,
    }


def atomic_torch_save(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(str(temporary), str(path))


def module_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest().upper()
