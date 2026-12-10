from __future__ import annotations

import csv
import hashlib
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def verify_bundle(bundle_root: Path) -> Dict[str, Any]:
    root = Path(bundle_root).resolve()
    manifest_path = root / "manifests" / "bundle_manifest.json"
    sha_path = root / "manifests" / "bundle_sha256.csv"
    if not manifest_path.is_file() or not sha_path.is_file():
        raise FileNotFoundError("bundle manifest is incomplete")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    with sha_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            path = root / row["relative_path"]
            observed = _sha256(path) if path.is_file() else None
            size = path.stat().st_size if path.is_file() else None
            match = observed == row["sha256"].upper() and size == int(row["size_bytes"])
            rows.append({"relative_path": row["relative_path"], "match": match})
    if not rows or not all(row["match"] for row in rows):
        failed = [row["relative_path"] for row in rows if not row["match"]]
        raise RuntimeError("bundle SHA256 verification failed: {}".format(failed[:10]))
    external = []
    for path_text, expected in manifest.get("runtime_external_dependency_sha256", {}).items():
        path = Path(path_text)
        observed = _sha256(path) if path.is_file() else None
        external.append({"path": str(path), "expected_sha256": expected, "observed_sha256": observed, "match": observed == str(expected).upper()})
    if not all(item["match"] for item in external):
        raise RuntimeError("hash-bound runtime dependency drift")
    return {
        "root": str(root), "manifest": manifest, "entry_count": len(rows),
        "all_match": True, "external_runtime_dependencies": external,
        "bundle_sha256_manifest_sha256": _sha256(sha_path),
    }


@dataclass
class LoadedFinal21Bundle:
    root: Path
    verification: Mapping[str, Any]
    adapter: Any
    frozen: Any
    frame_model: Any
    assembler: Any

    def predict_group(self, chronological_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if len(chronological_rows) != 3:
            raise ValueError("predict_group requires exactly three chronological rows")
        ordered = sorted((dict(row) for row in chronological_rows), key=lambda row: int(row["frame_local_idx"]))
        if [int(row["frame_local_idx"]) for row in ordered] != [0, 1, 2]:
            raise ValueError("frame chronology must be 0,1,2")
        groups = {int(row["split_group"]) for row in ordered}
        if len(groups) != 1:
            raise ValueError("rows span multiple source groups")
        prepared = [self.adapter.prepare_legacy_row(row) for row in ordered]
        import torch
        with torch.inference_mode():
            return self.assembler.predict_group(prepared, retain_frame_outputs=True)


def load_final21_bundle(bundle_root: Path, device: str = "cuda:0") -> LoadedFinal21Bundle:
    root = Path(bundle_root).resolve()
    verification = verify_bundle(root)
    manifest = verification["manifest"]
    if device != "cuda:0":
        raise ValueError("formal learned inference scope is cuda:0 FP32 only")

    code = root / "code"
    data_contract = code / "data_contract"
    vendor = code / "vendor"
    for directory in (vendor, data_contract, code):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))

    # Import order is deliberate: it keeps the copied frozen runtime modules in
    # sys.modules even where the unchanged parent sources prepend their original
    # evidence directories to sys.path.
    importlib.import_module("p0_02_common")
    clean_physical_module = importlib.import_module("clean_physical_factory")
    legacy_decode_module = importlib.import_module("legacy_decode")
    config_i4 = importlib.import_module("config_i4")
    config_i4.INCIDENCE_CSV = root / "topology" / "node_element_incidence.csv"
    config_i4.PHYSICAL_EDGES_CSV = root / "topology" / "unique_physical_edges.csv"
    # Preload the copied execution dependency closure before clean_v21_factory
    # prepends its immutable provenance locations.  Only static topology and
    # container utilities are reused; learned/scaler semantics are unchanged.
    importlib.import_module("orientation_utils")
    importlib.import_module("v20_physical_adapter")
    importlib.import_module("graph_static_cache")
    importlib.import_module("c3d8r_kinematics_utils")
    importlib.import_module("v20_c3d8r_kinematics")
    importlib.import_module("v20_graph_data")
    clean_v21_module = importlib.import_module("clean_v21_factory")
    clean_v21_module.PROJECT_ROOT = root
    clean_v21_module.I4_DIR = vendor
    clean_v21_module.V40_DIR = vendor
    clean_v21_module.ORIENTATION_DIR = vendor
    clean_v21_module.GRAPH_SAMPLE_SOURCE = vendor / "v20_graph_data.py"
    clean_v21_module.STATIC_CACHE_SOURCE = vendor / "graph_static_cache.py"
    clean_v21_module.AUTHORITATIVE_INCIDENCE_SOURCE = (
        root / "topology" / "node_element_incidence.csv"
    )
    clean_v21_module.AUTHORITATIVE_PHYSICAL_EDGE_SOURCE = (
        root / "topology" / "unique_physical_edges.csv"
    )
    # Bind decoder and V60 train-only transforms to the copies inside this
    # verified bundle.  The classes and numeric operation order are unchanged;
    # only their default file locations are made bundle-relative.
    legacy_decode_module.LegacyPhysicalDecoder.__init__.__kwdefaults__[
        "adapter_path"
    ] = vendor / "v20_physical_adapter.py"

    def bundled_legacy_scalers(cls):
        return cls(
            macro=root / "scalers" / "legacy" / "macro_scaler.pkl",
            u=root / "scalers" / "legacy" / "micro_u_scaler.pkl",
            s=root / "scalers" / "legacy" / "micro_s_scaler.pkl",
            le=root / "scalers" / "legacy" / "micro_le_scaler.pkl",
        )

    def bundled_clean_scalers(cls):
        return cls(
            macro=root / "scalers" / "clean" / "v60_macro_train_only_scaler.joblib",
            u=root / "scalers" / "clean" / "v60_u_train_only_scaler.joblib",
            s=root / "scalers" / "clean" / "v60_s6_train_only_scaler.joblib",
            le=root / "scalers" / "clean" / "v60_le6_train_only_scaler.joblib",
            source_mode="FORMAL_V60_INDEPENDENT",
        )

    legacy_decode_module.LegacyScalerPaths.project_defaults = classmethod(
        bundled_legacy_scalers
    )
    clean_physical_module.CleanScalerPaths.formal_v60_defaults = classmethod(
        bundled_clean_scalers
    )
    importlib.import_module("final21_adapter")
    importlib.import_module("p0_02r1_common")
    importlib.import_module("sdv1_rule_impl")
    target_module = importlib.import_module("target_free_input_adapter")
    models_module = importlib.import_module("final21_models")
    assembler_module = importlib.import_module("final21_assembler")

    adapter = target_module.TargetFreeFinal21Adapter()
    scalers = models_module.ScalerArrays.from_factory(adapter.factory)
    checkpoint_paths = {
        "B3": root / "checkpoints" / "b3_best_validation.pt",
        "S6": root / "checkpoints" / "s6_best_validation.pt",
        "C2": root / "checkpoints" / "c2_best_formal.pt",
    }
    frozen = models_module.load_frozen_models(
        scalers=scalers,
        device=device,
        checkpoint_paths=checkpoint_paths,
        plan_path=root / "manifests" / "frozen_retraining_plan.json",
        expected_checkpoint_hashes=manifest["checkpoint_sha256"],
    )
    frame_model, assembler = assembler_module.build_final21_model(frozen)
    if not frozen.identity.get("all_parameters_frozen") or not frozen.identity.get("all_models_eval"):
        raise RuntimeError("bundle model freeze contract failed")
    return LoadedFinal21Bundle(root, verification, adapter, frozen, frame_model, assembler)


__all__ = ["LoadedFinal21Bundle", "load_final21_bundle", "verify_bundle"]
