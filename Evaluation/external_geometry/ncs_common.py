from __future__ import annotations

import csv
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


PROJECT_ROOT = Path(r"C:\paper\paperThree")
NCS_ROOT = Path(r"H:\processed_generalization_360_pt")
TRANSFER_ROOT = Path(r"H:\10_csv_transfer_bundle")
EXECUTION_ROOT = PROJECT_ROOT / "NCS_Extension/04_generalization_benchmark_360_execution_package"
GEOMETRY_ROOT = EXECUTION_ROOT / "03_geometry_assets"
P0_ROOT = PROJECT_ROOT / "V20/61_clean_final21_freeze_20260805/02b_final21_full_validation_and_bundle"
BUNDLE_ROOT = P0_ROOT / "frozen_final21_bundle"
OUT_ROOT = PROJECT_ROOT / "NCS_Extension/06_v60_ncs360_calibration_freeze"
INDEX_PATH = NCS_ROOT / "conversion_index.csv"
MASTER_MANIFEST = EXECUTION_ROOT / "00_governance/ncs_generalization_360_master_execution_manifest.json"
GEOMETRY_MANIFEST = GEOMETRY_ROOT / "geometry_asset_manifest.json"

CALIBRATION_SPLITS = frozenset(("DEVELOPMENT_QC", "CALIBRATION"))
LOCKED_SPLITS = frozenset(("FINAL_LOCKED", "FINAL_LOCKED_AUDIT"))
ALL_SPLITS = CALIBRATION_SPLITS | LOCKED_SPLITS
FRAME_ORDER = {"early": 0, "intermediate": 1, "late": 2}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def array_sha256(value: Any) -> str:
    import numpy as np

    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest().upper()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def atomic_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.tmp-{}-{}".format(path.name, os.getpid(), uuid.uuid4().hex))
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def atomic_json(path: Path, payload: Any) -> None:
    atomic_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] = ()) -> None:
    path = Path(path)
    if not fieldnames:
        keys: List[str] = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        fieldnames = keys
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.tmp-{}-{}".format(path.name, os.getpid(), uuid.uuid4().hex))
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(str(temporary), str(path))


def read_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_conversion_index() -> List[Dict[str, str]]:
    with INDEX_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    if len(rows) != 1080:
        raise RuntimeError("NCS conversion index must contain 1080 rows")
    if any(row.get("calibration_or_final") not in ALL_SPLITS for row in rows):
        raise RuntimeError("unknown NCS governance split")
    return rows


def split_rows(rows: Iterable[Mapping[str, str]], allowed: Sequence[str]) -> List[Dict[str, str]]:
    allowed_set = frozenset(str(value) for value in allowed)
    if not allowed_set or not allowed_set.issubset(ALL_SPLITS):
        raise ValueError("invalid governance split guard")
    selected = [dict(row) for row in rows if row["calibration_or_final"] in allowed_set]
    for row in selected:
        row["absolute_path"] = str((NCS_ROOT / row["pt_file"]).resolve())
        row["frame_local_idx"] = str(FRAME_ORDER[row["stage"]])
    selected.sort(key=lambda row: (int(row["group_index"]), int(row["frame_local_idx"])))
    return selected


def group_rows(rows: Iterable[Mapping[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    result: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        result.setdefault(str(row["group_id"]), []).append(dict(row))
    for group_id, values in result.items():
        values.sort(key=lambda row: int(row["frame_local_idx"]))
        if len(values) != 3 or [int(row["frame_local_idx"]) for row in values] != [0, 1, 2]:
            raise RuntimeError("NCS group {} does not contain chronological 0/1/2".format(group_id))
        if len({row["graph_cache_key"] for row in values}) != 1:
            raise RuntimeError("NCS group topology changes across frames")
    return result


def master_records() -> Dict[str, Dict[str, Any]]:
    payload = read_json(MASTER_MANIFEST)
    records = {str(row["PlannedGroupID"]): dict(row) for row in payload["records"]}
    if len(records) != 360:
        raise RuntimeError("master execution manifest must bind 360 groups")
    return records


def geometry_records() -> Dict[str, Dict[str, Any]]:
    payload = read_json(GEOMETRY_MANIFEST)
    return {str(row["AssetID"]): dict(row) for row in payload["records"]}


def resolve_orientation(master: Mapping[str, Any], geometries: Mapping[str, Mapping[str, Any]]) -> Path:
    asset = str(master["GeometryAsset"])
    if asset == "FIXED_BASE":
        path = PROJECT_ROOT / "ori/1.ori"
    else:
        if asset not in geometries:
            raise KeyError("geometry asset missing: {}".format(asset))
        path = Path(str(geometries[asset]["OriPath"]))
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != str(master["OriSHA256"]).upper():
        raise RuntimeError("orientation SHA256 mismatch for {}".format(master["PlannedGroupID"]))
    return path.resolve()


def source_geometry_paths(group_id: str) -> Dict[str, Path]:
    base = TRANSFER_ROOT / "04_jobs" / str(group_id) / "extracted_three_frames"
    result = {
        "nodes": base / "node_coordinates.csv",
        "connectivity": base / "element_connectivity.csv",
    }
    for path in result.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return result


def load_complete_gate(path: Path, expected_gate: str = "") -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = read_json(path)
    if expected_gate and payload.get("gate") != expected_gate and payload.get("verdict") != expected_gate:
        text = path.read_text(encoding="utf-8", errors="replace")
        if expected_gate not in text:
            raise RuntimeError("gate identity mismatch: {}".format(path))
    return payload if isinstance(payload, dict) else {"raw": payload}


def output_manifest(root: Path, destination: Path) -> None:
    rows = []
    for path in sorted(Path(root).rglob("*"), key=lambda item: str(item).lower()):
        if not path.is_file() or path.resolve() == destination.resolve():
            continue
        rows.append({
            "relative_path": str(path.relative_to(root)).replace("\\", "/"),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    atomic_csv(destination, rows, ("relative_path", "size_bytes", "sha256"))


def load_stratum(ratio: float) -> str:
    value = float(ratio)
    if not (value > 0.0 and value <= 1.0):
        raise ValueError("LoadCompletionRatio outside (0,1]")
    if value < 0.25:
        return "L0"
    if value < 0.50:
        return "L1"
    if value < 0.75:
        return "L2"
    if value < 1.00:
        return "L3"
    return "L4"

