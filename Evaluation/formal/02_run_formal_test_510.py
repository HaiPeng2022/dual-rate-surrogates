from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(r"C:\paper\paperThree\V20\65_dual_model_clean_reevaluation_20260812")
PTEST = Path(r"C:\paper\paperThree\V20\64_v60_final_test_510")
PTEST_CODE = PTEST / "code"
POST_CODE = Path(r"C:\paper\paperThree\V20\63_clean_sharedtrunk_norouting_interleaved_seed20260727\04_post_training_routing_evidence_pipeline\code")
STAGE = ROOT / "05_formal_test_510"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, payload, replace: bool = True) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_csv(path: Path, rows, fields=None, replace: bool = True) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    rows = list(rows)
    fields = list(fields) if fields is not None else (list(rows[0]) if rows else [])
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    os.replace(str(temporary), str(path))


def atomic_text(path: Path, value: str, replace: bool = True) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(str(temporary), str(path))


def atomic_npz(path: Path, arrays) -> str:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.tmp-{}.npz".format(path.stem, os.getpid()))
    np.savez_compressed(str(temporary), **arrays)
    os.replace(str(temporary), str(path))
    return sha256_file(path)


def output_manifest(root: Path, destination: Path | None = None) -> Path:
    root = Path(root)
    destination = Path(destination) if destination else root / "output_sha256_manifest.csv"
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item != destination):
        rows.append({"relative_path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    atomic_csv(destination, rows, ["relative_path", "size_bytes", "sha256"])
    return destination


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_v60() -> None:
    out = STAGE / "v60_runtime"
    gate = out / "PASS_V60_FINAL_TEST_510_COMPLETE.gate"
    if gate.is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    source_gate = PTEST / "PASS_PTEST_00_PROTOCOL_FROZEN.gate"
    if not source_gate.is_file():
        raise FileNotFoundError(source_gate)
    shutil.copy2(str(source_gate), str(out / source_gate.name))
    if str(PTEST_CODE) not in sys.path:
        sys.path.insert(0, str(PTEST_CODE))
    module = load_module(PTEST_CODE / "01_run_v60_final_test.py", "p65_v60_formal_test_parent")
    module.ROOT = out
    module.RESULTS = out / "results"
    module.OUT_DIR = module.RESULTS
    module.ROW_SHARD_DIR = module.RESULTS / "row_shards"
    module.GROUP_SHARD_DIR = module.RESULTS / "group_sufficient_statistics"
    module.SMOKE_DIR = module.RESULTS / "smoke_samples"
    module.METRIC_DIR = module.RESULTS / "integrated_metrics"
    module.atomic_json = atomic_json
    module.atomic_csv = atomic_csv
    module.atomic_text = atomic_text
    module.atomic_npz = atomic_npz
    module.output_manifest = output_manifest
    result = int(module.main())
    if result != 0 or not gate.is_file():
        raise RuntimeError("V60 formal-test runtime failed with exit {}".format(result))


def run_shared() -> None:
    out = STAGE / "shared_runtime"
    gate = out / "PASS_PTEST_01_BASELINE_FINAL_TEST_COMPLETE.gate"
    if gate.is_file():
        return
    if str(POST_CODE) not in sys.path:
        sys.path.insert(0, str(POST_CODE))
    module = load_module(POST_CODE / "02_run_ptest_01_formal_test.py", "p65_shared_formal_test_parent")
    module.VALIDATION_OUT = ROOT / "04_validation_510/shared_runtime"
    module.TEST_OUT = out
    module.GATE = gate
    module.PAIR_GATE = out / "PASS_V60_BASELINE_FINAL_TEST_PAIRED_COMPARISON.gate"
    result = int(module.main())
    if result != 0 or not gate.is_file():
        raise RuntimeError("Shared formal-test runtime failed with exit {}".format(result))


def main() -> int:
    if not (ROOT / "PASS_P65_VALIDATION_510_REEVALUATION.gate").is_file():
        raise RuntimeError("P65 Validation Gate missing")
    STAGE.mkdir(parents=True, exist_ok=True)
    run_v60()
    run_shared()
    v60_report = json.loads((STAGE / "v60_runtime/v60_final_test_report.json").read_text(encoding="utf-8-sig"))
    shared_report = json.loads((STAGE / "shared_runtime/final_test_model_comparison_report.json").read_text(encoding="utf-8-sig"))
    passed = v60_report["status"] == "PASS" and shared_report["status"] == "PASS"
    gate = ROOT / ("PASS_P65_FORMAL_TEST_510_REEVALUATION.gate" if passed else "FAIL_P65_FORMAL_TEST_510_REEVALUATION.gate")
    atomic_json(gate, {
        "gate": gate.stem, "created_at_utc": utc_now(), "status": "PASS" if passed else "FAIL",
        "v60_groups": v60_report["groups"], "shared_groups": shared_report["groups"],
        "v60_frames": v60_report["frames"], "shared_frames": shared_report["frames"],
        "prediction_target_access_count": int(v60_report["prediction_construction_target_leakage_count"]) + int(shared_report["prediction_target_access_count"]),
        "checkpoint_reselection": False,
    })
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
