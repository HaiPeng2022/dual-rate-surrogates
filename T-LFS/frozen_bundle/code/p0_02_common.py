from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import socket
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union


PROJECT_ROOT = Path(r"C:\paper\paperThree")
V60_ROOT = PROJECT_ROOT / "V20/60_clean_physics_semantic_rebuild"
P0_ROOT = PROJECT_ROOT / "V20/61_clean_final21_freeze_20260805"
P0_01_ROOT = P0_ROOT / "01_clean_sdv1_rule_validation_audit"
OUT_DIR = Path(__file__).resolve().parent

MANIFEST = V60_ROOT / "00_governance/clean_dev_manifest.csv"
PLAN = V60_ROOT / "00_governance/frozen_retraining_plan.json"
SCALER_MANIFEST = V60_ROOT / "02_scalers/outputs/v60_frozen_scaler_manifest.json"
INTEGRATED_REPORT = (
    V60_ROOT
    / "08_formal_training/integrated_validation/integrated_validation_final_report.json"
)
INTEGRATED_ROOT = INTEGRATED_REPORT.parent
P0_01_REPORT = P0_01_ROOT / "p0_01_clean_sdv1_rule_validation_report.json"
P0_01_GROUP_SHARDS = P0_01_ROOT / "sdv1_group_sufficient_shards"

CHECKPOINTS = {
    "B3": V60_ROOT / "08_formal_training/b3/best_validation.pt",
    "S6": V60_ROOT / "08_formal_training/s6/best_validation.pt",
    "C2": V60_ROOT / "08_formal_training/c2/best_formal.pt",
}

EXPECTED_PARENT_HASHES = {
    str(V60_ROOT / "08_formal_training/formal_sequence_final_report.json"):
        "002629EFE1C6527B44AD636428A87627DB03D9C6944B005CE28FB7DCC8EF6174",
    str(V60_ROOT / "08_formal_training/sequence_identity_manifest.json"):
        "359E0F600B3E4E98553877BFA19C658A9F2A32CC544FAD92AAC31E3B422E0645",
    str(INTEGRATED_REPORT):
        "44FD814C4F1D9E88EC0D1C316C8DA760A837F4432E40831F5FEFE63A6D1D116D",
    str(MANIFEST):
        "478AE377D86988446C72047C4B8E5C4DA905592314AAB32D80D48ED69FE7FE1B",
    str(P0_01_ROOT / "p0_01_clean_sdv1_rule_validation_report.json"):
        "6D44C0351BB0B09F8F7AFBEC97F25411FD7B47DD293065BB36E9A13FDBAEB9A9",
    str(P0_01_ROOT / "p0_01_clean_sdv1_rule_validation_report.md"):
        "C9B0335C5956CD148864093156BDE06C6D287A0E2EAC30883EA6AA9F3947629E",
    str(P0_01_ROOT / "p0_01_run_manifest.json"):
        "CDAE17B5CD8530DDF794D6550D687FF2D9D35C65182924736E72F036ABE294C0",
    str(P0_01_ROOT / "output_sha256_manifest.csv"):
        "60CD8A275CE29BBB6B75C792D66B32B35F3BAB4754442D1983D51285B87584B6",
    str(P0_01_ROOT / "PASS_P0_01_SDV1_RULE_VALIDATION_AUDITED.gate"):
        "E8F8BCB6B1DD2693C0F7DD96C6CFA3898DCF6720F1ED6EF07F5D8170553F465C",
    str(P0_01_ROOT / "author_decision_record.json"):
        "14CDF0A9459D18A8AAACF768CB138F257AA0793BCBD3238CE6654F6E5CE5E8FE",
    str(P0_01_ROOT / "deterministic_compatibility_contract.json"):
        "C8176681CD7E4044E60832FFAD79EC03B8655BE573B3A310F8007D8F0E84D45A",
    str(P0_01_ROOT / "sdv1_frozen_rule_registration.json"):
        "13C7B7CA38B503814AACDCBAA3A05C4A70382D11309A72BAB36A9394FE56D58E",
    str(CHECKPOINTS["B3"]):
        "30FA466B898443E2725C3183C76E7C93396ABAC197CBB54A4967FAEC287EDC1A",
    str(CHECKPOINTS["S6"]):
        "D99ADC044173731C315181204E7AC960775C17CBC1412C60965F059C05B9B3CA",
    str(CHECKPOINTS["C2"]):
        "3C8B48EC81458EF5E4156D78965D2379F21307F035A51FD896FC52EB7A29B126",
}

EXPECTED_SCALER_HASHES = {
    "MACRO": "1B57EF0647438C4B92B4A735E348139827D4E5CEB92895836403E27102C57F98",
    "U": "D90C1A03DE997D8E94B56E046838532F1312041584F94C9D3E3776FFA5F4989E",
    "S6": "2AEC96111265C371B1BA7A96851D59CAFF45A641A09B89995EAD5FC07A059A90",
    "LE6": "59B164842A74FE441DA3D1F1A50410DAC9FCC822BAA5FFF8D724FD6D7A66B6ED",
}
EXPECTED_SCALER_MANIFEST_SHA256 = (
    "B26E9AB739197CF824E142106218968E04C4082E0EAC346F01073468F9F39E7B"
)

EXPECTED_GROUPS = 510
EXPECTED_ROWS = 1530
MAX_OUTPUT_BYTES = 3 * 1024 ** 3
RUN_MANIFEST = OUT_DIR / "p0_02_run_manifest.json"
ACCESS_LEDGER = OUT_DIR / "source_access_ledger.csv"

FORBIDDEN_PATH_MARKERS = (
    "processed_generalization_360",
    "10_csv_transfer_bundle",
    "final_locked",
    "final_locked_audit",
    "v20\\54_staged_final_all_sdv_locked_test",
    "v20/54_staged_final_all_sdv_locked_test",
    "v20\\54_staged_final_all_sdv_locked",
    "v20/54_staged_final_all_sdv_locked",
)


class P002Error(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Union[str, Path], chunk_size: int = 8 * 1024 * 1024) -> str:
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest().upper()


def _atomic_write(path: Path, payload: bytes, replace: bool) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError("refusing to overwrite existing output: {}".format(path))
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists() and not replace:
            raise FileExistsError("refusing to overwrite existing output: {}".format(path))
        os.replace(tmp_name, str(path))
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_json(path: Path, value: Any, replace: bool = False) -> None:
    _atomic_write(path, json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8") + b"\n", replace)


def atomic_text(path: Path, value: str, replace: bool = False) -> None:
    _atomic_write(path, value.encode("utf-8"), replace)


def atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str], replace: bool = False) -> None:
    import io
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({name: row.get(name, "") for name in fieldnames})
    _atomic_write(path, buffer.getvalue().encode("utf-8-sig"), replace)


def read_json(path: Union[str, Path]) -> Dict[str, Any]:
    source = Path(path)
    assert_path_allowed(source)
    with source.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError("expected JSON object: {}".format(source))
    return value


def assert_path_allowed(path: Union[str, Path]) -> None:
    text = str(Path(path).resolve()).lower().replace("/", "\\")
    for marker in FORBIDDEN_PATH_MARKERS:
        if marker.replace("/", "\\") in text:
            raise PermissionError("forbidden P0-02 path: {}".format(path))


def access_record(path: Union[str, Path], stage: str, reason: str, decision: str = "OPENED_READ_ONLY") -> Dict[str, Any]:
    source = Path(path)
    assert_path_allowed(source)
    exists = source.exists()
    return {
        "timestamp_utc": now_iso(),
        "stage": stage,
        "path": str(source.resolve()) if exists else str(source),
        "decision": decision if exists else "MISSING",
        "reason": reason,
        "file_type": source.suffix.lower(),
        "size_bytes": source.stat().st_size if source.is_file() else None,
        "sha256": sha256_file(source) if source.is_file() and source.suffix.lower() not in (".pt", ".pth") else None,
    }


def append_access_records(records: Iterable[Mapping[str, Any]]) -> None:
    fields = ["timestamp_utc", "stage", "path", "decision", "reason", "file_type", "size_bytes", "sha256"]
    existing: List[Dict[str, Any]] = []
    if ACCESS_LEDGER.is_file():
        with ACCESS_LEDGER.open("r", encoding="utf-8-sig", newline="") as handle:
            existing = list(csv.DictReader(handle))
    existing.extend(dict(record) for record in records)
    atomic_csv(ACCESS_LEDGER, existing, fields, replace=ACCESS_LEDGER.exists())


def verify_parent_identity() -> Dict[str, Any]:
    rows = []
    all_match = True
    for raw_path, expected in EXPECTED_PARENT_HASHES.items():
        path = Path(raw_path)
        observed = sha256_file(path) if path.is_file() else None
        match = observed == expected
        all_match = all_match and match
        rows.append({
            "path": str(path.resolve()) if path.exists() else str(path),
            "expected_sha256": expected,
            "observed_sha256": observed,
            "status": "MATCH" if match else "DRIFT",
            "size_bytes": path.stat().st_size if path.is_file() else None,
        })
    scaler_manifest_hash = sha256_file(SCALER_MANIFEST) if SCALER_MANIFEST.is_file() else None
    scaler_manifest = read_json(SCALER_MANIFEST) if scaler_manifest_hash else {}
    scaler_rows = []
    scaler_match = scaler_manifest_hash == EXPECTED_SCALER_MANIFEST_SHA256
    for name, expected in EXPECTED_SCALER_HASHES.items():
        record = (scaler_manifest.get("artifacts") or {}).get(name) or {}
        path = Path(str(record.get("path", "")))
        observed = sha256_file(path) if path.is_file() else None
        match = observed == expected and str(record.get("sha256", "")).upper() == expected
        scaler_match = scaler_match and match
        scaler_rows.append({"name": name, "path": str(path), "expected_sha256": expected, "observed_sha256": observed, "status": "MATCH" if match else "DRIFT"})
    all_match = all_match and scaler_match
    return {
        "format": "P0_02_PARENT_IDENTITY_VERIFICATION_V1",
        "verified_at_utc": now_iso(),
        "all_match": all_match,
        "parent_files": rows,
        "scaler_manifest": {
            "path": str(SCALER_MANIFEST),
            "expected_sha256": EXPECTED_SCALER_MANIFEST_SHA256,
            "observed_sha256": scaler_manifest_hash,
            "normalization_depth": scaler_manifest.get("normalization_depth"),
            "status": "MATCH" if scaler_match else "DRIFT",
        },
        "scalers": scaler_rows,
    }


def environment_capture() -> Dict[str, Any]:
    value: Dict[str, Any] = {
        "captured_at_utc": now_iso(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "command": list(sys.argv),
        "pid": os.getpid(),
        "pythondontwritebytecode": bool(sys.dont_write_bytecode),
    }
    try:
        import torch
        value.update({
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cudnn": torch.backends.cudnn.version(),
        })
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            value["gpu"] = {
                "name": props.name,
                "total_memory_bytes": props.total_memory,
                "device_count": torch.cuda.device_count(),
            }
    except Exception as exc:
        value["torch_capture_error"] = repr(exc)
    return value


def load_run_manifest() -> Dict[str, Any]:
    return read_json(RUN_MANIFEST)


def output_tree_size(path: Optional[Path] = None) -> int:
    root = OUT_DIR if path is None else Path(path)
    total = 0
    for item in root.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def require_gate(name: str) -> Dict[str, Any]:
    path = OUT_DIR / name
    if not path.is_file():
        raise P002Error("required gate missing: {}".format(name))
    return read_json(path)


def new_run_uuid() -> str:
    return str(uuid.uuid4())
