from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


PROJECT_ROOT = Path(r"C:\paper\paperThree")
V60_ROOT = PROJECT_ROOT / "V20/60_clean_physics_semantic_rebuild"
P0_ROOT = PROJECT_ROOT / "V20/61_clean_final21_freeze_20260805"
P0_01_ROOT = P0_ROOT / "01_clean_sdv1_rule_validation_audit"
P0_02_ROOT = P0_ROOT / "02_final21_assembler_freeze"
P0_02A_ROOT = P0_ROOT / "02a_le23_cpu_cuda_parity_execution_repair"
P0_02R_ROOT = P0_ROOT / "02r_single_cuda_numerical_contract_freeze"
OUT_DIR = Path(__file__).resolve().parent

MANIFEST = V60_ROOT / "00_governance/clean_dev_manifest.csv"
SCALER_MANIFEST = V60_ROOT / "02_scalers/outputs/v60_frozen_scaler_manifest.json"
PYTHON_EXE = Path(r"C:\ProgramData\anaconda3\envs\fiber\python.exe")
PARENT_P0_02_MANIFEST = P0_02_ROOT / "output_sha256_manifest.csv"
PARENT_P0_02A_MANIFEST = P0_02A_ROOT / "output_sha256_manifest.csv"
PARENT_P0_02R_MANIFEST = P0_02R_ROOT / "output_sha256_manifest.csv"
EXPECTED_SCALER_MANIFEST_SHA256 = "B26E9AB739197CF824E142106218968E04C4082E0EAC346F01073468F9F39E7B"
CHECKPOINTS = {
    "B3": V60_ROOT / "08_formal_training/b3/best_validation.pt",
    "S6": V60_ROOT / "08_formal_training/s6/best_validation.pt",
    "C2": V60_ROOT / "08_formal_training/c2/best_formal.pt",
}

PARENT_RUN_UUIDS = {
    "P0_02": "45b66af6-df77-478e-a85a-2572ca2d7f50",
    "P0_02A": "3747599d-1f29-4a34-905d-65bec6af23e4",
    "P0_02R": "86658715-6cb9-4070-9ef7-079e0f0be03a",
}

PARENT_MANIFEST_HASHES = {
    "P0_02": "50B6C22870A9E4F99ACB77CFB56E83ACF78B37C06FCEDD3B44A0941A4FDCBB77",
    "P0_02A": "146F6947C55D3C6E576BE3783257C325F506EEE88EAA8C1F14D2888912C9B7D5",
    "P0_02R": "2EC6D89CD62D44191B098B98714653A72683FB80C124E0B7995CCA557459F7BD",
}

FAIL_GATES = {
    "P0_02": (
        P0_02_ROOT / "FAIL_P0_02_FINAL21_FREEZE.gate",
        "637C53063241650F1DA0DF4B56BCA7953E9D3E46F97FF4267085EACF1411452D",
    ),
    "P0_02A": (
        P0_02A_ROOT / "FAIL_P0_02A_LE23_CPU_CUDA_PARITY_EXECUTION_REPAIR.gate",
        "26CDC1E1DE6A88AE0C66AB0C918BB8A8F7D26DC8054AFBA74556C31D76682FE3",
    ),
    "P0_02R": (
        P0_02R_ROOT / "FAIL_P0_02R_SINGLE_CUDA_NUMERICAL_CONTRACT.gate",
        "F4F0B44291D79A674963CCC6AD613F78B7083508BD9A93DF34032203B1776C7A",
    ),
}

EXPECTED_DIRECT_HASHES = {
    str(V60_ROOT / "08_formal_training/formal_sequence_final_report.json"):
        "002629EFE1C6527B44AD636428A87627DB03D9C6944B005CE28FB7DCC8EF6174",
    str(V60_ROOT / "08_formal_training/sequence_identity_manifest.json"):
        "359E0F600B3E4E98553877BFA19C658A9F2A32CC544FAD92AAC31E3B422E0645",
    str(V60_ROOT / "08_formal_training/integrated_validation/integrated_validation_final_report.json"):
        "44FD814C4F1D9E88EC0D1C316C8DA760A837F4432E40831F5FEFE63A6D1D116D",
    str(MANIFEST):
        "478AE377D86988446C72047C4B8E5C4DA905592314AAB32D80D48ED69FE7FE1B",
    str(P0_01_ROOT / "p0_01_clean_sdv1_rule_validation_report.json"):
        "6D44C0351BB0B09F8F7AFBEC97F25411FD7B47DD293065BB36E9A13FDBAEB9A9",
    str(P0_01_ROOT / "PASS_P0_01_SDV1_RULE_VALIDATION_AUDITED.gate"):
        "E8F8BCB6B1DD2693C0F7DD96C6CFA3898DCF6720F1ED6EF07F5D8170553F465C",
    str(V60_ROOT / "08_formal_training/b3/best_validation.pt"):
        "30FA466B898443E2725C3183C76E7C93396ABAC197CBB54A4967FAEC287EDC1A",
    str(V60_ROOT / "08_formal_training/s6/best_validation.pt"):
        "D99ADC044173731C315181204E7AC960775C17CBC1412C60965F059C05B9B3CA",
    str(V60_ROOT / "08_formal_training/c2/best_formal.pt"):
        "3C8B48EC81458EF5E4156D78965D2379F21307F035A51FD896FC52EB7A29B126",
    str(SCALER_MANIFEST):
        "B26E9AB739197CF824E142106218968E04C4082E0EAC346F01073468F9F39E7B",
}

EXPECTED_SCALER_HASHES = {
    "MACRO": "1B57EF0647438C4B92B4A735E348139827D4E5CEB92895836403E27102C57F98",
    "U": "D90C1A03DE997D8E94B56E046838532F1312041584F94C9D3E3776FFA5F4989E",
    "S6": "2AEC96111265C371B1BA7A96851D59CAFF45A641A09B89995EAD5FC07A059A90",
    "LE6": "59B164842A74FE441DA3D1F1A50410DAC9FCC822BAA5FFF8D724FD6D7A66B6ED",
}

SOURCE_GROUPS = (16, 19, 22)
FRAMES_PER_GROUP = 3
FRESH_PROCESS_COUNT = 10
MAX_OUTPUT_BYTES = 1024 ** 3


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_run_uuid() -> str:
    return str(uuid.uuid4())


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_array(value: Any) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest().upper()


def sha256_array_bytes(value: Any) -> str:
    return sha256_array(value)


def read_json(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError("expected JSON object: {}".format(path))
    return value


def _atomic_write(path: Path, payload: bytes, replace: bool = False) -> None:
    path = Path(path)
    resolved_out = OUT_DIR.resolve()
    resolved_parent = path.parent.resolve()
    if resolved_parent != resolved_out and resolved_out not in resolved_parent.parents:
        raise PermissionError("writes restricted to P0-02R1 output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, str(path))
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def atomic_json(path: Path, value: Any, replace: bool = False) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write(path, payload, replace=replace)


def atomic_text(path: Path, value: str, replace: bool = False) -> None:
    _atomic_write(path, value.encode("utf-8"), replace=replace)


def atomic_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
    replace: bool = False,
) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({name: row.get(name) for name in fieldnames})
    _atomic_write(path, stream.getvalue().encode("utf-8-sig"), replace=replace)


def verify_manifest_tree(root: Path, manifest: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            relative = str(record["relative_path"])
            path = root / Path(relative)
            exists = path.is_file()
            size = path.stat().st_size if exists else None
            observed = sha256_file(path) if exists else None
            expected_size = int(record["size_bytes"])
            expected_hash = str(record["sha256"]).upper()
            match = exists and size == expected_size and observed == expected_hash
            rows.append({
                "relative_path": relative,
                "path": str(path),
                "expected_size": expected_size,
                "observed_size": size,
                "expected_sha256": expected_hash,
                "observed_sha256": observed,
                "status": "MATCH" if match else "DRIFT",
            })
    return {
        "root": str(root),
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "entry_count": len(rows),
        "all_match": bool(rows) and all(row["status"] == "MATCH" for row in rows),
        "entries": rows,
    }


def output_manifest_rows(exclude: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    excluded = set(exclude or ())
    rows: List[Dict[str, Any]] = []
    for path in sorted(OUT_DIR.rglob("*"), key=lambda p: str(p.relative_to(OUT_DIR)).lower()):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        relative = str(path.relative_to(OUT_DIR)).replace("\\", "/")
        if relative in excluded:
            continue
        rows.append({"relative_path": relative, "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return rows


def output_tree_size() -> int:
    return sum(path.stat().st_size for path in OUT_DIR.rglob("*") if path.is_file())


def load_run_manifest() -> Dict[str, Any]:
    return read_json(OUT_DIR / "p0_02r1_run_manifest.json")
