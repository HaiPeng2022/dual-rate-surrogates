from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List


ROOT = Path(r"C:\paper\paperThree\V20\63_clean_sharedtrunk_norouting_interleaved_seed20260727")
CONTRACT = ROOT / "00_contract"
PREFLIGHT = ROOT / "01_preflight"
PILOT = Path(r"C:\paper\paperThree\V20\62_clean_sharedtrunk_norouting_seed20260727")
P0 = Path(r"C:\paper\paperThree\V20\61_clean_final21_freeze_20260805\02b_final21_full_validation_and_bundle")
V60 = Path(r"C:\paper\paperThree\V20\60_clean_physics_semantic_rebuild")
SEED = 20260727
PATTERN = [
    "ULE", "S6", "ULE", "S6", "C2",
    "ULE", "S6", "ULE", "S6", "ULE", "S6", "C2",
    "ULE", "S6", "ULE", "S6", "ULE", "S6", "C2",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def atomic_json(path: Path, payload: Any, *, overwrite: bool = False) -> None:
    path = Path(path)
    if path.exists() and not overwrite:
        raise RuntimeError("refusing to overwrite %s" % path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(str(temporary), str(path))


def atomic_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, Any]], *, overwrite: bool = False) -> None:
    path = Path(path)
    if path.exists() and not overwrite:
        raise RuntimeError("refusing to overwrite %s" % path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def identity(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def output_manifest(root: Path, destination: Path) -> None:
    rows = []
    destination = Path(destination)
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.resolve() != destination.resolve() and not path.name.endswith(".tmp"):
            rows.append({
                "relative_path": str(path.relative_to(root)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    atomic_csv(destination, ["relative_path", "size_bytes", "sha256"], rows)

