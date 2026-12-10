"""Crash-safe epoch checkpoint transaction helpers.

The authoritative epoch commit is ``last.pt``.  A best checkpoint is never
serialized independently from uncommitted in-memory state.  Instead, an
improved, already committed ``last.pt`` is atomically promoted byte-for-byte
to the best path.  On resume, a promotion interrupted after the last commit
can therefore be recovered without replaying the committed optimizer epoch.

This module deliberately has no torch dependency.  It can be imported before
CUDA/model initialization and is shared by the B3, S6 and Stage C2 trainers.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping


class InjectedCheckpointTransactionCrash(RuntimeError):
    """Fault used only by CPU transaction tests."""


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def checkpoint_sha256_path(path: str | Path) -> Path:
    return Path(f"{Path(path)}.sha256")


def checkpoint_commit_path(path: str | Path) -> Path:
    return Path(f"{Path(path)}.commit.json")


def _read_sidecar(path: Path) -> str | None:
    sidecar = checkpoint_sha256_path(path)
    if not sidecar.is_file():
        return None
    fields = sidecar.read_text(encoding="ascii").strip().split()
    return fields[0].upper() if fields else None


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temporary.open("w", encoding="ascii", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    import json

    _atomic_text(
        path,
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
    )


def _generation_directory(path: Path) -> Path:
    return path.parent / ".checkpoint_generations" / path.name


def _valid_generation_id(value: str) -> bool:
    return bool(value) and all(
        character.isascii()
        and (character.isalnum() or character == "-")
        for character in value
    )


def _load_commit_manifest(logical: Path) -> dict[str, Any] | None:
    import json

    manifest_path = checkpoint_commit_path(logical)
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="ascii"))
    if manifest.get("format") != "V60_CHECKPOINT_GENERATION_COMMIT_V1":
        raise RuntimeError("FAIL_CHECKPOINT_TRANSACTION_COMMIT_MANIFEST_FORMAT")
    expected_logical = logical.resolve()
    recorded_logical = Path(str(manifest.get("logical_path", ""))).resolve()
    if recorded_logical != expected_logical:
        raise RuntimeError(
            "FAIL_CHECKPOINT_TRANSACTION_COMMIT_LOGICAL_PATH"
        )
    generation_id = str(manifest.get("generation_id", "")).strip()
    if not _valid_generation_id(generation_id):
        raise RuntimeError(
            "FAIL_CHECKPOINT_TRANSACTION_COMMIT_GENERATION_ID"
        )
    expected_generation = (
        _generation_directory(logical) / f"{generation_id}.pt"
    ).resolve()
    recorded_generation = _manifest_generation_path(
        logical, manifest, "generation_path"
    )
    if recorded_generation != expected_generation:
        raise RuntimeError(
            "FAIL_CHECKPOINT_TRANSACTION_COMMIT_GENERATION_PATH"
        )
    generation_sha256 = str(
        manifest.get("generation_sha256", "")
    ).upper()
    if len(generation_sha256) != 64 or any(
        character not in "0123456789ABCDEF"
        for character in generation_sha256
    ):
        raise RuntimeError(
            "FAIL_CHECKPOINT_TRANSACTION_COMMIT_GENERATION_SHA256"
        )
    previous_id = str(
        manifest.get("previous_generation_id", "") or ""
    ).strip()
    previous_path = _manifest_generation_path(
        logical, manifest, "previous_generation_path"
    )
    previous_sha256 = str(
        manifest.get("previous_generation_sha256", "") or ""
    ).upper()
    if previous_id:
        if not _valid_generation_id(previous_id):
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_COMMIT_PREVIOUS_ID"
            )
        expected_previous = (
            _generation_directory(logical) / f"{previous_id}.pt"
        ).resolve()
        if previous_path != expected_previous:
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_COMMIT_PREVIOUS_PATH"
            )
        if len(previous_sha256) != 64 or any(
            character not in "0123456789ABCDEF"
            for character in previous_sha256
        ):
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_COMMIT_PREVIOUS_SHA256"
            )
    elif previous_path is not None or previous_sha256:
        raise RuntimeError(
            "FAIL_CHECKPOINT_TRANSACTION_COMMIT_PREVIOUS_FIELDS"
        )
    return dict(manifest)


def _manifest_generation_path(
    logical: Path,
    manifest: Mapping[str, Any],
    key: str,
) -> Path | None:
    value = manifest.get(key)
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    generation = Path(raw)
    if not generation.is_absolute():
        generation = (logical.parent / generation).resolve()
    return generation.resolve()


def gc_checkpoint_generations(path: str | Path) -> dict[str, Any]:
    """Prune checkpoint generations without ever deleting the pointer target.

    The atomic commit manifest explicitly records the current generation and,
    for commits made by this implementation, the immediately previous
    committed generation.  Only those two payloads are retained.  Any other
    complete or incomplete generation is an unreferenced orphan and can be
    removed safely.  This bounds periodic-recovery storage while preserving a
    one-generation rollback buffer.
    """

    logical = Path(path)
    directory = _generation_directory(logical)
    manifest = _load_commit_manifest(logical)
    if manifest is None:
        # Without the atomic pointer there is no authority from which to
        # distinguish a committed generation from an orphan.  In particular,
        # the logical ``*.pt`` mirror is explicitly non-authoritative.  Keep
        # every byte for diagnosis/recovery; a later valid commit can collect
        # the orphan only after it has installed a new, verified pointer.
        return {
            "logical_path": str(logical.resolve()),
            "current_generation": None,
            "previous_generation": None,
            "retained_generation_count": (
                len(list(directory.glob("*.pt")))
                if directory.is_dir()
                else 0
            ),
            "removed_payloads": [],
            "removed_sidecars": [],
            "removed_temporaries": [],
            "gc_performed": False,
            "gc_skipped_reason": "NO_COMMIT_MANIFEST",
        }
    protected: set[Path] = set()
    current: Path | None = None
    previous: Path | None = None
    if manifest is not None:
        current = _manifest_generation_path(
            logical, manifest, "generation_path"
        )
        previous = _manifest_generation_path(
            logical, manifest, "previous_generation_path"
        )
        if current is None or not current.is_file():
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_GENERATION_MISSING"
            )
        observed = sha256_file(current)
        expected = str(manifest.get("generation_sha256", "")).upper()
        if observed != expected or _read_sidecar(current) != observed:
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_GENERATION_SHA256"
            )
        protected.add(current)
        if previous is not None:
            if not previous.is_file():
                raise RuntimeError(
                    "FAIL_CHECKPOINT_TRANSACTION_PREVIOUS_GENERATION_MISSING"
                )
            previous_expected = str(
                manifest.get("previous_generation_sha256", "")
            ).upper()
            previous_observed = sha256_file(previous)
            if (
                previous_expected
                and previous_observed == previous_expected
                and _read_sidecar(previous) == previous_observed
            ):
                protected.add(previous)
            else:
                raise RuntimeError(
                    "FAIL_CHECKPOINT_TRANSACTION_PREVIOUS_GENERATION_SHA256"
                )

    removed_payloads: list[str] = []
    removed_sidecars: list[str] = []
    removed_temporaries: list[str] = []
    if directory.is_dir():
        for candidate in sorted(directory.iterdir()):
            resolved = candidate.resolve()
            if candidate.name.startswith(".") or candidate.suffix == ".tmp":
                if candidate.is_file():
                    candidate.unlink()
                    removed_temporaries.append(str(resolved))
                continue
            if candidate.suffix == ".pt":
                if resolved in protected:
                    continue
                sidecar = checkpoint_sha256_path(candidate)
                # Delete the payload first and its now-useless sidecar second.
                # The pointer target is in ``protected`` and cannot reach here.
                candidate.unlink()
                removed_payloads.append(str(resolved))
                if sidecar.is_file():
                    sidecar.unlink()
                    removed_sidecars.append(str(sidecar.resolve()))
            elif candidate.name.endswith(".pt.sha256"):
                payload = Path(str(candidate)[: -len(".sha256")])
                if not payload.exists() and candidate.is_file():
                    candidate.unlink()
                    removed_sidecars.append(str(resolved))
        try:
            directory.rmdir()
        except OSError:
            pass

    return {
        "logical_path": str(logical.resolve()),
        "current_generation": str(current) if current is not None else None,
        "previous_generation": (
            str(previous) if previous is not None else None
        ),
        "retained_generation_count": len(protected),
        "removed_payloads": removed_payloads,
        "removed_sidecars": removed_sidecars,
        "removed_temporaries": removed_temporaries,
        "gc_performed": True,
        "gc_skipped_reason": None,
    }


def resolve_committed_checkpoint(
    path: str | Path,
    *,
    require_commit: bool = False,
) -> dict[str, Any]:
    """Resolve the authoritative generation behind a logical checkpoint."""

    logical = Path(path)
    manifest_path = checkpoint_commit_path(logical)
    if manifest_path.is_file():
        manifest = _load_commit_manifest(logical)
        assert manifest is not None
        generation = _manifest_generation_path(
            logical, manifest, "generation_path"
        )
        if generation is None:
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_GENERATION_MISSING"
            )
        if not generation.is_file():
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_GENERATION_MISSING"
            )
        observed = sha256_file(generation)
        expected = str(manifest.get("generation_sha256", "")).upper()
        if observed != expected:
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_GENERATION_SHA256"
            )
        sidecar = _read_sidecar(generation)
        if sidecar != observed:
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_GENERATION_SIDECAR"
            )
        return {
            "logical_path": str(logical.resolve()),
            "commit_manifest": str(manifest_path.resolve()),
            "generation_path": str(generation.resolve()),
            "sha256": observed,
            "generation_id": str(manifest.get("generation_id", "")),
            "legacy_single_file": False,
        }
    if require_commit:
        raise RuntimeError(
            "FAIL_CHECKPOINT_TRANSACTION_COMMIT_REQUIRED"
        )
    if not logical.is_file():
        raise FileNotFoundError(logical)
    observed = sha256_file(logical)
    sidecar = _read_sidecar(logical)
    if sidecar is not None and sidecar != observed:
        raise RuntimeError("FAIL_CHECKPOINT_TRANSACTION_LEGACY_SHA256")
    return {
        "logical_path": str(logical.resolve()),
        "commit_manifest": None,
        "generation_path": str(logical.resolve()),
        "sha256": observed,
        "generation_id": None,
        "legacy_single_file": True,
    }


def commit_checkpoint_generation(
    path: str | Path,
    *,
    write_payload: Callable[[Path], None],
    fault_injector: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Commit payload+sidecar as a generation, then atomically switch pointer.

    The logical ``*.pt`` file and sidecar are compatibility mirrors only. The
    commit manifest is the single atomic authority. A crash before pointer
    replacement leaves the prior generation valid; a crash after pointer
    replacement leaves the new generation valid even if mirror refresh did
    not finish.
    """

    logical = Path(path)
    logical.parent.mkdir(parents=True, exist_ok=True)
    # Startup/next-commit collection clears payloads orphaned by a prior
    # interruption while preserving the current and previous committed states.
    gc_before = gc_checkpoint_generations(logical)
    previous_manifest = _load_commit_manifest(logical)
    previous_generation = None
    previous_generation_sha256 = None
    previous_generation_id = None
    if previous_manifest is not None:
        previous_generation = _manifest_generation_path(
            logical, previous_manifest, "generation_path"
        )
        previous_generation_sha256 = str(
            previous_manifest.get("generation_sha256", "")
        ).upper()
        previous_generation_id = str(
            previous_manifest.get("generation_id", "")
        )
    generation_id = (
        f"{time.time_ns()}-{os.getpid()}-{uuid.uuid4().hex}"
    )
    directory = _generation_directory(logical)
    directory.mkdir(parents=True, exist_ok=True)
    generation = directory / f"{generation_id}.pt"
    temporary = directory / f".{generation_id}.payload.tmp"
    try:
        write_payload(temporary)
        if not temporary.is_file():
            raise RuntimeError(
                "FAIL_CHECKPOINT_TRANSACTION_PAYLOAD_WRITER"
            )
        # Windows rejects ``fsync`` on a read-only descriptor. Reopen the
        # completed payload read/write solely to flush it to durable storage.
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, generation)
    finally:
        if temporary.exists():
            temporary.unlink()
    digest = sha256_file(generation)
    if fault_injector is not None:
        fault_injector("after_generation_payload_before_sidecar")
    _atomic_text(
        checkpoint_sha256_path(generation),
        f"{digest}  {generation.name}\n",
    )
    if fault_injector is not None:
        fault_injector("after_generation_sidecar_before_commit_pointer")
    manifest = {
        "format": "V60_CHECKPOINT_GENERATION_COMMIT_V1",
        "logical_path": str(logical.resolve()),
        "generation_id": generation_id,
        "generation_path": str(generation.resolve()),
        "generation_sha256": digest,
        "previous_generation_id": previous_generation_id,
        "previous_generation_path": (
            str(previous_generation.resolve())
            if previous_generation is not None
            else None
        ),
        "previous_generation_sha256": previous_generation_sha256,
    }
    _atomic_json(checkpoint_commit_path(logical), manifest)
    if fault_injector is not None:
        fault_injector("after_commit_pointer_before_compatibility_mirror")

    # Compatibility mirror. It is deliberately non-authoritative.
    mirror_temporary = logical.with_name(
        f".{logical.name}.mirror-{uuid.uuid4().hex}"
    )
    try:
        with generation.open("rb") as read_handle, mirror_temporary.open(
            "wb"
        ) as write_handle:
            shutil.copyfileobj(read_handle, write_handle, 8 * 1024 * 1024)
            write_handle.flush()
            os.fsync(write_handle.fileno())
        os.replace(mirror_temporary, logical)
    finally:
        if mirror_temporary.exists():
            mirror_temporary.unlink()
    _atomic_text(
        checkpoint_sha256_path(logical),
        f"{digest}  {logical.name}\n",
    )
    if fault_injector is not None:
        fault_injector("after_compatibility_mirror_before_generation_gc")
    gc_after = gc_checkpoint_generations(logical)
    return {
        "path": str(logical.resolve()),
        "sha256": digest,
        "generation_id": generation_id,
        "generation_path": str(generation.resolve()),
        "commit_manifest": str(checkpoint_commit_path(logical).resolve()),
        "commit_manifest_sha256": sha256_file(
            checkpoint_commit_path(logical)
        ),
        "generation_gc_before": gc_before,
        "generation_gc_after": gc_after,
    }


def atomic_promote_committed_checkpoint(
    last_path: str | Path,
    best_path: str | Path,
) -> dict[str, Any]:
    """Atomically clone a verified committed checkpoint to the best path."""

    source = Path(last_path)
    destination = Path(best_path)
    resolved = resolve_committed_checkpoint(source)
    generation_source = Path(resolved["generation_path"])
    source_sha256 = str(resolved["sha256"])

    def write_promoted(temporary: Path) -> None:
        with generation_source.open("rb") as read_handle, temporary.open(
            "wb"
        ) as write_handle:
            shutil.copyfileobj(read_handle, write_handle, 8 * 1024 * 1024)
            write_handle.flush()
            os.fsync(write_handle.fileno())

    promoted = commit_checkpoint_generation(
        destination, write_payload=write_promoted
    )
    if promoted["sha256"] != source_sha256:
        raise RuntimeError(
            "FAIL_CHECKPOINT_TRANSACTION_PROMOTION_SHA256_MISMATCH"
        )
    return {
        "last_path": str(source.resolve()),
        "best_path": str(destination.resolve()),
        "sha256": source_sha256,
        "byte_identical": True,
        "promotion_generation": promoted,
    }


def commit_last_then_promote_best(
    *,
    save_last: Callable[[], Mapping[str, Any] | None],
    last_path: str | Path,
    best_path: str | Path,
    improved: bool,
    fault_injector: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Commit ``last`` first and promote it if this epoch is the new best.

    ``fault_injector`` is not exposed by formal CLIs.  It exists so the unit
    test can raise at the exact post-commit/pre-promotion crash window.
    """

    saved = save_last()
    last = Path(last_path)
    committed = resolve_committed_checkpoint(last)
    committed_sha256 = str(committed["sha256"])
    if fault_injector is not None:
        fault_injector("after_last_commit_before_best_promotion")
    promotion = None
    if improved:
        promotion = atomic_promote_committed_checkpoint(last, best_path)
    return {
        "last": dict(saved or {}),
        "last_sha256": committed_sha256,
        "improved": bool(improved),
        "promotion": promotion,
    }


def recover_pending_best_promotion(
    *,
    last_path: str | Path,
    best_path: str | Path,
    committed_epoch: int,
    best_epoch: int | None,
) -> dict[str, Any]:
    """Recover a best promotion without replaying a committed epoch."""

    if best_epoch is None or int(best_epoch) != int(committed_epoch):
        return {
            "required": False,
            "recovered": False,
            "reason": "best_epoch_is_not_committed_epoch",
        }
    last = Path(last_path)
    best = Path(best_path)
    committed = resolve_committed_checkpoint(last)
    last_sha256 = str(committed["sha256"])
    best_resolved = None
    try:
        best_resolved = resolve_committed_checkpoint(best)
    except FileNotFoundError:
        best_resolved = None
    if best_resolved is not None and best_resolved["sha256"] == last_sha256:
        return {
            "required": True,
            "recovered": False,
            "reason": "already_promoted",
            "sha256": last_sha256,
        }
    promoted = atomic_promote_committed_checkpoint(last, best)
    return {
        "required": True,
        "recovered": True,
        "reason": "recovered_from_committed_last",
        **promoted,
    }


__all__ = [
    "InjectedCheckpointTransactionCrash",
    "atomic_promote_committed_checkpoint",
    "checkpoint_sha256_path",
    "checkpoint_commit_path",
    "commit_checkpoint_generation",
    "commit_last_then_promote_best",
    "gc_checkpoint_generations",
    "recover_pending_best_promotion",
    "resolve_committed_checkpoint",
    "sha256_file",
]
