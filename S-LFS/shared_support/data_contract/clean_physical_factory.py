"""Lazy V60 graph factory with exactly one train-only normalization.

No full PT copy is created and no sample cache is retained.  Stored PT inputs
are first decoded to physical space with the authoritative legacy adapter.
External deployment queries enter through a separate physical-only API and
therefore never call a legacy inverse transform.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import joblib
import numpy as np
import torch

try:
    from .clean_schema import (
        CLEAN_DATA_CONTRACT_VERSION,
        MACRO_FEATURE_ORDER,
        MACRO_DIMENSION,
        MACRO_SCHEMA_SOURCE_SHA256,
        MACRO_SCHEMA_VERSION,
        NORMALIZATION_DEPTH,
        NODE_TYPE_CONTRACT,
        SDV_NORMALIZATION_POLICY,
        CleanGraphSample,
        assert_node_type_tensor_exact,
        assert_development_path_allowed,
        assert_development_split_allowed,
    )
    from .legacy_decode import LegacyPhysicalDecoder, LegacyScalerPaths
    from .macro_schema import (
        assert_external_macro_semantics,
        assert_macro_schema,
        canonical_macro_schema_binding,
    )
    from .region_masks import build_region_masks
except ImportError:  # pragma: no cover - permits direct script use
    from clean_schema import (  # type: ignore
        CLEAN_DATA_CONTRACT_VERSION,
        MACRO_FEATURE_ORDER,
        MACRO_DIMENSION,
        MACRO_SCHEMA_SOURCE_SHA256,
        MACRO_SCHEMA_VERSION,
        NORMALIZATION_DEPTH,
        NODE_TYPE_CONTRACT,
        SDV_NORMALIZATION_POLICY,
        CleanGraphSample,
        assert_node_type_tensor_exact,
        assert_development_path_allowed,
        assert_development_split_allowed,
    )
    from legacy_decode import LegacyPhysicalDecoder, LegacyScalerPaths  # type: ignore
    from macro_schema import (  # type: ignore
        assert_external_macro_semantics,
        assert_macro_schema,
        canonical_macro_schema_binding,
    )
    from region_masks import build_region_masks  # type: ignore


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class CleanScalerPaths:
    macro: Path
    u: Path
    s: Path
    le: Path
    source_mode: str = "FORMAL_V60_INDEPENDENT"

    @classmethod
    def formal_v60_defaults(cls) -> "CleanScalerPaths":
        root = (
            PROJECT_ROOT
            / "V20/60_clean_physics_semantic_rebuild/02_scalers/outputs"
        )
        return cls(
            macro=root / "v60_macro_train_only_scaler.joblib",
            u=root / "v60_u_train_only_scaler.joblib",
            s=root / "v60_s6_train_only_scaler.joblib",
            le=root / "v60_le6_train_only_scaler.joblib",
            source_mode="FORMAL_V60_INDEPENDENT",
        )

    @classmethod
    def audited_v20_test_only_defaults(cls) -> "CleanScalerPaths":
        fullfield = PROJECT_ROOT / (
                "V20/14_v8_fullfield_exact/outputs/train_only_scalers/"
                "v20_fullfield_train_only_scalers.joblib"
        )
        return cls(
            macro=PROJECT_ROOT
            / "V20/05_train_only_scalers/outputs/v20_macro_scaler.pkl",
            u=PROJECT_ROOT
            / "V20/05_train_only_scalers/outputs/v20_u_scaler.pkl",
            s=fullfield,
            le=fullfield,
            source_mode="AUDITED_V20_TEST_ONLY",
        )


def _check_scaler(scaler: Any, expected: int, name: str) -> None:
    if not hasattr(scaler, "transform") or not hasattr(scaler, "inverse_transform"):
        raise TypeError(f"{name} scaler must provide transform/inverse_transform")
    observed = getattr(scaler, "n_features_in_", None)
    if observed is not None and int(observed) != int(expected):
        raise ValueError(f"{name} scaler dimension {observed} != {expected}")


def _require_complete_macro_schema_binding(
    binding: Mapping[str, Any], *, label: str
) -> Mapping[str, Any]:
    """Require order, units, value system and shear semantics as one identity."""

    assert_macro_schema(
        binding.get("macro_schema_version"),
        binding.get("macro_feature_order") or (),
        binding.get("macro_schema_source_sha256"),
    )
    canonical = canonical_macro_schema_binding()
    scalar_keys = (
        "macro_schema_version",
        "macro_schema_source_sha256",
        "macro_schema_local_sha256",
        "macro_value_unit_system",
        "macro_strain_shear_convention",
        "macro_semantics_local_sha256",
    )
    sequence_keys = (
        "macro_feature_order",
        "macro_feature_units",
        "macro_legacy_gpa_header_mpa_indices",
    )
    for key in scalar_keys:
        if str(binding.get(key, "")).upper() != str(
            canonical.get(key, "")
        ).upper():
            raise ValueError(
                "FAIL_V60_AUTHORITATIVE_24D_SEMANTICS: "
                f"{label} scaler binding mismatch for {key}"
            )
    for key in sequence_keys:
        if tuple(binding.get(key) or ()) != tuple(canonical.get(key) or ()):
            raise ValueError(
                "FAIL_V60_AUTHORITATIVE_24D_SEMANTICS: "
                f"{label} scaler binding mismatch for {key}"
            )
    return canonical


@dataclass(frozen=True)
class CleanScalerBundle:
    macro: Any
    u: Any
    s: Any
    le: Any
    paths: Mapping[str, str]
    sha256: Mapping[str, str]
    fit_scope: str
    source_mode: str
    macro_schema_binding: Mapping[str, Any]
    legacy_test_only: bool = False

    def __post_init__(self) -> None:
        for scaler, expected, name in (
            (self.macro, 24, "macro"),
            (self.u, 3, "U"),
            (self.s, 6, "S"),
            (self.le, 6, "LE"),
        ):
            _check_scaler(scaler, expected, name)
        scope = str(self.fit_scope).upper()
        if "TRAIN" not in scope:
            raise ValueError(f"clean scalers do not declare train-only scope: {self.fit_scope}")
        if any(token in scope for token in ("TEST", "ALL_5100", "VALIDATION")):
            if not self.legacy_test_only:
                raise ValueError(
                    f"clean scaler fit scope is not train-only: {self.fit_scope}"
                )
        if self.legacy_test_only and self.source_mode != "AUDITED_V20_TEST_ONLY":
            raise ValueError("legacy_test_only bundle has an inconsistent source mode")
        _require_complete_macro_schema_binding(
            self.macro_schema_binding, label="BUNDLE"
        )

    @classmethod
    def load(
        cls,
        paths: CleanScalerPaths,
        *,
        allow_audited_v20_test_only: bool = False,
    ) -> "CleanScalerBundle":
        source_mode = str(paths.source_mode).upper()
        legacy_test_only = source_mode == "AUDITED_V20_TEST_ONLY"
        if legacy_test_only and not allow_audited_v20_test_only:
            raise PermissionError(
                "AUDITED_V20_TEST_ONLY_SCALERS_REJECTED_FOR_FORMAL_V60"
            )
        if source_mode not in {
            "FORMAL_V60_INDEPENDENT",
            "AUDITED_V20_TEST_ONLY",
        }:
            raise ValueError(f"unknown scaler source mode: {paths.source_mode}")
        for path in (paths.macro, paths.u, paths.s, paths.le):
            if not Path(path).is_file():
                raise FileNotFoundError(path)

        def load_independent(
            path: Path, entity: str
        ) -> tuple[Any, str, Mapping[str, Any]]:
            payload = joblib.load(path)
            if isinstance(payload, Mapping):
                if "scaler" not in payload:
                    raise ValueError(
                        f"formal {entity} artifact must contain a 'scaler' object"
                    )
                scaler = payload["scaler"]
                fit_scope = str(payload.get("fit_scope", ""))
                declared = str(payload.get("entity", entity)).upper()
                if declared != entity.upper():
                    raise ValueError(
                        f"formal scaler entity mismatch: {declared} != {entity}"
                    )
                binding = payload.get("macro_schema_binding")
                if not isinstance(binding, Mapping):
                    raise ValueError(
                        f"formal {entity} scaler lacks macro_schema_binding"
                    )
                _require_complete_macro_schema_binding(
                    binding, label=entity
                )
                return scaler, fit_scope, binding
            raise TypeError(
                f"formal {entity} scaler must be an independent provenance mapping"
            )

        if legacy_test_only:
            macro = joblib.load(paths.macro)
            u = joblib.load(paths.u)
            s_payload = joblib.load(paths.s)
            le_payload = s_payload if paths.le == paths.s else joblib.load(paths.le)
            if not isinstance(s_payload, Mapping) or "S" not in s_payload:
                raise ValueError("audited V20 test artifact lacks S")
            if not isinstance(le_payload, Mapping) or "LE" not in le_payload:
                raise ValueError("audited V20 test artifact lacks LE")
            s = s_payload["S"]
            le = le_payload["LE"]
            fit_scope = "AUDITED_V20_TRAIN_ONLY_TRANSITIONAL_TEST_ONLY"
            macro_schema_binding = canonical_macro_schema_binding()
        else:
            macro, macro_scope, macro_binding = load_independent(
                paths.macro, "MACRO"
            )
            u, u_scope, u_binding = load_independent(paths.u, "U")
            s, s_scope, s_binding = load_independent(paths.s, "S6")
            le, le_scope, le_binding = load_independent(paths.le, "LE6")
            scopes = {macro_scope, u_scope, s_scope, le_scope}
            if len(scopes) != 1 or not next(iter(scopes), ""):
                raise ValueError(
                    f"formal scaler fit scopes must be identical and nonempty: {scopes}"
                )
            fit_scope = next(iter(scopes))
            bindings = (macro_binding, u_binding, s_binding, le_binding)
            for entity, binding in zip(
                ("MACRO", "U", "S6", "LE6"), bindings
            ):
                _require_complete_macro_schema_binding(
                    binding, label=entity
                )
            canonical = canonical_macro_schema_binding()
            macro_schema_binding = canonical
        return cls(
            macro=macro,
            u=u,
            s=s,
            le=le,
            paths={
                "macro": str(Path(paths.macro).resolve()),
                "u": str(Path(paths.u).resolve()),
                "s": str(Path(paths.s).resolve()),
                "le": str(Path(paths.le).resolve()),
            },
            sha256={
                "macro": sha256_file(paths.macro),
                "u": sha256_file(paths.u),
                "s": sha256_file(paths.s),
                "le": sha256_file(paths.le),
            },
            fit_scope=fit_scope,
            source_mode=source_mode,
            macro_schema_binding=macro_schema_binding,
            legacy_test_only=legacy_test_only,
        )

    @classmethod
    def from_objects(
        cls,
        *,
        macro: Any,
        u: Any,
        s: Any,
        le: Any,
        fit_scope: str = "SYNTHETIC_TRAIN_ONLY",
    ) -> "CleanScalerBundle":
        return cls(
            macro=macro,
            u=u,
            s=s,
            le=le,
            paths={},
            sha256={},
            fit_scope=fit_scope,
            source_mode="SYNTHETIC_TRAIN_ONLY",
            macro_schema_binding=canonical_macro_schema_binding(),
            legacy_test_only=False,
        )


def _finite_transform_once(values: np.ndarray, scaler: Any, name: str) -> np.ndarray:
    physical = np.asarray(values, dtype=np.float64)
    if physical.ndim != 2 or not np.isfinite(physical).all():
        raise ValueError(f"{name} physical input must be finite [N,C]")
    normalized = np.asarray(scaler.transform(physical), dtype=np.float64)
    if normalized.shape != physical.shape or not np.isfinite(normalized).all():
        raise ValueError(f"{name} train-only transform returned invalid values")
    return normalized.astype(np.float32)


def derived_mises_from_s6(s6: np.ndarray) -> np.ndarray:
    s = np.asarray(s6, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 6:
        raise ValueError("S6 must be [N,6]")
    s11, s22, s33, s12, s13, s23 = (s[:, index] for index in range(6))
    value = np.sqrt(
        np.maximum(
            0.0,
            0.5
            * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2)
            + 3.0 * (s12**2 + s13**2 + s23**2),
        )
    )
    return value.reshape(-1, 1)


def frame_free_node_continuous(coordinates: np.ndarray) -> np.ndarray:
    """Nine deterministic geometry features; no frame/stage one-hot."""
    pos = np.asarray(coordinates, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or not np.isfinite(pos).all():
        raise ValueError("coordinates must be finite [N,3]")
    minimum = pos.min(axis=0)
    maximum = pos.max(axis=0)
    span = maximum - minimum
    if np.any(span <= 1.0e-12):
        raise ValueError(f"invalid graph extent {span.tolist()}")
    center = 0.5 * (minimum + maximum)
    centered = (pos - center) / span
    angle = 2.0 * np.pi * (pos - minimum) / span
    return np.concatenate([centered, np.sin(angle), np.cos(angle)], axis=1).astype(
        np.float32
    )


def _row_value(row: Mapping[str, Any], key: str, default: Any = None) -> Any:
    if hasattr(row, "get"):
        return row.get(key, default)
    return default


MANIFEST_PT_METADATA_MISMATCH = "FAIL_V60_MANIFEST_PT_METADATA_MISMATCH"
_MANIFEST_PT_INT_BINDINGS = (
    ("model_id", "model_id"),
    ("sample_id", "sample_id"),
    ("frame_id", "frame_id"),
    ("frame_local_idx", "frame_local_idx"),
)


def _required_manifest_int(row: Mapping[str, Any], key: str) -> int:
    value = _row_value(row, key, None)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(
            f"{MANIFEST_PT_METADATA_MISMATCH}: manifest field {key!r} missing"
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{MANIFEST_PT_METADATA_MISMATCH}: "
            f"manifest field {key!r} is not an integer: {value!r}"
        ) from exc
    if not np.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(
            f"{MANIFEST_PT_METADATA_MISMATCH}: "
            f"manifest field {key!r} is not an integer: {value!r}"
        )
    return int(numeric)


def _normalized_path_identity(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return os.path.normcase(os.path.abspath(text))


def assert_manifest_matches_decoded_pt(
    row: Mapping[str, Any],
    decoded: Any,
    pt_path: str | Path,
) -> Mapping[str, Any]:
    """Fail closed unless manifest identity exactly matches decoded PT.

    This catches a valid-but-wrong PT path as well as row/frame/model
    permutation.  The check is deliberately performed after trusted decoding
    and before any target normalization or model input is constructed.
    """

    expected_path = _normalized_path_identity(pt_path)
    observed_path = _normalized_path_identity(getattr(decoded, "path", ""))
    failures: list[str] = []
    if not observed_path:
        failures.append("decoded.path missing")
    elif observed_path != expected_path:
        failures.append(
            f"path expected={expected_path!r} observed={observed_path!r}"
        )

    metadata = getattr(decoded, "metadata", None)
    if not isinstance(metadata, Mapping):
        failures.append("decoded.metadata missing or not a mapping")
        metadata = {}
    verified: dict[str, Any] = {
        "absolute_path": expected_path,
    }
    for manifest_key, metadata_key in _MANIFEST_PT_INT_BINDINGS:
        expected = _required_manifest_int(row, manifest_key)
        observed_raw = metadata.get(metadata_key)
        if observed_raw is None:
            failures.append(f"PT metadata {metadata_key!r} missing")
            continue
        try:
            observed_numeric = float(observed_raw)
        except (TypeError, ValueError):
            failures.append(
                f"PT metadata {metadata_key!r} is not an integer: "
                f"{observed_raw!r}"
            )
            continue
        if (
            not np.isfinite(observed_numeric)
            or not observed_numeric.is_integer()
        ):
            failures.append(
                f"PT metadata {metadata_key!r} is not an integer: "
                f"{observed_raw!r}"
            )
            continue
        observed = int(observed_numeric)
        if observed != expected:
            failures.append(
                f"{metadata_key} expected={expected} observed={observed}"
            )
        verified[metadata_key] = observed
    # The authoritative macro table has exactly three chronological rows per
    # source group.  ``macro_row`` is stored inside every original PT and was
    # created as ``source_group_id * 3 + frame_local_idx``.  Binding it here
    # closes a remaining identity gap: a PT can have internally consistent
    # model/frame metadata yet still point at the wrong 24-D macro row.
    expected_macro_row = (
        _required_manifest_int(row, "source_sample_id") * 3
        + _required_manifest_int(row, "frame_local_idx")
    )
    observed_macro_raw = metadata.get("macro_row")
    if observed_macro_raw is None:
        failures.append("PT metadata 'macro_row' missing")
    else:
        try:
            observed_macro_numeric = float(observed_macro_raw)
        except (TypeError, ValueError):
            failures.append(
                "PT metadata 'macro_row' is not an integer: "
                f"{observed_macro_raw!r}"
            )
        else:
            if (
                not np.isfinite(observed_macro_numeric)
                or not observed_macro_numeric.is_integer()
            ):
                failures.append(
                    "PT metadata 'macro_row' is not an integer: "
                    f"{observed_macro_raw!r}"
                )
            else:
                observed_macro_row = int(observed_macro_numeric)
                if observed_macro_row != expected_macro_row:
                    failures.append(
                        "macro_row "
                        f"expected={expected_macro_row} "
                        f"observed={observed_macro_row}"
                    )
                verified["macro_row"] = observed_macro_row
    if failures:
        raise ValueError(
            f"{MANIFEST_PT_METADATA_MISMATCH}: " + "; ".join(failures)
        )
    return verified


class CleanPhysicalGraphFactory:
    """Stateless, lazy graph decoder for train/validation only."""

    def __init__(
        self,
        decoder: LegacyPhysicalDecoder,
        clean_scalers: CleanScalerBundle,
        *,
        require_pt_metadata: bool = False,
        mat_tag_atol: float = 0.0,
        allow_legacy_test_only_bundle: bool = False,
    ) -> None:
        if clean_scalers.legacy_test_only and not allow_legacy_test_only_bundle:
            raise PermissionError(
                "AUDITED_V20_TEST_ONLY_SCALERS_REJECTED_FOR_FORMAL_V60"
            )
        self.decoder = decoder
        self.clean = clean_scalers
        self.require_pt_metadata = bool(require_pt_metadata)
        self.mat_tag_atol = float(mat_tag_atol)
        if self.mat_tag_atol != 0.0:
            raise ValueError(
                "FAIL_V60_MAT_TAG_EXACT_DOMAIN: CleanPhysicalGraphFactory "
                "forbids nonzero MatTag tolerance"
            )
        self._pt_load_count = 0

    @classmethod
    def from_paths(
        cls,
        *,
        legacy_scalers: Optional[LegacyScalerPaths] = None,
        clean_scalers: Optional[CleanScalerPaths] = None,
        require_pt_metadata: bool = False,
        allow_audited_v20_test_scalers: bool = False,
    ) -> "CleanPhysicalGraphFactory":
        decoder = LegacyPhysicalDecoder(
            legacy_scalers or LegacyScalerPaths.project_defaults()
        )
        bundle = CleanScalerBundle.load(
            clean_scalers or CleanScalerPaths.formal_v60_defaults(),
            allow_audited_v20_test_only=allow_audited_v20_test_scalers,
        )
        return cls(
            decoder,
            bundle,
            require_pt_metadata=require_pt_metadata,
            allow_legacy_test_only_bundle=allow_audited_v20_test_scalers,
        )

    @property
    def sample_cache_size(self) -> int:
        return 0

    def normalize_external_physical_macro(
        self,
        macro_physical: np.ndarray | torch.Tensor,
        *,
        schema_version: str,
        ordered_names: tuple[str, ...] | list[str],
        schema_source_sha256: str,
        ordered_units: tuple[str, ...] | list[str] | None = None,
        value_unit_system: str | None = None,
        strain_shear_convention: str | None = None,
    ) -> torch.Tensor:
        """Normalize a physical deployment query without any legacy inverse."""
        assert_macro_schema(
            schema_version, ordered_names, schema_source_sha256
        )
        assert_external_macro_semantics(
            ordered_units,
            value_unit_system,
            strain_shear_convention,
        )
        if torch.is_tensor(macro_physical):
            physical = macro_physical.detach().cpu().numpy()
        else:
            physical = np.asarray(macro_physical)
        physical = np.asarray(physical, dtype=np.float64).reshape(1, -1)
        if physical.shape != (1, MACRO_DIMENSION):
            raise ValueError(f"external physical macro must be [1,24], got {physical.shape}")
        normalized = _finite_transform_once(
            physical, self.clean.macro, "external physical macro"
        )
        return torch.from_numpy(normalized.reshape(-1))

    def get(self, row: Mapping[str, Any]) -> CleanGraphSample:
        split = assert_development_split_allowed(_row_value(row, "split", ""))
        raw_pt_path = _row_value(row, "absolute_path", "")
        if raw_pt_path is None or not str(raw_pt_path).strip():
            raise ValueError("row is missing absolute_path")
        pt_path = assert_development_path_allowed(raw_pt_path)

        decoded = self.decoder.decode_graph(
            pt_path, require_metadata=self.require_pt_metadata
        )
        self._pt_load_count += 1
        verified_pt_identity: Mapping[str, Any] | None = None
        if self.require_pt_metadata:
            verified_pt_identity = assert_manifest_matches_decoded_pt(
                row, decoded, pt_path
            )

        phase_np, masks = build_region_masks(
            decoded.mat_tag, atol=self.mat_tag_atol
        )
        u_phys = np.asarray(decoded.u, dtype=np.float64)
        s7_phys = np.asarray(decoded.s, dtype=np.float64)
        le_phys = np.asarray(decoded.le, dtype=np.float64)
        sdv_phys = np.asarray(decoded.sdv, dtype=np.float64)
        macro_phys = np.asarray(decoded.macro, dtype=np.float64).reshape(1, -1)
        if s7_phys.ndim != 2 or s7_phys.shape[1] != 7:
            raise ValueError(f"legacy physical stress target must be [N,7], got {s7_phys.shape}")
        s6_phys = s7_phys[:, :6]

        normalized = {
            "U": _finite_transform_once(u_phys, self.clean.u, "U"),
            "S": _finite_transform_once(s6_phys, self.clean.s, "S"),
            "LE": _finite_transform_once(le_phys, self.clean.le, "LE"),
        }
        macro_norm = _finite_transform_once(
            macro_phys, self.clean.macro, "macro"
        ).reshape(-1)

        pos = np.asarray(decoded.pos, dtype=np.float64)
        mat_native = np.asarray(decoded.mat_tag, dtype=np.float64).reshape(-1)
        node_type = np.asarray(decoded.node_type, dtype=np.float64).reshape(-1)
        node_type_tensor = assert_node_type_tensor_exact(
            torch.from_numpy(node_type),
            expected_count=int(pos.shape[0]),
            label=f"{pt_path}:decoded.NodeType",
        )
        node_type_exact = node_type_tensor.detach().cpu().numpy()
        node_type_sha256 = hashlib.sha256(
            np.ascontiguousarray(node_type_exact, dtype=np.int64).tobytes()
        ).hexdigest().upper()
        node_input = np.column_stack([pos, mat_native, node_type]).astype(np.float32)
        target_physical = {
            "U": torch.from_numpy(u_phys.astype(np.float32)),
            "S": torch.from_numpy(s6_phys.astype(np.float32)),
            "LE": torch.from_numpy(le_phys.astype(np.float32)),
            "SDV": torch.from_numpy(sdv_phys.astype(np.float32)),
        }
        target_normalized = {
            key: torch.from_numpy(value) for key, value in normalized.items()
        }
        derived = {
            "Mises_from_S6": torch.from_numpy(
                derived_mises_from_s6(s6_phys).astype(np.float32)
            ),
            "Mises_legacy_label": torch.from_numpy(
                s7_phys[:, 6:7].astype(np.float32)
            ),
        }
        metadata = {
            "contract_version": CLEAN_DATA_CONTRACT_VERSION,
            **canonical_macro_schema_binding(),
            "macro_schema_assertion_source": (
                "V60_STORED_PT_LEGACY_DECODE_BRIDGE_FROZEN_ORDER"
            ),
            "pt_file": str(_row_value(row, "pt_file", Path(pt_path).name)),
            "absolute_path": str(pt_path),
            "split": split,
            "source_group_id": str(
                _row_value(
                    row,
                    "source_sample_id",
                    _row_value(row, "group_id", ""),
                )
            ),
            "graph_family": str(_row_value(row, "graph_family", "")),
            "frame_id_metadata_only": _row_value(row, "frame_id", None),
            "frame_order_metadata_only": _row_value(
                row, "frame_order", _row_value(row, "frame_local_idx", None)
            ),
            "frame_encoding_used": False,
            "node_type_contract": NODE_TYPE_CONTRACT,
            "node_type_fail_closed": True,
            "node_type_repair_applied": False,
            "source_node_type_sha256": node_type_sha256,
            "manifest_pt_metadata_required": self.require_pt_metadata,
            "manifest_pt_metadata_verified": verified_pt_identity is not None,
            "verified_pt_identity": dict(verified_pt_identity or {}),
            "sdv_normalization_policy": SDV_NORMALIZATION_POLICY,
            "sdv_target_contract": {
                "SDV_physical": "RETURNED_UNMODIFIED",
                "SDV14": "INSTANTANEOUS_PHYSICAL_DEFERRED_TO_C2",
                "SDV15": (
                    "PHYSICAL_THREE_SNAPSHOT_CUMMAX_DEFERRED_TO_C2"
                ),
                "generic_sdv_scaler_used": False,
            },
            "normalization_trace": {
                "stored_pt": "legacy_inverse_to_physical",
                "train_only_transform_count": 1,
                "normalization_depth": NORMALIZATION_DEPTH,
            },
            "legacy_adapter_sha256": self.decoder.adapter_sha256,
            "clean_scaler_sha256": dict(self.clean.sha256),
            "clean_scaler_macro_schema_binding": dict(
                self.clean.macro_schema_binding
            ),
        }
        return CleanGraphSample(
            node_input=torch.from_numpy(node_input),
            node_continuous=torch.from_numpy(frame_free_node_continuous(pos)),
            edge_index=torch.from_numpy(
                np.asarray(decoded.edge_index, dtype=np.int64).copy()
            ).long(),
            edge_attr=torch.from_numpy(
                np.asarray(decoded.edge_attr, dtype=np.float32).copy()
            ),
            coordinates=torch.from_numpy(pos.astype(np.float32)),
            macro_physical=torch.from_numpy(
                macro_phys.reshape(-1).astype(np.float32)
            ),
            macro_normalized=torch.from_numpy(macro_norm),
            target_physical=target_physical,
            target_normalized=target_normalized,
            derived_physical=derived,
            mat_tag_native=torch.from_numpy(mat_native.astype(np.float32)),
            phase_code=torch.from_numpy(phase_np).long(),
            region_masks=masks.as_torch_dict(),
            node_type=torch.from_numpy(node_type_exact).long(),
            metadata=metadata,
            normalization_depth=NORMALIZATION_DEPTH,
        )

    def stats(self) -> Dict[str, Any]:
        return {
            "contract_version": CLEAN_DATA_CONTRACT_VERSION,
            "pt_load_count": int(self._pt_load_count),
            "legacy_decode_count": int(self.decoder.decode_count),
            "sample_cache_size": 0,
            "normalization_depth": NORMALIZATION_DEPTH,
            **canonical_macro_schema_binding(),
            "frame_encoding": "FORBIDDEN_METADATA_ONLY",
            "node_type_contract": NODE_TYPE_CONTRACT,
            "node_type_fail_closed": True,
            "node_type_repair_applied": False,
            "legacy_decoder": dict(self.decoder.provenance()),
            "clean_scaler_paths": dict(self.clean.paths),
            "clean_scaler_sha256": dict(self.clean.sha256),
            "clean_scaler_fit_scope": self.clean.fit_scope,
            "clean_scaler_source_mode": self.clean.source_mode,
            "legacy_test_only_scalers": bool(self.clean.legacy_test_only),
            "sdv_normalization_policy": SDV_NORMALIZATION_POLICY,
        }
