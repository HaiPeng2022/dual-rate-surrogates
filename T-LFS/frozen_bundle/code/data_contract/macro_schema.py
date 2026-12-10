"""Dependency-free authoritative 24-D macro-input contract.

The schema identity is part of every formal V60 scaler/sample/query.  Width
alone is deliberately insufficient: a 24-vector with a permuted feature axis
is rejected before normalization or model execution.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


MACRO_SCHEMA_VERSION = "AUTHORITATIVE_24D_ORDER_V2_1"
MACRO_SCHEMA_SOURCE_SHA256 = (
    "25FE170063A82AC72C2B0683EE0189837F4B3E841F9D7872529D53329C69A7B8"
)
MACRO_FEATURE_ORDER = (
    "Vf",
    "E1_GPa",
    "E2_GPa",
    "E3_GPa",
    "nu12",
    "nu13",
    "nu23",
    "G12_GPa",
    "G13_GPa",
    "G23_GPa",
    "Tensile_Strength_MPa",
    "Compressive_Strength_MPa",
    "Elastic_Modulus_GPa",
    "Poisson_Ratio",
    "Yield_Strength_MPa",
    "Tangent_Modulus_Nonlinear_GPa",
    "Tensile_Strength_MPa.1",
    "Compressive_Strength_MPa.1",
    "Avg_Strain_11",
    "Avg_Strain_22",
    "Avg_Strain_33",
    "Avg_Strain_12",
    "Avg_Strain_13",
    "Avg_Strain_23",
)
# Historical column names ending in ``_GPa`` are compatibility labels only.
# The stored numeric values, Abaqus material constants and train-only scaler
# inputs are all MPa-scale.  Strain components are dimensionless.
MACRO_FEATURE_UNITS = (
    "dimensionless",
    "MPa",
    "MPa",
    "MPa",
    "dimensionless",
    "dimensionless",
    "dimensionless",
    "MPa",
    "MPa",
    "MPa",
    "MPa",
    "MPa",
    "MPa",
    "dimensionless",
    "MPa",
    "MPa",
    "MPa",
    "MPa",
    "dimensionless",
    "dimensionless",
    "dimensionless",
    "dimensionless",
    "dimensionless",
    "dimensionless",
)
MACRO_VALUE_UNIT_SYSTEM = "MPA_NATIVE_WITH_LEGACY_GPA_HEADERS"
MACRO_STRAIN_SHEAR_CONVENTION = (
    "ENGINEERING_SHEAR_GAMMA12_GAMMA13_GAMMA23"
)
LEGACY_GPA_HEADER_MPA_INDICES = (1, 2, 3, 7, 8, 9, 12, 15)
FROZEN_MACRO_SCHEMA_PATH = (
    Path(__file__).resolve().parent
    / "authoritative_24d_order_v2_1_frozen.json"
)
FROZEN_MACRO_SEMANTICS_PATH = (
    Path(__file__).resolve().parent
    / "authoritative_24d_semantics_v2_1_frozen.json"
)


class MacroSchemaMismatch(ValueError):
    """Raised when a caller cannot prove exact 24-D feature-axis identity."""


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def assert_macro_schema(
    version: Any,
    ordered_names: Sequence[Any],
    source_sha: Any,
) -> Mapping[str, Any]:
    """Require version, ordered names and source hash to match exactly."""

    actual_version = str(version).strip()
    actual_names = tuple(str(value) for value in ordered_names)
    actual_sha = str(source_sha).strip().upper()
    failures: list[str] = []
    if actual_version != MACRO_SCHEMA_VERSION:
        failures.append(
            f"version={actual_version!r}, expected={MACRO_SCHEMA_VERSION!r}"
        )
    if actual_names != MACRO_FEATURE_ORDER:
        mismatch = next(
            (
                index
                for index, (actual, expected) in enumerate(
                    zip(actual_names, MACRO_FEATURE_ORDER)
                )
                if actual != expected
            ),
            min(len(actual_names), len(MACRO_FEATURE_ORDER)),
        )
        failures.append(
            "ordered_names mismatch at "
            f"index={mismatch}; observed_count={len(actual_names)}"
        )
    if actual_sha != MACRO_SCHEMA_SOURCE_SHA256:
        failures.append(
            f"source_sha256={actual_sha!r}, "
            f"expected={MACRO_SCHEMA_SOURCE_SHA256!r}"
        )
    if failures:
        raise MacroSchemaMismatch(
            "FAIL_V60_AUTHORITATIVE_24D_SCHEMA: " + "; ".join(failures)
        )
    return {
        "macro_schema_version": MACRO_SCHEMA_VERSION,
        "macro_feature_order": list(MACRO_FEATURE_ORDER),
        "macro_schema_source_sha256": MACRO_SCHEMA_SOURCE_SHA256,
        "macro_schema_local_path": str(FROZEN_MACRO_SCHEMA_PATH.resolve()),
        "macro_schema_local_sha256": sha256_file(FROZEN_MACRO_SCHEMA_PATH),
    }


def assert_external_macro_semantics(
    ordered_units: Sequence[Any] | None,
    value_unit_system: Any,
    strain_shear_convention: Any,
) -> Mapping[str, Any]:
    """Require deployment queries to prove units and shear convention.

    No automatic GPa/MPa conversion is performed.  This is intentional:
    accepting a caller-declared GPa vector would silently introduce a
    thousand-fold material-property error because the frozen numerical
    contract is MPa-native despite several historical column suffixes.
    """

    failures: list[str] = []
    if ordered_units is None:
        actual_units: tuple[str, ...] = ()
        failures.append("ordered_units missing")
    else:
        actual_units = tuple(str(value).strip() for value in ordered_units)
        if actual_units != MACRO_FEATURE_UNITS:
            mismatch = next(
                (
                    index
                    for index, (actual, expected) in enumerate(
                        zip(actual_units, MACRO_FEATURE_UNITS)
                    )
                    if actual != expected
                ),
                min(len(actual_units), len(MACRO_FEATURE_UNITS)),
            )
            failures.append(
                "ordered_units mismatch at "
                f"index={mismatch}; observed_count={len(actual_units)}"
            )
    actual_unit_system = str(value_unit_system or "").strip()
    if actual_unit_system != MACRO_VALUE_UNIT_SYSTEM:
        failures.append(
            f"value_unit_system={actual_unit_system!r}, "
            f"expected={MACRO_VALUE_UNIT_SYSTEM!r}"
        )
    actual_shear = str(strain_shear_convention or "").strip()
    if actual_shear != MACRO_STRAIN_SHEAR_CONVENTION:
        failures.append(
            f"strain_shear_convention={actual_shear!r}, "
            f"expected={MACRO_STRAIN_SHEAR_CONVENTION!r}"
        )
    if failures:
        raise MacroSchemaMismatch(
            "FAIL_V60_AUTHORITATIVE_24D_UNITS_OR_SHEAR: "
            + "; ".join(failures)
        )
    return {
        "macro_feature_units": list(MACRO_FEATURE_UNITS),
        "macro_value_unit_system": MACRO_VALUE_UNIT_SYSTEM,
        "macro_strain_shear_convention": MACRO_STRAIN_SHEAR_CONVENTION,
        "macro_legacy_gpa_header_mpa_indices": list(
            LEGACY_GPA_HEADER_MPA_INDICES
        ),
        "macro_semantics_local_path": str(
            FROZEN_MACRO_SEMANTICS_PATH.resolve()
        ),
        "macro_semantics_local_sha256": sha256_file(
            FROZEN_MACRO_SEMANTICS_PATH
        ),
    }


def load_and_validate_frozen_macro_schema() -> Mapping[str, Any]:
    """Validate the checked-in V60 copy and all explicit 0..23 bindings."""

    if not FROZEN_MACRO_SCHEMA_PATH.is_file():
        raise FileNotFoundError(FROZEN_MACRO_SCHEMA_PATH)
    payload = json.loads(FROZEN_MACRO_SCHEMA_PATH.read_text(encoding="utf-8"))
    assert_macro_schema(
        payload.get("schema_version"),
        payload.get("authoritative_order") or (),
        payload.get("source_sha256"),
    )
    bindings = payload.get("index_bindings")
    if not isinstance(bindings, list) or len(bindings) != 24:
        raise MacroSchemaMismatch(
            "FAIL_V60_AUTHORITATIVE_24D_SCHEMA: expected 24 index bindings"
        )
    index_fields = ("index", "scaler_index", "b3_index", "s6_index", "c2_index")
    for index, row in enumerate(bindings):
        if not isinstance(row, dict):
            raise MacroSchemaMismatch(
                f"FAIL_V60_AUTHORITATIVE_24D_SCHEMA: binding {index} is not an object"
            )
        if any(int(row.get(field, -1)) != index for field in index_fields):
            raise MacroSchemaMismatch(
                "FAIL_V60_AUTHORITATIVE_24D_SCHEMA: "
                f"binding permutation at index={index}"
            )
        if str(row.get("name")) != MACRO_FEATURE_ORDER[index]:
            raise MacroSchemaMismatch(
                "FAIL_V60_AUTHORITATIVE_24D_SCHEMA: "
                f"binding name mismatch at index={index}"
            )
    if not FROZEN_MACRO_SEMANTICS_PATH.is_file():
        raise FileNotFoundError(FROZEN_MACRO_SEMANTICS_PATH)
    semantics = json.loads(
        FROZEN_MACRO_SEMANTICS_PATH.read_text(encoding="utf-8")
    )
    assert_macro_schema(
        semantics.get("schema_version"),
        semantics.get("authoritative_order") or (),
        semantics.get("source_sha256"),
    )
    assert_external_macro_semantics(
        semantics.get("authoritative_units"),
        semantics.get("value_unit_system"),
        semantics.get("strain_shear_convention"),
    )
    declared_indices = tuple(
        int(value)
        for value in semantics.get("legacy_gpa_header_mpa_indices", ())
    )
    if declared_indices != LEGACY_GPA_HEADER_MPA_INDICES:
        raise MacroSchemaMismatch(
            "FAIL_V60_AUTHORITATIVE_24D_UNITS_OR_SHEAR: "
            "legacy GPa-header/MPa-value indices mismatch"
        )
    return payload


def canonical_macro_schema_binding() -> Mapping[str, Any]:
    load_and_validate_frozen_macro_schema()
    binding = dict(assert_macro_schema(
        MACRO_SCHEMA_VERSION,
        MACRO_FEATURE_ORDER,
        MACRO_SCHEMA_SOURCE_SHA256,
    ))
    binding.update(
        assert_external_macro_semantics(
            MACRO_FEATURE_UNITS,
            MACRO_VALUE_UNIT_SYSTEM,
            MACRO_STRAIN_SHEAR_CONVENTION,
        )
    )
    return binding


__all__ = [
    "FROZEN_MACRO_SCHEMA_PATH",
    "FROZEN_MACRO_SEMANTICS_PATH",
    "LEGACY_GPA_HEADER_MPA_INDICES",
    "MACRO_FEATURE_ORDER",
    "MACRO_FEATURE_UNITS",
    "MACRO_SCHEMA_SOURCE_SHA256",
    "MACRO_SCHEMA_VERSION",
    "MACRO_STRAIN_SHEAR_CONVENTION",
    "MACRO_VALUE_UNIT_SYSTEM",
    "MacroSchemaMismatch",
    "assert_external_macro_semantics",
    "assert_macro_schema",
    "canonical_macro_schema_binding",
    "load_and_validate_frozen_macro_schema",
    "sha256_file",
]
