"""Clean V60 bridge to the V21KinHybridNE GraphSample interface.

Only static topology/orientation/PBC construction is reused from V40.
All sample-dependent values originate from :class:`CleanPhysicalGraphFactory`.
The historical ``V21FactoryFast`` and its scaler route are never imported.

The current bridge intentionally supplies dummy kinematic operators.  It is
valid only for the no-Hkin B3 route until a clean differentiable-kinematics
builder passes its own formal gate.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
from torch import Tensor

try:
    from .clean_physical_factory import CleanPhysicalGraphFactory
    from .clean_schema import (
        NODE_TYPE_CONTRACT,
        NODE_TYPE_CONTRACT_ERROR,
        CleanGraphSample,
        assert_node_type_tensor_exact,
    )
except ImportError:  # pragma: no cover - supports direct script imports
    from clean_physical_factory import CleanPhysicalGraphFactory  # type: ignore
    from clean_schema import (  # type: ignore
        NODE_TYPE_CONTRACT,
        NODE_TYPE_CONTRACT_ERROR,
        CleanGraphSample,
        assert_node_type_tensor_exact,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[3]
I4_DIR = PROJECT_ROOT / "V20/08_single_graph_preflight"
V40_DIR = PROJECT_ROOT / "V20/40_v24c_fast_fullscale_runtime"
ORIENTATION_DIR = PROJECT_ROOT / "V19/04_orientation_library"
for directory in (I4_DIR, V40_DIR, ORIENTATION_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import graph_static_cache as _legacy_static_cache_module  # noqa: E402
from orientation_utils import (  # noqa: E402
    orientation_sha256,
    read_orientation_file,
    validate_orientation_matrix,
)
from v20_graph_data import GraphSample  # noqa: E402


StaticGraphCache = _legacy_static_cache_module.StaticGraphCache
GRAPH_SAMPLE_SOURCE = I4_DIR / "v20_graph_data.py"
STATIC_CACHE_SOURCE = V40_DIR / "graph_static_cache.py"
AUTHORITATIVE_INCIDENCE_SOURCE = (
    PROJECT_ROOT / "V20/06_pbc_validation/outputs/node_element_incidence.csv"
)
AUTHORITATIVE_PHYSICAL_EDGE_SOURCE = (
    PROJECT_ROOT / "V20/06_pbc_validation/outputs/unique_physical_edges.csv"
)
HKIN_NOT_READY = "FAIL_V60_HKIN_OPERATOR_NOT_IMPLEMENTED"
HKIN_MODE = "DUMMY_NO_HKIN_ONLY"
ORIENTATION_REQUIRED = "FAIL_V60_AUTHORITATIVE_ORIENTATION_REQUIRED"
ORIENTATION_HASH_MISMATCH = "FAIL_V60_ORIENTATION_HASH_MISMATCH"
ORIENTATION_INVALID = "FAIL_V60_ORIENTATION_INVALID"
GRAPH_FAMILY_UNKNOWN = "FAIL_V60_GRAPH_FAMILY_UNKNOWN"
PHYSICAL_EDGES_REQUIRED = "FAIL_V60_AUTHORITATIVE_PHYSICAL_EDGES_REQUIRED"
PBC_EDGES_FORBIDDEN = "FAIL_V60_PBC_EDGES_FORBIDDEN_BY_FROZEN_PLAN"
PHYSICAL_EDGE_CONTRACT = (
    "AUTHORITATIVE_UNDIRECTED_CANONICAL_TO_EXPLICIT_BIDIRECTIONAL_V1"
)
STATIC_TOPOLOGY_CONTRACT = (
    "V60_SHARED_AUTHORITATIVE_INCIDENCE_PHYSICAL_EDGES_V1"
)
STATIC_TOPOLOGY_SOURCE_MISMATCH = (
    "FAIL_V60_STATIC_TOPOLOGY_SOURCE_MISMATCH"
)
STATIC_TOPOLOGY_DRIFT = "FAIL_V60_STATIC_TOPOLOGY_SOURCE_DRIFT"
STATIC_TOPOLOGY_INVALID = "FAIL_V60_STATIC_TOPOLOGY_INVALID"
ORIENTATION_ORTHOGONALITY_TOL = 1.0e-6
ORIENTATION_DETERMINANT_TOL = 1.0e-6


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolved_path_text(path: str | Path) -> str:
    return str(Path(path).resolve()).lower()


def _file_snapshot(path: Path) -> Dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"{STATIC_TOPOLOGY_SOURCE_MISMATCH}: missing {source}"
        )
    stat = source.stat()
    return {
        "path": str(source.resolve()),
        "sha256": sha256_file(source).upper(),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def authoritative_static_topology_binding() -> Dict[str, Any]:
    """Freeze the exact V40 sources that formal V60 is allowed to share.

    ``StaticGraphCache._read_common_context`` is independent of graph family
    and coordinates: it reads these two module-level CSV paths and uses
    ``node_count`` only for an index-range assertion.  Formal V60 therefore
    shares the resulting immutable incidence/connectivity/physical-edge
    tensors, but only after proving that V40 is configured to the V60
    authoritative paths.  Per-geometry coordinates, phase, NodeType,
    orientation and targets are not part of this binding and are never shared.
    """

    configured_incidence = Path(
        _legacy_static_cache_module.i4_cfg.INCIDENCE_CSV
    )
    configured_edges = Path(
        _legacy_static_cache_module.i4_cfg.PHYSICAL_EDGES_CSV
    )
    expected_incidence = AUTHORITATIVE_INCIDENCE_SOURCE
    expected_edges = AUTHORITATIVE_PHYSICAL_EDGE_SOURCE
    if (
        _resolved_path_text(configured_incidence)
        != _resolved_path_text(expected_incidence)
        or _resolved_path_text(configured_edges)
        != _resolved_path_text(expected_edges)
    ):
        raise RuntimeError(
            f"{STATIC_TOPOLOGY_SOURCE_MISMATCH}: "
            f"configured_incidence={configured_incidence}, "
            f"expected_incidence={expected_incidence}, "
            f"configured_edges={configured_edges}, "
            f"expected_edges={expected_edges}"
        )
    payload: Dict[str, Any] = {
        "contract": STATIC_TOPOLOGY_CONTRACT,
        "incidence": _file_snapshot(expected_incidence),
        "physical_edges": _file_snapshot(expected_edges),
        "legacy_static_cache_source": _file_snapshot(STATIC_CACHE_SOURCE),
        "legacy_loader_invariant": (
            "_read_common_context reads fixed i4_cfg incidence/physical-edge "
            "CSV sources; row key and coordinates do not alter topology"
        ),
    }
    identity_payload = {
        "contract": payload["contract"],
        "incidence_path": payload["incidence"]["path"],
        "incidence_sha256": payload["incidence"]["sha256"],
        "physical_edges_path": payload["physical_edges"]["path"],
        "physical_edges_sha256": payload["physical_edges"]["sha256"],
        "legacy_static_cache_source_sha256": payload[
            "legacy_static_cache_source"
        ]["sha256"],
    }
    payload["identity_sha256"] = hashlib.sha256(
        json.dumps(
            identity_payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest().upper()
    return payload


def _nonempty_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def normalize_physical_edges_bidirectional(
    raw_edges: Tensor,
    node_count: int,
) -> tuple[Tensor, Dict[str, Any]]:
    """Canonicalize an undirected list and expand both directions exactly once."""

    edges = torch.as_tensor(raw_edges).detach().cpu().long()
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError(
            f"{PHYSICAL_EDGES_REQUIRED}: raw physical edges must be [2,E], "
            f"got {tuple(edges.shape)}"
        )
    if edges.numel() == 0:
        raise ValueError(f"{PHYSICAL_EDGES_REQUIRED}: raw edge list is empty")
    if int(edges.min()) < 0 or int(edges.max()) >= int(node_count):
        raise ValueError(
            f"{PHYSICAL_EDGES_REQUIRED}: edge index outside node_count={node_count}"
        )
    raw = edges.t().contiguous().numpy().astype(np.int64, copy=False)
    low = np.minimum(raw[:, 0], raw[:, 1])
    high = np.maximum(raw[:, 0], raw[:, 1])
    nonself = low != high
    canonical_raw = np.column_stack([low[nonself], high[nonself]])
    if canonical_raw.size == 0:
        raise ValueError(
            f"{PHYSICAL_EDGES_REQUIRED}: all physical edges are self loops"
        )
    canonical = np.unique(canonical_raw, axis=0)
    if not bool(np.all(canonical[:, 0] < canonical[:, 1])):
        raise RuntimeError("FAIL_V60_PHYSICAL_EDGE_CANONICALIZATION")
    forward = torch.from_numpy(canonical.T.copy()).long().contiguous()
    directed = torch.cat([forward, forward.flip(0)], dim=1).contiguous()
    half = int(forward.shape[1])
    if (
        int(directed.shape[1]) != 2 * half
        or not torch.equal(directed[:, half:], directed[:, :half].flip(0))
    ):
        raise RuntimeError("FAIL_V60_PHYSICAL_EDGE_BIDIRECTIONAL_EXPANSION")
    digest = hashlib.sha256(directed.numpy().tobytes(order="C")).hexdigest()
    metadata = {
        "physical_edge_contract": PHYSICAL_EDGE_CONTRACT,
        "raw_edge_count": int(raw.shape[0]),
        "self_loop_removed_count": int(np.count_nonzero(~nonself)),
        "duplicate_or_reverse_removed_count": int(
            canonical_raw.shape[0] - canonical.shape[0]
        ),
        "unique_undirected_edge_count": half,
        "directed_edge_count": int(directed.shape[1]),
        "bidirectional_expansion_factor": 2,
        "each_direction_exactly_once": True,
        "physical_edges_sha256": digest,
    }
    return directed, metadata


def physical_edge_source_sha256(raw_edges: Tensor) -> str:
    """Return a content identity for the authoritative pre-normalized edges.

    ``StaticGraphCache.key`` is primarily a geometry key.  It is therefore not
    sufficient on its own to identify topology: two contexts with identical
    coordinates but different edge content must never share a normalized-edge
    cache entry.  The digest is over a canonical contiguous int64 ``[2,E]``
    representation and is included in both the cache key and sample metadata.
    """

    edges = torch.as_tensor(raw_edges).detach().cpu().long().contiguous()
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError(
            f"{PHYSICAL_EDGES_REQUIRED}: raw physical edges must be [2,E], "
            f"got {tuple(edges.shape)}"
        )
    digest = hashlib.sha256()
    digest.update(str(tuple(edges.shape)).encode("ascii"))
    digest.update(str(edges.numpy().dtype).encode("ascii"))
    digest.update(edges.numpy().tobytes(order="C"))
    return digest.hexdigest().upper()


def _graph_family(row: Mapping[str, Any]) -> tuple[str, str]:
    """Return an explicit family, inferring it only from the frozen source ID."""
    supplied = _nonempty_text(row.get("graph_family"))
    if supplied:
        return supplied, "manifest_graph_family"
    source_text = _nonempty_text(
        row.get("source_sample_id", row.get("sample_id"))
    )
    try:
        source_sample_id = int(float(source_text))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{GRAPH_FAMILY_UNKNOWN}: graph_family is absent and "
            f"source_sample_id={source_text!r} is not an integer"
        ) from exc
    if source_sample_id < 0:
        raise ValueError(
            f"{GRAPH_FAMILY_UNKNOWN}: source_sample_id must be non-negative, "
            f"got {source_sample_id}"
        )
    family = "base_graph_5000" if source_sample_id < 5000 else "last100_graph"
    return family, "source_sample_id_lt_5000"


def infer_graph_family(row: Mapping[str, Any]) -> tuple[str, str]:
    """Public single-source graph-family inference used by V60 audits."""
    return _graph_family(row)


def validate_authoritative_orientation_file(
    row: Mapping[str, Any],
    element_count: int,
    *,
    cache: Optional[Dict[str, tuple[Tensor, Dict[str, Any]]]] = None,
) -> tuple[Tensor, Dict[str, Any]]:
    """Read and hard-validate one authoritative orientation file.

    This is the single formal V60 validation implementation used by both the
    graph bridge and metadata-only preflight audits.  ``orientation_hash`` is
    the canonical hash of ``(ElemID, Q)`` used by the frozen manifests, not the
    byte hash of the text file.  The raw file byte hash is retained separately
    for provenance.

    The static graph contract is element-index ordered, so authoritative
    orientation element IDs must be exactly ``1..element_count`` in ascending
    order.  Merely having the correct number of unique IDs is insufficient:
    accepting a permutation would silently attach material axes to the wrong
    C3D8R elements.
    """
    path_text = _nonempty_text(row.get("orientation_file"))
    expected_hash = _nonempty_text(row.get("orientation_hash")).lower()
    if not path_text or not expected_hash:
        raise ValueError(
            f"{ORIENTATION_REQUIRED}: both orientation_file and "
            "orientation_hash are mandatory"
        )
    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(
            f"{ORIENTATION_REQUIRED}: orientation file not found: {path}"
        )
    cache_key = f"{path.resolve()}|{expected_hash}|{int(element_count)}"
    if cache is not None and cache_key in cache:
        value, cached = cache[cache_key]
        return value, {**cached, "orientation_cache_hit": True}

    parsed = read_orientation_file(path)
    q = np.asarray(parsed.Q, dtype=np.float64)
    elem_ids = np.asarray(parsed.elem_ids, dtype=np.int64)
    if q.shape != (int(element_count), 3, 3):
        raise ValueError(
            f"{ORIENTATION_INVALID}: orientation shape={q.shape}, "
            f"expected={(int(element_count), 3, 3)}"
        )
    if elem_ids.shape != (int(element_count),):
        raise ValueError(
            f"{ORIENTATION_INVALID}: element ID shape={elem_ids.shape}, "
            f"expected={(int(element_count),)}"
        )
    expected_elem_ids = np.arange(1, int(element_count) + 1, dtype=np.int64)
    element_ids_exact = bool(np.array_equal(elem_ids, expected_elem_ids))
    report = parsed.report
    if (
        int(report.get("unique_elem_count", -1)) != int(element_count)
        or int(report.get("duplicate_elem_count", -1)) != 0
        or int(report.get("malformed_line_count", -1)) != 0
        or not element_ids_exact
    ):
        raise ValueError(
            f"{ORIENTATION_INVALID}: invalid element coverage/order/report: "
            f"element_ids_exact={element_ids_exact}, report={report}"
        )
    invalid = np.asarray(
        parsed.diagnostics.get("invalid", np.ones(element_count, dtype=bool))
    )
    if invalid.shape != (int(element_count),) or bool(np.any(invalid)):
        raise ValueError(
            f"{ORIENTATION_INVALID}: parser marked "
            f"{int(np.sum(invalid)) if invalid.shape == (int(element_count),) else 'unknown'} "
            "orientation rows invalid"
        )

    check = validate_orientation_matrix(q)
    finite = np.asarray(check["finite"], dtype=bool)
    orthogonality_error = np.asarray(
        check["orthogonality_error"], dtype=np.float64
    )
    determinant = np.asarray(check["determinant"], dtype=np.float64)
    max_orthogonality = float(np.max(orthogonality_error))
    max_determinant_error = float(np.max(np.abs(determinant - 1.0)))
    if (
        not bool(np.all(finite))
        or max_orthogonality > ORIENTATION_ORTHOGONALITY_TOL
        or max_determinant_error > ORIENTATION_DETERMINANT_TOL
        or bool(np.any(determinant <= 0.0))
    ):
        raise ValueError(
            f"{ORIENTATION_INVALID}: finite={bool(np.all(finite))}, "
            f"max_orthogonality_error={max_orthogonality:.9g}, "
            f"max_abs_det_minus_one={max_determinant_error:.9g}, "
            f"min_det={float(np.min(determinant)):.9g}"
        )

    actual_hash = orientation_sha256(elem_ids, q).lower()
    if actual_hash != expected_hash:
        raise ValueError(
            f"{ORIENTATION_HASH_MISMATCH}: expected={expected_hash}, "
            f"actual={actual_hash}, path={path}"
        )
    value = torch.from_numpy(q.astype(np.float32, copy=False)).contiguous()
    metadata = {
        "orientation_validation_mode": (
            "AUTHORITATIVE_FILE_CANONICAL_HASH_STRICT"
        ),
        "orientation_file": str(path.resolve()),
        "orientation_hash_expected": expected_hash,
        "orientation_hash_actual": actual_hash,
        "orientation_file_sha256": sha256_file(path),
        "orientation_cache_hit": False,
        "orientation_row_count": int(report.get("row_count", len(elem_ids))),
        "orientation_unique_elem_count": int(
            report.get("unique_elem_count", len(np.unique(elem_ids)))
        ),
        "orientation_duplicate_elem_count": int(
            report.get("duplicate_elem_count", 0)
        ),
        "orientation_malformed_line_count": int(
            report.get("malformed_line_count", 0)
        ),
        "orientation_min_elem_id": int(np.min(elem_ids)),
        "orientation_max_elem_id": int(np.max(elem_ids)),
        "orientation_element_ids_exact_1_to_E": element_ids_exact,
        "orientation_finite": bool(np.all(finite)),
        "orientation_min_determinant": float(np.min(determinant)),
        "orientation_max_determinant": float(np.max(determinant)),
        "orientation_max_orthogonality_error": max_orthogonality,
        "orientation_max_determinant_error": max_determinant_error,
    }
    if cache is not None:
        cache[cache_key] = (value, metadata)
    return value, metadata


@dataclass
class CleanV21Sample:
    """Field-compatible replacement for historical ``V21FastSample``."""

    graph: GraphSample
    target: Dict[str, Tensor]
    physical: Dict[str, Tensor]
    phase: Tensor
    phase_validity: Tensor
    true_hkin_norm: Optional[Tensor]
    meta: Dict[str, Any]

    def to(self, device: torch.device | str) -> "CleanV21Sample":
        values: Dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, GraphSample):
                values[item.name] = value.to(device)
            elif isinstance(value, Tensor):
                values[item.name] = value.to(device, non_blocking=True)
            elif isinstance(value, dict):
                values[item.name] = {
                    key: tensor.to(device, non_blocking=True)
                    if isinstance(tensor, Tensor)
                    else tensor
                    for key, tensor in value.items()
                }
            else:
                values[item.name] = value
        return CleanV21Sample(**values)


def _element_features(
    coordinates: Tensor,
    connectivity: Tensor,
    orientation_q: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the nine live element features: centroid3 + two Q axes6."""
    pos = coordinates.detach().cpu().float()
    connectivity = connectivity.detach().cpu().long()
    if connectivity.ndim != 2 or connectivity.shape[1] != 8:
        raise ValueError(f"C3D8R connectivity must be [E,8], got {connectivity.shape}")
    if int(connectivity.min()) < 0 or int(connectivity.max()) >= len(pos):
        raise ValueError("connectivity contains an out-of-range node index")
    element_nodes = pos[connectivity]
    centroids = element_nodes.mean(dim=1)
    minimum = pos.min(dim=0).values
    maximum = pos.max(dim=0).values
    span = maximum - minimum
    if torch.any(span <= 1.0e-12):
        raise ValueError(f"invalid graph extent: {span.tolist()}")
    center = 0.5 * (minimum + maximum)
    centroid_normalized = (centroids - center) / span
    q = orientation_q.detach().cpu().float()
    if q.shape != (connectivity.shape[0], 3, 3):
        raise ValueError(
            f"orientation_Q must be [E,3,3], got {tuple(q.shape)}"
        )
    element_continuous = torch.cat(
        [centroid_normalized, q[:, :, 0], q[:, :, 1]],
        dim=1,
    )
    return element_continuous, centroids, span


def _node_features(clean: CleanGraphSample) -> Tensor:
    """Return the nine live geometry features; frame metadata never enters."""
    geometry = clean.node_continuous.detach().cpu().float()
    if geometry.ndim != 2 or geometry.shape[1] != 9:
        raise ValueError(f"clean node geometry must be [N,9], got {geometry.shape}")
    return geometry.contiguous()


class CleanV21Factory:
    """Bridge clean dynamic tensors into the existing V21 graph dataclass."""

    def __init__(
        self,
        clean_factory: CleanPhysicalGraphFactory,
        *,
        static_cache: Optional[Any] = None,
        test_only_allow_static_orientation: bool = False,
        test_only_allow_dynamic_edge_fallback: bool = False,
    ) -> None:
        self.clean_factory = clean_factory
        # An explicitly injected cache belongs to synthetic/test code and keeps
        # its original per-call semantics.  The default formal route is the
        # only route allowed to share topology, after binding the exact fixed
        # V40 incidence and physical-edge sources below.
        self._formal_shared_topology_enabled = static_cache is None
        self.static_cache = (
            static_cache if static_cache is not None else StaticGraphCache()
        )
        if test_only_allow_static_orientation and static_cache is None:
            raise ValueError(
                "test_only_allow_static_orientation requires an explicitly "
                "injected test static_cache"
            )
        if test_only_allow_dynamic_edge_fallback and static_cache is None:
            raise ValueError(
                "test_only_allow_dynamic_edge_fallback requires an explicitly "
                "injected test static_cache"
            )
        self.test_only_allow_static_orientation = bool(
            test_only_allow_static_orientation
        )
        self.test_only_allow_dynamic_edge_fallback = bool(
            test_only_allow_dynamic_edge_fallback
        )
        self.kinematics_ready = False
        self.hkin_mode = HKIN_MODE
        self._bridge_build_count = 0
        self._validated_orientation: Dict[str, tuple[Tensor, Dict[str, Any]]] = {}
        self._validated_physical_edges: Dict[
            str, tuple[Tensor, Dict[str, Any]]
        ] = {}
        self._physical_edge_source_hash_by_tensor: Dict[
            tuple[int, int, int, int], tuple[Tensor, str]
        ] = {}
        self._formal_topology_binding: Optional[Dict[str, Any]] = (
            authoritative_static_topology_binding()
            if self._formal_shared_topology_enabled
            else None
        )
        self._formal_shared_context: Optional[Any] = None
        self._formal_shared_node_count: Optional[int] = None
        self._formal_shared_context_hits = 0
        self._formal_shared_context_misses = 0

    def _assert_formal_topology_sources_unchanged(self) -> None:
        binding = self._formal_topology_binding
        if binding is None:
            return
        configured = (
            Path(_legacy_static_cache_module.i4_cfg.INCIDENCE_CSV),
            Path(_legacy_static_cache_module.i4_cfg.PHYSICAL_EDGES_CSV),
        )
        expected = (
            AUTHORITATIVE_INCIDENCE_SOURCE,
            AUTHORITATIVE_PHYSICAL_EDGE_SOURCE,
        )
        for configured_path, expected_path, key in zip(
            configured, expected, ("incidence", "physical_edges")
        ):
            if _resolved_path_text(configured_path) != _resolved_path_text(
                expected_path
            ):
                raise RuntimeError(
                    f"{STATIC_TOPOLOGY_SOURCE_MISMATCH}: {key} configured "
                    f"path changed to {configured_path}"
                )
            stat = expected_path.stat()
            frozen = binding[key]
            if (
                int(stat.st_size) != int(frozen["size_bytes"])
                or int(stat.st_mtime_ns) != int(frozen["mtime_ns"])
            ):
                current_hash = sha256_file(expected_path).upper()
                raise RuntimeError(
                    f"{STATIC_TOPOLOGY_DRIFT}: {key} changed after factory "
                    f"construction; expected_sha256={frozen['sha256']}, "
                    f"current_sha256={current_hash}"
                )
        source_stat = STATIC_CACHE_SOURCE.stat()
        frozen_source = binding["legacy_static_cache_source"]
        if (
            int(source_stat.st_size) != int(frozen_source["size_bytes"])
            or int(source_stat.st_mtime_ns) != int(frozen_source["mtime_ns"])
        ):
            current_hash = sha256_file(STATIC_CACHE_SOURCE).upper()
            raise RuntimeError(
                f"{STATIC_TOPOLOGY_DRIFT}: legacy static loader changed after "
                "factory construction; "
                f"expected_sha256={frozen_source['sha256']}, "
                f"current_sha256={current_hash}"
            )

    @staticmethod
    def _validate_shared_static_context(
        context: Any,
        *,
        node_count: int,
    ) -> None:
        incidence_node = context.incidence_node.detach().cpu().long()
        incidence_element = context.incidence_element.detach().cpu().long()
        local_slot = context.local_slot.detach().cpu().long()
        connectivity = context.connectivity.detach().cpu().long()
        raw_edges = context.physical_edges.detach().cpu().long()
        natural_sign = context.natural_sign.detach().cpu().float()
        if connectivity.ndim != 2 or int(connectivity.shape[1]) != 8:
            raise RuntimeError(
                f"{STATIC_TOPOLOGY_INVALID}: connectivity shape "
                f"{tuple(connectivity.shape)}"
            )
        element_count = int(connectivity.shape[0])
        incidence_count = int(incidence_node.numel())
        if (
            incidence_count != element_count * 8
            or incidence_element.numel() != incidence_count
            or local_slot.numel() != incidence_count
            or tuple(natural_sign.shape) != (incidence_count, 3)
        ):
            raise RuntimeError(
                f"{STATIC_TOPOLOGY_INVALID}: incidence/slot/sign shapes do "
                "not describe exactly eight nodes per element"
            )
        if (
            int(incidence_node.min()) < 0
            or int(incidence_node.max()) + 1 != int(node_count)
            or int(incidence_element.min()) != 0
            or int(incidence_element.max()) + 1 != element_count
            or not torch.equal(
                connectivity.reshape(-1), incidence_node.reshape(-1)
            )
            or not torch.equal(
                local_slot.reshape(element_count, 8),
                torch.arange(8, dtype=torch.long)
                .view(1, 8)
                .expand(element_count, -1),
            )
        ):
            raise RuntimeError(
                f"{STATIC_TOPOLOGY_INVALID}: incidence/connectivity/index "
                f"contract failed for node_count={node_count}"
            )
        if (
            raw_edges.ndim != 2
            or int(raw_edges.shape[0]) != 2
            or raw_edges.numel() == 0
            or int(raw_edges.min()) < 0
            or int(raw_edges.max()) + 1 != int(node_count)
        ):
            raise RuntimeError(
                f"{STATIC_TOPOLOGY_INVALID}: physical-edge shape/range "
                f"{tuple(raw_edges.shape)}"
            )
        if context.pbc_edges.numel() != 0:
            raise RuntimeError(
                f"{PBC_EDGES_FORBIDDEN}: shared formal topology unexpectedly "
                "contains PBC message edges"
            )

    def _static_context(
        self,
        row: Mapping[str, Any],
        static_view: Any,
    ) -> tuple[Any, str, Dict[str, Any]]:
        """Return a per-test context or the one immutable formal topology.

        The formal context contains no coordinates, phase, NodeType,
        orientation or target values.  Geometry-dependent centroids and
        incidence-relative vectors are recomputed later from the current
        sample's coordinates; orientation is separately loaded and hash-gated.
        """

        if not self._formal_shared_topology_enabled:
            context = self.static_cache.get_context(row, static_view)
            return context, str(context.key), {
                "static_topology_contract": "EXPLICIT_TEST_CACHE_NOT_SHARED",
                "static_topology_shared": False,
                "static_topology_cache_hit": False,
            }
        self._assert_formal_topology_sources_unchanged()
        node_count = int(getattr(static_view, "pos").shape[0])
        if self._formal_shared_context is None:
            context = self.static_cache.get_context(row, static_view)
            self._validate_shared_static_context(
                context, node_count=node_count
            )
            self._formal_shared_context = context
            self._formal_shared_node_count = node_count
            self._formal_shared_context_misses += 1
            cache_hit = False
        else:
            if node_count != int(self._formal_shared_node_count):
                raise RuntimeError(
                    f"{STATIC_TOPOLOGY_INVALID}: all formal graphs must share "
                    f"node_count={self._formal_shared_node_count}, got "
                    f"{node_count}"
                )
            context = self._formal_shared_context
            self._formal_shared_context_hits += 1
            cache_hit = True
        assert self._formal_topology_binding is not None
        topology_key = (
            f"{STATIC_TOPOLOGY_CONTRACT}|"
            f"{self._formal_topology_binding['identity_sha256']}|"
            f"nodes={node_count}"
        )
        return context, topology_key, {
            "static_topology_contract": STATIC_TOPOLOGY_CONTRACT,
            "static_topology_shared": True,
            "static_topology_cache_hit": cache_hit,
            "static_topology_identity_sha256": self._formal_topology_binding[
                "identity_sha256"
            ],
            "static_topology_incidence_path": self._formal_topology_binding[
                "incidence"
            ]["path"],
            "static_topology_incidence_sha256": self._formal_topology_binding[
                "incidence"
            ]["sha256"],
            "static_topology_physical_edges_path": (
                self._formal_topology_binding["physical_edges"]["path"]
            ),
            "static_topology_physical_edges_file_sha256": (
                self._formal_topology_binding["physical_edges"]["sha256"]
            ),
            "static_topology_node_count": node_count,
        }

    def _authoritative_orientation(
        self,
        row: Mapping[str, Any],
        element_count: int,
    ) -> tuple[Tensor, Dict[str, Any]]:
        """Read and hard-validate the authoritative per-element orientation.

        ``orientation_hash`` is the canonical hash of ``(ElemID, Q)`` used by
        the frozen manifests, not the byte hash of the text file.  The raw file
        byte hash is retained separately for provenance.
        """
        if self.test_only_allow_static_orientation:
            value = self.static_cache.orientation(row, element_count)
            return value.detach().cpu().float(), {
                "orientation_validation_mode": (
                    "TEST_ONLY_INJECTED_STATIC_ORIENTATION"
                ),
                "orientation_file": "",
                "orientation_hash_expected": "",
                "orientation_hash_actual": "",
                "orientation_file_sha256": "",
                "orientation_cache_hit": False,
                "orientation_max_orthogonality_error": 0.0,
                "orientation_max_determinant_error": 0.0,
            }

        return validate_authoritative_orientation_file(
            row,
            element_count,
            cache=self._validated_orientation,
        )

    @property
    def sample_cache_size(self) -> int:
        return 0

    def assert_formal_b3_mode(self, *, use_kinematics: bool) -> None:
        """Hard gate against silently training with dummy Hkin operators."""
        if use_kinematics or not self.kinematics_ready:
            if use_kinematics:
                raise RuntimeError(
                    f"{HKIN_NOT_READY}: use_kinematics=True, hkin_mode={self.hkin_mode}"
                )

    def get(
        self,
        row: Mapping[str, Any],
        *,
        require_kinematics: bool = False,
    ) -> CleanV21Sample:
        if require_kinematics:
            self.assert_formal_b3_mode(use_kinematics=True)
        clean = self.clean_factory.get(row)
        graph_family, graph_family_source = infer_graph_family(row)
        row_for_static = dict(row)
        row_for_static["graph_family"] = graph_family
        # StaticGraphCache only inspects ``pos`` for its topology key.  Passing
        # this small view avoids a second PT load and keeps dynamic values on
        # the clean-factory route.
        static_view = SimpleNamespace(pos=clean.coordinates)
        (
            context,
            static_topology_cache_key,
            static_topology_metadata,
        ) = self._static_context(row_for_static, static_view)
        orientation_q, orientation_metadata = self._authoritative_orientation(
            row_for_static, int(context.connectivity.shape[0])
        )

        element_continuous, centroids, span = _element_features(
            clean.coordinates, context.connectivity, orientation_q
        )
        incidence_node = context.incidence_node.detach().cpu().long()
        incidence_element = context.incidence_element.detach().cpu().long()
        if incidence_node.numel() != incidence_element.numel():
            raise ValueError("node/element incidence lengths differ")
        if int(incidence_node.max()) >= clean.coordinates.shape[0]:
            raise ValueError("incidence references an out-of-range node")
        if int(incidence_element.max()) >= context.connectivity.shape[0]:
            raise ValueError("incidence references an out-of-range element")
        incidence_relative = (
            clean.coordinates.detach().cpu().float()[incidence_node]
            - centroids[incidence_element]
        ) / span

        raw_physical_edges = context.physical_edges.detach().cpu().long()
        if raw_physical_edges.numel() == 0:
            if not self.test_only_allow_dynamic_edge_fallback:
                raise ValueError(
                    f"{PHYSICAL_EDGES_REQUIRED}: StaticGraphCache returned no "
                    "authoritative physical edges; dynamic PT edge_index "
                    "fallback is forbidden in formal V60"
                )
            raw_physical_edges = clean.edge_index.detach().cpu().long()
        tensor_identity = (
            int(raw_physical_edges.data_ptr()),
            int(raw_physical_edges.shape[0]),
            int(raw_physical_edges.shape[1]),
            int(getattr(raw_physical_edges, "_version", 0)),
        )
        edge_source_record = self._physical_edge_source_hash_by_tensor.get(
            tensor_identity
        )
        if edge_source_record is None:
            edge_source_sha256 = physical_edge_source_sha256(
                raw_physical_edges
            )
            self._physical_edge_source_hash_by_tensor[
                tensor_identity
            ] = (raw_physical_edges, edge_source_sha256)
        else:
            # Keep a strong alias to the original storage in the cache record.
            # This prevents a freed tensor's data pointer from being reused for
            # different edge content under the same identity tuple.
            edge_source_sha256 = edge_source_record[1]
        edge_cache_key = (
            f"{static_topology_cache_key}|{int(clean.coordinates.shape[0])}|"
            f"{int(raw_physical_edges.shape[1])}|{edge_source_sha256}"
        )
        if edge_cache_key not in self._validated_physical_edges:
            self._validated_physical_edges[
                edge_cache_key
            ] = normalize_physical_edges_bidirectional(
                raw_physical_edges,
                int(clean.coordinates.shape[0]),
            )
        physical_edges, physical_edge_metadata = self._validated_physical_edges[
            edge_cache_key
        ]
        if context.pbc_edges.numel() != 0:
            raise ValueError(
                f"{PBC_EDGES_FORBIDDEN}: formal V60 is frozen to "
                "physical-edge-only message passing"
            )
        element_count = int(context.connectivity.shape[0])
        d_n_d_x = torch.zeros((element_count, 8, 3), dtype=torch.float32)
        # False prevents dummy operators from being interpreted as verified
        # physical operators by downstream kinematic utilities.
        geometry_valid = torch.zeros((element_count,), dtype=torch.bool)

        u_mean = torch.as_tensor(
            self.clean_factory.clean.u.mean_, dtype=torch.float32
        )
        u_scale = torch.as_tensor(
            self.clean_factory.clean.u.scale_, dtype=torch.float32
        )
        node_type_category = assert_node_type_tensor_exact(
            clean.node_type.detach().cpu(),
            expected_count=int(clean.coordinates.shape[0]),
            label="CleanV21Factory.node_type_category",
        )
        graph_node_type_sha256 = hashlib.sha256(
            node_type_category.contiguous().numpy().tobytes()
        ).hexdigest().upper()
        if (
            graph_node_type_sha256
            != str(clean.metadata.get("source_node_type_sha256", "")).upper()
        ):
            raise RuntimeError(
                f"{NODE_TYPE_CONTRACT_ERROR}: source/bridge NodeType hash mismatch"
            )
        graph_metadata = {
            **clean.metadata,
            "graph_bridge": "V60_CLEAN_V21_STATIC_BRIDGE_V1",
            "node_continuous_contract": "geometry9_live_only",
            "element_continuous_contract": (
                "centroid3_plus_Q_first_two_axes6_live_only"
            ),
            "frame_zero_padding": False,
            "dead_fixed_zero_features_removed": True,
            "hkin_mode": self.hkin_mode,
            "kinematics_ready": False,
            "formal_b3_allowed_mode": "NO_HKIN_ONLY",
            "graph_family": graph_family,
            "graph_family_source": graph_family_source,
            "physical_edges_source": (
                "clean_dynamic_edge_index_TEST_ONLY"
                if self.test_only_allow_dynamic_edge_fallback
                and context.physical_edges.numel() == 0
                else "authoritative_StaticGraphCache"
            ),
            "physical_edge_source_sha256": edge_source_sha256,
            "physical_edge_cache_key_includes_source_sha256": True,
            **physical_edge_metadata,
            "physical_edge_normalization_location": (
                "CleanV21Factory_once_per_authoritative_topology"
            ),
            **static_topology_metadata,
            "pbc_mode": "DISABLED_PHYSICAL_EDGES_ONLY",
            "node_type_contract": NODE_TYPE_CONTRACT,
            "node_type_fail_closed": True,
            "node_type_repair_applied": False,
            "graph_node_type_sha256": graph_node_type_sha256,
            **orientation_metadata,
            "graph_sample_source": str(GRAPH_SAMPLE_SOURCE),
            "graph_sample_source_sha256": sha256_file(GRAPH_SAMPLE_SOURCE),
            "static_cache_source": str(STATIC_CACHE_SOURCE),
            "static_cache_source_sha256": sha256_file(STATIC_CACHE_SOURCE),
        }
        graph = GraphSample(
            coordinates=clean.coordinates.detach().cpu().float(),
            node_continuous=_node_features(clean),
            mat_category=clean.phase_code.detach().cpu().long(),
            node_type_category=node_type_category,
            element_continuous=element_continuous,
            macro_normalized=clean.macro_normalized.detach().cpu().float(),
            connectivity=context.connectivity.detach().cpu().long(),
            incidence_node=incidence_node,
            incidence_element=incidence_element,
            local_slot=context.local_slot.detach().cpu().long(),
            incidence_relative=incidence_relative.float(),
            natural_sign=context.natural_sign.detach().cpu().float(),
            physical_edges=physical_edges,
            pbc_edges=context.pbc_edges.detach().cpu().long(),
            pbc_shift=context.pbc_shift.detach().cpu().float(),
            pbc_axis_mask=context.pbc_axis_mask.detach().cpu().float(),
            pbc_relation_type=context.pbc_relation_type.detach().cpu().long(),
            orientation_Q=orientation_q.detach().cpu().float(),
            dN_dX=d_n_d_x,
            geometry_valid=geometry_valid,
            u_true_physical=clean.target_physical["U"].detach().cpu().float(),
            u_true_normalized=clean.target_normalized["U"].detach().cpu().float(),
            u_mean=u_mean,
            u_scale=u_scale,
            metadata=graph_metadata,
        )
        target = {
            key: value.detach().cpu().float()
            for key, value in clean.target_normalized.items()
        }
        physical = {
            key: value.detach().cpu().float()
            for key, value in clean.target_physical.items()
        }
        physical.update(
            {
                key: value.detach().cpu().float()
                for key, value in clean.derived_physical.items()
            }
        )
        self._bridge_build_count += 1
        return CleanV21Sample(
            graph=graph,
            target=target,
            physical=physical,
            phase=clean.phase_code.detach().cpu().long(),
            # SDV validity belongs to the semantic C2 target builder.  The B3
            # bridge exposes a shape-compatible all-false placeholder only.
            phase_validity=torch.zeros((3, 5), dtype=torch.bool),
            true_hkin_norm=None,
            meta={
                **clean.metadata,
                "bridge_build_index": self._bridge_build_count,
                "hkin_mode": self.hkin_mode,
                "kinematics_ready": False,
                "graph_family": graph_family,
                "graph_family_source": graph_family_source,
                **physical_edge_metadata,
                "physical_edge_source_sha256": edge_source_sha256,
                "physical_edge_cache_key_includes_source_sha256": True,
                **static_topology_metadata,
                **orientation_metadata,
            },
        )

    def cache_stats(self) -> Dict[str, Any]:
        static = (
            self.static_cache.cache_stats()
            if hasattr(self.static_cache, "cache_stats")
            else {}
        )
        return {
            **dict(static),
            "bridge_build_count": int(self._bridge_build_count),
            "sample_cache_size": 0,
            "clean_factory_sample_cache_size": int(
                self.clean_factory.sample_cache_size
            ),
            "clean_factory_pt_load_count": int(
                self.clean_factory.stats()["pt_load_count"]
            ),
            "kinematics_ready": False,
            "hkin_mode": self.hkin_mode,
            "validated_orientation_cache_size": int(
                len(self._validated_orientation)
            ),
            "validated_physical_edge_cache_size": int(
                len(self._validated_physical_edges)
            ),
            "physical_edge_source_hash_cache_size": int(
                len(self._physical_edge_source_hash_by_tensor)
            ),
            "formal_shared_topology_enabled": bool(
                self._formal_shared_topology_enabled
            ),
            "formal_shared_topology_cache_size": int(
                self._formal_shared_context is not None
            ),
            "formal_shared_topology_cache_hit": int(
                self._formal_shared_context_hits
            ),
            "formal_shared_topology_cache_miss": int(
                self._formal_shared_context_misses
            ),
            "formal_shared_topology_identity_sha256": (
                self._formal_topology_binding["identity_sha256"]
                if self._formal_topology_binding is not None
                else ""
            ),
            "test_only_allow_static_orientation": bool(
                self.test_only_allow_static_orientation
            ),
            "test_only_allow_dynamic_edge_fallback": bool(
                self.test_only_allow_dynamic_edge_fallback
            ),
        }
