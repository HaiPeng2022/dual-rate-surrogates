"""V60 clean physical-space data contract.

This package is deliberately independent from the historical fast factories.
It exposes a lazy, one-sample-at-a-time path:

legacy stored values -> physical values -> train-only normalization.
"""

from .clean_physical_factory import (
    CleanPhysicalGraphFactory,
    CleanScalerBundle,
    CleanScalerPaths,
)
from .clean_schema import (
    CLEAN_DATA_CONTRACT_VERSION,
    CleanGraphSample,
    assert_development_path_allowed,
)
from .legacy_decode import LegacyPhysicalDecoder, LegacyScalerPaths
from .region_masks import RegionMasks, build_region_masks, phase_code_from_native

__all__ = [
    "CLEAN_DATA_CONTRACT_VERSION",
    "CleanGraphSample",
    "CleanPhysicalGraphFactory",
    "CleanScalerBundle",
    "CleanScalerPaths",
    "LegacyPhysicalDecoder",
    "LegacyScalerPaths",
    "RegionMasks",
    "assert_development_path_allowed",
    "build_region_masks",
    "phase_code_from_native",
]
