"""Hard guards for the permanently consumed paperThree locked-test assets.

This module is deliberately dependency-free so every clean-rebuild entry point
can import it before importing torch, pandas, or project data loaders.

The historical CSV manifest may be read as metadata in order to construct a
train/validation-only manifest.  This module prevents opening protected target,
metric, ledger, and lock paths and prevents commands that request a test split.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence


DENIAL = "ACCESS_DENIED_LOCKED_TEST_PERMANENTLY_CONSUMED"
ALLOWED_DEVELOPMENT_SPLITS = frozenset({"train", "val", "validation", "dev", "development"})

_PROTECTED_EXACT_COMPONENTS = frozenset({"locked_test", "official_test"})
_PROTECTED_NAME_FRAGMENTS = (
    "final_test_consumed",
    "test_final_metrics",
    "test_per_group",
    "test_prediction_ledger",
    "locked_test_preregistration",
    "run_locked_test_once",
    "run_final_locked_test_once",
)
_PROTECTED_TEST_ARTIFACT_PATTERN = re.compile(
    r"(?:^|[_-])(?:official|locked|final)[_-]?test(?:$|[_.-])",
    re.IGNORECASE,
)
# These two source files must remain importable/runnable so the guard can
# protect every other entry point.  No metric/prediction artifact is exempt.
_GUARD_SOURCE_BASENAMES = frozenset(
    {"locked_test_guard.py", "test_locked_test_guard.py"}
)
_PROTECTED_COMMAND_PATTERNS = (
    re.compile(r"(?:^|\s)--split(?:=|\s+)test(?:\s|$)", re.IGNORECASE),
    re.compile(r"(?:^|\s)--run_test(?:=|\s+)(?:1|true|yes)(?:\s|$)", re.IGNORECASE),
    re.compile(r"(?:^|\s)--allow_test(?:=|\s+)(?:1|true|yes)(?:\s|$)", re.IGNORECASE),
    re.compile(r"(?:^|\s)--run_locked_test_once(?:=|\s+)(?:1|true|yes)(?:\s|$)", re.IGNORECASE),
)

DEFAULT_PROTECTED_ROOTS = (
    Path(
        r"C:\paper\paperThree\V20\54_stageD_final_all_sdv_locked_test"
        r"\outputs_stageD_final_20260715_223705\locked_test"
    ),
)


def _normalise_path(path: str | os.PathLike[str]) -> Path:
    """Return an absolute, normalised path without requiring it to exist."""

    return Path(path).expanduser().resolve(strict=False)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def protected_roots(extra_roots: Iterable[str | os.PathLike[str]] = ()) -> tuple[Path, ...]:
    roots = list(DEFAULT_PROTECTED_ROOTS)
    configured = os.environ.get("PAPERTHREE_PROTECTED_TEST_ROOTS", "")
    if configured:
        roots.extend(Path(value) for value in configured.split(os.pathsep) if value.strip())
    roots.extend(Path(value) for value in extra_roots)
    return tuple(_normalise_path(root) for root in roots)


def assert_allowed_split(split: Any) -> str:
    """Allow development splits only and return their canonical name."""

    value = str(split).strip().lower()
    if value not in ALLOWED_DEVELOPMENT_SPLITS:
        raise RuntimeError(f"{DENIAL}: split={split!r}")
    return "train" if value == "train" else "val"


def deny_protected_path(
    value: str | os.PathLike[str],
    *,
    extra_roots: Iterable[str | os.PathLike[str]] = (),
) -> Path:
    """Reject a protected historical-test path without opening it."""

    path = _normalise_path(value)
    lowered_parts = tuple(part.lower() for part in path.parts)
    lowered_name = path.name.lower()

    if any(part in _PROTECTED_EXACT_COMPONENTS for part in lowered_parts):
        raise RuntimeError(f"{DENIAL}: path={path}")
    if any(fragment in lowered_name for fragment in _PROTECTED_NAME_FRAGMENTS):
        raise RuntimeError(f"{DENIAL}: path={path}")
    if (
        lowered_name not in _GUARD_SOURCE_BASENAMES
        and _PROTECTED_TEST_ARTIFACT_PATTERN.search(lowered_name)
    ):
        raise RuntimeError(f"{DENIAL}: path={path}")
    for root in protected_roots(extra_roots):
        if path == root or _is_relative_to(path, root):
            raise RuntimeError(f"{DENIAL}: path={path}")
    return path


def deny_protected_command(command: Sequence[Any] | str) -> tuple[str, ...]:
    """Reject commands capable of launching or aggregating a test run."""

    if isinstance(command, str):
        arguments = (command,)
        joined = command
    else:
        arguments = tuple(str(value) for value in command)
        joined = " ".join(arguments)

    lowered = joined.lower()
    if any(fragment in lowered for fragment in _PROTECTED_NAME_FRAGMENTS):
        raise RuntimeError(f"{DENIAL}: command={joined}")
    if any(pattern.search(joined) for pattern in _PROTECTED_COMMAND_PATTERNS):
        raise RuntimeError(f"{DENIAL}: command={joined}")

    for index, argument in enumerate(arguments[:-1]):
        if argument.strip().lower() == "--split" and arguments[index + 1].strip().lower() not in {
            "train",
            "val",
            "validation",
            "dev",
            "development",
        }:
            raise RuntimeError(f"{DENIAL}: command={joined}")

    # Path-looking arguments are also checked. Ordinary identifiers containing
    # the word "test" (for example a unit-test module) are intentionally legal.
    for argument in arguments:
        basename = Path(argument).name.lower()
        if (
            basename not in _GUARD_SOURCE_BASENAMES
            and _PROTECTED_TEST_ARTIFACT_PATTERN.search(basename)
        ):
            raise RuntimeError(f"{DENIAL}: command={joined}")
        if any(separator in argument for separator in ("\\", "/")):
            deny_protected_path(argument)
    return arguments


def assert_zero_locked_test_access(value: Any) -> None:
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{DENIAL}: invalid access counter={value!r}") from exc
    if count != 0:
        raise RuntimeError(f"{DENIAL}: locked_test_access_count={count}")


def guarded_open(
    path: str | os.PathLike[str],
    mode: str = "r",
    *args: Any,
    **kwargs: Any,
):
    """Open a non-protected path after enforcing the guard."""

    return deny_protected_path(path).open(mode, *args, **kwargs)


def install_python_open_audit_hook() -> None:
    """Install an optional process-wide guard for subsequent Python file opens.

    Clean-rebuild launchers may call this once at process start. The hook cannot
    be removed, which is intentional for unattended runs.
    """

    marker = "_paperthree_locked_test_audit_hook_installed"
    if getattr(sys, marker, False):
        return

    def audit(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and args and isinstance(args[0], (str, os.PathLike)):
            deny_protected_path(args[0])

    sys.addaudithook(audit)
    setattr(sys, marker, True)


__all__ = [
    "ALLOWED_DEVELOPMENT_SPLITS",
    "DEFAULT_PROTECTED_ROOTS",
    "DENIAL",
    "assert_allowed_split",
    "assert_zero_locked_test_access",
    "deny_protected_command",
    "deny_protected_path",
    "guarded_open",
    "install_python_open_audit_hook",
    "protected_roots",
]
