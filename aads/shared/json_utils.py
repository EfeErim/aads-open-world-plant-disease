from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

JsonDict = dict[str, Any]


def nested_dict(source: Mapping[str, Any] | None, *keys: str) -> JsonDict:
    """Safely traverse nested mapping keys and return a dict at the leaf.

    Returns an empty dict if any intermediate step is not a mapping or the
    final value is not a mapping.
    """
    current: Any = source
    for key in keys:
        if not isinstance(current, Mapping):
            return {}
        current = current.get(key, {})
    return dict(current) if isinstance(current, Mapping) else {}

_MISSING = object()


def ensure_parent(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def read_json(
    path: str | Path,
    *,
    default: Any = _MISSING,
    expect_type: type[Any] | tuple[type[Any], ...] | None = None,
) -> Any:
    resolved = Path(path)
    if not resolved.exists():
        if default is _MISSING:
            raise FileNotFoundError(resolved)
        return copy.deepcopy(default)

    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if expect_type is not None and not isinstance(payload, expect_type):
        raise ValueError(f"Expected {expect_type} JSON in {resolved}, got {type(payload)!r}")
    return payload


def read_json_dict(path: str | Path, *, default: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = read_json(path, default=(default or {}), expect_type=dict)
    return dict(payload)


def write_json(
    path: str | Path,
    payload: Any,
    *,
    indent: int = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
) -> Path:
    resolved = ensure_parent(path)
    resolved.write_text(
        json.dumps(payload, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys),
        encoding="utf-8",
    )
    return resolved


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base) if isinstance(base, dict) else {}
    if not isinstance(override, dict):
        return merged
    return _deep_merge_dicts(merged, override)


def _deep_merge_dicts(merged: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into `merged` and return the result."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged
