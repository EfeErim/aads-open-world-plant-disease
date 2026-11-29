"""Read one typed field from a JSON-like payload.

Each reader looks the key up once. A missing key takes the default, and a value that cannot be
converted raises, as the plain conversion would.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeVar

_T = TypeVar("_T")


def str_field(data: Mapping[str, Any], key: str, default: str) -> str:
    return str(data.get(key, default))


def text_field(data: Mapping[str, Any], key: str, default: str = "") -> str:
    """Like str_field, but a null or empty value also falls back to ``default``."""
    return str(data.get(key) or default)


def float_field(data: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    return float(data.get(key, default))


def int_field(data: Mapping[str, Any], key: str, default: int = 0) -> int:
    return int(data.get(key, default))


def bool_field(data: Mapping[str, Any], key: str, default: bool) -> bool:
    """``bool(value)``, except that a string raises: ``bool("false")`` would read as True."""
    value = data.get(key, default)
    if isinstance(value, str):
        raise TypeError(f"{key} must be a JSON boolean, got the string {value!r}")
    return bool(value)


def dict_field(data: Mapping[str, Any], key: str) -> dict[str, Any]:
    return dict(data.get(key, {}))


def str_list_field(data: Mapping[str, Any], key: str) -> list[str]:
    return [str(item) for item in data.get(key, [])]


def optional_field(data: Mapping[str, Any], key: str, convert: Callable[[Any], _T]) -> _T | None:
    """``convert`` applied to the value, or None when the key is missing or null."""
    value = data.get(key)
    return None if value is None else convert(value)


def optional_str_field(data: Mapping[str, Any], key: str) -> str | None:
    return optional_field(data, key, str)


def optional_str_list_field(data: Mapping[str, Any], key: str) -> list[str] | None:
    return optional_field(data, key, lambda value: [str(item) for item in value])


def float_map_field(data: Mapping[str, Any], key: str) -> dict[str, float] | None:
    """A ``{name: float}`` mapping, or None when the value is missing or not a mapping."""
    value = data.get(key)
    if not isinstance(value, dict):
        return None
    return {str(name): float(number) for name, number in value.items()}
