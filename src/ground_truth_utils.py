"""Utilities for comparing ground-truth labels and digitizer outputs."""

from __future__ import annotations

from typing import Any, Iterable, List


ITEM_LABEL_TO_BASE = {
    "1B": 1,
    "1R": 1,
    "1S_blue": 1,
    "1S_gold": 1,
}


def normalize_label(value: Any, mode: str = "base") -> Any:
    """Normalize labels for comparison.

    mode="base": map grass item labels to base terrain 1.
    mode="strict": leave labels unchanged.
    """
    if mode == "strict":
        return value
    if isinstance(value, str) and value in ITEM_LABEL_TO_BASE:
        return ITEM_LABEL_TO_BASE[value]
    return value


def normalize_row(row: Iterable[Any], mode: str = "base") -> List[Any]:
    return [normalize_label(v, mode=mode) for v in row]


def normalize_matrix(matrix: Iterable[Iterable[Any]], mode: str = "base") -> List[List[Any]]:
    return [normalize_row(row, mode=mode) for row in matrix]
