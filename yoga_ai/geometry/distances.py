"""Scale-invariant distances using torso / shoulder / hip as body rulers."""

from __future__ import annotations

from typing import Sequence

import numpy as np

ArrayLike = Sequence[float] | np.ndarray


def euclidean(a: ArrayLike, b: ArrayLike) -> float:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    n = min(va.size, vb.size)
    if n < 2:
        return float("nan")
    return float(np.linalg.norm(va[:n] - vb[:n]))


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator is None or not np.isfinite(denominator) or abs(denominator) < 1e-9:
        return float("nan")
    if numerator is None or not np.isfinite(numerator):
        return float("nan")
    return float(numerator / denominator)


def midpoint(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    n = min(va.size, vb.size)
    return (va[:n] + vb[:n]) * 0.5
