"""Angle utilities. Joint angle at B given points A-B-C (degrees)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

ArrayLike = Sequence[float] | np.ndarray


def _as_vec(p: ArrayLike) -> np.ndarray:
    v = np.asarray(p, dtype=np.float64).reshape(-1)
    if v.size < 2:
        raise ValueError("point must have at least 2 coordinates")
    return v[:3] if v.size >= 3 else v[:2]


def angle_at(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> float:
    """Interior angle ABC in degrees, using 2D or 3D coordinates."""
    ba = _as_vec(a) - _as_vec(b)
    bc = _as_vec(c) - _as_vec(b)
    na = np.linalg.norm(ba)
    nc = np.linalg.norm(bc)
    if na < 1e-9 or nc < 1e-9:
        return float("nan")
    cos = float(np.dot(ba, bc) / (na * nc))
    cos = min(1.0, max(-1.0, cos))
    return math.degrees(math.acos(cos))


def vector_angle_deg(v: ArrayLike, w: ArrayLike) -> float:
    """Unsigned angle between two vectors, degrees."""
    a = _as_vec(v)
    b = _as_vec(w)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    cos = float(np.dot(a, b) / (na * nb))
    cos = min(1.0, max(-1.0, cos))
    return math.degrees(math.acos(cos))


def segment_elevation_deg(p_from: ArrayLike, p_to: ArrayLike, *, y_down: bool = True) -> float:
    """Angle of segment vs +X axis in the image plane.

    With y_down=True (OpenCV / MediaPipe image coords), +Y is downward.
    Returns degrees in (-180, 180].
    """
    a = _as_vec(p_from)
    b = _as_vec(p_to)
    dx = float(b[0] - a[0])
    dy = float(b[1] - a[1])
    if y_down:
        dy = -dy
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return float("nan")
    return math.degrees(math.atan2(dy, dx))


def wrap_angle_diff(a: float, b: float) -> float:
    """Smallest signed difference a-b in degrees, in (-180, 180]."""
    d = (a - b + 180.0) % 360.0 - 180.0
    return d if d != -180.0 else 180.0
