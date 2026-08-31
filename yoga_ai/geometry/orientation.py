"""Segment and body-line orientations in the image plane."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from yoga_ai.geometry.angles import segment_elevation_deg, vector_angle_deg

ArrayLike = Sequence[float] | np.ndarray


def line_orientation_deg(p0: ArrayLike, p1: ArrayLike, *, y_down: bool = True) -> float:
    return segment_elevation_deg(p0, p1, y_down=y_down)


def deviation_from_horizontal_deg(p0: ArrayLike, p1: ArrayLike, *, y_down: bool = True) -> float:
    ang = line_orientation_deg(p0, p1, y_down=y_down)
    if not np.isfinite(ang):
        return float("nan")
    # Fold into [0, 90]: 0 means horizontal.
    a = abs(ang) % 180.0
    return min(a, 180.0 - a)


def deviation_from_vertical_deg(p0: ArrayLike, p1: ArrayLike, *, y_down: bool = True) -> float:
    ang = line_orientation_deg(p0, p1, y_down=y_down)
    if not np.isfinite(ang):
        return float("nan")
    a = abs(abs(ang) - 90.0)
    return min(a, 180.0 - a)


def collinearity_deg(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> float:
    """How far ABC is from a straight line (0 = collinear)."""
    from yoga_ai.geometry.angles import angle_at

    ang = angle_at(a, b, c)
    if not np.isfinite(ang):
        return float("nan")
    return abs(180.0 - ang)


def two_segment_alignment_deg(a0: ArrayLike, a1: ArrayLike, b0: ArrayLike, b1: ArrayLike) -> float:
    va = np.asarray(a1, dtype=np.float64).reshape(-1) - np.asarray(a0, dtype=np.float64).reshape(-1)
    vb = np.asarray(b1, dtype=np.float64).reshape(-1) - np.asarray(b0, dtype=np.float64).reshape(-1)
    return vector_angle_deg(va, vb)
