"""Unit tests for joint angles."""

import math

import numpy as np
import pytest

from yoga_ai.geometry.angles import angle_at, wrap_angle_diff


def test_right_angle():
    assert angle_at((1, 0), (0, 0), (0, 1)) == pytest.approx(90.0, abs=1e-6)


def test_straight_line():
    assert angle_at((1, 0), (0, 0), (-1, 0)) == pytest.approx(180.0, abs=1e-6)


def test_3d_same_as_2d_when_z_zero():
    a2 = angle_at((1, 0), (0, 0), (0, 1))
    a3 = angle_at((1, 0, 0), (0, 0, 0), (0, 1, 0))
    assert a2 == pytest.approx(a3)


def test_degenerate_returns_nan():
    assert math.isnan(angle_at((0, 0), (0, 0), (1, 0)))


def test_wrap_angle_diff():
    assert wrap_angle_diff(10, 350) == pytest.approx(20.0)
