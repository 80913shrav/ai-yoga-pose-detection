from yoga_ai.geometry.distances import euclidean, safe_ratio
from yoga_ai.geometry.orientation import deviation_from_horizontal_deg, deviation_from_vertical_deg


def test_euclidean():
    assert euclidean((0, 0), (3, 4)) == 5.0


def test_safe_ratio_scale_invariance():
    a = safe_ratio(10.0, 20.0)
    b = safe_ratio(100.0, 200.0)
    assert a == b == 0.5


def test_safe_ratio_zero_denom():
    import math

    assert math.isnan(safe_ratio(1.0, 0.0))


def test_horizontal_line():
    assert deviation_from_horizontal_deg((0, 0.5), (1, 0.5), y_down=True) == 0.0


def test_vertical_line():
    d = deviation_from_vertical_deg((0.5, 1.0), (0.5, 0.0), y_down=True)
    assert d < 1.0
