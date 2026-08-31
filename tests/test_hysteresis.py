from yoga_ai.pose.smoothing import ClassificationHysteresis


def test_hysteresis_does_not_switch_on_one_frame():
    h = ClassificationHysteresis(min_hold_frames=5, min_confidence=0.5)
    pid, _, stable = h.update("virabhadrasana_ii", 0.9)
    assert pid == "virabhadrasana_ii"
    assert stable
    pid2, _, _ = h.update("trikonasana", 0.9)
    assert pid2 == "virabhadrasana_ii"
    for _ in range(3):
        pid2, _, _ = h.update("trikonasana", 0.9)
        assert pid2 == "virabhadrasana_ii"
    pid3, _, stable3 = h.update("trikonasana", 0.9)
    assert pid3 == "trikonasana"
    assert stable3
