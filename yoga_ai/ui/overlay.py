"""OpenCV overlay: skeleton, pose id, classification confidence, form score, corrections."""

from __future__ import annotations

import cv2
import numpy as np

from yoga_ai.pose.landmarks import POSE_CONNECTIONS
from yoga_ai.types import FrameResult, PersonPose

_GREEN = (80, 200, 120)
_RED = (60, 60, 220)
_WHITE = (240, 240, 240)
_YELLOW = (40, 200, 240)
_BG = (20, 20, 20)


def _xy(person: PersonPose, i: int, w: int, h: int) -> tuple[int, int]:
    lm = person.landmarks_image[i]
    return int(lm.x * w), int(lm.y * h)


def draw_skeleton(frame: np.ndarray, person: PersonPose) -> None:
    h, w = frame.shape[:2]
    for a, b in POSE_CONNECTIONS:
        if person.visibility(a) < 0.4 or person.visibility(b) < 0.4:
            continue
        cv2.line(frame, _xy(person, a, w, h), _xy(person, b, w, h), _GREEN, 2)
    for i, lm in enumerate(person.landmarks_image):
        if lm.visibility < 0.4:
            continue
        color = _GREEN if lm.visibility >= 0.6 else _YELLOW
        cv2.circle(frame, _xy(person, i, w, h), 3, color, -1)


def _panel(frame: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.55) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), _BG, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def render(frame: np.ndarray, result: FrameResult) -> np.ndarray:
    out = frame.copy()
    if result.person is not None:
        draw_skeleton(out, result.person)

    h, w = out.shape[:2]
    _panel(out, 12, 12, min(520, w - 24), 210)
    cls = result.classification
    form = result.form

    cv2.putText(out, f"Pose: {cls.display_name}", (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.75, _WHITE, 2)
    cv2.putText(
        out,
        f"Classification confidence: {cls.confidence * 100:.0f}%",
        (24, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        _YELLOW,
        2,
    )
    if form and form.overall_score is not None:
        cv2.putText(
            out,
            f"Form score: {form.overall_score:.0f}/100",
            (24, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            _WHITE,
            2,
        )
    elif form:
        cv2.putText(out, "Form score: withheld", (24, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _YELLOW, 2)
    else:
        cv2.putText(out, "Form score: --", (24, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _WHITE, 2)

    verdict = form.verdict if form else "—"
    vcolor = _GREEN if verdict == "GOOD FORM" else _RED
    if verdict in ("UNABLE TO EVALUATE", "UNKNOWN POSE", "—"):
        vcolor = _YELLOW
    cv2.putText(out, verdict, (24, 142), cv2.FONT_HERSHEY_SIMPLEX, 0.7, vcolor, 2)
    cv2.putText(out, f"FPS {result.fps:.0f}  people={result.person_count}", (24, 174), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1)
    cv2.putText(
        out,
        "Not medical advice. Geometry vs reference ranges only.",
        (24, 202),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (180, 180, 180),
        1,
    )

    if form:
        y0 = 236
        _panel(out, 12, y0, min(560, w - 24), 28 + 22 * min(8, len(form.parameters)))
        yy = y0 + 22
        for p in form.parameters[:8]:
            mark = "OK" if p.status == "ok" else ("--" if p.status == "unavailable" else "X")
            color = _GREEN if mark == "OK" else (_YELLOW if mark == "--" else _RED)
            meas = f"{p.measured:.0f}{p.unit}" if p.measured is not None and p.unit == "deg" else (
                f"{p.measured:.2f}" if p.measured is not None else "n/a"
            )
            sc = f"{p.score:.0f}" if p.score is not None else "--"
            cv2.putText(
                out,
                f"{mark}  {p.name}: {meas}  ({sc})",
                (24, yy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )
            yy += 22

        if form.corrections:
            cy = h - 28 * min(4, len(form.corrections)) - 20
            _panel(out, 12, cy, w - 24, h - cy - 8)
            yy = cy + 24
            cv2.putText(out, "Correction:", (24, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _WHITE, 2)
            yy += 26
            for msg in form.corrections[:3]:
                cv2.putText(out, _wrap(msg, 70), (24, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.48, _YELLOW, 1)
                yy += 24

    return out


def _wrap(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"
