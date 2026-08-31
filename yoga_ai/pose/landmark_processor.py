"""Landmark validation, primary-person selection, and coordinate helpers."""

from __future__ import annotations

from yoga_ai.pose.landmarks import CORE_BODY, DEFAULT_VISIBILITY_MIN, LM
from yoga_ai.types import Landmark, PersonPose


def is_reliable(lm: Landmark, min_vis: float = DEFAULT_VISIBILITY_MIN) -> bool:
    return lm.visibility >= min_vis and lm.presence >= min_vis


def min_visibility(person: PersonPose, indices: tuple[int, ...] | list[int]) -> float:
    if not indices:
        return 0.0
    return min(person.visibility(i) for i in indices)


def core_ok(person: PersonPose, min_vis: float = DEFAULT_VISIBILITY_MIN) -> bool:
    return min_visibility(person, CORE_BODY) >= min_vis


def bbox_area(person: PersonPose) -> float:
    xs = [lm.x for lm in person.landmarks_image if lm.visibility > 0.1]
    ys = [lm.y for lm in person.landmarks_image if lm.visibility > 0.1]
    if len(xs) < 4:
        return 0.0
    return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))


def centrality(person: PersonPose) -> float:
    """1.0 if hip midpoint is at image center (normalized coords ~0.5, 0.5)."""
    lh = person.landmarks_image[LM.LEFT_HIP]
    rh = person.landmarks_image[LM.RIGHT_HIP]
    mx = 0.5 * (lh.x + rh.x)
    my = 0.5 * (lh.y + rh.y)
    dist = ((mx - 0.5) ** 2 + (my - 0.5) ** 2) ** 0.5
    return max(0.0, 1.0 - dist / 0.75)


def mean_visibility(person: PersonPose) -> float:
    vis = [lm.visibility for lm in person.landmarks_image]
    return sum(vis) / max(1, len(vis))


def select_primary(people: list[PersonPose]) -> PersonPose | None:
    """Prefer the largest, most visible, most central person. Single-person first."""
    if not people:
        return None
    scored = []
    for p in people:
        if not core_ok(p, min_vis=0.25):
            continue
        score = bbox_area(p) * (0.4 + 0.6 * mean_visibility(p)) * (0.5 + 0.5 * centrality(p))
        scored.append((score, p))
    if not scored:
        return people[0]
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[0][1]


def landmark_to_list(person: PersonPose, world: bool = False) -> list[dict]:
    src = person.landmarks_world if world and person.landmarks_world else person.landmarks_image
    out = []
    for i, lm in enumerate(src or []):
        out.append(
            {
                "index": i,
                "x": lm.x,
                "y": lm.y,
                "z": lm.z,
                "visibility": lm.visibility,
                "presence": lm.presence,
            }
        )
    return out
