"""Weighted overall form score. Distinct from classification confidence."""

from __future__ import annotations

from yoga_ai.types import ParameterScore


def overall_score(parameters: list[ParameterScore]) -> float | None:
    usable = [p for p in parameters if p.score is not None]
    if not usable:
        return None
    wsum = sum(p.weight for p in usable)
    if wsum <= 0:
        return None
    return float(sum(p.score * p.weight for p in usable) / wsum)


def verdict(score: float | None, n_errors: int, n_unavailable: int, n_total: int, evaluability: str) -> str:
    if evaluability == "D":
        return "UNABLE TO EVALUATE"
    if n_total == 0:
        return "UNABLE TO EVALUATE"
    if n_unavailable >= max(1, int(0.6 * n_total)):
        return "UNABLE TO EVALUATE"
    if score is None:
        return "UNABLE TO EVALUATE"
    if n_errors == 0 and score >= 85:
        return "GOOD FORM"
    return "NEEDS CORRECTION"
