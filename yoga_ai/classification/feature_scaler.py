"""Optional StandardScaler fitted during Pipeline A. Identity if missing."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


def transform(scaler: StandardScaler | None, x: np.ndarray) -> np.ndarray:
    if scaler is None:
        return x
    x2 = x.reshape(1, -1) if x.ndim == 1 else x
    return scaler.transform(x2)
