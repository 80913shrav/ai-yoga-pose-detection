#!/usr/bin/env python
"""Pipeline A: train lightweight classifiers on geometric features. Compare and export the winner.

No RGB CNN. Requires features.jsonl produced without packing images into the model.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from yoga_ai.classification.model_loader import save_bundle
from yoga_ai.geometry.features import FEATURE_KEYS
from training._common import ROOT


def load_xy(path: Path):
    X, y, persons = [], [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            vec = row.get("feature_vector")
            if not vec or row.get("pose_id") is None:
                continue
            X.append(vec)
            y.append(row["pose_id"])
            persons.append(row.get("person_id") or row.get("path"))
    return np.asarray(X, dtype=np.float32), np.asarray(y), persons


def group_split(X, y, persons, test_frac, seed):
    """Keep all rows of the same person_id on one side when possible."""
    rng = np.random.RandomState(seed)
    groups = {}
    for i, p in enumerate(persons):
        groups.setdefault(p, []).append(i)
    keys = list(groups.keys())
    rng.shuffle(keys)
    n_test = max(1, int(len(keys) * test_frac))
    test_keys = set(keys[:n_test])
    test_idx, train_idx = [], []
    for k, idxs in groups.items():
        (test_idx if k in test_keys else train_idx).extend(idxs)
    if not train_idx or not test_idx:
        return train_test_split(X, y, test_size=test_frac, random_state=seed, stratify=y)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def models():
    rf = RandomForestClassifier(n_estimators=300, max_depth=18, n_jobs=-1, random_state=0)
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance")
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=0)
    out = {
        "random_forest": rf,
        "knn": knn,
        "mlp": mlp,
    }
    try:
        from xgboost import XGBClassifier

        out["xgboost"] = XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            tree_method="hist",
            n_jobs=-1,
            eval_metric="mlogloss",
        )
    except Exception as e:
        print("xgboost unavailable:", e)
    try:
        from lightgbm import LGBMClassifier

        out["lightgbm"] = LGBMClassifier(n_estimators=250, num_leaves=31, n_jobs=-1, random_state=0)
    except Exception as e:
        print("lightgbm unavailable:", e)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "pose_classifier.joblib")
    ap.add_argument("--report", type=Path, default=ROOT / "datasets" / "processed" / "classifier_compare.json")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    X, y_raw, persons = load_xy(args.features)
    if len(X) < 20:
        raise SystemExit(f"Need more feature rows (got {len(X)}). This script does not invent a trained model.")

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    Xtr, Xte, ytr, yte = group_split(X, y, persons, args.test_frac, args.seed)

    comparison = []
    winner = None
    winner_name = None
    winner_f1 = -1.0

    for name, clf in models().items():
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", clf),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        train_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = pipe.predict(Xte)
        infer_s = (time.perf_counter() - t1) / max(1, len(Xte))
        acc = float(accuracy_score(yte, pred))
        f1 = float(f1_score(yte, pred, average="macro"))
        rec = {
            "model": name,
            "macro_f1": f1,
            "accuracy": acc,
            "fit_seconds": train_s,
            "infer_seconds_per_row": infer_s,
        }
        comparison.append(rec)
        print(name, rec)
        # Prefer high F1; break ties toward faster CPU models (rf/knn/lgbm).
        speed_bonus = 0.01 if name in ("random_forest", "lightgbm", "knn") else 0.0
        score = f1 + speed_bonus
        if f1 > winner_f1 or (abs(f1 - winner_f1) < 1e-4 and score > winner_f1):
            winner_f1 = f1
            winner = pipe
            winner_name = name

    pred = winner.predict(Xte)
    report = {
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
        "classes": list(le.classes_),
        "feature_keys": FEATURE_KEYS,
        "comparison": comparison,
        "selected": winner_name,
        "selected_macro_f1": winner_f1,
        "classification_report": classification_report(yte, pred, target_names=list(le.classes_), zero_division=0),
        "split": "person-grouped when person_id present",
        "maturity": "prototype — not production-validated",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({k: v for k, v in report.items() if k != "classification_report"}, indent=2) + "\n\n" + report["classification_report"], encoding="utf-8")

    bundle = {
        "model": winner,
        "scaler": None,  # scaler lives inside the pipeline
        "classes": list(le.classes_),
        "label_encoder": le,
        "feature_keys": FEATURE_KEYS,
        "model_name": winner_name,
        "trained_on": "geometric features from MediaPipe landmarks (Pipeline A)",
        "contains_dataset_images": False,
    }
    # SklearnClassifier expects predict_proba on bundle['model'] — pipeline supports it if clf does.
    save_bundle(args.out, bundle)
    print(f"Selected {winner_name}  macro-F1={winner_f1:.3f}  saved {args.out}")
    print("This is not a production-validated model.")


if __name__ == "__main__":
    main()
