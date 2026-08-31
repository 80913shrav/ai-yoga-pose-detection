#!/usr/bin/env python
"""Evaluate a saved Pipeline A classifier: accuracy, macro-F1, top-3, confusion matrix."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from yoga_ai.classification.model_loader import load_bundle
from training._common import ROOT, write_json
from training.train_classifier import load_xy


def topk(model, X, y, k=3) -> float:
    if not hasattr(model, "predict_proba"):
        return float("nan")
    proba = model.predict_proba(X)
    classes = model.classes_ if hasattr(model, "classes_") else None
    # Pipeline
    clf = model
    if hasattr(model, "named_steps"):
        clf = model.named_steps["clf"]
        classes = clf.classes_
        proba = model.predict_proba(X)
    hits = 0
    for i, row in enumerate(proba):
        idx = np.argsort(row)[::-1][:k]
        mapped = [classes[j] for j in idx]
        if y[i] in mapped:
            hits += 1
    return hits / max(1, len(y))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "pose_classifier.joblib")
    ap.add_argument("--out", type=Path, default=ROOT / "datasets" / "processed" / "eval_classifier.json")
    args = ap.parse_args()
    bundle = load_bundle(args.model)
    if bundle is None:
        raise SystemExit("No classifier bundle. Train first; do not invent metrics.")
    X, y, _ = load_xy(args.features)
    model = bundle["model"]
    classes = list(bundle["classes"])
    # encode y to match
    pred = model.predict(X)
    # pred may be int labels
    if pred.dtype.kind in "iu":
        pred_names = [classes[int(i)] for i in pred]
    else:
        pred_names = [str(p) for p in pred]
    acc = float(accuracy_score(y, pred_names))
    f1 = float(f1_score(y, pred_names, average="macro", zero_division=0))
    prec = float(precision_score(y, pred_names, average="macro", zero_division=0))
    rec = float(recall_score(y, pred_names, average="macro", zero_division=0))
    labels = sorted(set(y) | set(pred_names))
    cm = confusion_matrix(y, pred_names, labels=labels).tolist()
    report = {
        "n": int(len(y)),
        "accuracy": acc,
        "macro_f1": f1,
        "macro_precision": prec,
        "macro_recall": rec,
        "top3_accuracy": topk(model, X, y, 3) if hasattr(model, "predict_proba") else None,
        "labels": labels,
        "confusion_matrix": cm,
        "note": "If this file is the training set, numbers are not a generalization estimate.",
    }
    write_json(args.out, report)
    print(json.dumps({k: report[k] for k in ("n", "accuracy", "macro_f1", "macro_precision", "macro_recall")}, indent=2))


if __name__ == "__main__":
    main()
