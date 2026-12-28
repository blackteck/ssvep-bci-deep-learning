"""Evaluation metrics for SSVEP-BCI classification."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_itr(
    num_classes: int,
    accuracy: float,
    window_sec: float,
    gaze_shift_sec: float = 0.50,
) -> float:
    """Compute Wolpaw Information Transfer Rate (ITR) in bits/minute.

    Args:
        num_classes: Number of BCI targets (e.g., 40).
        accuracy: Classification accuracy in [0, 1].
        window_sec: EEG stimulation window duration in seconds.
        gaze_shift_sec: Assumed gaze-shifting time between selections in seconds.
    """
    n = int(num_classes)
    p = float(accuracy)
    t_total = float(window_sec) + float(gaze_shift_sec)
    if t_total <= 0 or n <= 1:
        return 0.0

    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        bits = math.log2(n)
    else:
        bits = (
            math.log2(n)
            + p * math.log2(p)
            + (1.0 - p) * math.log2((1.0 - p) / (n - 1))
        )
    return max(0.0, bits * (60.0 / t_total))


def evaluate_predictions(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    num_classes: int = 40,
    window_sec: float = 1.0,
    gaze_shift_sec: float = 0.50,
) -> dict:
    """Compute accuracy, Macro-F1, Wolpaw ITR, and confusion matrix."""
    yt = np.asarray(list(y_true), dtype=np.int64)
    yp = np.asarray(list(y_pred), dtype=np.int64)
    acc = float(accuracy_score(yt, yp))
    f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    itr = compute_itr(num_classes, acc, window_sec, gaze_shift_sec)
    cm = confusion_matrix(yt, yp, labels=np.arange(num_classes))
    return {
        "accuracy": acc,
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1": round(f1, 4),
        "itr_bits_per_min": round(itr, 2),
        "num_samples": int(len(yt)),
        "confusion_matrix": cm,
    }
