"""Statistics for model comparison."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def paired_bootstrap(
    y_true,
    proba_a,
    proba_b,
    metric: Callable = roc_auc_score,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Compare model b with model a on the same rows.

    Each resample draws rows with replacement and scores BOTH models on the SAME rows:
    that pairing removes the noise of "which customers happened to be in the sample".
    Returns the observed difference (b - a), its 95 % interval, and the share of
    resamples where b wins.
    """
    y_true, proba_a, proba_b = map(np.asarray, (y_true, proba_a, proba_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:  # ROC AUC needs both classes
            continue
        diffs.append(metric(y_true[idx], proba_b[idx]) - metric(y_true[idx], proba_a[idx]))
    diffs = np.asarray(diffs)
    return {
        "diff": float(metric(y_true, proba_b) - metric(y_true, proba_a)),
        "low": float(np.percentile(diffs, 2.5)),
        "high": float(np.percentile(diffs, 97.5)),
        "p_better": float((diffs > 0).mean()),
    }
