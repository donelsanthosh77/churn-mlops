"""Stage 3 of the pipeline: score the model on the test set and apply the quality gate.

Writes reports/metrics.json, then exits with code 1 if ROC AUC is below the gate.

python -m churn.evaluate
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from churn.config import load_params
from churn.features import split_xy

METRICS_PATH = Path("reports/metrics.json")


def compute_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    """Threshold-free ROC AUC plus the decision metrics at the chosen threshold."""
    y_pred = proba >= threshold
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def main() -> int:
    params = load_params()
    eval_params = params["evaluate"]
    processed = Path(params["data"]["processed_dir"])
    X_test, y_test = split_xy(pd.read_csv(processed / "test.csv"))

    model = joblib.load("models/model.joblib")
    proba = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, proba, eval_params["threshold"])

    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print("evaluate:", " ".join(f"{k}={v}" for k, v in metrics.items()))

    # Quality gate: a model below the bar must not go further.
    if metrics["roc_auc"] < eval_params["min_roc_auc"]:
        print(
            f"GATE FAILED: roc_auc {metrics['roc_auc']} < min_roc_auc {eval_params['min_roc_auc']}",
            file=sys.stderr,
        )
        return 1
    print(f"gate passed: roc_auc {metrics['roc_auc']} >= {eval_params['min_roc_auc']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
