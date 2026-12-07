"""Stage 2 of the pipeline: train the churn model and track the run with MLflow.

Training only looks at the training set. The test set is kept for the evaluate stage.

python -m churn.train
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn.config import load_params
from churn.features import build_pipeline, split_xy

MODEL_PATH = Path("models/model.joblib")
METADATA_PATH = Path("models/metadata.json")
# Types skops refuses to load unless declared trusted: our own transformer, and the tree
# storage of random forests. Both come from our own training, so we trust them.
TRUSTED_TYPES = ["churn.features.RatioFeatures", "sklearn.tree._tree.Tree"]


def git_commit() -> str:
    """The current commit, so every run can be traced back to its code."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def setup_mlflow(experiment: str) -> None:
    # Use an absolute MLFLOW_TRACKING_URI so DVC experiments share one database.
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment)  # created on first use


def main() -> None:
    params = load_params()
    train_params = params["train"]
    model_name = train_params["model"]
    processed = Path(params["data"]["processed_dir"])
    train_df = pd.read_csv(processed / "train.csv")
    X_train, y_train = split_xy(train_df)

    setup_mlflow(params["mlflow"]["experiment"])
    with mlflow.start_run(run_name=model_name) as run:
        # Same names as in params.yaml, so a run can be traced back to its configuration.
        mlflow.log_params({"model": model_name, "seed": params["seed"]})
        mlflow.log_params(train_params.get(model_name, {}))
        mlflow.set_tags({"git_commit": git_commit(), "stage": "train"})
        # The dataset's digest and schema, not the data itself.
        mlflow.log_input(mlflow.data.from_pandas(train_df, name="train"), context="training")

        pipeline = build_pipeline(train_params, params["seed"])
        # 5-fold cross-validation on the training set: the score to compare models with.
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=params["seed"])
        cv = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="roc_auc").mean()
        mlflow.log_metric("cv_roc_auc", cv)

        # Final model: fitted once on the whole training set.
        pipeline.fit(X_train, y_train)
        signature = infer_signature(X_train, pipeline.predict_proba(X_train)[:, 1])
        logged = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,  # input columns and types, output
            input_example=X_train.head(3),
            skops_trusted_types=TRUSTED_TYPES,
        )

        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH)
        metadata = {
            "run_id": run.info.run_id,
            "model_uri": logged.model_uri,
            "model": model_name,
            "cv_roc_auc": round(float(cv), 4),
            "train_rows": len(train_df),
            "git_commit": git_commit(),
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"train: {model_name} cv_roc_auc={cv:.4f} run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
