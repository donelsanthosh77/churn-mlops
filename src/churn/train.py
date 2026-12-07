"""Stage 2 of the pipeline: train the churn model.

Training only looks at the training set. The test set is kept for the evaluate stage.

python -m churn.train
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn.config import load_params
from churn.features import build_pipeline, split_xy

MODEL_PATH = Path("models/model.joblib")


def main() -> None:
    params = load_params()
    processed = Path(params["data"]["processed_dir"])
    X_train, y_train = split_xy(pd.read_csv(processed / "train.csv"))

    pipeline = build_pipeline(params["train"], params["seed"])

    # 5-fold cross-validation on the training set: the score to compare models with.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=params["seed"])
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="roc_auc")

    # Final model: fitted once on the whole training set.
    pipeline.fit(X_train, y_train)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"train: cv_roc_auc={cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")


if __name__ == "__main__":
    main()
