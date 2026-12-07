"""Hyperparameter search with Optuna, every trial tracked in MLflow.

The search only looks at the training set (cross-validation). It writes its best
configuration to reports/best_params.yaml; a human copies it into params.yaml.

python -m churn.tune --trials 20
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import mlflow
import optuna
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_score

from churn.config import load_params
from churn.features import build_pipeline, split_xy

BEST_PARAMS_PATH = Path("reports/best_params.yaml")


def suggest(trial: optuna.Trial) -> dict[str, Any]:
    """The search space: the algorithm is a choice too, each with its own hyperparameters."""
    model = trial.suggest_categorical("model", ["logistic_regression", "random_forest"])
    if model == "logistic_regression":
        hyper = {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
    else:
        hyper = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        }
    return {"model": model, model: hyper}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()

    params = load_params()
    seed = params["seed"]
    processed = Path(params["data"]["processed_dir"])
    X, y = split_xy(pd.read_csv(processed / "train.csv"))
    # Same folds for every trial, so scores are comparable.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("churn-tuning")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        train_params = suggest(trial)
        pipeline = build_pipeline(train_params, seed)
        score = cross_val_score(pipeline, X, y, cv=folds, scoring="roc_auc").mean()
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(trial.params)
            mlflow.log_metric("cv_roc_auc", score)
        print(f"trial {trial.number:2d}: cv_roc_auc={score:.4f} {trial.params}")
        return score

    # Seeded TPE sampler: the same search on every machine.
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    with mlflow.start_run(run_name="optuna-search"):
        study.optimize(objective, n_trials=args.trials)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_roc_auc", study.best_value)

    best = dict(study.best_params)
    model = best.pop("model")
    result = {"train": {"model": model, model: best}, "cv_roc_auc": round(study.best_value, 4)}
    BEST_PARAMS_PATH.parent.mkdir(exist_ok=True)
    BEST_PARAMS_PATH.write_text(yaml.safe_dump(result, sort_keys=False))
    print(f"best: cv_roc_auc={study.best_value:.4f} {study.best_params}")
    print(f"wrote {BEST_PARAMS_PATH} (copy it into params.yaml by hand if you adopt it)")


if __name__ == "__main__":
    main()
