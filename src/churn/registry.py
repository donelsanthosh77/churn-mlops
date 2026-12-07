"""Model registry: register, promote with evidence, export, roll back.

python -m churn.registry register
python -m churn.registry promote [--data CSV] [--min-delta 0.0] [--bootstrap]
python -m churn.registry export [--alias champion] [--out models/champion]
python -m churn.registry alias champion 1        # rollback: one command
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import roc_auc_score

from churn.config import load_params
from churn.features import split_xy
from churn.stats import paired_bootstrap


def client_and_name() -> tuple[MlflowClient, str]:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return MlflowClient(), load_params()["mlflow"]["model_name"]


def version_of(client: MlflowClient, name: str, alias: str):
    """The model version behind an alias, or None if the alias is not set."""
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def register(_: argparse.Namespace) -> None:
    """New version from the model the pipeline just trained; it becomes @challenger."""
    client, name = client_and_name()
    metadata = json.loads(Path("models/metadata.json").read_text())
    metrics = json.loads(Path("reports/metrics.json").read_text())
    version = mlflow.register_model(metadata["model_uri"], name).version
    for key, value in metrics.items():
        client.set_model_version_tag(name, version, f"test_{key}", str(value))
    client.set_model_version_tag(name, version, "git_commit", git_commit())
    client.set_registered_model_alias(name, "challenger", version)
    print(f"registered {name} version {version} as @challenger")


def roc_auc_on(name: str, version: str, X, y):
    proba = mlflow.sklearn.load_model(f"models:/{name}/{version}").predict_proba(X)[:, 1]
    return roc_auc_score(y, proba), proba


def promote(args: argparse.Namespace) -> None:
    """Move @champion to the challenger only if the evidence says it is better."""
    client, name = client_and_name()
    challenger = version_of(client, name, "challenger")
    if challenger is None:
        raise SystemExit("no @challenger version: run 'register' first")
    champion = version_of(client, name, "champion")
    if champion is None:
        client.set_registered_model_alias(name, "champion", challenger.version)
        print(f"no champion yet: version {challenger.version} becomes @champion")
        return
    if champion.version == challenger.version:
        print(f"version {champion.version} is already @champion: nothing to do")
        return

    # Both models scored on the SAME data, so the comparison is fair.
    X, y = split_xy(pd.read_csv(args.data))
    auc_champ, p_champ = roc_auc_on(name, champion.version, X, y)
    auc_chall, p_chall = roc_auc_on(name, challenger.version, X, y)
    print(f"champion   v{champion.version}: roc_auc={auc_champ:.4f}")
    print(f"challenger v{challenger.version}: roc_auc={auc_chall:.4f}")

    if args.bootstrap:
        result = paired_bootstrap(y, p_champ, p_chall)
        print(
            f"difference {result['diff']:+.4f}, 95% interval "
            f"[{result['low']:+.4f}, {result['high']:+.4f}], "
            f"P(challenger better) {result['p_better']:.3f}"
        )
        wins = result["low"] > args.min_delta  # even the pessimistic case beats the margin
    else:
        wins = auc_chall - auc_champ >= args.min_delta

    if not wins:
        print(f"KEPT: version {champion.version} stays @champion")
        return
    client.set_registered_model_alias(name, "champion", challenger.version)
    client.set_model_version_tag(name, champion.version, "replaced_by", challenger.version)
    print(f"PROMOTED: version {challenger.version} is now @champion")


def export(args: argparse.Namespace) -> None:
    """Write the aliased model and its metadata to a folder, for the serving image."""
    client, name = client_and_name()
    version = version_of(client, name, args.alias)
    if version is None:
        raise SystemExit(f"no @{args.alias} version")
    model = mlflow.sklearn.load_model(f"models:/{name}@{args.alias}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    metadata = {
        "name": name,
        "version": version.version,
        "alias": args.alias,
        "run_id": version.run_id,
        "tags": version.tags,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"exported {name} v{version.version} (@{args.alias}) to {out}")


def set_alias(args: argparse.Namespace) -> None:
    """Point any alias at any version. Rolling back is this one command."""
    client, name = client_and_name()
    previous = version_of(client, name, args.alias)
    client.set_registered_model_alias(name, args.alias, args.version)
    was = f"version {previous.version}" if previous else "unset"
    print(f"@{args.alias} now points to version {args.version} (was {was})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Model registry commands")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("register", help="register the last trained model as @challenger")

    p = sub.add_parser("promote", help="promote @challenger if it beats @champion")
    p.add_argument("--data", default="data/processed/test.csv")
    p.add_argument("--min-delta", type=float, default=0.0)
    p.add_argument("--bootstrap", action="store_true", help="require a 95%% interval win")

    p = sub.add_parser("export", help="write a model and its metadata to a folder")
    p.add_argument("--alias", default="champion")
    p.add_argument("--out", default="models/champion")

    p = sub.add_parser("alias", help="move an alias to a version (rollback)")
    p.add_argument("alias")
    p.add_argument("version")

    args = parser.parse_args()
    commands = {"register": register, "promote": promote, "export": export, "alias": set_alias}
    commands[args.command](args)


if __name__ == "__main__":
    main()
