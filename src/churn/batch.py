"""Score a weekly CRM export in batch: check the file, quarantine bad rows, rank the rest.

python -m churn.batch --input data/production/week.csv --output reports/scores.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from churn.features import FEATURES
from churn.schema import check_batch, quarantine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quarantine", type=Path, default=Path("reports/quarantine.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/champion/model.joblib"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    check_batch(df)  # a broken export stops here: BatchError, nothing is scored
    valid, invalid = quarantine(df[["customer_id", *FEATURES]])

    model = joblib.load(args.model)
    meta_path = args.model.parent / "metadata.json"
    version = (
        json.loads(meta_path.read_text()).get("version", "unknown")
        if meta_path.exists()
        else "unknown"
    )
    scores = pd.DataFrame(
        {
            "customer_id": valid["customer_id"],
            "churn_probability": model.predict_proba(valid[FEATURES])[:, 1].round(4),
            "model_version": version,
        }
    ).sort_values("churn_probability", ascending=False)  # call the riskiest first

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output, index=False)
    invalid.to_csv(args.quarantine, index=False)
    print(
        f"batch: {len(scores)} scored ({args.output}), "
        f"{len(invalid)} quarantined ({args.quarantine})"
    )


if __name__ == "__main__":
    main()
