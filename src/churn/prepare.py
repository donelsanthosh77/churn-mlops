"""Stage 1 of the pipeline: clean the raw data and split it.

python -m churn.prepare
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import load_params
from churn.schema import RAW_SCHEMA


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate customers (the same id exported twice by the CRM)."""
    # A duplicate could land in both train and test, inflating metrics.
    return df.drop_duplicates(subset="customer_id").reset_index(drop=True)


def split(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split: train and test keep the same churn rate."""
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=df["churn"])


def main() -> None:
    params = load_params()  # every path and value comes from params.yaml
    raw = pd.read_csv(params["data"]["raw_path"])
    # Training fails fast: any invalid row stops the pipeline.
    # lazy=True reports every problem at once.
    df = RAW_SCHEMA.validate(clean(raw), lazy=True)
    train, test = split(df, params["data"]["test_size"], params["seed"])

    out = Path(params["data"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)  # no spurious index column
    test.to_csv(out / "test.csv", index=False)
    print(f"prepare: {len(raw)} raw rows, train {len(train)}, test {len(test)}")


if __name__ == "__main__":
    main()
