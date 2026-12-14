"""Shared test fixtures.

scope="session": expensive, read-only objects are built once for the whole test run.
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
import pytest

from churn.data import generate_customers
from churn.features import build_pipeline, split_xy
from churn.prepare import clean

# A small, fast forest: tests check behaviour, not model quality.
SMALL_FOREST = {
    "model": "random_forest",
    "random_forest": {"n_estimators": 30, "max_depth": 6, "min_samples_leaf": 5},
}


@pytest.fixture(scope="session")
def customers() -> pd.DataFrame:
    """A raw export of about 3 000 customers (with its duplicates and missing totals)."""
    return generate_customers(3000, seed=7)


@pytest.fixture(scope="session")
def model(customers):
    """A pipeline trained once on the first 2 000 clean customers."""
    X, y = split_xy(clean(customers).head(2000))
    return build_pipeline(SMALL_FOREST, seed=42).fit(X, y)


@pytest.fixture(scope="session")
def model_file(model, tmp_path_factory):
    """The model saved in a temporary folder with its metadata. Never touches models/."""
    folder = tmp_path_factory.mktemp("model")
    joblib.dump(model, folder / "model.joblib")
    (folder / "metadata.json").write_text(
        json.dumps({"version": "test", "seed": 42, "model": "random_forest"})
    )
    return folder / "model.joblib"
