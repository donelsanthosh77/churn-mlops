"""Tests for the data generator, the data contract, preparation and the model file."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pandera.errors as pe
import pytest

from churn.data import generate_customers
from churn.features import FEATURES, split_xy
from churn.prepare import clean, split
from churn.schema import RAW_SCHEMA, BatchError, check_batch, quarantine

# --- Generator -------------------------------------------------------------------------


def test_generator_is_deterministic():
    pd.testing.assert_frame_equal(generate_customers(500, seed=3), generate_customers(500, seed=3))


def test_different_seeds_give_different_data():
    assert not generate_customers(500, seed=1).equals(generate_customers(500, seed=2))


def test_churn_rate_is_realistic(customers):
    assert 0.15 < customers["churn"].mean() < 0.40


def test_raw_export_contains_duplicates(customers):
    assert customers["customer_id"].duplicated().any()


def test_missing_totals_only_for_new_customers(customers):
    missing = customers[customers["total_charges"].isna()]
    assert len(missing) > 0
    assert (missing["tenure_months"] == 0).all()


# --- Data contract ---------------------------------------------------------------------


def test_contract_accepts_clean_data(customers):
    RAW_SCHEMA.validate(clean(customers), lazy=True)


def test_contract_rejects_duplicate_ids(customers):
    with pytest.raises(pe.SchemaErrors):
        RAW_SCHEMA.validate(customers, lazy=True)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("contract", "weekly"),
        ("tenure_months", -2),
        ("monthly_charges", 900.0),
        ("is_senior", 2),
        ("support_calls", -1),
    ],
)
def test_contract_rejects_bad_values(customers, column, bad_value):
    df = clean(customers).astype({column: object})
    df.loc[0, column] = bad_value
    with pytest.raises(pe.SchemaErrors):
        RAW_SCHEMA.validate(df, lazy=True)


def test_contract_rejects_inconsistent_total(customers):
    df = clean(customers)
    row = df.index[df["tenure_months"] > 0][0]
    df.loc[row, "total_charges"] = df.loc[row, "tenure_months"] * df.loc[row, "monthly_charges"] * 3
    with pytest.raises(pe.SchemaErrors):
        RAW_SCHEMA.validate(df, lazy=True)


def test_contract_rejects_unexpected_column(customers):
    # Exercise 2: strict=True means a new CRM column cannot sneak in.
    with pytest.raises(pe.SchemaErrors):
        RAW_SCHEMA.validate(clean(customers).assign(discount=0.1), lazy=True)


# --- Preparation -----------------------------------------------------------------------


def test_clean_removes_duplicates(customers):
    cleaned = clean(customers)
    assert cleaned["customer_id"].is_unique
    assert len(cleaned) == customers["customer_id"].nunique()


def test_split_is_stratified_without_overlap(customers):
    train, test = split(clean(customers), test_size=0.2, seed=42)
    assert set(train["customer_id"]).isdisjoint(test["customer_id"])
    assert abs(train["churn"].mean() - test["churn"].mean()) < 0.01


# --- Scoring-time checks ---------------------------------------------------------------


def test_quarantine_sets_bad_rows_aside_with_a_reason():
    week = generate_customers(300, seed=21, duplicates=False).drop(columns="churn")
    week = week.astype({"contract": object})
    week.loc[5, "contract"] = "weekly"
    week.loc[9, "monthly_charges"] = 900.0
    valid, invalid = quarantine(week[["customer_id", *FEATURES]])
    assert (len(valid), len(invalid)) == (298, 2)
    assert sorted(invalid.index) == [5, 9]
    assert invalid["reason"].str.len().gt(0).all()


def test_quarantine_reports_a_row_level_rule_once():
    week = generate_customers(300, seed=21, duplicates=False).drop(columns="churn")
    week.loc[9, "total_charges"] = 99_999.0  # impossible for this tenure and price
    _, invalid = quarantine(week[["customer_id", *FEATURES]])
    assert invalid["reason"].tolist() == [
        "row: total_charges inconsistent with tenure_months x monthly_charges"
    ]


def test_check_batch_rejects_truncated_export():
    week = generate_customers(300, seed=21, duplicates=False)
    with pytest.raises(BatchError):
        check_batch(week.head(10))


def test_check_batch_rejects_empty_column():
    week = generate_customers(300, seed=21, duplicates=False)
    with pytest.raises(BatchError):
        check_batch(week.assign(support_calls=np.nan))


# --- Model -----------------------------------------------------------------------------


def test_model_returns_probabilities(model, customers):
    X, _ = split_xy(clean(customers).tail(200))
    proba = model.predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_model_file_reloads_with_same_predictions(model, model_file, customers):
    X, _ = split_xy(clean(customers).tail(200))
    reloaded = joblib.load(model_file)
    np.testing.assert_allclose(reloaded.predict_proba(X), model.predict_proba(X))
    metadata = json.loads((model_file.parent / "metadata.json").read_text())
    assert metadata["seed"] == 42
