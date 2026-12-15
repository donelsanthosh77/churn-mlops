"""Data contract for the raw CRM export, enforced with pandera."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from churn.data import CONTRACTS, INTERNET_SERVICES, PAYMENT_METHODS

# Contract for the training data (the label `churn` is required).
RAW_SCHEMA = pa.DataFrameSchema(
    columns={
        "customer_id": pa.Column(str, unique=True),
        "tenure_months": pa.Column(int, pa.Check.in_range(0, 72)),
        "monthly_charges": pa.Column(float, pa.Check.in_range(0, 500)),
        # The only column allowed to be empty: new customers are not billed yet.
        "total_charges": pa.Column(float, pa.Check.ge(0), nullable=True),
        "contract": pa.Column(str, pa.Check.isin(CONTRACTS)),
        "payment_method": pa.Column(str, pa.Check.isin(PAYMENT_METHODS)),
        "internet_service": pa.Column(str, pa.Check.isin(INTERNET_SERVICES)),
        "support_calls": pa.Column(int, pa.Check.ge(0)),
        "is_senior": pa.Column(int, pa.Check.isin([0, 1])),
        "churn": pa.Column(int, pa.Check.isin([0, 1])),
    },
    # Row-level rule: total charges may not exceed tenure x price
    # by more than 10 % (+1 for rounding).
    # Missing totals are allowed.
    checks=pa.Check(
        lambda df: (
            df["total_charges"].isna()
            | (df["total_charges"] <= df["tenure_months"] * df["monthly_charges"] * 1.10 + 1.0)
        ),
        error="total_charges inconsistent with tenure_months x monthly_charges",
    ),
    name="raw_customers",
    coerce=True,  # "14" read as text becomes 14; unconvertible values are reported
    strict=True,  # unexpected columns are an error
)

# Same contract for customers to score: no label yet.
SCORING_SCHEMA = RAW_SCHEMA.remove_columns(["churn"]).set_name("scoring_customers")


class BatchError(ValueError):
    """The whole batch is unusable. Stop; do not quarantine row by row."""


def check_batch(df: pd.DataFrame, min_rows: int = 100, max_missing: float = 0.05) -> None:
    """File-level checks that a row schema cannot express."""
    if len(df) < min_rows:
        raise BatchError(f"only {len(df)} rows (minimum {min_rows}): incomplete export?")
    missing = df.drop(columns=["total_charges"], errors="ignore").isna().mean()
    too_empty = missing[missing > max_missing]
    if not too_empty.empty:
        raise BatchError(f"columns too empty: {too_empty.round(3).to_dict()}")


def quarantine(
    df: pd.DataFrame, schema: pa.DataFrameSchema = SCORING_SCHEMA
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a batch into (valid rows, invalid rows with a `reason` column)."""
    try:
        return schema.validate(df, lazy=True), df.iloc[0:0].assign(reason=pd.Series(dtype=str))
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
        # Failures without a row index concern the table itself (e.g. a missing column).
        # No row can be fixed alone, so re-raise and stop the run.
        if cases["index"].isna().any():
            raise
        cases = cases.assign(index=cases["index"].astype(int))
        # One readable label per failing rule, e.g. "contract: isin([...])" or "row: ...".
        # A row-level rule is reported once per column: name it "row" to keep a single reason.
        column = cases["column"].where(cases["schema_context"] == "Column", "row").fillna("row")
        label = column + ": " + cases["check"].astype(str)
        reasons = label.groupby(cases["index"]).agg(lambda s: "; ".join(sorted(set(s))))
        invalid = df.loc[reasons.index].assign(reason=reasons.to_numpy())
        valid = schema.validate(df.drop(index=reasons.index), lazy=True)
        return valid, invalid
