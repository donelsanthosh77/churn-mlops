"""Behavioural tests of the trained model: properties, not exact scores.

They use the small forest from conftest.py, trained on the first 2 000 clean customers,
and score the customers it never saw.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import recall_score, roc_auc_score

from churn.features import split_xy
from churn.prepare import clean


@pytest.fixture(scope="module")
def holdout(customers) -> pd.DataFrame:
    """Customers the model was not trained on."""
    return clean(customers).iloc[2000:].reset_index(drop=True)


def churn_proba(model, df: pd.DataFrame) -> np.ndarray:
    X, _ = split_xy(df)
    return model.predict_proba(X)[:, 1]


# --- Quality ---------------------------------------------------------------------------


def test_roc_auc_above_gate(model, holdout):
    assert roc_auc_score(holdout["churn"], churn_proba(model, holdout)) > 0.75


def test_beats_always_stay_baseline(model, holdout):
    accuracy = ((churn_proba(model, holdout) >= 0.5) == holdout["churn"]).mean()
    baseline = 1 - holdout["churn"].mean()  # always predict "stays"
    assert accuracy >= baseline


# --- Validity --------------------------------------------------------------------------


def test_one_probability_per_customer_in_0_1(model, holdout):
    proba = churn_proba(model, holdout)
    assert proba.shape == (len(holdout),)
    assert ((proba >= 0) & (proba <= 1)).all()


# --- Invariance ------------------------------------------------------------------------


def test_customer_id_does_not_change_predictions(model, holdout):
    renamed = holdout.assign(customer_id="X-" + holdout["customer_id"])
    # allclose: parallel trees can differ by 1e-16 between two calls, which is not a change.
    np.testing.assert_allclose(churn_proba(model, holdout), churn_proba(model, renamed))


# --- Direction -------------------------------------------------------------------------


def test_more_support_calls_raise_risk(model, holdout):
    more_calls = holdout.assign(support_calls=holdout["support_calls"] + 4)
    assert churn_proba(model, more_calls).mean() > churn_proba(model, holdout).mean()


def test_two_year_contract_lowers_risk(model, holdout):
    monthly = holdout.assign(contract="month-to-month")
    two_year = holdout.assign(contract="two-year")
    assert churn_proba(model, two_year).mean() < churn_proba(model, monthly).mean()


# --- Robustness ------------------------------------------------------------------------


def test_missing_total_charges_gives_valid_output(model, holdout):
    proba = churn_proba(model, holdout.assign(total_charges=np.nan))
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()


# --- Slices and fairness ---------------------------------------------------------------


def test_seniors_are_not_ranked_worse(model, holdout):
    """Slice test: the ROC AUC gap between seniors and others stays under 0.10."""
    proba = churn_proba(model, holdout)
    senior = holdout["is_senior"] == 1
    auc = {
        group: roc_auc_score(holdout.loc[mask, "churn"], proba[mask])
        for group, mask in {"senior": senior, "other": ~senior}.items()
    }
    assert abs(auc["senior"] - auc["other"]) < 0.10, auc


def test_equal_opportunity_for_seniors(model, holdout):
    """Churners are caught at a similar rate (recall) whether senior or not."""
    predicted = churn_proba(model, holdout) >= 0.5
    senior = (holdout["is_senior"] == 1).to_numpy()
    recall = {
        "senior": recall_score(holdout["churn"][senior], predicted[senior]),
        "other": recall_score(holdout["churn"][~senior], predicted[~senior]),
    }
    assert abs(recall["senior"] - recall["other"]) < 0.10, recall
