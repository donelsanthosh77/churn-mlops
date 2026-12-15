"""Property-based tests with Hypothesis.

Instead of a few hand-written examples, Hypothesis generates hundreds of inputs that
respect a specification and looks for one that breaks a property. When it finds one, it
shrinks it to the simplest failing example.

The file is written on Day 1 (Lab 1.3): the properties of the API (Lab 3.1) and of the
drift metric (Lab 4.2) are skipped until those modules exist, then run automatically.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from churn.data import CONTRACTS, INTERNET_SERVICES, PAYMENT_METHODS
from churn.features import FEATURES, RatioFeatures

# The specification of a valid customer, as a Hypothesis strategy: every generated
# dictionary respects the data contract (ranges, categories, optional total).
valid_customers = st.fixed_dictionaries(
    {
        "tenure_months": st.integers(0, 72),
        "monthly_charges": st.floats(0.01, 500, allow_nan=False),
        "total_charges": st.one_of(st.none(), st.floats(0, 40_000, allow_nan=False)),
        "contract": st.sampled_from(CONTRACTS),
        "payment_method": st.sampled_from(PAYMENT_METHODS),
        "internet_service": st.sampled_from(INTERNET_SERVICES),
        "support_calls": st.integers(0, 100),
        "is_senior": st.sampled_from([0, 1]),
    }
)


# @given: Hypothesis calls the test many times with generated batches of 1 to 20.
@given(st.lists(valid_customers, min_size=1, max_size=20))
@settings(max_examples=100, deadline=None)
def test_ratio_features_never_produce_nan_or_infinity(customers):
    # The property: whatever the valid inputs, the engineered features are finite numbers.
    out = RatioFeatures().transform(pd.DataFrame(customers)[FEATURES])
    values = out[["total_charges", "avg_monthly_spend", "calls_per_year"]].to_numpy(float)
    assert np.isfinite(values).all()


@given(customer=valid_customers)
@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_any_valid_customer_gets_a_valid_probability(model_file, customer):
    api = pytest.importorskip("churn.api")  # skipped until Lab 3.1
    from fastapi.testclient import TestClient

    # The property: any valid customer gets a 200 and a probability between 0 and 1.
    with TestClient(api.create_app(model_path=model_file)) as client:
        response = client.post("/predict", json={"customers": [customer]})
    assert response.status_code == 200
    assert 0.0 <= response.json()["predictions"][0]["churn_probability"] <= 1.0


@given(st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=20, max_size=300))
@settings(max_examples=100, deadline=None)
def test_psi_is_never_negative_and_zero_against_itself(values):
    psi_numeric = pytest.importorskip("churn.monitoring").psi_numeric  # skipped until Lab 4.2
    # Two properties of PSI: zero for identical samples, never negative otherwise.
    series = pd.Series(values)
    assert psi_numeric(series, series) < 1e-6
    assert psi_numeric(series, series.sample(frac=1.0, replace=True, random_state=0)) >= 0
