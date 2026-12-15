"""Tests for the prediction service, using the small model from conftest.py."""

from __future__ import annotations

import json

import joblib
import pytest
from fastapi.testclient import TestClient

from churn.api import create_app

CUSTOMER = {
    "customer_id": "C1",
    "tenure_months": 2,
    "monthly_charges": 95.0,
    "total_charges": 190.0,
    "contract": "month-to-month",
    "payment_method": "electronic-check",
    "internet_service": "fiber",
    "support_calls": 4,
    "is_senior": 0,
}
LOYAL = {
    **CUSTOMER,
    "customer_id": "C2",
    "tenure_months": 60,
    "total_charges": 5700.0,
    "contract": "two-year",
    "support_calls": 0,
}


@pytest.fixture
def client(model_file):
    with TestClient(create_app(model_path=model_file)) as c:  # "with" runs the lifespan
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_endpoint_reports_the_version(client):
    assert client.get("/model").json()["version"] == "test"


def test_predict_returns_one_probability_per_customer(client):
    response = client.post("/predict", json={"customers": [CUSTOMER, LOYAL]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "test"
    assert [p["customer_id"] for p in body["predictions"]] == ["C1", "C2"]  # same order
    assert all(0 <= p["churn_probability"] <= 1 for p in body["predictions"])


def test_total_charges_is_optional(client):
    absent = {k: v for k, v in CUSTOMER.items() if k != "total_charges"}
    assert client.post("/predict", json={"customers": [absent]}).status_code == 200
    null = {**CUSTOMER, "total_charges": None}
    assert client.post("/predict", json={"customers": [null]}).status_code == 200


@pytest.mark.parametrize(
    "change",
    [
        {"tenure_months": -1},
        {"contract": "weekly"},
        {"is_senior": 5},
        {"discount": 0.1},  # unknown field
    ],
)
def test_invalid_input_is_rejected(client, change):
    response = client.post("/predict", json={"customers": [{**CUSTOMER, **change}]})
    assert response.status_code == 422


def test_empty_batch_is_rejected(client):
    assert client.post("/predict", json={"customers": []}).status_code == 422


def test_metrics_are_exposed(client):
    client.post("/predict", json={"customers": [CUSTOMER]})
    text = client.get("/metrics").text
    assert 'churn_api_requests_total{endpoint="/predict",status="200"} 1.0' in text
    assert 'churn_predictions_total{label="churn"}' in text
    assert 'churn_predictions_total{label="stay"}' in text
    assert 'endpoint="/metrics"' not in text  # scrapes are not counted
    assert 'churn_model_info{version="test"} 1.0' in text


def test_predictions_are_logged(model_file, tmp_path):
    log = tmp_path / "predictions.jsonl"
    with TestClient(create_app(model_path=model_file, prediction_log=log)) as c:
        c.post("/predict", json={"customers": [CUSTOMER]})
    record = json.loads(log.read_text().splitlines()[0])
    assert record["customer_id"] == "C1"
    assert 0 <= record["churn_probability"] <= 1


def test_shadow_model_is_scored_logged_but_never_returned(model_file, tmp_path):
    log = tmp_path / "predictions.jsonl"
    app = create_app(model_path=model_file, prediction_log=log, shadow_model_path=model_file)
    with TestClient(app) as c:
        body = c.post("/predict", json={"customers": [CUSTOMER]}).json()
        metrics = c.get("/metrics").text
    assert "shadow" not in json.dumps(body)  # the caller never sees it
    assert "shadow_probability" in json.loads(log.read_text().splitlines()[0])
    # Same model on both sides: one comparison, no difference, no disagreement.
    assert "churn_shadow_abs_diff_count 1.0" in metrics
    # A bucket, not the exact sum: a forest adds its trees in any order (noise of 1e-17).
    assert 'churn_shadow_abs_diff_bucket{le="0.01"} 1.0' in metrics
    assert "churn_shadow_disagreements_total 0.0" in metrics


def test_a_failing_shadow_model_never_breaks_predictions(model_file, tmp_path):
    broken = tmp_path / "broken.joblib"
    joblib.dump("not a model", broken)  # loads fine, fails at predict time
    with TestClient(create_app(model_path=model_file, shadow_model_path=broken)) as c:
        response = c.post("/predict", json={"customers": [CUSTOMER]})
        metrics = c.get("/metrics").text
    assert response.status_code == 200
    assert "churn_shadow_errors_total 1.0" in metrics


def test_the_request_id_is_echoed_or_created(client):
    given = client.get("/health", headers={"X-Request-ID": "crm-7f3a"})
    assert given.headers["X-Request-ID"] == "crm-7f3a"
    created = client.get("/health").headers["X-Request-ID"]
    assert len(created) == 32
    int(created, 16)  # 32 hexadecimal characters


def test_predict_requires_the_api_key_when_configured(model_file):
    with TestClient(create_app(model_path=model_file, api_key="s3cret")) as c:
        payload = {"customers": [CUSTOMER]}
        assert c.post("/predict", json=payload).status_code == 401
        assert c.post("/predict", json=payload, headers={"X-API-Key": "nope"}).status_code == 401
        ok = c.post("/predict", json=payload, headers={"X-API-Key": "s3cret"})
        assert ok.status_code == 200
        assert c.get("/health").status_code == 200  # health stays open
