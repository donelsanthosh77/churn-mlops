"""Prediction service: validated input, one model load, logs, metrics, request ids.

MODEL_PATH=models/champion/model.joblib uv run uvicorn churn.api:app --port 8000

Environment variables:
    MODEL_PATH         the model to serve (metadata.json next to it gives its version)
    PREDICTION_LOG     JSON Lines file, one line per prediction (Day 4 drift report)
    SHADOW_MODEL_PATH  a second model scored on the same requests, logged, never returned
    CHURN_API_KEY      if set, /predict requires the header X-API-Key
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

from churn.features import FEATURES

access_log = logging.getLogger("churn.access")
error_log = logging.getLogger("churn.errors")


# --- Request and response schemas: the API contract ------------------------------------


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")  # an unknown field is an error, not ignored

    customer_id: str | None = None  # echoed back, never used by the model
    tenure_months: int = Field(ge=0, le=72)
    monthly_charges: float = Field(gt=0, le=500)
    total_charges: float | None = Field(default=None, ge=0)  # missing for new customers
    contract: Literal["month-to-month", "one-year", "two-year"]
    payment_method: Literal["card", "bank-transfer", "electronic-check"]
    internet_service: Literal["fiber", "dsl", "none"]
    support_calls: int = Field(ge=0, le=100)
    is_senior: Literal[0, 1]


class PredictRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    customer_id: str | None
    churn_probability: float
    churn: bool


class PredictResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


# --- Metrics, on a private registry so each app (and each test) has its own ------------


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = Counter(
            "churn_api_requests_total", "HTTP requests", ["endpoint", "status"], registry=r
        )
        self.latency = Histogram(
            "churn_api_request_latency_seconds", "Request latency", ["endpoint"], registry=r
        )
        self.predictions = Counter(
            "churn_predictions_total", "Predictions by class", ["label"], registry=r
        )
        # Create both series at 0 now: a series that first appears with a non-zero value
        # hides its first increase from rate().
        for label in ("churn", "stay"):
            self.predictions.labels(label)
        self.probability = Histogram(
            "churn_prediction_probability",
            "Predicted churn probability",
            buckets=[i / 10 for i in range(1, 11)],
            registry=r,
        )
        self.monthly_charges = Histogram(
            "churn_input_monthly_charges",
            "Input monthly charges (a drift signal)",
            buckets=[20, 40, 60, 80, 100, 120, 140, 200, 500],
            registry=r,
        )
        self.model_info = Gauge("churn_model_info", "Model being served", ["version"], registry=r)
        self.shadow_disagreements = Counter(
            "churn_shadow_disagreements_total",
            "Customers for which the shadow model takes the other decision",
            registry=r,
        )
        self.shadow_abs_diff = Histogram(
            "churn_shadow_abs_diff",
            "Absolute difference between shadow and served probabilities",
            buckets=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
            registry=r,
        )
        self.shadow_errors = Counter(
            "churn_shadow_errors_total", "Shadow model failures", registry=r
        )


def load_model(path: str | Path) -> tuple[object, dict]:
    """The model and its metadata (metadata.json next to it, if present)."""
    path = Path(path)
    model = joblib.load(path)
    meta_path = path.parent / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return model, meta


def write_log(path, version: str, rows: list[dict], predictions, shadow) -> None:
    """Append one JSON line per prediction (inputs + output), for the drift report."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            record = {
                "timestamp": now,
                "model_version": version,
                **row,
                "churn_probability": predictions[i].churn_probability,
            }
            if shadow is not None:
                record["shadow_probability"] = round(float(shadow[i]), 4)
            f.write(json.dumps(record) + "\n")


def create_app(
    model_path: str | Path | None = None,
    prediction_log: str | Path | None = None,
    shadow_model_path: str | Path | None = None,
    api_key: str | None = None,
    threshold: float = 0.5,
) -> FastAPI:
    """Build the service. Tests call this with their own model, log and key."""
    model_path = model_path or os.environ.get("MODEL_PATH", "models/champion/model.joblib")
    prediction_log = prediction_log or os.environ.get("PREDICTION_LOG")
    shadow_model_path = shadow_model_path or os.environ.get("SHADOW_MODEL_PATH")
    api_key = api_key or os.environ.get("CHURN_API_KEY")
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load once at startup, never per request.
        app.state.model, app.state.metadata = load_model(model_path)
        meta = app.state.metadata
        app.state.version = str(meta.get("version") or meta.get("run_id") or "unknown")
        app.state.shadow = None
        if shadow_model_path:
            app.state.shadow, _ = load_model(shadow_model_path)
        metrics.model_info.labels(version=app.state.version).set(1)
        yield

    app = FastAPI(title="Churn prediction API", version="1.0", lifespan=lifespan)

    @app.middleware("http")
    async def access_and_request_id(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        start = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - start
        response.headers["X-Request-ID"] = request_id
        path = request.url.path
        if path == "/metrics":  # Prometheus scrapes every few seconds: counting it is noise
            return response
        metrics.requests.labels(endpoint=path, status=str(response.status_code)).inc()
        metrics.latency.labels(endpoint=path).observe(duration)
        access_log.info(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": path,
                    "status": response.status_code,
                    "duration_ms": round(duration * 1000, 2),
                }
            )
        )
        return response

    def check_key(x_api_key: str | None = Header(default=None)) -> None:
        if api_key and x_api_key != api_key:
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/model")
    def model_info(request: Request) -> dict:
        # The version, plus everything metadata.json knows about the model (lineage).
        return {"version": request.app.state.version, **request.app.state.metadata}

    @app.post("/predict", response_model=PredictResponse, dependencies=[Depends(check_key)])
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        # A plain "def": FastAPI runs it in a thread pool, so CPU work never blocks the server.
        state = request.app.state
        rows = [c.model_dump() for c in body.customers]
        X = pd.DataFrame(rows)[FEATURES].astype({"total_charges": float})
        try:
            proba = state.model.predict_proba(X)[:, 1]
        except Exception:
            error_log.exception("inference failed")  # full traceback stays server-side
            raise HTTPException(status_code=500, detail="inference failed") from None

        shadow = None
        if state.shadow is not None:
            try:  # the shadow must never break the real answer
                shadow = state.shadow.predict_proba(X)[:, 1]
                for served, other in zip(proba, shadow, strict=True):
                    metrics.shadow_abs_diff.observe(abs(float(other) - float(served)))
                    if (other >= threshold) != (served >= threshold):
                        metrics.shadow_disagreements.inc()
            except Exception:
                metrics.shadow_errors.inc()
                error_log.exception("shadow model failed")

        predictions = []
        for i, row in enumerate(rows):
            p = round(float(proba[i]), 4)
            churn = bool(proba[i] >= threshold)
            predictions.append(
                Prediction(customer_id=row["customer_id"], churn_probability=p, churn=churn)
            )
            metrics.predictions.labels("churn" if churn else "stay").inc()
            metrics.probability.observe(p)
            metrics.monthly_charges.observe(row["monthly_charges"])

        if prediction_log:
            try:  # a logging failure must never fail the prediction
                write_log(prediction_log, state.version, rows, predictions, shadow)
            except OSError:
                error_log.exception("could not write the prediction log")

        return PredictResponse(model_version=state.version, predictions=predictions)

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


logging.basicConfig(level=logging.INFO, format="%(message)s")
app = create_app()
