# churn-mlops

Predicts which TelcoNova customers will churn, and runs the model as a complete system: versioned
data, a tracked and gated training pipeline, a model registry, a prediction API, monitoring, drift
detection, and safe releases. Built during the aivancity MLOps course.

The model in production is `churn-classifier` version 3 ([model card](MODEL_CARD.md)).

## Install
Needs [uv](https://docs.astral.sh/uv/), Docker and make, on Linux, macOS or WSL.
```
make install
```

## Data and training
```
uv run python -m churn.data --n 5000 --seed 2026 --drift 1.0 --out data/raw/customers.csv   # data-v2
make pipeline      # prepare, train, evaluate; fails below ROC AUC 0.75
make mlflow-ui     # the tracked runs, on port 5000
```
`make data` writes the older `data-v1`, from before the price increase.

## Release a model
```
make register                                                                  # -> @challenger
uv run python -m churn.registry promote --bootstrap --data data/production/labeled_8.csv
make export                                                                    # -> models/champion/
```
The labelled week comes from `churn.simulate` (below). Rollback:
`uv run python -m churn.registry alias champion 2`, then `make export` and `make up`.

## Serve and monitor
```
make up            # API :8000/docs, Prometheus :9090, Grafana :3000
uv run python -m churn.simulate --n 600 --drift 1.0 --seed 8                   # simulated traffic
uv run python -m churn.monitoring --current data/production/labeled_8.csv --model models/champion/model.joblib
make down
```
`make up` needs the champion in `models/champion/`, so run `make export` first. To see the
`ChurnRateShift` alert fire with version 3, send about two minutes of `--drift 2.0` traffic:
version 3 was trained on the `--drift 1.0` market.

## Where things are
| Path | Content |
|---|---|
| `src/churn/` | data, contract, pipeline stages, registry, API, canary router, drift report |
| `dvc.yaml`, `params.yaml` | the pipeline and its parameters |
| `monitoring/`, `docker-compose.yml` | Prometheus, alert and recording rules, Grafana dashboard |
| `k8s/`, `loadtest/` | Kubernetes manifests and load tests |
| `.github/workflows/ci.yml` | lint, tests, training with the quality gate, image to GHCR |
| `MODEL_CARD.md`, `READINESS.md`, `AI_ACT.md` | model card, readiness review with its gaps, AI Act assessment |

## Tests
```
make test
make lint
```
