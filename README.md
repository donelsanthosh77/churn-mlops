# churn-mlops

Predicts which TelcoNova customers will churn, and runs the model as a complete system: versioned
data, a tracked and gated training pipeline, a model registry, a prediction API, monitoring, drift
detection, and safe releases. Built during the aivancity MLOps course.

The model in production is `churn-classifier` version 3 ([model card](MODEL_CARD.md)).

## What each day added
| Day | Labs | Result |
|---|---|---|
| 1. Foundations | 1.1 to 1.4 | the notebook became a package with a locked environment; data contract and quarantine; tests and pre-commit hooks; data versioned with DVC |
| 2. Training | 2.1 to 2.4 | a three-stage DVC pipeline with a quality gate; MLflow tracking; Optuna search, model tests, business and explanation reports; model registry with promotion and rollback |
| 3. Serving | 3.1 to 3.4 | FastAPI service and batch scoring; non-root Docker image; CI/CD that publishes to GHCR; load test and Kubernetes manifests |
| 4. Operations | 4.1 to 4.4 | Prometheus, Grafana and alerts; drift report; retraining on `data-v2` and promotion of version 3; shadow, canary and automatic rollback |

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
`make train` runs only the first two stages, without the quality gate. `make data` writes the older `data-v1`, from before the price increase.

Optional analyses, written to `reports/` (not in Git):
```
uv run python -m churn.tune --trials 20                                          # Optuna search
uv run python -m churn.business --model models/model.joblib                      # calibration, profit
uv run python -m churn.explain --model models/model.joblib                       # why customers are flagged
```

## Release a model
```
make register                                                                  # -> @challenger
uv run python -m churn.registry promote --bootstrap --data data/production/labeled_8.csv
make export                                                                    # -> models/champion/
```
The labelled week comes from `churn.simulate` (below). Rollback:
`uv run python -m churn.registry alias champion 2`, then `make export` and `make up`.

## Serve without monitoring
All of these need the champion in `models/champion/` (`make export`).
```
make serve                          # development server, port 8000
make docker-build                   # image churn-api:local with the champion inside
make docker-run                     # the image, port 8000
curl localhost:8000/model           # which version is answering
uv run python -m churn.batch --input <customers.csv> --output reports/scores.csv
```
CI also publishes an image to `ghcr.io/donelsanthosh77/churn-mlops` for each commit on `main`. Its
model is retrained in CI, so `/model` shows an MLflow run id there instead of a registry version.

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

## Shadow and canary releases
Version 2 must first be exported: `uv run python -m churn.registry export --alias legacy --out models/legacy`.

Shadow: version 2 answers, version 3 scores the same requests silently.
```
MODEL_PATH=models/legacy/model.joblib SHADOW_MODEL_PATH=models/champion/model.joblib \
    uv run uvicorn churn.api:app --port 8000
```
Canary: the router sends 25 % of customers to version 3, and goes back to 0 % by itself if its calls fail.
Run each command in its own terminal.
```
MODEL_PATH=models/legacy/model.joblib uv run uvicorn churn.api:app --port 8001
MODEL_PATH=models/champion/model.joblib uv run uvicorn churn.api:app --port 8002
CHAMPION_URL=http://localhost:8001 CANARY_URL=http://localhost:8002 CANARY_PERCENT=25 \
    uv run uvicorn churn.router:app --port 8000
```

## Load test and Kubernetes
One container saturates between 30 and 50 simulated users: [results and commands](loadtest/RESULTS.md).

On a local cluster (needs [kind](https://kind.sigs.k8s.io/) and kubectl):
```
make docker-build
kind create cluster --name churn
kind load docker-image churn-api:local --name churn
kubectl apply -k k8s/
kubectl port-forward service/churn-api 8081:80      # then http://localhost:8081/docs
kind delete cluster --name churn                    # frees about 1 GB of memory
```
The autoscaler also needs metrics-server in the cluster. It has not been seen scaling end to end.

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
uv run pytest --cov=churn      # with the coverage report
```
