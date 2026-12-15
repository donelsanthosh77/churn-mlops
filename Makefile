# Shortcuts shared by the whole team. "make help" lists them.
# Recipe lines MUST start with a tab character, not spaces.
.DEFAULT_GOAL := help
# Used when the shell does not set it: the same default as the Python code.
MLFLOW_TRACKING_URI ?= sqlite:///mlflow.db

help: ## List the available commands
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'

install: ## Create the virtual environment
	uv sync --extra train
	uv run pre-commit install

data: ## Generate the raw dataset (stands in for the CRM export)
	uv run python -m churn.data --n 5000 --seed 42 --out data/raw/customers.csv

train: ## Prepare the data and train the model
	uv run python -m churn.prepare
	uv run python -m churn.train

pipeline: ## Run the DVC pipeline and show the metrics
	uv run dvc repro
	uv run dvc metrics show

lint: ## Check style and common bugs
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix style automatically
	uv run ruff check --fix .
	uv run ruff format .

mlflow-ui: ## Open the MLflow UI on port 5000
	uv run mlflow ui --backend-store-uri $(MLFLOW_TRACKING_URI) --port 5000

register: ## Register the last trained model as @challenger
	uv run python -m churn.registry register

promote: ## Promote @challenger if it beats @champion
	uv run python -m churn.registry promote

export: ## Export @champion to models/champion
	uv run python -m churn.registry export

serve: ## Serve the champion model on port 8000
	MODEL_PATH=models/champion/model.joblib PREDICTION_LOG=logs/predictions.jsonl uv run uvicorn churn.api:app --reload --port 8000

docker-build: ## Build the API image with the champion model
	docker build --build-arg MODEL_DIR=models/champion -t churn-api:local .

docker-run: ## Run the API image on port 8000
	docker run --rm -p 8000:8000 churn-api:local

# logs/ must exist before the bind mount of docker-compose.yml.
up: ## Start API + Prometheus + Grafana
	mkdir -p logs
	docker compose up --build -d

down: ## Stop the stack
	docker compose down

test: ## Run the test suite
	uv run pytest

# These targets are commands, not files: always run them.
.PHONY: help install data train pipeline mlflow-ui register promote export serve docker-build docker-run up down lint format test
