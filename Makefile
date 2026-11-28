# Shortcuts shared by the whole team. "make help" lists them.
# Recipe lines MUST start with a tab character, not spaces.
.DEFAULT_GOAL := help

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

lint: ## Check style and common bugs
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix style automatically
	uv run ruff check --fix .
	uv run ruff format .

test: ## Run the test suite
	uv run pytest

# These targets are commands, not files: always run them.
.PHONY: help install data train lint format test
