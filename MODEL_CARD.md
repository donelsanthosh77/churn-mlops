# Model card: churn-classifier v3

## Model details
- Logistic regression (C=1.0) in a scikit-learn pipeline: ratio features, scaling, one-hot encoding.
- Registered as `churn-classifier` version 3, alias `@champion`, in the MLflow registry.
- Trained by the DVC pipeline (`dvc repro`), seed 42. Replaced version 2 (same algorithm, trained on `data-v1`).
- Rollback: `uv run python -m churn.registry alias champion 2`, then `make export` and
  `docker compose up --build -d api` (rehearsed: under 30 seconds).

## Intended use
- Rank TelcoNova customers by their risk of leaving, so the retention team calls the riskiest first.
- Used weekly on the customer base, for a team with limited call capacity.

## Out-of-scope uses
- Any decision that harms a customer (price increases, refusing service, credit decisions).
- Customers of other operators or markets: the model has never seen them.
- Explaining *why* a specific customer leaves: the scores are correlations, not causes.

## Training data
- CRM export of 5 000 synthetic customers after the price increase (DVC tag `data-v2`, seed 2026,
  drift 1.0), deduplicated, 4 000 in the stratified training split.
- Churn rate 31.1 %. Only the new market is used: adding `data-v1` scores 0.878 instead of 0.894 on
  the week after the price increase.

## Evaluation data
- 1 000 held-out customers of `data-v2` (stratified test split), never used for training.
- 600 labelled customers of the week after the price increase, to compare versions 2 and 3.

## Metrics
| Metric | Value |
|---|---|
| ROC AUC (test set of `data-v2`) | 0.8714 |
| Cross-validated ROC AUC (training set) | 0.8763 |
| Accuracy at threshold 0.5 | 0.800 (baseline "nobody churns": 0.689) |
| Precision / recall at 0.5 | 0.696 / 0.633 |
| F1 | 0.663 |
| ROC AUC on the week after the price increase (600 customers) | 0.894 (v2: 0.796) |

Against version 2 on that week: +0.0983 ROC AUC, 95 % paired bootstrap interval [+0.0624, +0.1367].

## Metrics per slice (test set of `data-v2`)
| Slice | Customers | Churn rate | ROC AUC | Recall at 0.5 |
|---|---|---|---|---|
| Seniors | 159 | 29.6 % | 0.880 | 0.745 |
| Non-seniors | 841 | 31.4 % | 0.870 | 0.614 |
| Month-to-month | 642 | 33.5 % | 0.880 | 0.665 |
| One-year | 218 | 27.1 % | 0.849 | 0.576 |
| Two-year | 140 | 26.4 % | 0.856 | 0.541 |

## Limitations
- Trained on synthetic data; real CRM data will behave differently.
- Specialised in the market after the price increase: on a week of the old market, a model trained
  on `data-v2` alone scores 0.728 (0.845 when trained on `data-v1`). If prices go back down, retrain.
- Performance will degrade when prices or the customer mix change again. `churn.monitoring` (PSI,
  domain classifier, ROC AUC on labelled weeks) and the `ChurnRateShift` alert watch for it.
- Small slices (seniors: 159 customers, 47 churners) give noisy estimates.

## Ethical considerations
- `is_senior` is an input. Seniors are ranked as well as others (ROC AUC gap 0.01), but at threshold
  0.5 the model catches more of the churning seniors (recall 0.745 against 0.614). This gap of 0.13
  is above the 0.10 limit used in the model tests; it rests on 47 senior churners and means more
  retention offers for seniors, not fewer. Review it on the next labelled weeks.
- A high score should lead to a retention offer, never to worse treatment.

## Owners
- Donel (aivancity MLOps course). Contact via the repository.
