# Model card: churn-classifier v2

## Model details
- Logistic regression (C=1.0) in a scikit-learn pipeline: ratio features, scaling, one-hot encoding.
- Registered as `churn-classifier` version 2, alias `@champion`, in the MLflow registry.
- Trained by the DVC pipeline (`dvc repro`), seed 42. Replaced version 1 (random forest).

## Intended use
- Rank TelcoNova customers by their risk of leaving, so the retention team calls the riskiest first.
- Used weekly on the customer base, for a team with limited call capacity.

## Out-of-scope uses
- Any decision that harms a customer (price increases, refusing service, credit decisions).
- Customers of other operators or markets: the model has never seen them.
- Explaining *why* a specific customer leaves: the scores are correlations, not causes.

## Training data
- 5 000 synthetic CRM customers (seed 42), deduplicated, 4 000 in the stratified training split.
- Churn rate 27.3 %. Data versioned with DVC (tag `data-v1`).

## Evaluation data
- 1 000 held-out customers (stratified test split), never used for training or model selection.

## Metrics (test set)
| Metric | Value |
|---|---|
| ROC AUC | 0.8571 |
| Cross-validated ROC AUC (training set) | 0.8243 |
| Accuracy at threshold 0.5 | 0.808 (baseline "nobody churns": 0.727) |
| Precision / recall at 0.5 | 0.698 / 0.524 |
| F1 | 0.598 |

Against version 1 on the same test set: +0.0143 ROC AUC, 95 % paired bootstrap interval [+0.0057, +0.0231].

## Metrics per slice (test set)
| Slice | Customers | Churn rate | ROC AUC | Recall at 0.5 |
|---|---|---|---|---|
| Seniors | 169 | 32.5 % | 0.844 | 0.545 |
| Non-seniors | 831 | 26.2 % | 0.859 | 0.518 |
| Month-to-month | 528 | 39.0 % | 0.822 | 0.631 |
| One-year | 262 | 20.6 % | 0.810 | 0.222 |
| Two-year | 210 | 6.2 % | 0.888 | 0.077 |

## Limitations
- Trained on synthetic data; real CRM data will behave differently.
- Recall is low for one- and two-year contracts: few churners there, so most are missed at 0.5.
- Performance will degrade when prices or the customer mix change (drift); monitoring is planned on Day 4.
- Small slices (seniors: 169 customers) give noisy estimates.

## Ethical considerations
- `is_senior` is an input. Tests check that seniors are ranked as well as others (ROC AUC gap < 0.10) and caught at a similar rate (recall gap < 0.10).
- A high score should lead to a retention offer, never to worse treatment.

## Owners
- Donel (aivancity MLOps course). Contact via the repository.
