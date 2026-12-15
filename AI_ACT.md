# AI Act assessment

Written on 2026-12-15 for the course (Lab 4.4, Step 9). Not reviewed by a legal or compliance team.
The regulation (EU 2024/1689) applies in stages and its timeline is still changing: review this
page before any real use.

| Use case | Risk level | Release strategy | Guardrail metrics |
|---|---|---|---|
| 1. TelcoNova churn ranking (this project) | Minimal | Shadow, then canary at 5, 25 and 100 % | Error rate, latency, share of predicted churners, retention rate of called customers against a control group |
| 2. Credit check for a 24-month phone plan | High | Shadow against the current rules, then a canary with human review of every refusal | Refusal rate overall and per group, share of refusals overturned, default rate |
| 3. Ranking CVs for interviews | High | Shadow with a fairness audit, no automatic rejection | Selection rate per group, agreement with human reviewers |

## 1. Churn ranking: minimal risk
- **Why:** it is marketing analytics. It decides who receives a retention call, a person makes the
  call, and nobody loses access to a service. It is not one of the high-risk uses of the Act.
- **What would change the level:** using the score to refuse a service or a contract. The model card
  lists these uses as out of scope.
- **GDPR still applies in full:** the features and the prediction log are personal data. Measures:
  one stated purpose (retention), only the features the model needs, restricted access, a
  retention period for `logs/predictions.jsonl` (not defined yet).
- **Fairness:** `is_senior` is an input. Version 3 catches more of the churning seniors (recall 0.745
  against 0.614), so they receive more offers. To review on the next labelled weeks.
- **Oversight:** promotion needs a human command and evidence (`registry promote --bootstrap`); an
  alert or a drift report never retrains or deploys by itself.

## 2. Credit check: high risk
- **Why:** assessing the creditworthiness of natural persons is listed as high risk.
- **Measures:** risk management, data governance, technical documentation, a log of every decision,
  human oversight, accuracy and robustness tests, conformity assessment, and an explanation for the
  applicant. GDPR Article 22: a right to human intervention and to contest the decision.

## 3. CV ranking: high risk
- **Why:** recruitment is listed as high risk, and past hiring data often encodes discrimination.
- **Measures:** the same obligations, a fairness audit per protected group before any use, human
  review of every rejection, transparency to candidates, and continuous monitoring of selection
  rates. Deciding not to deploy is a valid outcome.
