# Monitoring Plan: D2C Churn Scoring API
## Post-Deployment Tracking Guide

**Service:** Churn Scoring API v1.0  
**Model:** Random Forest Classifier  
**Deployed:** 2024-07-01 (target)  
**Review Cadence:** Weekly operational, Monthly model performance

---

## 1. Data Drift Monitoring

### What is data drift?
The distribution of input features sent to the API drifts away from the distribution in the training data, causing the model to score on a population it was not trained for.

### What to monitor

| Feature | Method | Alert Threshold | Frequency |
|---|---|---|---|
| `recency_days` | Population Stability Index (PSI) | PSI > 0.20 | Weekly |
| `frequency` | PSI | PSI > 0.20 | Weekly |
| `monetary` | PSI | PSI > 0.20 | Weekly |
| `email_open_rate` | PSI | PSI > 0.25 | Monthly |
| `return_rate` | PSI | PSI > 0.25 | Monthly |
| Top-5 features combined | Max PSI across features | Any PSI > 0.25 | Weekly |

**PSI interpretation:**
- PSI < 0.10 → No significant drift
- 0.10–0.20 → Minor drift, monitor closely
- > 0.20 → Significant drift, investigate and consider retraining

### Tools
- Store a baseline distribution snapshot (mean, std, percentiles) from training data
- Weekly: compute PSI on rolling 7-day window of API requests vs baseline
- Alert channel: Slack #ml-monitoring or email

---

## 2. Prediction Distribution Monitoring

### Why this matters
Even if input data looks fine, model output distribution can shift — indicating either genuine business change or model degradation.

### What to monitor

| Metric | Baseline (training) | Alert |
|---|---|---|
| Mean churn probability | ~0.52 | Drift > ±10 percentage points |
| % customers flagged as "High"/"Very High" | ~35% | Drift > ±12% |
| % customers scored as churn_predicted=1 | ~52% | Drift > ±10% |
| Score histogram shape | Bimodal (active vs churned) | Unimodal shape = warning |

**Weekly:** Plot score distribution histogram. If the bimodal shape (two peaks) collapses into a single peak, the model may have lost discriminative power.

---

## 3. Business Outcome Tracking

### Prediction vs Reality Loop
The model predicts churn. After 90 days, we can observe whether those predictions were correct.

| Metric | How to compute | Frequency |
|---|---|---|
| Actual churn rate vs predicted | Label outcomes 90 days post-scoring | Monthly |
| ROC-AUC on labelled cohort | Compute on cohort with known outcomes | Monthly |
| Campaign recovery rate by risk band | Track conversions from win-back campaigns | Per campaign |
| Revenue saved from interventions | Track orders from "At Risk" + "Can't Lose" segments | Monthly |

**Target:** Maintain ROC-AUC > 0.75 on real-world labelled outcomes.

**Alert:** If monthly ROC-AUC drops below 0.70, trigger model review immediately.

---

## 4. API Error & Performance Monitoring

### Operational metrics

| Metric | Target | Alert |
|---|---|---|
| HTTP 5xx error rate | < 0.5% | > 1% for 10 min |
| HTTP 422 (validation error) rate | < 2% | > 5% (indicates upstream data quality issue) |
| Mean response latency `/predict` | < 100ms | > 500ms |
| Mean response latency `/batch_predict` | < 2s per 500 | > 5s |
| Model load failures at startup | 0 | Any failure = page on-call |

### Infrastructure
- Log all requests with: timestamp, customer_id, input features hash, output probability, risk_band
- Retain logs for 90 days minimum (needed for outcome labelling)
- Set up uptime check on `/health` endpoint every 5 minutes

---

## 5. Retraining Triggers

Initiate model retraining if ANY of the following occur:

| Trigger | Threshold |
|---|---|
| Time elapsed since last training | > 6 months |
| Monthly ROC-AUC on labelled outcomes | Drops > 0.05 from baseline |
| Actual churn rate changes significantly | > 8 percentage points vs training baseline |
| Any top-5 feature PSI | > 0.25 (sustained 2+ weeks) |
| Business rule change | New churn definition (e.g., 60-day window instead of 90-day) |
| Significant product/pricing changes | Launch of subscription model, major price change |

### Retraining process
1. Collect new snapshot data with updated ground truth labels
2. Re-run `train_and_save_model.py` with new data
3. Compare metrics on held-out test set vs current production model
4. If new model ROC-AUC ≥ current model − 0.02: deploy
5. A/B test in production for 2 weeks before full rollout
6. Archive old model version before replacing

---

## 6. Responsible Use Statement

### How the API output SHOULD be used

✅ Prioritise which customers to include in retention campaign audiences  
✅ Decide which risk band to assign to a customer for personalised messaging  
✅ Allocate customer success team bandwidth to high-risk customers  
✅ Report on aggregate churn risk trends for business planning  

### How the API output MUST NOT be used

❌ **Do not automatically deny service** to customers with high churn scores  
❌ **Do not discriminate on price** — do not show different prices to high-risk customers  
❌ **Do not share churn scores externally** — these are internal analytics only  
❌ **Do not use scores for employment decisions** — not related to staff management  
❌ **Do not use as the sole basis for any automated action** — always have human review for "Very High" interventions  
❌ **Do not profile by demographic group** — monitor for disparate impact across age and gender groups quarterly  

### Privacy Considerations
- Churn scores are derived from behavioural data and must be stored with the same access controls as PII
- Customers should be able to request their churn score under applicable data protection regulations
- Scores must not be stored in logs alongside PII without appropriate security controls

---

## 7. Escalation Path

| Severity | Issue | Escalation |
|---|---|---|
| P1 | API down / model not loading | Page on-call ML engineer immediately |
| P2 | ROC-AUC drops below 0.70 | ML team + Marketing head within 4 hours |
| P3 | Data drift alert (PSI > 0.20) | ML team review within 24 hours |
| P4 | Campaign outcome unexpectedly low | Monthly model review meeting |
