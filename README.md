# Part 4: FastAPI Churn Scoring Service & Reproducible ML Workflow
## D2C Customer Churn Intelligence Capstone

### Overview
A production-ready REST API that serves the trained churn prediction model. Built with FastAPI, fully tested, Dockerized, and includes a monitoring plan and responsible-use statement.

---

### Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Retrain the model from scratch
python train_and_save_model.py

# 3. Start the API
uvicorn app.main:app --reload --port 8000

# 4. Open interactive Swagger UI
# → http://localhost:8000/docs

# 5. Run tests
pytest tests/ -v
```

### Docker

```bash
# Build
docker build -t churn-api:1.0 .

# Run
docker run -p 8000:8000 churn-api:1.0

# Health check
curl http://localhost:8000/health
```

---

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Model status and API version |
| POST | `/predict` | Score one customer |
| POST | `/batch_predict` | Score up to 500 customers |
| GET | `/model-info` | Feature list, risk band definitions, metadata |
| GET | `/docs` | Interactive Swagger UI |

---

### Sample Request & Response

**Request:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "C00042",
    "recency_days": 95.0,
    "frequency": 3.0,
    "monetary": 210.0,
    "avg_order_value": 70.0,
    "tenure_days": 365.0,
    "return_rate": 0.10,
    "orders_per_day": 0.008,
    "revenue_per_day": 0.58,
    "has_any_order": 1,
    "high_return_flag": 0,
    "discount_dependency": 0.05,
    "ticket_count": 1.0,
    "avg_satisfaction": 3.2,
    "unresolved_tickets": 0.0,
    "has_open_ticket": 0,
    "total_sessions": 8.0,
    "avg_session_duration": 4.5,
    "total_pages": 35.0,
    "campaigns_received": 2.0,
    "email_open_rate": 0.3,
    "conversion_rate": 0.1,
    "campaign_engaged": 1,
    "age": 35,
    "gender_enc": 1,
    "acquisition_channel_enc": 2,
    "loyalty_tier_enc": 1
  }'
```

**Response:**
```json
{
  "customer_id": "C00042",
  "churn_probability": 0.7234,
  "churn_predicted": 1,
  "risk_band": "High",
  "recommendation": "Win-back campaign with 15% discount, time-limited 7 days.",
  "threshold_used": 0.4
}
```

---

### Test Results: 24/24 Passing

```
test_health_returns_200              PASSED
test_health_response_schema          PASSED
test_health_version                  PASSED
test_predict_200                     PASSED
test_predict_response_fields         PASSED
test_predict_probability_range       PASSED
test_predict_binary_class            PASSED
test_predict_valid_risk_band         PASSED
test_predict_customer_id_preserved   PASSED
test_high_recency_predicts_churn     PASSED
test_active_customer_low_risk        PASSED
test_threshold_used_value            PASSED
test_batch_predict_200               PASSED
test_batch_predict_count             PASSED
test_batch_latency_field             PASSED
test_batch_limit_exceeded            PASSED
test_batch_empty_rejected            PASSED
test_missing_required_fields         PASSED
test_negative_recency_rejected       PASSED
test_satisfaction_out_of_range       PASSED
test_return_rate_out_of_range        PASSED
test_model_info_200                  PASSED
test_model_info_has_features         PASSED
test_model_info_has_risk_bands       PASSED
```

---

### Project Structure

```
part4/
├── app/
│   ├── __init__.py
│   └── main.py                 ← FastAPI application
├── tests/
│   ├── __init__.py
│   └── test_api.py             ← 24 comprehensive tests
├── model/
│   ├── model.pkl               ← Pre-trained RandomForest
│   ├── scaler.pkl              ← StandardScaler
│   └── metrics.json            ← Training metrics
├── train_and_save_model.py     ← Reproducible training script
├── monitoring_plan.md          ← Production monitoring guide
├── Dockerfile                  ← Docker container definition
├── requirements.txt
└── README.md
```

---

### Responsible Use

See `monitoring_plan.md` for the complete responsible-use statement. In brief:

✅ Use for: campaign audience selection, CS team prioritisation, risk-band-based messaging  
❌ Do NOT use for: price discrimination, service denial, external sharing, automated decisions without human review
