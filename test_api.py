"""
API Tests for D2C Churn Scoring Service
Run: pytest tests/ -v
"""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

# ── Fixtures ───────────────────────────────────────────────────────────────────
ACTIVE_CUSTOMER = {
    "customer_id": "C00001",
    "recency_days": 30.0,
    "frequency": 8.0,
    "monetary": 560.0,
    "avg_order_value": 70.0,
    "tenure_days": 400.0,
    "return_rate": 0.05,
    "orders_per_day": 0.02,
    "revenue_per_day": 1.40,
    "has_any_order": 1,
    "high_return_flag": 0,
    "discount_dependency": 0.05,
    "ticket_count": 0.0,
    "avg_satisfaction": 4.2,
    "unresolved_tickets": 0.0,
    "has_open_ticket": 0,
    "total_sessions": 18.0,
    "avg_session_duration": 6.5,
    "total_pages": 80.0,
    "campaigns_received": 4.0,
    "email_open_rate": 0.60,
    "conversion_rate": 0.30,
    "campaign_engaged": 1,
    "age": 34,
    "gender_enc": 1,
    "acquisition_channel_enc": 0,
    "loyalty_tier_enc": 2
}

HIGH_CHURN_CUSTOMER = {
    "customer_id": "C99999",
    "recency_days": 400.0,
    "frequency": 0.0,
    "monetary": 0.0,
    "avg_order_value": 0.0,
    "tenure_days": 500.0,
    "return_rate": 0.0,
    "orders_per_day": 0.0,
    "revenue_per_day": 0.0,
    "has_any_order": 0,
    "high_return_flag": 0,
    "discount_dependency": 0.0,
    "ticket_count": 0.0,
    "avg_satisfaction": 3.0,
    "unresolved_tickets": 0.0,
    "has_open_ticket": 0,
    "total_sessions": 0.0,
    "avg_session_duration": 0.0,
    "total_pages": 0.0,
    "campaigns_received": 0.0,
    "email_open_rate": 0.0,
    "conversion_rate": 0.0,
    "campaign_engaged": 0,
    "age": 28,
    "gender_enc": 0,
    "acquisition_channel_enc": 1,
    "loyalty_tier_enc": 0
}

# ── Health endpoint ─────────────────────────────────────────────────────────
def test_health_returns_200():
    r = client.get("/health")
    assert r.status_code == 200

def test_health_response_schema():
    r = client.get("/health")
    d = r.json()
    assert "status" in d
    assert "model_loaded" in d
    assert "version" in d
    assert "n_features" in d

def test_health_version():
    r = client.get("/health")
    assert r.json()["version"] == "1.0.0"

# ── Single predict ──────────────────────────────────────────────────────────
def test_predict_200():
    r = client.post("/predict", json=ACTIVE_CUSTOMER)
    assert r.status_code == 200

def test_predict_response_fields():
    r = client.post("/predict", json=ACTIVE_CUSTOMER)
    d = r.json()
    for field in ["customer_id","churn_probability","churn_predicted","risk_band","recommendation","threshold_used"]:
        assert field in d, f"Missing field: {field}"

def test_predict_probability_range():
    r = client.post("/predict", json=ACTIVE_CUSTOMER)
    p = r.json()["churn_probability"]
    assert 0.0 <= p <= 1.0

def test_predict_binary_class():
    r = client.post("/predict", json=ACTIVE_CUSTOMER)
    assert r.json()["churn_predicted"] in [0, 1]

def test_predict_valid_risk_band():
    r = client.post("/predict", json=ACTIVE_CUSTOMER)
    assert r.json()["risk_band"] in ["Low", "Medium", "High", "Very High"]

def test_predict_customer_id_preserved():
    r = client.post("/predict", json=ACTIVE_CUSTOMER)
    assert r.json()["customer_id"] == "C00001"

def test_high_recency_predicts_churn():
    """Customer with 400 days recency and 0 orders must be predicted as churned"""
    r = client.post("/predict", json=HIGH_CHURN_CUSTOMER)
    d = r.json()
    assert d["churn_predicted"] == 1
    assert d["churn_probability"] > 0.5
    assert d["risk_band"] in ["High", "Very High"]

def test_active_customer_low_risk():
    """Customer with 30 days recency and 8 orders should be low/medium risk"""
    r = client.post("/predict", json=ACTIVE_CUSTOMER)
    assert r.json()["risk_band"] in ["Low", "Medium"]

def test_threshold_used_value():
    r = client.post("/predict", json=ACTIVE_CUSTOMER)
    assert r.json()["threshold_used"] == 0.40

# ── Batch predict ───────────────────────────────────────────────────────────
def test_batch_predict_200():
    r = client.post("/batch_predict", json={"customers": [ACTIVE_CUSTOMER, HIGH_CHURN_CUSTOMER]})
    assert r.status_code == 200

def test_batch_predict_count():
    r = client.post("/batch_predict", json={"customers": [ACTIVE_CUSTOMER, HIGH_CHURN_CUSTOMER]})
    d = r.json()
    assert d["total_scored"] == 2
    assert len(d["predictions"]) == 2

def test_batch_latency_field():
    r = client.post("/batch_predict", json={"customers": [ACTIVE_CUSTOMER]})
    assert "latency_ms" in r.json()

def test_batch_limit_exceeded():
    big_batch = {"customers": [ACTIVE_CUSTOMER] * 501}
    r = client.post("/batch_predict", json=big_batch)
    assert r.status_code == 422

def test_batch_empty_rejected():
    r = client.post("/batch_predict", json={"customers": []})
    assert r.status_code == 422

# ── Input validation ────────────────────────────────────────────────────────
def test_missing_required_fields():
    r = client.post("/predict", json={"customer_id": "X"})
    assert r.status_code == 422

def test_negative_recency_rejected():
    bad = {**ACTIVE_CUSTOMER, "recency_days": -1.0}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422

def test_satisfaction_out_of_range():
    bad = {**ACTIVE_CUSTOMER, "avg_satisfaction": 10.0}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422

def test_return_rate_out_of_range():
    bad = {**ACTIVE_CUSTOMER, "return_rate": 1.5}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422

# ── Model info ──────────────────────────────────────────────────────────────
def test_model_info_200():
    r = client.get("/model-info")
    assert r.status_code == 200

def test_model_info_has_features():
    r = client.get("/model-info")
    d = r.json()
    assert "features" in d
    assert len(d["features"]) == 26

def test_model_info_has_risk_bands():
    r = client.get("/model-info")
    d = r.json()
    assert "risk_bands" in d
    assert "Low" in d["risk_bands"]
    assert "Very High" in d["risk_bands"]
