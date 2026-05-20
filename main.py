"""
D2C Churn Scoring API — FastAPI Service
Part 4: Churn Prediction Model & CRM Integration
"""
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional
import numpy as np
import joblib
import os
import time
import logging

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("churn_api")

# ── Model Loading ──────────────────────────────────────────────────────────────
MODEL_DIR  = os.path.join(os.path.dirname(__file__), '..', 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')

try:
    model = joblib.load(MODEL_PATH)
    logger.info(f"Model loaded: {type(model).__name__}")
except Exception as e:
    logger.warning(f"Model not loaded: {e}")
    model = None

FEATURES = [
    'recency_days', 'frequency', 'monetary', 'avg_order_value', 'tenure_days',
    'return_rate', 'orders_per_day', 'revenue_per_day',
    'has_any_order', 'high_return_flag', 'discount_dependency',
    'ticket_count', 'avg_satisfaction', 'unresolved_tickets', 'has_open_ticket',
    'total_sessions', 'avg_session_duration', 'total_pages',
    'campaigns_received', 'email_open_rate', 'conversion_rate', 'campaign_engaged',
    'age', 'gender_enc', 'acquisition_channel_enc', 'loyalty_tier_enc',
]

RISK_BANDS = [
    (0.00, 0.30, "Low",       "No intervention needed. Continue regular engagement."),
    (0.30, 0.50, "Medium",    "Send personalised nurture email or loyalty points nudge."),
    (0.50, 0.70, "High",      "Win-back campaign with 15% discount, time-limited 7 days."),
    (0.70, 1.01, "Very High", "Urgent CS outreach + 20% personalised retention offer."),
]

def get_risk_band(prob: float):
    for lo, hi, band, rec in RISK_BANDS:
        if lo <= prob < hi:
            return band, rec
    return "Very High", RISK_BANDS[-1][3]

# ── Pydantic Models ────────────────────────────────────────────────────────────
class CustomerFeatures(BaseModel):
    customer_id: str = Field(..., description="Unique customer identifier", examples=["C00001"])
    recency_days: float = Field(..., ge=0, description="Days since last order before snapshot")
    frequency: float = Field(..., ge=0, description="Total number of orders placed")
    monetary: float = Field(..., ge=0, description="Total spend in ₹")
    avg_order_value: float = Field(0.0, ge=0, description="Average order value in ₹")
    tenure_days: float = Field(0.0, ge=0, description="Days since customer acquisition")
    return_rate: float = Field(0.0, ge=0.0, le=1.0, description="Proportion of orders returned")
    orders_per_day: float = Field(0.0, ge=0, description="Purchase velocity (orders/day)")
    revenue_per_day: float = Field(0.0, ge=0, description="Revenue velocity (₹/day)")
    has_any_order: int = Field(1, ge=0, le=1, description="1 if customer placed at least one order")
    high_return_flag: int = Field(0, ge=0, le=1, description="1 if return_rate > 25%")
    discount_dependency: float = Field(0.0, ge=0.0, le=1.0, description="Discount spend / total spend")
    ticket_count: float = Field(0.0, ge=0, description="Number of support tickets raised")
    avg_satisfaction: float = Field(3.0, ge=1.0, le=5.0, description="Average CSAT score")
    unresolved_tickets: float = Field(0.0, ge=0, description="Number of unresolved tickets")
    has_open_ticket: int = Field(0, ge=0, le=1, description="1 if customer has unresolved ticket")
    total_sessions: float = Field(0.0, ge=0, description="Total web/app sessions")
    avg_session_duration: float = Field(0.0, ge=0, description="Average session duration (minutes)")
    total_pages: float = Field(0.0, ge=0, description="Total pages viewed")
    campaigns_received: float = Field(0.0, ge=0, description="Number of campaigns sent")
    email_open_rate: float = Field(0.0, ge=0.0, le=1.0, description="Email open rate")
    conversion_rate: float = Field(0.0, ge=0.0, le=1.0, description="Campaign conversion rate")
    campaign_engaged: int = Field(0, ge=0, le=1, description="1 if email_open_rate > 30%")
    age: int = Field(30, ge=18, le=100, description="Customer age")
    gender_enc: int = Field(0, ge=0, le=10, description="Encoded gender (from LabelEncoder)")
    acquisition_channel_enc: int = Field(0, ge=0, le=20, description="Encoded acquisition channel")
    loyalty_tier_enc: int = Field(0, ge=0, le=10, description="Encoded loyalty tier")

    @field_validator('recency_days', 'frequency', 'monetary')
    @classmethod
    def must_be_non_negative(cls, v):
        if v < 0:
            raise ValueError('Must be non-negative')
        return v

class ChurnPrediction(BaseModel):
    customer_id: str
    churn_probability: float
    churn_predicted: int
    risk_band: str
    recommendation: str
    threshold_used: float

class BatchRequest(BaseModel):
    customers: List[CustomerFeatures]

    @field_validator('customers')
    @classmethod
    def check_batch_size(cls, v):
        if len(v) == 0:
            raise ValueError('Batch must contain at least 1 customer')
        if len(v) > 500:
            raise ValueError('Batch size cannot exceed 500')
        return v

class BatchResponse(BaseModel):
    predictions: List[ChurnPrediction]
    total_scored: int
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_type: str
    version: str
    n_features: int

# ── App Init ───────────────────────────────────────────────────────────────────
app = FastAPI(
    title="D2C Churn Scoring API",
    description="""
## Churn Intelligence API for Internal CRM Use

Predicts the probability that a customer will churn in the next 90 days,
using a Random Forest model trained on RFM + behavioural signals.

### Risk Bands
| Band | Probability | Recommended Action |
|---|---|---|
| Low | 0–30% | No action needed |
| Medium | 30–50% | Nurture email / loyalty nudge |
| High | 50–70% | Win-back offer (15% discount) |
| Very High | 70–100% | Urgent CS outreach + 20% offer |

### ⚠️ Responsible Use
This API must only be used for retention campaign prioritisation.
Do not use to deny service, price discriminate, or share externally.
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

DECISION_THRESHOLD = 0.40

# ── Helper ─────────────────────────────────────────────────────────────────────
def score_one(cust: CustomerFeatures) -> ChurnPrediction:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training pipeline first.")
    x = np.array([[getattr(cust, f) for f in FEATURES]])
    prob = float(model.predict_proba(x)[0][1])
    band, rec = get_risk_band(prob)
    return ChurnPrediction(
        customer_id=cust.customer_id,
        churn_probability=round(prob, 4),
        churn_predicted=int(prob >= DECISION_THRESHOLD),
        risk_band=band,
        recommendation=rec,
        threshold_used=DECISION_THRESHOLD,
    )

# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """
    Health check endpoint.
    Returns model load status, model type, and API version.
    """
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        model_type=type(model).__name__ if model else "None",
        version="1.0.0",
        n_features=len(FEATURES),
    )

@app.post("/predict", response_model=ChurnPrediction, tags=["Prediction"])
def predict(customer: CustomerFeatures):
    """
    Score a single customer for churn risk.

    Returns:
    - **churn_probability**: Model's probability estimate (0.0–1.0)
    - **churn_predicted**: Binary prediction (0=Active, 1=Churned) using threshold=0.40
    - **risk_band**: Low / Medium / High / Very High
    - **recommendation**: Suggested retention action

    Note: Threshold 0.40 is used (not 0.50) because missing a churner costs ~3.7× more than a false alarm.
    """
    return score_one(customer)

@app.post("/batch_predict", response_model=BatchResponse, tags=["Prediction"])
def batch_predict(request: BatchRequest):
    """
    Score multiple customers in one request.

    - Maximum batch size: 500 customers
    - Returns predictions list + total_scored + latency_ms
    """
    t0 = time.time()
    predictions = [score_one(c) for c in request.customers]
    latency_ms = round((time.time() - t0) * 1000, 2)
    return BatchResponse(
        predictions=predictions,
        total_scored=len(predictions),
        latency_ms=latency_ms,
    )

@app.get("/model-info", tags=["Model"])
def model_info():
    """
    Returns model metadata, feature list, and risk band definitions.
    """
    return {
        "model_type": type(model).__name__ if model else "Not loaded",
        "version": "1.0.0",
        "snapshot_date": "2024-06-30",
        "decision_threshold": DECISION_THRESHOLD,
        "n_features": len(FEATURES),
        "features": FEATURES,
        "risk_bands": {
            band: {"range": f"{int(lo*100)}–{int(min(hi,1)*100)}%", "recommendation": rec}
            for lo, hi, band, rec in RISK_BANDS
        },
        "intended_use": "Internal CRM retention targeting only",
        "not_for": [
            "Automated service denial",
            "Price discrimination",
            "External sharing",
            "Demographic profiling"
        ],
    }

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error on {request.url}: {exc}")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
