"""
Reproducible ML Training Pipeline
Trains the churn model from raw data and saves all artifacts to model/

Run:
    python train_and_save_model.py

Outputs:
    model/model.pkl      — Trained RandomForest model
    model/scaler.pkl     — StandardScaler (for LR)
    model/metrics.json   — Evaluation metrics
"""
import pandas as pd
import numpy as np
import joblib, os, json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE

DATA_PATH  = os.path.join(os.path.dirname(__file__), '..', 'data')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model')
os.makedirs(MODEL_PATH, exist_ok=True)

FEATURES = [
    'recency_days', 'frequency', 'monetary', 'avg_order_value', 'tenure_days',
    'return_rate', 'orders_per_day', 'revenue_per_day',
    'has_any_order', 'high_return_flag', 'discount_dependency',
    'ticket_count', 'avg_satisfaction', 'unresolved_tickets', 'has_open_ticket',
    'total_sessions', 'avg_session_duration', 'total_pages',
    'campaigns_received', 'email_open_rate', 'conversion_rate', 'campaign_engaged',
    'age', 'gender_enc', 'acquisition_channel_enc', 'loyalty_tier_enc',
]

def prepare_features(snap):
    snap = snap.copy()
    snap['tenure_days']         = snap['tenure_days'].fillna(0)
    snap['recency_days']        = snap['recency_days'].fillna(snap['tenure_days'])
    snap['frequency']           = snap['frequency'].fillna(0)
    snap['monetary']            = snap['monetary'].fillna(0)
    snap['avg_order_value']     = snap['avg_order_value'].fillna(0)
    snap['return_rate']         = snap['return_rate'].fillna(0)
    snap['ticket_count']        = snap['ticket_count'].fillna(0)
    snap['avg_satisfaction']    = snap['avg_satisfaction'].fillna(3.0)
    snap['unresolved_tickets']  = snap['unresolved_tickets'].fillna(0)
    snap['total_sessions']      = snap['total_sessions'].fillna(0)
    snap['avg_session_duration']= snap['avg_session_duration'].fillna(0)
    snap['total_pages']         = snap['total_pages'].fillna(0)
    snap['campaigns_received']  = snap['campaigns_received'].fillna(0)
    snap['email_open_rate']     = snap['email_open_rate'].fillna(0)
    snap['conversion_rate']     = snap['conversion_rate'].fillna(0)

    snap['orders_per_day']       = snap['frequency'] / snap['tenure_days'].replace(0, np.nan).fillna(1)
    snap['revenue_per_day']      = snap['monetary']  / snap['tenure_days'].replace(0, np.nan).fillna(1)
    snap['has_any_order']        = (snap['frequency'] > 0).astype(int)
    snap['has_open_ticket']      = (snap['unresolved_tickets'] > 0).astype(int)
    snap['high_return_flag']     = (snap['return_rate'] > 0.25).astype(int)
    snap['campaign_engaged']     = (snap['email_open_rate'] > 0.3).astype(int)
    snap['discount_dependency']  = (snap['total_discount'] / snap['monetary'].replace(0, np.nan)).fillna(0)

    for col in ['gender', 'acquisition_channel', 'loyalty_tier']:
        le = LabelEncoder()
        snap[col+'_enc'] = le.fit_transform(snap[col].fillna('Unknown'))

    return snap

def train():
    print("Loading data...")
    snap = pd.read_csv(f'{DATA_PATH}/modeling_snapshot.csv',
                       parse_dates=['acquisition_date','snapshot_date'])

    snap = prepare_features(snap)
    X = snap[FEATURES]
    y = snap['churned'].fillna(0).astype(int)

    print(f"Dataset: {X.shape}  Churn rate: {y.mean():.2%}")

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

    # SMOTE on training only
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    scaler = StandardScaler()
    scaler.fit(X_train_res)

    print(f"Training RandomForest on {len(X_train_res)} samples...")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    clf.fit(X_train_res, y_train_res)

    # Evaluate on test
    y_prob = clf.predict_proba(X_test)[:,1]
    y_pred = (y_prob >= 0.40).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "model_name": "Random Forest",
        "threshold": 0.40,
        "snapshot_date": "2024-06-30",
        "test_roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
        "test_pr_auc":    round(average_precision_score(y_test, y_prob), 4),
        "test_f1_churn":  round(f1_score(y_test, y_pred), 4),
        "test_precision": round(precision_score(y_test, y_pred), 4),
        "test_recall":    round(recall_score(y_test, y_pred), 4),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "n_train": int(len(X_train_res)),
        "n_test":  int(len(X_test)),
        "features": FEATURES,
    }

    print(f"Test ROC-AUC: {metrics['test_roc_auc']}  F1: {metrics['test_f1_churn']}")
    print(classification_report(y_test, y_pred, target_names=['Active','Churned']))

    joblib.dump(clf, f'{MODEL_PATH}/model.pkl')
    joblib.dump(scaler, f'{MODEL_PATH}/scaler.pkl')
    with open(f'{MODEL_PATH}/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved: model/model.pkl, model/scaler.pkl, model/metrics.json")
    return clf

if __name__ == '__main__':
    train()
