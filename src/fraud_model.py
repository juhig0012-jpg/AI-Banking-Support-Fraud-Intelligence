"""Trains the fraud classifier and turns its output probability into the
three-tier risk label the spec asks for (High -> Fraud, Medium -> Sensitive,
Low -> General) instead of a bare binary flag.
"""

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import (
    BANKING_DATA_CSV, FRAUD_FEATURES, FRAUD_MODEL_FILE, HIGH_RISK_THRESHOLD,
    LOCATION_ENCODER_FILE, MEDIUM_RISK_THRESHOLD, MODELS_DIR, SCALER_FILE,
)


def add_customer_history(df):
    """A customer's own historical fraud rate, computed leave-one-out from
    the data itself - this is what a real system would actually have
    available (this customer's past tickets), not a hidden ground-truth
    number handed to the model."""
    totals = df.groupby("customer_id")["is_fraud"].agg(["sum", "count"])
    df = df.merge(totals, on="customer_id", how="left", suffixes=("", "_cust"))
    # leave-one-out: subtract this row's own outcome so the feature doesn't
    # just encode the label it's trying to predict
    df["customer_fraud_history_rate"] = (
        (df["sum"] - df["is_fraud"]) / (df["count"] - 1).replace(0, 1)
    ).fillna(0)
    return df.drop(columns=["sum", "count"])


def engineer_features(df):
    df = add_customer_history(df)
    df["is_night"] = df["hour"].apply(lambda h: 1 if h < 6 or h > 22 else 0)
    df["high_amount"] = df["amount"].apply(lambda a: 1 if a > 15000 else 0)
    df["is_international"] = (~df["location"].isin(
        {"Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata", "Ahmedabad"}
    )).astype(int)

    location_encoder = LabelEncoder()
    df["location_enc"] = location_encoder.fit_transform(df["location"])
    txn_encoder = LabelEncoder()
    df["txn_type_enc"] = txn_encoder.fit_transform(df["transaction_type"])

    return df, location_encoder, txn_encoder


def train(df):
    df, location_encoder, txn_encoder = engineer_features(df)

    X = df[FRAUD_FEATURES]
    y = df["is_fraud"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
    }

    results = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, preds),
            "auc": roc_auc_score(y_test, proba),
        }
        print(f"\n{name}")
        print(f"Accuracy: {results[name]['accuracy']:.4f} | AUC: {results[name]['auc']:.4f}")
        print(classification_report(y_test, preds, target_names=["Not Fraud", "Fraud"], zero_division=0))

    best_name = max(results, key=lambda n: results[n]["auc"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name} (AUC {results[best_name]['auc']:.4f})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, FRAUD_MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump({"location": location_encoder, "txn_type": txn_encoder}, LOCATION_ENCODER_FILE)

    return best_name, results[best_name]


def risk_tier(fraud_probability):
    """High -> Fraud, Medium -> Sensitive, Low -> General - the three-tier
    split the spec asks for, instead of a plain fraud/not-fraud flag."""
    if fraud_probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if fraud_probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "Low"


if __name__ == "__main__":
    df = pd.read_csv(BANKING_DATA_CSV)
    train(df)
