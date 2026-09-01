"""Wires the NLP, RAG, fraud, and action layers into one call - this is what
the spec's architecture diagram calls "User Query -> Intent + Sentiment ->
Retriever -> RAG -> Outputs".
"""

import joblib
import pandas as pd

from config import BANKING_DATA_CSV, FRAUD_FEATURES, FRAUD_MODEL_FILE, LOCATION_ENCODER_FILE, SCALER_FILE
from action_layer import suggest_action
from fraud_model import risk_tier
from llm_client import generate_response
from nlp import analyze_sentiment, classify_intent, is_urgent
from rag import PolicyRetriever

_history = None  # lazily-loaded customer history, shared across calls


def _load_customer_history():
    global _history
    if _history is None:
        df = pd.read_csv(BANKING_DATA_CSV)
        totals = df.groupby("customer_id")["is_fraud"].agg(["sum", "count"])
        _history = (totals["sum"] / totals["count"]).to_dict()
        _history["__population_avg__"] = df["is_fraud"].mean()
    return _history


def _customer_fraud_history_rate(customer_id):
    history = _load_customer_history()
    return history.get(customer_id, history["__population_avg__"])


class BankingAssistant:
    """Loads the fraud model and policy retriever once, then answers
    queries - same "expensive setup once, cheap calls after" shape as the
    other projects' search engines, and for the same reason: this is meant
    to back an interactive app, not be reloaded from disk on every query."""

    def __init__(self):
        self.fraud_model = joblib.load(FRAUD_MODEL_FILE)
        self.scaler = joblib.load(SCALER_FILE)
        encoders = joblib.load(LOCATION_ENCODER_FILE)
        self.location_encoder = encoders["location"]
        self.txn_encoder = encoders["txn_type"]
        self.retriever = PolicyRetriever()

    def _fraud_probability(self, customer_id, amount, location, hour, transaction_type):
        is_night = 1 if (hour < 6 or hour > 22) else 0
        high_amount = 1 if amount > 15000 else 0
        is_international = 0 if location in self.location_encoder.classes_ and location in {
            "Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata", "Ahmedabad",
        } else 1

        location_enc = (
            self.location_encoder.transform([location])[0]
            if location in self.location_encoder.classes_ else 0
        )
        txn_enc = (
            self.txn_encoder.transform([transaction_type])[0]
            if transaction_type in self.txn_encoder.classes_ else 0
        )

        row = pd.DataFrame([{
            "amount": amount, "hour": hour, "location_enc": location_enc,
            "txn_type_enc": txn_enc, "is_night": is_night, "high_amount": high_amount,
            "is_international": is_international,
            "customer_fraud_history_rate": _customer_fraud_history_rate(customer_id),
        }])[FRAUD_FEATURES]

        scaled = self.scaler.transform(row)
        return float(self.fraud_model.predict_proba(scaled)[0][1])

    def handle_query(self, query, customer_id=None, amount=0, location="Delhi", hour=12,
                      transaction_type="inquiry"):
        intent = classify_intent(query)
        sentiment_label, sentiment_score = analyze_sentiment(query)
        urgent = is_urgent(query, intent)

        fraud_probability = self._fraud_probability(customer_id, amount, location, hour, transaction_type)
        risk = risk_tier(fraud_probability)
        action = suggest_action(intent, risk, urgent)

        retrieved = self.retriever.retrieve(query, top_k=2)

        try:
            response = generate_response(query, intent, sentiment_label, retrieved)
            generation_mode = "llm"
        except RuntimeError as exc:
            # no LLM_API_KEY configured yet - fall back to the best retrieved
            # passage rather than crashing the whole query. Still real
            # retrieval, just missing the generation step on top of it.
            response = retrieved[0]["text"] if retrieved else str(exc)
            generation_mode = "retrieval_only"

        return {
            "query": query,
            "intent": intent,
            "sentiment": sentiment_label,
            "sentiment_score": round(sentiment_score, 3),
            "is_urgent": urgent,
            "fraud_probability": round(fraud_probability, 4),
            "risk_tier": risk,
            "suggested_action": action,
            "response": response,
            "generation_mode": generation_mode,
            "retrieved_sources": [d["title"] for d in retrieved],
            "retrieved_docs": retrieved,
        }
