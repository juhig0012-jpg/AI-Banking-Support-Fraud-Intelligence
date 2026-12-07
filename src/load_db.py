"""Scores every historical ticket (fraud probability, risk tier, sentiment,
suggested action) and loads the result into a local SQLite database.

This only runs the lightweight parts of the pipeline (NLP + fraud model),
not the LLM generation step - re-generating a conversational response for
2,000 historical tickets would mean 2,000 API calls for a batch job that
doesn't need one. LLM generation is for the live chat in app.py, not bulk
historical scoring.
"""

import sqlite3

import joblib
import pandas as pd

from action_layer import suggest_action
from config import (
    BANKING_DATA_CSV, DB_PATH, FRAUD_FEATURES, FRAUD_MODEL_FILE,
    LOCATION_ENCODER_FILE, SCALER_FILE, SCHEMA_PATH,
)
from fraud_model import add_customer_history, risk_tier
from nlp import analyze_sentiment, is_urgent


def score_tickets(df):
    df = add_customer_history(df)
    df["is_night"] = df["hour"].apply(lambda h: 1 if h < 6 or h > 22 else 0)
    df["high_amount"] = df["amount"].apply(lambda a: 1 if a > 15000 else 0)
    df["is_international"] = (~df["location"].isin(
        {"Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata", "Ahmedabad"}
    )).astype(int)

    fraud_model = joblib.load(FRAUD_MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    encoders = joblib.load(LOCATION_ENCODER_FILE)
    df["location_enc"] = encoders["location"].transform(df["location"])
    df["txn_type_enc"] = encoders["txn_type"].transform(df["transaction_type"])

    scaled = scaler.transform(df[FRAUD_FEATURES])
    df["fraud_probability"] = fraud_model.predict_proba(scaled)[:, 1]
    df["risk_tier"] = df["fraud_probability"].apply(risk_tier)

    sentiments = df["query"].apply(analyze_sentiment)
    df["sentiment"] = sentiments.apply(lambda s: s[0])
    df["suggested_action"] = [
        suggest_action(row.category, row.risk_tier, is_urgent(row.query, row.category))
        for row in df.itertuples()
    ]
    return df


def build_customers_table(scored):
    grouped = scored.groupby("customer_id")["is_fraud"].agg(total_tickets="count", fraud_tickets="sum")
    grouped["fraud_history_rate"] = (grouped["fraud_tickets"] / grouped["total_tickets"]).round(4)
    return grouped.reset_index()


def load_db(db_path=DB_PATH):
    df = pd.read_csv(BANKING_DATA_CSV)
    scored = score_tickets(df)
    customers = build_customers_table(scored)

    tickets_table = scored[[
        "transaction_id", "customer_id", "query", "category", "resolution", "amount",
        "transaction_type", "location", "hour", "is_fraud",
        "fraud_probability", "risk_tier", "sentiment", "suggested_action",
    ]]

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        # drop rather than clear, so a db built from an older schema picks up
        # new columns; child before parent, or the FK blocks dropping customers
        conn.executescript("DROP TABLE IF EXISTS tickets; DROP TABLE IF EXISTS customers;")
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            conn.executescript(f.read())

        customers.to_sql("customers", conn, if_exists="append", index=False)
        tickets_table.to_sql("tickets", conn, if_exists="append", index=False)
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        print(f"Load failed, rolled back: {exc}")
        raise
    finally:
        conn.close()

    print(f"Loaded {len(customers):,} customers and {len(tickets_table):,} tickets into {db_path}")


if __name__ == "__main__":
    load_db()
