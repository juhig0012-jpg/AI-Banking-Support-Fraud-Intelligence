"""Orchestrates the full pipeline end to end and runs a handful of demo
queries - the single-command entry point the README's "How to Run" points
at. Each step is a real module under src/ now rather than one big script;
this file just calls them in the right order and prints a summary.

Run directly:
    python banking_ai_system.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import BANKING_DATA_CSV, FRAUD_MODEL_FILE, POLICY_INDEX_FILE, TICKET_INDEX_FILE  # noqa: E402
from fraud_model import train  # noqa: E402
from generate_data import main as generate_data  # noqa: E402
from load_db import load_db  # noqa: E402
from pipeline import BankingAssistant  # noqa: E402
from rag import build_policy_index, build_ticket_index  # noqa: E402

DEMO_QUERIES = [
    ("I see a transaction of Rs 45,000 I didn't make", "C0007", 45000, "London", 3, "debit"),
    ("How do I apply for a home loan", "C0012", 0, "Delhi", 11, "inquiry"),
    ("My KYC is pending and I cannot withdraw money", "C0031", 0, "Mumbai", 15, "inquiry"),
    ("Repeated failed login attempts on my account", "C0044", 0, "Russia", 23, "inquiry"),
]


def ensure_pipeline_ready():
    if not BANKING_DATA_CSV.exists():
        print("No dataset found - generating one...")
        generate_data()

    if not FRAUD_MODEL_FILE.exists():
        print("\nNo trained fraud model found - training...")
        df = pd.read_csv(BANKING_DATA_CSV)
        train(df)

    if not POLICY_INDEX_FILE.exists():
        print("\nNo policy index found - building...")
        build_policy_index()

    if not TICKET_INDEX_FILE.exists():
        print("\nNo ticket index found - building...")
        build_ticket_index()


def run_demo_queries(assistant):
    print("\n" + "=" * 60)
    print("DEMO QUERIES")
    print("=" * 60)
    for query, customer_id, amount, location, hour, txn_type in DEMO_QUERIES:
        result = assistant.handle_query(
            query, customer_id=customer_id, amount=amount,
            location=location, hour=hour, transaction_type=txn_type,
        )
        print(f"\nQuery      : {query}")
        print(f"Intent     : {result['intent']}  |  Tone: {result['sentiment']}")
        print(f"Risk       : {result['risk_tier']}  (fraud probability {result['fraud_probability']:.1%})")
        print(f"Action     : {result['suggested_action']}")
        cases = result["similar_cases"]
        top = f" (top: {cases[0]['category']})" if cases else ""
        print(f"Past cases : {len(cases)} similar{top}")
        print(f"Response   : {result['response'][:200]}")
        if result["generation_mode"] == "retrieval_only":
            print("             (no LLM_API_KEY set - showing retrieved passage, see README)")
        elif result["generation_mode"] == "llm_error":
            print(f"             (LLM call failed: {result['generation_error']} - showing retrieved passage)")


def save_dashboard(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    df["is_night"] = (df["hour"] < 6) | (df["hour"] > 22)
    by_hour = df.groupby("hour")["is_fraud"].mean() * 100
    axes[0].bar(by_hour.index, by_hour.values, color="#eb6834")
    axes[0].set_title("Fraud Rate by Hour")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Fraud %")

    by_category = df["category"].value_counts()
    axes[1].barh(by_category.index[::-1], by_category.values[::-1], color="#2a78d6")
    axes[1].set_title("Tickets by Category")

    fig.tight_layout()
    fig.savefig("banking_dashboard.png", dpi=150)
    plt.close(fig)
    print("\nSaved banking_dashboard.png")


def main():
    ensure_pipeline_ready()
    assistant = BankingAssistant()

    run_demo_queries(assistant)

    df = pd.read_csv(BANKING_DATA_CSV)
    save_dashboard(df)

    print("\nLoading scored tickets into db/banking.db...")
    load_db()

    print("\nDone. Run `streamlit run app.py` for the interactive interface.")


if __name__ == "__main__":
    main()
