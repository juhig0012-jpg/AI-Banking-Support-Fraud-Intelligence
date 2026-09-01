"""Streamlit interface for the banking support assistant.

Run with:
    streamlit run app.py

Needs the fraud model, policy index, and (for the database browser tab)
db/banking.db to already exist - run the src/ pipeline first, see README.md.
"""

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import DB_PATH  # noqa: E402
from pipeline import BankingAssistant  # noqa: E402

st.set_page_config(page_title="Banking Support & Fraud Intelligence", layout="wide")

RISK_COLORS = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}


@st.cache_resource
def load_assistant():
    return BankingAssistant()


@st.cache_data
def load_tickets():
    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM tickets", conn)
    conn.close()
    return df


try:
    assistant = load_assistant()
except FileNotFoundError as exc:
    st.error(f"Missing a required file: {exc}")
    st.error("Run the pipeline first: generate_data.py -> fraud_model.py -> rag.py -> load_db.py")
    st.stop()

st.title("AI-Powered Banking Support & Fraud Intelligence")

page = st.sidebar.radio("Page", ["Query Assistant", "Ticket History"])

if page == "Query Assistant":
    st.subheader("Customer Query")

    col1, col2 = st.columns([2, 1])
    with col1:
        query = st.text_area(
            "What did the customer say?",
            "I see a transaction of Rs 10,000 I didn't make",
            height=100,
        )
    with col2:
        customer_id = st.text_input("Customer ID (optional)", "C0001")
        amount = st.number_input("Transaction amount", 0.0, 500000.0, 10000.0, step=500.0)
        location = st.text_input("Location", "Delhi")
        hour = st.slider("Hour of day", 0, 23, 14)
        transaction_type = st.selectbox(
            "Transaction type",
            ["transfer", "inquiry", "debit", "upi", "neft", "atm_withdrawal", "card_payment"],
        )

    if st.button("Run Query", type="primary"):
        with st.spinner("Classifying, retrieving policy context, generating response..."):
            result = assistant.handle_query(
                query, customer_id=customer_id or None, amount=amount,
                location=location, hour=hour, transaction_type=transaction_type,
            )

        risk_icon = RISK_COLORS.get(result["risk_tier"], "")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Intent", result["intent"])
        col2.metric("Tone", result["sentiment"])
        col3.metric("Risk Level", f"{risk_icon} {result['risk_tier']}")
        col4.metric("Fraud Probability", f"{result['fraud_probability']:.1%}")

        st.subheader("Suggested Response")
        st.write(result["response"])
        if result["generation_mode"] == "retrieval_only":
            st.caption(
                "⚠️ No LLM_API_KEY configured - showing the raw retrieved policy passage "
                "instead of an LLM-generated response. Add a key to .env to enable generation "
                "(see README)."
            )

        st.subheader("Suggested Action")
        st.info(result["suggested_action"])

        with st.expander("Retrieved policy sources"):
            for doc in result["retrieved_docs"]:
                st.markdown(f"**{doc['title']}** (relevance {doc['relevance_score']:.3f})")
                st.text(doc["text"])

elif page == "Ticket History":
    st.subheader("Historical Tickets")
    tickets = load_tickets()

    if tickets.empty:
        st.info("No data yet - run `python src/load_db.py` first.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            category_filter = st.multiselect("Category", sorted(tickets["category"].unique()))
        with col2:
            risk_filter = st.multiselect("Risk tier", sorted(tickets["risk_tier"].unique()))

        filtered = tickets
        if category_filter:
            filtered = filtered[filtered["category"].isin(category_filter)]
        if risk_filter:
            filtered = filtered[filtered["risk_tier"].isin(risk_filter)]

        m1, m2, m3 = st.columns(3)
        m1.metric("Tickets", f"{len(filtered):,}")
        m2.metric("Fraud Rate", f"{filtered['is_fraud'].mean() * 100:.1f}%" if len(filtered) else "n/a")
        m3.metric("High Risk", f"{(filtered['risk_tier'] == 'High').sum():,}")

        st.bar_chart(filtered["category"].value_counts())
        st.dataframe(filtered.head(200), use_container_width=True)
