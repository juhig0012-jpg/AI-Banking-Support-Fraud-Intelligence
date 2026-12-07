"""Streamlit interface for the banking support assistant.

Run with:
    streamlit run app.py

Needs the fraud model, policy index, ticket index (built by `python src/rag.py`),
and (for the Ticket History page) db/banking.db to already exist - run the src/
pipeline first, see README.md.
"""

import math
import sqlite3
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import DB_PATH  # noqa: E402
from pipeline import BankingAssistant  # noqa: E402
from ticket_queries import PAGE_SIZE, fetch_page, fetch_summary  # noqa: E402

st.set_page_config(page_title="Banking Support & Fraud Intelligence", layout="wide")

RISK_COLORS = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}


@st.cache_resource
def load_assistant():
    return BankingAssistant()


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
            "Someone used my card without my permission",
            height=100,
        )
    with col2:
        customer_id = st.text_input("Customer ID (optional)", "C0109")
        amount = st.number_input("Transaction amount", 0.0, 500000.0, 85000.0, step=500.0)
        location = st.text_input("Location", "Nigeria")
        hour = st.slider("Hour of day", 0, 23, 2)
        transaction_type = st.selectbox(
            "Transaction type",
            ["transfer", "inquiry", "debit", "upi", "neft", "atm_withdrawal", "card_payment"],
            index=6,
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
        elif result["generation_mode"] == "llm_error":
            st.warning(
                "LLM call failed, showing the retrieved policy passage instead: "
                f"{result['generation_error']}"
            )

        st.subheader("Suggested Action")
        st.info(result["suggested_action"])

        with st.expander("Retrieved policy sources"):
            for doc in result["retrieved_docs"]:
                st.markdown(f"**{doc['title']}** (relevance {doc['relevance_score']:.3f})")
                st.text(doc["text"])

        with st.expander("Similar past cases"):
            if not result["similar_cases"]:
                st.write("No similar past tickets found.")
            for case in result["similar_cases"]:
                st.markdown(
                    f"**{case['query']}** - {case['category']} "
                    f"(relevance {case['relevance_score']:.3f})"
                )
                st.text(f"Resolution: {case['resolution']}")

elif page == "Ticket History":
    st.subheader("Historical Tickets")

    if not DB_PATH.exists():
        st.info("No data yet - run `python src/load_db.py` first.")
        st.stop()

    conn = sqlite3.connect(DB_PATH)
    try:
        categories = [r[0] for r in conn.execute("SELECT DISTINCT category FROM tickets ORDER BY category")]
        risk_tiers = [r[0] for r in conn.execute(
            "SELECT DISTINCT risk_tier FROM tickets WHERE risk_tier IS NOT NULL ORDER BY risk_tier"
        )]

        col1, col2 = st.columns(2)
        with col1:
            category_filter = st.multiselect("Category", categories)
        with col2:
            risk_filter = st.multiselect("Risk tier", risk_tiers)

        summary = fetch_summary(conn, category_filter, risk_filter)
        m1, m2, m3 = st.columns(3)
        m1.metric("Tickets", f"{summary['tickets']:,}")
        m2.metric("Fraud Rate", f"{summary['fraud_rate'] * 100:.1f}%" if summary["tickets"] else "n/a")
        m3.metric("High Risk", f"{summary['high_risk']:,}")
        st.bar_chart(summary["by_category"])

        n_pages = max(1, math.ceil(summary["tickets"] / PAGE_SIZE))
        # keyed on the filters so a narrower filter starts back at page 1
        page_no = st.number_input("Page", 1, n_pages, key=f"page-{category_filter}-{risk_filter}")
        rows, total = fetch_page(conn, category_filter, risk_filter, page=int(page_no))
        if total:
            first = (int(page_no) - 1) * PAGE_SIZE + 1
            st.caption(f"Showing {first}-{first + len(rows) - 1} of {total:,}")
        st.dataframe(rows, use_container_width=True)
    except sqlite3.Error as exc:
        st.error(
            f"Could not read the ticket database: {exc}. It may be out of date - rebuild it with "
            "`python src/load_db.py` (or `python banking_ai_system.py`)."
        )
    finally:
        conn.close()
