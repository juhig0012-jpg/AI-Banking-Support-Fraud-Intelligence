"""Generates a larger, more realistic banking_data.csv.

The dataset that shipped with this project had only 30 hand-written rows -
enough to demo the pipeline, but training a fraud classifier on it and
reporting "100% accuracy" was really just overfitting a trivially small,
near-linearly-separable sample, not a real result. This script builds a
bigger sample (2,000 rows) with actual signal (fraud correlates with night
hours, international locations, high amounts, and a customer's own history)
so the reported metrics mean something.

Run directly:
    python src/generate_data.py
"""

import random

import numpy as np
import pandas as pd

from config import BANKING_DATA_CSV, DOMESTIC_CITIES

RNG_SEED = 11
N_CUSTOMERS = 300
N_TICKETS = 2000

INTERNATIONAL_LOCATIONS = ["London", "Dubai", "Singapore", "New York", "Nigeria", "Russia", "USA"]
# fixed order: list(DOMESTIC_CITIES) follows set hash order, which changes per
# process; this is the order the committed banking_data.csv was generated with
DOMESTIC_LOCATIONS = ["Mumbai", "Ahmedabad", "Delhi", "Hyderabad", "Pune", "Bangalore", "Chennai", "Kolkata"]
assert set(DOMESTIC_LOCATIONS) == DOMESTIC_CITIES

TXN_TYPES = ["transfer", "inquiry", "debit", "upi", "neft", "atm_withdrawal", "card_payment"]

# (query template, category, needs_amount) - category feeds both the intent
# label and picks which policy doc should be the "right" retrieval match
QUERY_TEMPLATES = {
    "Account Inquiry": [
        "My account balance is not updated after transaction",
        "Balance shown is different from what I expected",
        "I transferred money but my balance didn't change",
        "Why is my available balance lower than my actual balance",
    ],
    "General Inquiry": [
        "I want to check my last 5 transactions",
        "How do I download my account statement",
        "Can you show me my recent transaction history",
    ],
    "Fraud Alert": [
        "Unauthorized transaction detected on my card",
        "I see a transaction of {amount} I didn't make",
        "Multiple withdrawals from ATM I never visited",
        "Someone used my card without my permission",
        "Sudden purchase from foreign website for electronics",
        "Large transfer to unknown account overseas",
        "Repeated failed login attempts on my account",
    ],
    "Loan Services": [
        "How do I apply for a home loan",
        "What documents are needed for a personal loan",
        "What is the status of my loan application",
    ],
    "Transaction Declined": [
        "Transaction declined even though I have balance",
        "My card payment got declined at the store",
        "Why did my online payment fail",
    ],
    "Card Management": [
        "My debit card is blocked how to unblock",
        "I lost my card, please block it immediately",
        "How do I request a new card",
    ],
    "Investment Query": [
        "What are the interest rates for fixed deposit",
        "Can I break my FD before maturity",
        "How do I open a recurring deposit",
    ],
    "NetBanking Support": [
        "I forgot my net banking password",
        "Unable to login to net banking",
        "OTP not received for net banking login",
    ],
    "Fund Transfer": [
        "My NEFT transfer is not credited yet",
        "UPI payment failed but amount was debited",
        "How long does RTGS take to reflect",
    ],
    "KYC Verification": [
        "My account is showing KYC pending",
        "What documents do I need for KYC update",
        "My withdrawal is blocked due to KYC",
    ],
    "Refund/Dispute": [
        "I cancelled my order but haven't received a refund",
        "Merchant refund not showing in my account",
        "I want to raise a dispute for a wrong charge",
    ],
}

# fraud is realistically concentrated in a handful of categories - a "loan
# status" query being fraud makes no sense, so don't force every category
# to have a chance of it
FRAUD_ELIGIBLE_CATEGORIES = {"Fraud Alert", "Transaction Declined", "Fund Transfer"}

# how a ticket of each category was closed out - gives past tickets something
# worth retrieving as a "similar case", not just the query text
RESOLUTIONS = {
    "Account Inquiry": "Balance reconciled after pending transactions settled; customer shown the updated ledger.",
    "General Inquiry": "Walked the customer through mini statement and statement download in net banking.",
    "Fraud Alert": "Transaction reviewed and found genuine after customer verification; card kept active.",
    "Loan Services": "Shared the document checklist and application link; application tracked by loan desk.",
    "Transaction Declined": "Decline traced to a daily limit or merchant issue; limit reset and customer advised to retry.",
    "Card Management": "Card blocked on request and a replacement dispatched to the registered address.",
    "Investment Query": "Shared current FD/RD rates and premature withdrawal terms; booking done through net banking.",
    "NetBanking Support": "Login reset through the forgot password flow after OTP to the registered mobile.",
    "Fund Transfer": "Transfer traced with the beneficiary bank; amount credited or auto-reversed within the TAT.",
    "KYC Verification": "KYC documents collected and verified; account restrictions lifted.",
    "Refund/Dispute": "Dispute raised with the merchant; refund credited after chargeback review.",
}
FRAUD_RESOLUTION = (
    "Card blocked, transaction disputed and escalated to the fraud team; "
    "provisional credit issued within 10 working days."
)


def resolution_for(category, is_fraud):
    return FRAUD_RESOLUTION if is_fraud else RESOLUTIONS[category]


def _make_customers(rng):
    rows = []
    for i in range(1, N_CUSTOMERS + 1):
        # a customer's own past fraud rate - a few genuinely have a spotty
        # history, most don't, mirrors how real fraud tends to cluster
        history_rate = float(np.clip(rng.beta(1.5, 20), 0.0, 0.6))
        rows.append({"customer_id": f"C{i:04d}", "fraud_history_rate": round(history_rate, 3)})
    return pd.DataFrame(rows)


def _pick_location(rng):
    # international location is decided on its own, before fraud is - about
    # 1 in 12 tickets are international regardless of outcome. fraud_prob
    # below then leans on *this* as a feature, rather than the location
    # being picked based on an already-decided fraud outcome, which would
    # make it a perfect (and fake) predictor instead of a real signal
    if rng.random() < 0.08:
        return rng.choice(INTERNATIONAL_LOCATIONS)
    return rng.choice(DOMESTIC_LOCATIONS)


def generate_tickets(rng, customers):
    customer_ids = customers["customer_id"].tolist()
    weights = np.ones(len(customer_ids)) / len(customer_ids)

    rows = []
    for i in range(1, N_TICKETS + 1):
        category = rng.choice(list(QUERY_TEMPLATES.keys()))
        template = rng.choice(QUERY_TEMPLATES[category])

        customer_id = rng.choice(customer_ids, p=weights)
        customer_row = customers.loc[customers["customer_id"] == customer_id].iloc[0]

        hour = int(rng.integers(0, 24))
        is_night = hour < 6 or hour > 22
        location = _pick_location(rng)
        is_international = location in INTERNATIONAL_LOCATIONS
        txn_type = rng.choice(TXN_TYPES)

        no_amount_categories = (
            "General Inquiry", "Loan Services", "NetBanking Support",
            "Investment Query", "KYC Verification",
        )
        if category in no_amount_categories:
            amount = 0
        else:
            # occasionally a genuinely large transaction regardless of
            # outcome - drawn before fraud is decided, so "high amount"
            # ends up correlated with fraud rather than a guaranteed tell
            amount = round(float(rng.exponential(4000) + 200), 2)
            if rng.random() < 0.08:
                amount = round(float(rng.uniform(20000, 150000)), 2)
        high_amount = amount > 15000

        eligible = category in FRAUD_ELIGIBLE_CATEGORIES
        # base rate nudged up by each risk factor independently - night hour,
        # international location, unusually high amount, and this customer's
        # own history - so the model has several genuinely correlated (but
        # none perfectly separating) features to actually learn from
        fraud_prob = 0.0
        if eligible:
            fraud_prob = (
                0.04
                + (0.10 if is_night else 0)
                + (0.20 if is_international else 0)
                + (0.15 if high_amount else 0)
                + customer_row["fraud_history_rate"] * 0.5
            )
            fraud_prob = float(np.clip(fraud_prob, 0.01, 0.85))
        is_fraud = int(rng.random() < fraud_prob)

        query = template.format(amount=f"Rs {amount:,.0f}") if "{amount}" in template else template

        rows.append({
            "transaction_id": f"T{i:04d}",
            "customer_id": customer_id,
            "query": query,
            "amount": amount,
            "transaction_type": txn_type,
            "location": location,
            "hour": hour,
            "is_fraud": is_fraud,
            "category": category,
            # derived from values above, no rng draw, so existing columns stay identical
            "resolution": resolution_for(category, is_fraud),
        })

    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(RNG_SEED)
    random.seed(RNG_SEED)

    customers = _make_customers(rng)
    tickets = generate_tickets(rng, customers)

    BANKING_DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    tickets.to_csv(BANKING_DATA_CSV, index=False)

    print(f"Wrote {len(tickets):,} rows to {BANKING_DATA_CSV}")
    print(f"Fraud rate: {tickets['is_fraud'].mean():.1%}")
    print(tickets["category"].value_counts())


if __name__ == "__main__":
    main()
