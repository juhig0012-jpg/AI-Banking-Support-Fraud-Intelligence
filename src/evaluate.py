"""Prints the numbers the README quotes: intent accuracy over the ticket
dataset, and policy retrieval quality over a small hand-labelled question set.

Run with `python src/evaluate.py` after `python src/rag.py` has built the
policy index.
"""

import pandas as pd

from config import BANKING_DATA_CSV
from nlp import classify_intent

# Paraphrased customer questions, each mapped to the policy file that should
# answer it. Worded away from the policy titles and the dataset's ticket
# templates so retrieval can't win on exact phrasing alone.
EVAL_QUESTIONS = [
    ("Money left my account an hour ago but the figure in my app still looks the same", "account_balance.txt"),
    ("How can I see exactly how much money I have right now?", "account_balance.txt"),
    ("I typed the wrong PIN three times at the ATM and now my card won't work", "card_blocked.txt"),
    ("Can I reactivate a card I reported missing last week?", "card_blocked.txt"),
    ("What return will I get if I lock my savings away for two years?", "fixed_deposit_rates.txt"),
    ("Do senior citizens get a better rate on term deposits?", "fixed_deposit_rates.txt"),
    ("There's a charge on my statement from a shop I've never been to", "fraud_unauthorized.txt"),
    ("Someone has been spending money from my account, what should I do?", "fraud_unauthorized.txt"),
    ("Which identity papers do I need to submit to re-verify my account?", "kyc_verification.txt"),
    ("My account only lets me withdraw now, why can't I use it normally?", "kyc_verification.txt"),
    ("I want to buy a flat, how do I get the bank to finance it?", "loan_home.txt"),
    ("How many days does it take to approve a housing loan once I submit papers?", "loan_home.txt"),
    ("Why was a penalty deducted from my savings account this quarter?", "minimum_balance.txt"),
    ("How much do I need to keep in a savings account to avoid charges?", "minimum_balance.txt"),
    ("I sent money to my landlord's account using the IFSC code yesterday and it still hasn't arrived", "neft_transfer.txt"),
    ("Will I get compensation if the bank delays my inter-bank transfer?", "neft_transfer.txt"),
    ("I can't remember my internet banking password, how do I set a new one?", "netbanking_password.txt"),
    ("My registered mobile number has changed, how do I reset my online banking login?", "netbanking_password.txt"),
    ("The shop cancelled my order, when will the money come back to my card?", "refund_policy.txt"),
    ("The merchant says they returned my payment but I still don't see it", "refund_policy.txt"),
    ("My card was rejected at the supermarket checkout even though I have money", "transaction_declined.txt"),
    ("Is there a daily spending limit on my debit card?", "transaction_declined.txt"),
    ("I sent money through Google Pay, it got deducted but my friend never got it", "upi_payment_failed.txt"),
    ("My payment to a UPI ID didn't go through", "upi_payment_failed.txt"),
]


def intent_accuracy(queries, labels, classify):
    correct = sum(classify(q) == label for q, label in zip(queries, labels))
    return correct / len(queries)


def hit_at_k(retrieved, expected, k):
    hits = sum(exp in docs[:k] for docs, exp in zip(retrieved, expected))
    return hits / len(expected)


def main():
    # Imported here so the tests can use EVAL_QUESTIONS without loading the embedding model.
    from rag import PolicyRetriever

    tickets = pd.read_csv(BANKING_DATA_CSV)
    predicted = tickets["query"].map(classify_intent)
    print(f"Intent classification ({len(tickets):,} tickets, regex rules vs dataset category)")
    print(f"  Overall accuracy: {intent_accuracy(tickets['query'], tickets['category'], classify_intent):.1%}")
    for category, group in tickets.groupby("category"):
        acc = (predicted[group.index] == group["category"]).mean()
        print(f"  {category:<22} {acc:6.1%}  (n={len(group)})")

    retriever = PolicyRetriever()
    results = [retriever.retrieve(q, top_k=2) for q, _ in EVAL_QUESTIONS]
    retrieved = [[doc["source"] for doc in docs] for docs in results]
    expected = [f for _, f in EVAL_QUESTIONS]
    hit1 = hit_at_k(retrieved, expected, 1)
    mean_top1 = sum(docs[0]["relevance_score"] for docs in results) / len(results)

    print(f"\nPolicy retrieval ({len(EVAL_QUESTIONS)} labelled questions, {len({*expected})} policies)")
    print(f"  Hit@1: {hit1:.1%}")
    print(f"  Hit@2: {hit_at_k(retrieved, expected, 2):.1%}")
    print(f"  Mean top-1 relevance score: {mean_top1:.3f}")
    print(f"\nResponse accuracy (grounding): {hit1:.1%}")
    print("  Equals retrieval hit@1, not a grading of generated text: responses are grounded in the retrieved")
    print("  policies (top-ranked first), plus similar past tickets, with policy authoritative.")

    misses = [(q, exp, docs[0]) for (q, exp), docs in zip(EVAL_QUESTIONS, results) if docs[0]["source"] != exp]
    if misses:
        print(f"\nTop-1 misses ({len(misses)}):")
        for question, exp, top in misses:
            print(f"  {question}")
            print(f"    expected {exp}, got {top['source']} ({top['relevance_score']:.3f})")


if __name__ == "__main__":
    main()
