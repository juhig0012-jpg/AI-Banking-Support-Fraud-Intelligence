"""Text cleaning, intent classification, and sentiment/urgency detection."""

import re

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_sentiment_analyzer = SentimentIntensityAnalyzer()

# checked in order, first match wins - "fraud" and "suspended" both showing
# up should land on Fraud Alert, not get shadowed by a more generic match
INTENT_PATTERNS = [
    ("Fraud Alert", r"unauthorized|fraud|didn.?t make|never visited|without my permission|stolen"),
    ("KYC Verification", r"kyc"),
    ("Card Management", r"card.*(block|lost|stolen)|block.*card|unblock"),
    ("Transaction Declined", r"declined|failed|payment fail"),
    ("Fund Transfer", r"neft|rtgs|upi|transfer"),
    ("Loan Services", r"loan"),
    ("NetBanking Support", r"net ?banking|login|password|otp"),
    ("Investment Query", r"fixed deposit|\bfd\b|recurring deposit|interest rate"),
    ("Refund/Dispute", r"refund|dispute|chargeback|cancelled my order"),
    ("Account Inquiry", r"balance"),
    ("General Inquiry", r"transaction history|statement|last \d+ transactions"),
]


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def classify_intent(query):
    cleaned = clean_text(query)
    for label, pattern in INTENT_PATTERNS:
        if re.search(pattern, cleaned):
            return label
    return "General Inquiry"


def analyze_sentiment(query):
    """VADER gives a compound score from -1 (very negative) to +1 (very
    positive). For a support query, a strongly negative score is the closest
    proxy we have to "this customer is frustrated/urgent" - VADER wasn't
    built for banking complaints specifically, but it does pick up on the
    same signals (profanity-adjacent words, exclamation marks, ALL CAPS,
    words like "never", "worst", "immediately") that a real urgency-
    detection model would use anyway.

    Returns (label, compound_score) where label is one of
    "Frustrated", "Neutral", "Calm".
    """
    scores = _sentiment_analyzer.polarity_scores(str(query))
    compound = scores["compound"]
    if compound <= -0.3:
        label = "Frustrated"
    elif compound >= 0.3:
        label = "Calm"
    else:
        label = "Neutral"
    return label, compound


def is_urgent(query, intent):
    """A query counts as urgent if it's frustrated in tone, or if the intent
    itself is inherently time-sensitive (fraud) regardless of how it's
    phrased - a calmly-worded fraud report is still urgent."""
    sentiment_label, _ = analyze_sentiment(query)
    return sentiment_label == "Frustrated" or intent == "Fraud Alert"
