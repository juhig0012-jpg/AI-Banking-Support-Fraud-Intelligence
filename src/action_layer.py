"""Suggests a concrete next action given the intent, risk tier, and urgency -
the piece that was entirely missing before. Plain rules, not a model: the
mapping from (risk, intent) to an action is a business policy decision, not
something that needs to be learned from data.
"""

ESCALATE_INTENTS = {"Fraud Alert", "Transaction Declined"}
DOCUMENT_INTENTS = {"Loan Services", "KYC Verification"}


def suggest_action(intent, risk_tier, is_urgent):
    if risk_tier == "High":
        if intent == "Fraud Alert":
            return "Block card immediately and escalate to the fraud team"
        return "Escalate to the fraud team for manual review before proceeding"

    if risk_tier == "Medium":
        if intent in ESCALATE_INTENTS:
            return "Escalate ticket to a senior support agent for review"
        return "Flag ticket for supervisor review, respond with standard guidance"

    # Low risk
    if intent in DOCUMENT_INTENTS:
        return "Request supporting documents from the customer to proceed"
    # a fraud report is urgent whatever its tone, so the frustration message
    # below would misdescribe a calmly worded one
    if intent == "Fraud Alert":
        return "Respond promptly, verify the transaction with the customer and monitor the account"
    if is_urgent:
        return "Respond promptly with standard guidance - customer is frustrated"
    return "Respond with standard guidance, no escalation needed"
