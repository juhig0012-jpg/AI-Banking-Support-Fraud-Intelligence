from action_layer import suggest_action


def test_high_risk_fraud_blocks_card():
    assert suggest_action("Fraud Alert", "High", True).startswith("Block card")


def test_low_risk_fraud_report_is_not_called_frustration():
    action = suggest_action("Fraud Alert", "Low", True)
    assert "frustrated" not in action
    assert "verify" in action.lower()


def test_low_risk_frustrated_customer_gets_prompt_reply():
    assert "frustrated" in suggest_action("Account Inquiry", "Low", True)


def test_low_risk_documents_intent_requests_documents():
    assert suggest_action("KYC Verification", "Low", True).startswith("Request supporting documents")
