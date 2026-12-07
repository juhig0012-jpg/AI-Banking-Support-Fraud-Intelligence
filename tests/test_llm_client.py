from llm_client import build_user_prompt


def test_prompt_has_policy_and_past_case_sections():
    p = build_user_prompt("q", "Fraud Alert", "Neutral",
        [{"title": "Fraud Policy", "text": "Block card."}],
        [{"query": "card misused", "category": "Fraud Alert", "resolution": "Card blocked."}])
    assert "Relevant policy information" in p and "Fraud Policy" in p
    assert "Similar past cases" in p and "Card blocked." in p
