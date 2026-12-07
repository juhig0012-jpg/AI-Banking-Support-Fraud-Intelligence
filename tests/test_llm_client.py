from types import SimpleNamespace

import pytest

import llm_client
from llm_client import LLMResponseError, build_user_prompt, generate_response


def test_prompt_has_policy_and_past_case_sections():
    p = build_user_prompt("q", "Fraud Alert", "Neutral",
        [{"title": "Fraud Policy", "text": "Block card."}],
        [{"query": "card misused", "category": "Fraud Alert", "resolution": "Card blocked."}])
    assert "Relevant policy information" in p and "Fraud Policy" in p
    assert "Similar past cases" in p and "Card blocked." in p


def _fake_client(choices):
    create = lambda **kw: SimpleNamespace(choices=choices)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.mark.parametrize("choices", [
    [],
    [SimpleNamespace(message=SimpleNamespace(content=None))],
    [SimpleNamespace(message=SimpleNamespace(content="   "))],
])
def test_empty_reply_raises_response_error(monkeypatch, choices):
    monkeypatch.setattr(llm_client, "get_client", lambda: _fake_client(choices))
    with pytest.raises(LLMResponseError):
        generate_response("q", "i", "s", [], [])


def test_reply_content_is_stripped(monkeypatch):
    choices = [SimpleNamespace(message=SimpleNamespace(content="  hi  "))]
    monkeypatch.setattr(llm_client, "get_client", lambda: _fake_client(choices))
    assert generate_response("q", "i", "s", [], []) == "hi"
