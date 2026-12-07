import httpx
import openai
import pytest

from llm_client import LLMNotConfiguredError, LLMResponseError
from pipeline import generate_with_fallback

POL = [{"title": "T", "text": "policy text"}]


def test_missing_key_falls_back_to_policy():
    def gen(*a): raise LLMNotConfiguredError("LLM_API_KEY is not set")
    assert generate_with_fallback("q", "i", "s", POL, [], generate=gen)[:2] == ("policy text", "retrieval_only")


def test_api_error_falls_back_with_message():
    exc = openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
    def gen(*a): raise exc
    resp, mode, err = generate_with_fallback("q", "i", "s", POL, [], generate=gen)
    assert (resp, mode) == ("policy text", "llm_error") and err == str(exc)


def test_empty_reply_falls_back_with_message():
    def gen(*a): raise LLMResponseError("LLM returned an empty reply")
    resp, mode, err = generate_with_fallback("q", "i", "s", POL, [], generate=gen)
    assert (resp, mode, err) == ("policy text", "llm_error", "LLM returned an empty reply")


def test_unrelated_errors_are_not_swallowed():
    def gen(*a): raise RuntimeError("bug")
    with pytest.raises(RuntimeError, match="bug"):
        generate_with_fallback("q", "i", "s", POL, [], generate=gen)


def test_success_passes_through():
    assert generate_with_fallback("q", "i", "s", POL, [], generate=lambda *a: "hi")[:2] == ("hi", "llm")
