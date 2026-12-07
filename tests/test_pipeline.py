import httpx
import openai

from pipeline import generate_with_fallback

POL = [{"title": "T", "text": "policy text"}]


def test_missing_key_falls_back_to_policy():
    def gen(*a): raise RuntimeError("LLM_API_KEY is not set")
    assert generate_with_fallback("q", "i", "s", POL, [], generate=gen)[:2] == ("policy text", "retrieval_only")


def test_api_error_falls_back_with_message():
    def gen(*a): raise openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
    resp, mode, err = generate_with_fallback("q", "i", "s", POL, [], generate=gen)
    assert (resp, mode) == ("policy text", "llm_error") and err


def test_success_passes_through():
    assert generate_with_fallback("q", "i", "s", POL, [], generate=lambda *a: "hi")[:2] == ("hi", "llm")
