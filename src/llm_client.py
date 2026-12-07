"""LLM-backed response generation - the actual "generate a context-aware
response from retrieved data" step, not a canned template lookup.

Uses the OpenAI SDK pointed at either real OpenAI or Google Gemini's
free-tier OpenAI-compatible endpoint (set LLM_BASE_URL to use the latter -
get a free key at https://aistudio.google.com/apikey, no credit card
needed). Nothing here is hardcoded to one provider or the other.
"""

import os

from openai import OpenAI

_client = None


class LLMNotConfiguredError(RuntimeError):
    """LLM_API_KEY is unset, so generation is skipped entirely."""


class LLMResponseError(Exception):
    """The provider answered, but with no usable text."""


SYSTEM_PROMPT = (
    "You are a banking support assistant. Answer the customer's question "
    "using ONLY the policy information provided below - don't invent "
    "figures, timelines, or rules that aren't in it. Keep the response to "
    "2-4 sentences, direct and reassuring, no preamble like 'Based on the "
    "policy...'. If the customer's tone suggests urgency, acknowledge that "
    "briefly before the practical steps. The similar past cases show how "
    "comparable tickets were resolved; use them as precedent, but if they "
    "conflict with the policy information, the policy is authoritative."
)


def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise LLMNotConfiguredError(
                "LLM_API_KEY is not set. Copy .env.example to .env and add a key - "
                "a free Gemini key from https://aistudio.google.com/apikey works "
                "with the default LLM_BASE_URL, or clear LLM_BASE_URL to use real "
                "OpenAI instead."
            )
        base_url = os.getenv("LLM_BASE_URL") or None
        _client = OpenAI(api_key=api_key, base_url=base_url)
    return _client


def build_user_prompt(query, intent, sentiment_label, policy_docs, similar_cases):
    policy_context = "\n\n".join(f"[{d['title']}]\n{d['text']}" for d in policy_docs)
    case_context = "\n\n".join(
        f"[{c['category']}] {c['query']}\nResolution: {c['resolution']}" for c in similar_cases
    ) or "None found."
    return (
        f"Customer query: {query}\n"
        f"Detected intent: {intent}\n"
        f"Detected tone: {sentiment_label}\n\n"
        f"Relevant policy information:\n{policy_context}\n\n"
        f"Similar past cases:\n{case_context}"
    )


def generate_response(query, intent, sentiment_label, policy_docs, similar_cases):
    user_prompt = build_user_prompt(query, intent, sentiment_label, policy_docs, similar_cases)

    client = get_client()
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )
    # Safety blocks and tool-call-only replies come back with no text.
    content = response.choices[0].message.content if response.choices else None
    if not content or not content.strip():
        raise LLMResponseError(f"LLM ({model}) returned an empty reply")
    return content.strip()
