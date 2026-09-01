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

SYSTEM_PROMPT = (
    "You are a banking support assistant. Answer the customer's question "
    "using ONLY the policy information provided below - don't invent "
    "figures, timelines, or rules that aren't in it. Keep the response to "
    "2-4 sentences, direct and reassuring, no preamble like 'Based on the "
    "policy...'. If the customer's tone suggests urgency, acknowledge that "
    "briefly before the practical steps."
)


def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env and add a key - "
                "a free Gemini key from https://aistudio.google.com/apikey works "
                "with the default LLM_BASE_URL, or clear LLM_BASE_URL to use real "
                "OpenAI instead."
            )
        base_url = os.getenv("LLM_BASE_URL") or None
        _client = OpenAI(api_key=api_key, base_url=base_url)
    return _client


def generate_response(query, intent, sentiment_label, retrieved_docs):
    context = "\n\n".join(f"[{d['title']}]\n{d['text']}" for d in retrieved_docs)
    user_prompt = (
        f"Customer query: {query}\n"
        f"Detected intent: {intent}\n"
        f"Detected tone: {sentiment_label}\n\n"
        f"Relevant policy information:\n{context}"
    )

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
    return response.choices[0].message.content.strip()
