# AI-Powered Banking Support & Fraud Intelligence System

NLP intent classification + sentiment detection, a real RAG pipeline (FAISS +
sentence embeddings, LLM-generated responses grounded in retrieved bank
policy documents), a fraud risk model with a three-tier risk label, a
rule-based action layer, and a Streamlit dashboard.

## Objectives

- **Automate customer support responses** - answer common banking queries
  from the bank's own policy documents and similar past tickets.
- **Detect potentially fraudulent transactions** - score each transaction
  and label it High, Medium or Low risk.
- **Assist support agents with intelligent insights** - surface intent, tone,
  urgency, similar past cases and a suggested next action for every query.

## What changed from the original version

The version of this project that existed before had a real gap between what
it looked like and what it did: the "RAG" was TF-IDF + cosine similarity
against a 10-entry Python dict (no embeddings, no vector database, no
document ingestion), there was no actual LLM call anywhere (responses were
canned text returned verbatim), no sentiment/urgency detection, no suggested-
action output, no Streamlit interface at all (just a CLI script + a static
PNG), and the fraud model was trained on 30 hand-written rows and reported a
misleading "100% accuracy". This version addresses each of those gaps -
see below for what's real now and what still needs a key from you to run
end to end.

## Architecture

```
User Query
  |
  v
Intent Classification (regex-based) + Sentiment Analysis (VADER)
  |
  v
Policy Retriever + Past-Ticket Retriever (sentence-transformers embeddings + FAISS)
  |
  v
LLM Response Generation (OpenAI-compatible client, grounded in retrieved policy
                         text and the 3 most similar past tickets' resolutions)
  |
  v
Fraud Model (Gradient Boosting) -> Risk Tier (High / Medium / Low)
  |
  v
Action Layer (rule-based: block card / escalate / request documents / respond)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add an LLM key. The default `.env.example` points at Google
Gemini's free-tier OpenAI-compatible endpoint - get a free key (no credit
card needed) at https://aistudio.google.com/apikey and paste it in as
`LLM_API_KEY`. To use real OpenAI instead, clear `LLM_BASE_URL` and set
`LLM_MODEL` to an OpenAI model id (e.g. `gpt-4o-mini`).

**Without a key**, everything still runs - intent classification, sentiment,
fraud scoring, and retrieval all work with zero external dependencies. Only
the final "LLM generates a response" step degrades: it falls back to
showing the raw retrieved policy passage instead of a generated one, and
says so explicitly rather than pretending otherwise. The same fallback
applies if a configured key fails at call time (bad key, rate limit,
network error): the query still returns, with the error message attached.

## Running it

```bash
python banking_ai_system.py     # generates data (first run only), trains
                                 # the fraud model, builds the policy and
                                 # past-ticket FAISS indexes,
                                 # runs 4 demo queries, saves the dashboard
                                 # PNG, loads db/banking.db
streamlit run app.py             # interactive query + ticket history UI
```

Each step is also runnable on its own if you want to regenerate just one
part:
```bash
python src/generate_data.py   # data/banking_data.csv (2,000 synthetic tickets)
python src/fraud_model.py     # models/fraud_model.pkl + scaler + encoders
python src/rag.py             # models/policy_index.bin from policies/*.txt and
                              # models/ticket_index.bin from the historical tickets
python src/load_db.py         # db/banking.db
```

## Project Structure

```
├── policies/               12 policy documents (real text files, not a hardcoded dict)
├── data/banking_data.csv    2,000 synthetic support tickets (generated)
├── db/schema.sql            normalized customers/tickets schema
├── models/                  fraud model, encoders, FAISS index (generated, not committed)
├── src/
│   ├── config.py            paths, thresholds, loads .env
│   ├── generate_data.py     synthetic dataset generator
│   ├── nlp.py                intent classification + sentiment/urgency
│   ├── rag.py                embeddings + FAISS index + retrieval
│   ├── llm_client.py         OpenAI-compatible client, response generation
│   ├── fraud_model.py        fraud classifier + 3-tier risk labeling
│   ├── action_layer.py       rule-based suggested actions
│   ├── pipeline.py           BankingAssistant - wires everything together
│   ├── load_db.py            scores all historical tickets into SQLite
│   ├── ticket_queries.py     paginated, parameterised ticket-history queries
│   └── evaluate.py           intent accuracy + retrieval metrics for Results
├── tests/                    pytest suite (no network, no embedding model)
├── app.py                    Streamlit UI
└── banking_ai_system.py      CLI orchestrator / demo
```

## Results

All numbers in this section except the fraud table come from
`python src/evaluate.py` (see [Evaluation](#evaluation)); the fraud table
comes from `python src/fraud_model.py`.

**Intent classification**: 87.5% accuracy over all 2,000 tickets against the
dataset's own category labels - within the spec's 85-95% target range.
The regex rules were written against the same templates that generated these
tickets, so this is not a held-out score on unseen customer wording.
Seven categories score 100%; the misses sit in four:

| Category | Accuracy |
|---|---|
| Account Inquiry | 72.0% |
| Card Management | 65.8% |
| Fraud Alert | 59.1% |
| Fund Transfer | 70.4% |

Each of those comes from a few phrasings the regex rules don't cover or
route elsewhere: "UPI payment failed but amount was debited" matches the
Transaction Declined rule before the Fund Transfer one, "How do I request a
new card" falls through to General Inquiry, and fraud tickets with no fraud
keyword ("Sudden purchase from foreign website", "Large transfer to unknown
account overseas") land in General Inquiry or Fund Transfer. Fraud Alert is
the weakest category at 59.1%. The fraud model scores every ticket
regardless of intent, so a misread intent doesn't skip fraud scoring, but it
can lose the automatic urgent flag and change the suggested action.

**Fraud detection** (2,000 tickets, 4.2% fraud rate, 25% held-out test set):

| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | 63.4% | 0.719 |
| Random Forest | 93.2% | 0.786 |
| **Gradient Boosting (best)** | **94.0%** | **0.800** |

An AUC of 0.80 on a realistically imbalanced, non-deterministic fraud
signal (night hour, international location, high amount, and the
customer's own history each nudge the probability without perfectly
determining the outcome) is a legitimate, checkable result - not the
misleading 100% the smaller dataset produced before.

**Retrieval relevance** (24 paraphrased customer questions, 2 per policy,
each labelled with the policy file that should answer it):

| Metric | Value |
|---|---|
| Hit@1 (right policy ranked first) | 83.3% |
| Hit@2 (right policy in the top 2) | 87.5% |
| Mean top-1 relevance score (cosine) | 0.479 |

4 of the 24 questions miss at rank 1. Three of them pull the UPI policy
instead of the right one (a "someone is spending my money" fraud question, a
withdraw-only KYC question, and an IFSC bank transfer question), and a
question about reactivating a card reported missing pulls the fraud policy.
The script prints each miss with its score.

**Response accuracy (grounding)**: 83.3%. This is retrieval hit@1, not a
separate grading of generated text. Responses are grounded in the
retrieved policies, top-ranked first, plus the 3 most similar past tickets
and their resolutions, with policy authoritative where they conflict. The
no-key fallback shows the top-ranked policy verbatim. With a key, the LLM
gets the top 2 policies and the past tickets, so hit@2 (87.5%) is how often
the right policy is somewhere in its context.

## Demo walkthrough

```
$ python banking_ai_system.py
...
Query      : I see a transaction of Rs 45,000 I didn't make
Intent     : Fraud Alert  |  Tone: Neutral
Risk       : Medium  (fraud probability 57.2%)
Action     : Escalate ticket to a senior support agent for review
Past cases : 3 similar (top: Fraud Alert)
Response   : Topic: UPI Payment Failed or Amount Debited but Not Received
...
             (no LLM_API_KEY set - showing retrieved passage, see README)

Query      : How do I apply for a home loan
Intent     : Loan Services  |  Tone: Neutral
Risk       : Low  (fraud probability 0.1%)
Action     : Request supporting documents from the customer to proceed
Past cases : 3 similar (top: Loan Services)
Response   : Topic: Home Loan Application
...
```

That run had no `LLM_API_KEY`, so each response is the top retrieved policy
passage; with a key it is an LLM-generated reply grounded in the policies and
past cases.

In the Streamlit app: the **Query Assistant** page lets you type a query
plus optional transaction context (amount, location, hour) and see the
intent, tone, risk tier, suggested action, and response live. Expanders show
the retrieved policy sources and the **Similar past cases** (past tickets with
their resolutions). If the LLM call fails, a warning shows the error and the
response falls back to the retrieved policy passage. The **Ticket History**
page browses the 2,000 scored historical tickets from `db/banking.db`,
filterable by category and risk tier, 50 per page; the summary metrics and
category chart follow the filters.

## Evaluation

```bash
python src/evaluate.py
```

Needs `data/banking_data.csv` and the policy index (`python src/rag.py`). It
prints overall and per-category intent accuracy, retrieval hit@1, hit@2 and
mean top-1 relevance over the labelled questions in `EVAL_QUESTIONS`, the
response accuracy (grounding) figure, and every question whose top policy
was wrong. The Results section above quotes this output.

## Testing

```bash
python -m pytest tests
```

The tests make no network calls and load no embedding model, so they run
without an API key or downloaded weights.

## Notes

- `models/` and `db/*.db` are gitignored - they're all regenerable from
  `data/banking_data.csv` and `policies/*.txt` via the scripts above.
- `.env` is gitignored - never commit your real API key. `.env.example` is
  the template with a placeholder.
- The synthetic dataset generator (`src/generate_data.py`) deliberately
  decides each transaction's features (night/international/high-amount)
  *before* deciding whether it's fraud, then lets those features nudge the
  fraud probability - an earlier version of this generator had it backwards
  (picking the location based on the already-decided fraud outcome), which
  made "international location" a perfect - and fake - predictor of fraud.
