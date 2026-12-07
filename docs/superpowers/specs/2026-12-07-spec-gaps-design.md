# Close the gaps against the GUVI project spec

## Why

The project is evaluated against the GUVI spec ("AI-Powered Banking Support &
Fraud Intelligence System using NLP + RAG"). A gap review found the pipeline
mostly in place but missing pieces an evaluator will check: retrieval of past
cases, robust LLM error handling, reproducible metrics, pagination, and tests.

## Goals

1. **Retrieve past tickets, not just policies** (spec Step 2: "Policies, Past
   tickets, Case histories"; sample workflow: "Similar past cases").
2. **Resolution field on tickets** (spec dataset #1: query, category, resolution).
3. **LLM API errors never crash a query** (spec guideline: try-except for API errors).
4. **Reproducible metrics** (spec "Metrics to Show": response accuracy, retrieval
   relevance score; "intent classification ~85-95%").
5. **Paginated Ticket History** (spec: avoid loading all data at once).
6. **Tests and a README Objectives section** (spec general best practices).

## Non-goals

- No change to the fraud model, its features, or its reported results.
- No switch to the external RAG_Banking_DataSet.
- No new UI pages beyond what's needed to show past cases.

## Anti-goals

- Regenerating the dataset in a way that changes existing rows (would silently
  change every published fraud number).
- README numbers that no script produces.
- Committing `.env` or any API key.

## Approaches (retrieval of past tickets)

- **A. Second FAISS index over tickets (chosen).** Policies and tickets are
  indexed separately; a query gets top-2 policies + top-3 similar past cases,
  passed to the LLM as two labelled context sections. Keeps policy grounding
  clean and lets the UI show the two kinds separately.
- **B. One combined index.** Simpler, but 2,000 short templated ticket texts
  would crowd the 12 policies out of the top-k.
- **C. Keyword/SQL lookup of tickets by intent.** Not "retrieval via embeddings"
  as the spec asks.

## Design

- **Resolution:** `generate_data.py` derives `resolution` from `category` (and
  `is_fraud` for Fraud Alert) via a fixed mapping, computed after the RNG loop
  so no random draws change - every existing column stays byte-identical.
  Regenerate `data/banking_data.csv`; add `resolution` to `db/schema.sql` and
  `load_db.py`.
- **Ticket index:** `rag.py` gains `build_ticket_index()` and `TicketRetriever`
  (same embedding model, `IndexFlatIP`, normalized vectors). Index files go in
  `models/` (gitignored). Duplicate query texts (templates repeat) are
  de-duplicated at retrieval time so the 3 past cases aren't the same sentence.
- **Pipeline:** `handle_query` returns `similar_cases`; the LLM prompt gets a
  "Similar past cases" section. `banking_ai_system.py` builds the ticket index
  if missing.
- **LLM errors:** `pipeline.py` catches the missing-key `RuntimeError` and
  `openai.APIError` (connection, auth, rate limit) separately; both fall back to
  the top retrieved policy text, with `generation_mode` of `retrieval_only` or
  `llm_error` and a message the UI shows.
- **Evaluation:** `src/evaluate.py` prints (a) intent accuracy of
  `classify_intent` vs `category` across all tickets, (b) retrieval hit@1, hit@2
  and mean top-1 relevance score over a labelled set of ~25 questions, each
  mapped to the policy file it should retrieve. "Response accuracy" is reported
  as retrieval hit@1, because responses are generated only from the retrieved
  policy; the README says so plainly. README Results quote the script's output.
- **Pagination:** Ticket History builds a parameterised SQL `WHERE` from the
  filters, fetches `COUNT(*)` plus `LIMIT 50 OFFSET n`; page number control.
  Metrics on that page come from SQL aggregates, not a full table load.
- **Streamlit:** Query page shows a "Similar past cases" expander (query,
  category, resolution, relevance) and the LLM-error caption when relevant.
- **Tests:** `tests/` with pytest - intent rules, action layer, risk tiers,
  resolution mapping, evaluate metric math, pipeline fallback with a stubbed LLM
  that raises. No network or model downloads in tests.
- **README:** Objectives section; ticket retrieval and evaluation documented;
  Results updated from `evaluate.py`.

## Left to the builder

Exact resolution wording, the labelled evaluation questions, and test layout.
