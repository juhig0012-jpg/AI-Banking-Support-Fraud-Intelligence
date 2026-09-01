# AI-Powered Banking Support & Fraud Intelligence — How to Run It & Code Walkthrough

This document has two parts:

1. **How to run the project**, start to finish, on a clean machine.
2. **A line-by-line explanation of every script** — `src/config.py`,
   `src/generate_data.py`, `src/nlp.py`, `src/rag.py`, `src/llm_client.py`,
   `src/fraud_model.py`, `src/action_layer.py`, `src/pipeline.py`,
   `src/load_db.py`, `app.py`, `banking_ai_system.py`, and `db/schema.sql`.

For the "what does the spec ask for vs. what's actually here" context (what
was missing before, the real accuracy/AUC numbers, the dataset-generation
bug I caught and fixed), see `README.md`. This document is purely about the
code.

---

## Part 1 — How to Run the Project

### 1. Prerequisites

- Python 3.9+
- (Optional, for real LLM-generated responses) a free Gemini API key from
  https://aistudio.google.com/apikey, or an OpenAI key

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Installs `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `joblib`,
`faiss-cpu`, `sentence-transformers`, `vaderSentiment`, `openai`,
`python-dotenv`, `streamlit`. The first run of `src/rag.py` downloads the
`all-MiniLM-L6-v2` embedding model (a few hundred MB) from Hugging Face -
that only happens once, it's cached afterward.

### 3. Set up your `.env` (optional but recommended)

```bash
cp .env.example .env
```

Edit `.env` and paste a key into `LLM_API_KEY`. Without one, everything
still runs - intent classification, sentiment, fraud scoring, and retrieval
all work with zero external calls. Only the final "LLM generates a
response" step degrades: it falls back to showing the raw retrieved policy
passage instead, and says so explicitly.

### 4. Run the pipeline, in this order, from the project root

```bash
python banking_ai_system.py     # does steps below automatically if missing,
                                 # then runs 4 demo queries + builds the dashboard
streamlit run app.py             # interactive UI
```

Or run each step individually:
```bash
python src/generate_data.py   # data/banking_data.csv (2,000 synthetic tickets)
python src/fraud_model.py     # models/fraud_model.pkl + scaler + encoders
python src/rag.py             # models/policy_index.bin (FAISS) from policies/*.txt
python src/load_db.py         # db/banking.db
```

Every script resolves its own paths from `src/config.py` (itself resolved
from `__file__`, not the terminal's current directory), so it doesn't
matter whether you run these from the project root or from inside `src/`.

### 5. If something goes wrong

| Symptom | Fix |
|---|---|
| `FileNotFoundError` for a model/index file | Run the missing earlier pipeline step |
| Response always says "no LLM_API_KEY set" | Copy `.env.example` to `.env` and add a key |
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| Slow first run | Normal - downloading/loading the embedding model happens once |

---

## Part 2 — Code Walkthrough

### `src/config.py`

Every path, threshold, and constant the rest of the project imports from -
nothing else hard-codes a path or a magic number.

```python
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
```

`Path(__file__).resolve().parent.parent` is the same "resolve from this
file's own location" trick used in every other project this session -
`config.py` lives in `src/`, so one `.parent` gets to `src/`, the second
gets to the project root. `load_dotenv(BASE_DIR / ".env")` reads the `.env`
file (if it exists - `load_dotenv` silently does nothing if it doesn't) and
populates `os.environ` with whatever's in it, which is what lets
`llm_client.py`'s plain `os.getenv("LLM_API_KEY")` calls find the key
later. This runs as a *side effect of importing config* - every other
module in this project imports something from `config`, so by the time any
of them actually needs an environment variable, it's already loaded.

```python
FRAUD_FEATURES = [
    "amount", "hour", "location_enc", "txn_type_enc",
    "is_night", "high_amount", "is_international",
    "customer_fraud_history_rate",
]
```

This exact list, in this exact order, is what `fraud_model.py` trains on
*and* what `pipeline.py` builds a single-row DataFrame with at prediction
time - keeping it in one shared place means the training features and the
live-prediction features can't silently drift out of sync with each other.

`HIGH_RISK_THRESHOLD = 0.70` / `MEDIUM_RISK_THRESHOLD = 0.30` are the two
cutoffs `fraud_model.risk_tier()` uses to turn a raw probability into
High/Medium/Low - named constants here rather than inline numbers in that
function, so tuning the thresholds later means changing one file.

---

### `src/generate_data.py`

Builds the 2,000-row synthetic dataset. Exists because the original 30-row
dataset was too small to train anything meaningfully or trust a reported
accuracy on.

#### Lines 22-29 — configuration

```python
RNG_SEED = 11
N_CUSTOMERS = 300
N_TICKETS = 2000

INTERNATIONAL_LOCATIONS = ["London", "Dubai", "Singapore", "New York", "Nigeria", "Russia", "USA"]
DOMESTIC_LOCATIONS = list(DOMESTIC_CITIES)

TXN_TYPES = ["transfer", "inquiry", "debit", "upi", "neft", "atm_withdrawal", "card_payment"]
```

`RNG_SEED = 11` feeds a single `np.random.default_rng` instance created once
in `main()` and threaded through every helper as the `rng` argument - same
reproducibility reasoning as the other synthetic-data generators in this
session's other projects: run this script twice, get identical output both
times.

#### Lines 33-94 — `QUERY_TEMPLATES`

```python
QUERY_TEMPLATES = {
    "Account Inquiry": [...],
    "General Inquiry": [...],
    "Fraud Alert": [
        "Unauthorized transaction detected on my card",
        "I see a transaction of {amount} I didn't make",
        ...
    ],
    ...
}
```

A dict mapping each of the 11 intent categories to a handful of realistic
query phrasings for that category. The `{amount}` placeholder in one Fraud
Alert template gets filled in later with the actual generated amount
(`template.format(amount=...)`), so the query text and the numeric `amount`
column stay consistent with each other rather than the query saying one
number and the column recording a different one.

#### Line 99 — `FRAUD_ELIGIBLE_CATEGORIES`

```python
FRAUD_ELIGIBLE_CATEGORIES = {"Fraud Alert", "Transaction Declined", "Fund Transfer"}
```

Only these three categories ever get a nonzero fraud probability - a "loan
status" or "KYC pending" query being fraud doesn't make sense, so those
categories are hard-locked to `is_fraud = 0` rather than technically
allowing (and then almost always failing) a fraud roll for every category.

#### Lines 102-109 — `_make_customers()`

```python
def _make_customers(rng):
    rows = []
    for i in range(1, N_CUSTOMERS + 1):
        history_rate = float(np.clip(rng.beta(1.5, 20), 0.0, 0.6))
        rows.append({"customer_id": f"C{i:04d}", "fraud_history_rate": round(history_rate, 3)})
    return pd.DataFrame(rows)
```

`rng.beta(1.5, 20)` draws from a Beta distribution shaped so most values
cluster low (a typical customer rarely has a fraud incident) with a long
tail toward higher values (a genuine minority have a spottier history) -
the same "persistent per-entity trait drawn from a skewed distribution"
pattern used for customers/drivers in the rapido-insights generator, here
representing each customer's latent tendency to be involved in a fraud
case (through no fault of their own - being targeted, not committing it).

#### Lines 112-120 — `_pick_location()`

```python
def _pick_location(rng):
    if rng.random() < 0.08:
        return rng.choice(INTERNATIONAL_LOCATIONS)
    return rng.choice(DOMESTIC_LOCATIONS)
```

About 1 in 12 tickets get an international location, decided completely on
its own with no reference to fraud at all. The comment right above this
function (in the actual file) explains why this matters so much: an
earlier version of this function took an `is_fraud_leaning` argument and
only picked an international location *when the ticket was already known
to be fraud* - which made "location is international" a perfect, 100%-
accurate (and completely fake) predictor of fraud, since by construction
every international-location row was fraud and every fraud row got an
international location. Deciding location first, independently, and only
*afterward* letting it nudge the fraud probability (see below) is what
makes it a genuine, imperfect correlation instead of a leaked label.

#### Lines 123-187 — `generate_tickets()`

The core generator - one row per ticket, and the part that had the actual
bug.

```python
hour = int(rng.integers(0, 24))
is_night = hour < 6 or hour > 22
location = _pick_location(rng)
is_international = location in INTERNATIONAL_LOCATIONS
txn_type = rng.choice(TXN_TYPES)
```

Every one of these - hour, location, transaction type - is drawn
completely independently, before anything about fraud is decided. This
ordering is the fix for the bug: every *feature* gets decided first, and
only then does the *outcome* (fraud or not) get computed from those
features - never the other way around.

```python
no_amount_categories = (
    "General Inquiry", "Loan Services", "NetBanking Support",
    "Investment Query", "KYC Verification",
)
if category in no_amount_categories:
    amount = 0
else:
    amount = round(float(rng.exponential(4000) + 200), 2)
    if rng.random() < 0.08:
        amount = round(float(rng.uniform(20000, 150000)), 2)
high_amount = amount > 15000
```

Categories that aren't inherently about a specific transaction (a loan
status question, a KYC question) get `amount = 0` - there's no real
transaction amount attached to those queries. For the rest,
`rng.exponential(4000) + 200` draws a realistic "mostly small, occasional
large" transaction size, and separately, 8% of the time, the amount gets
overridden to something genuinely large (Rs 20,000-150,000) *regardless of
what category or fraud outcome eventually gets decided* - this is the same
fix as location: a large amount is drawn on its own merits, not because the
ticket was pre-destined to be fraud. `high_amount = amount > 15000` is a
boolean feature computed directly from that already-decided amount.

```python
eligible = category in FRAUD_ELIGIBLE_CATEGORIES
fraud_prob = 0.0
if eligible:
    fraud_prob = (
        0.04
        + (0.10 if is_night else 0)
        + (0.20 if is_international else 0)
        + (0.15 if high_amount else 0)
        + customer_row["fraud_history_rate"] * 0.5
    )
    fraud_prob = float(np.clip(fraud_prob, 0.01, 0.85))
is_fraud = int(rng.random() < fraud_prob)
```

Only now, with every feature already fixed, does fraud probability get
computed - starting from a small base rate (4%) and adding independent
bumps for each risk factor that's actually present on this ticket. Every
bump is small enough that no single factor pushes the probability to 0% or
100% on its own - `is_international` alone adds 20 points, not a
guarantee - so a model trained on this data has to genuinely weigh several
correlated-but-imperfect signals together, exactly like a real fraud model
would, rather than keying off one leaked giveaway feature.
`np.clip(fraud_prob, 0.01, 0.85)` keeps the final probability inside a sane
range regardless of how many risk factors stack up.
`rng.random() < fraud_prob` is the actual coin flip that decides the
outcome, using the just-computed probability.

---

### `src/nlp.py`

Intent classification and the sentiment/urgency detection that didn't
exist before at all.

#### Lines 11-23 — `INTENT_PATTERNS`

```python
INTENT_PATTERNS = [
    ("Fraud Alert", r"unauthorized|fraud|didn.?t make|never visited|without my permission|stolen"),
    ("KYC Verification", r"kyc"),
    ("Card Management", r"card.*(block|lost|stolen)|block.*card|unblock"),
    ("Transaction Declined", r"declined|failed|payment fail"),
    ("Fund Transfer", r"neft|rtgs|upi|transfer"),
    ...
]
```

A list of `(label, regex_pattern)` pairs, checked *in order* -
`classify_intent()` below returns the first one whose pattern matches, so
the ordering itself is part of the logic: Fraud Alert is checked before
everything else specifically so a fraud-adjacent phrase doesn't get caught
by a more generic later pattern (the comment right above the list spells
this out - "fraud" and "suspended" should land on Fraud Alert, not get
shadowed). `didn.?t make` uses `.?` to match both "didn't make" and "didnt
make" (with or without the apostrophe) in one pattern, since
`clean_text()` (below) hasn't run yet when this is written but does strip
punctuation before matching actually happens - belt-and-suspenders against
either spelling surviving.

#### Lines 26-30 — `clean_text()`

```python
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
```

Lowercases, strips everything that isn't a letter/digit/whitespace
(punctuation, currency symbols, apostrophes), then collapses runs of
whitespace into single spaces. This runs before intent matching, so the
regex patterns above never need to account for case or punctuation
variation themselves.

#### Lines 33-38 — `classify_intent()`

```python
def classify_intent(query):
    cleaned = clean_text(query)
    for label, pattern in INTENT_PATTERNS:
        if re.search(pattern, cleaned):
            return label
    return "General Inquiry"
```

Walks `INTENT_PATTERNS` in order, returns the label of the first pattern
that matches anywhere in the cleaned text (`re.search`, not `re.match` -
the pattern doesn't have to be at the start of the string). If nothing
matches at all, `"General Inquiry"` is the fallback - a reasonable default
for a query that doesn't clearly fit any specific category.

#### Lines 41-61 — `analyze_sentiment()`

```python
def analyze_sentiment(query):
    """..."""
    scores = _sentiment_analyzer.polarity_scores(str(query))
    compound = scores["compound"]
    if compound <= -0.3:
        label = "Frustrated"
    elif compound >= 0.3:
        label = "Calm"
    else:
        label = "Neutral"
    return label, compound
```

`_sentiment_analyzer` is a module-level `SentimentIntensityAnalyzer`
instance (VADER, created once at import time at line 7 rather than
re-instantiated on every call - it loads a lexicon internally, so building
it once is cheap to reuse, expensive to rebuild per query).
`.polarity_scores(text)` returns several scores; `compound` is VADER's
single normalized summary score from -1 (very negative) to +1 (very
positive). The two thresholds (±0.3) turn that continuous score into three
buckets - the docstring is upfront about the honest limitation here: VADER
was built for general social-media-style text, not banking complaints
specifically, but it responds to the same surface signals (exclamation
marks, ALL CAPS, words like "worst"/"never"/"immediately") that a
purpose-built urgency classifier would also key off, so it's a reasonable
practical stand-in rather than a perfect match for the task.

#### Lines 64-69 — `is_urgent()`

```python
def is_urgent(query, intent):
    sentiment_label, _ = analyze_sentiment(query)
    return sentiment_label == "Frustrated" or intent == "Fraud Alert"
```

Urgency isn't *only* about tone - the docstring's own example is the key
insight: a calmly-worded fraud report ("I noticed an unauthorized charge
on my account") is still objectively urgent regardless of how politely
it's phrased, so this treats *either* a frustrated tone *or* a
Fraud-Alert intent as sufficient to flag urgency, rather than requiring
both or relying on tone alone.

---

### `src/rag.py`

The actual retrieval half of RAG - real sentence embeddings, real FAISS,
replacing the old TF-IDF-cosine-similarity-over-a-hardcoded-dict approach
entirely.

#### Lines 24-28 — `get_embedding_model()`

```python
_model = None

def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model
```

Loads the `all-MiniLM-L6-v2` sentence-transformer model once and caches it
in a module-level global - this model takes a moment to load from disk (and
the first time ever, to download), so every function that needs embeddings
calls this getter instead of instantiating a fresh `SentenceTransformer`
per call.

#### Lines 31-39 — `load_policy_documents()`

```python
def load_policy_documents():
    docs = []
    for path in sorted(POLICIES_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        title = text.splitlines()[0].replace("Topic:", "").strip()
        docs.append({"source": path.name, "title": title, "text": text})
    if not docs:
        raise ValueError(f"No policy documents found in {POLICIES_DIR}")
    return docs
```

Reads every `.txt` file in `policies/` - `sorted(...)` gives a stable,
reproducible ordering regardless of filesystem listing order (same
reasoning as `get_image_paths()` in the visual-product-similarity project).
Each policy file's first line is a `Topic: ...` header by convention (see
any file in `policies/`); `text.splitlines()[0].replace("Topic:",
"").strip()` extracts just the topic name from that header line to use as
a short, human-readable title, separate from the full document body. The
`if not docs: raise ValueError(...)` guard fails loudly and immediately if
the policies folder is empty or missing, rather than silently building an
empty (and useless) index.

#### Lines 42-60 — `build_policy_index()`

```python
def build_policy_index():
    docs = load_policy_documents()
    model = get_embedding_model()

    texts = [d["text"] for d in docs]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    ...
    faiss.write_index(index, str(POLICY_INDEX_FILE))
    np.save(POLICY_EMBEDDINGS_FILE, embeddings)
    with open(POLICY_CHUNKS_FILE, "wb") as f:
        pickle.dump(docs, f)
```

`model.encode(texts, normalize_embeddings=True)` embeds every policy
document's full text into a dense vector *and* L2-normalizes each one in
the same call (sentence-transformers has this built in, unlike the manual
`l2_normalize()` helper written by hand in the visual-product-similarity
project) - same reasoning as everywhere else this pattern shows up: once
vectors are unit-length, FAISS's inner-product search becomes equivalent
to cosine similarity. `faiss.IndexFlatIP(dimension)` is an *exact* (not
approximate) index - deliberately not the HNSW approach used in
visual-product-similarity, because with only 12 policy documents, building
an approximate-nearest-neighbor graph would be pure overhead for zero
benefit; exact search over 12 vectors is already instant. Three things get
saved: the FAISS index itself (`.bin`), the raw embedding vectors as a
plain numpy array (`.npy`, mostly useful for offline inspection/debugging),
and the original document dicts via pickle (`policy_chunks.pkl`) - the
index only knows about *vector positions*, so this pickle file is what
lets `PolicyRetriever` map a matched position back to the actual title/text
that document represents.

#### Lines 63-86 — `PolicyRetriever`

```python
class PolicyRetriever:
    def __init__(self):
        if not POLICY_INDEX_FILE.exists():
            raise FileNotFoundError(
                f"{POLICY_INDEX_FILE} not found - run `python src/rag.py` first "
                "to build the policy index."
            )
        self.index = faiss.read_index(str(POLICY_INDEX_FILE))
        with open(POLICY_CHUNKS_FILE, "rb") as f:
            self.docs = pickle.load(f)
        self.model = get_embedding_model()
```

The explicit `if not POLICY_INDEX_FILE.exists(): raise FileNotFoundError(...)`
check exists because `faiss.read_index()` on a missing file raises FAISS's
own generic, unhelpful C++-level error rather than a clear Python message -
checking first and raising a message that names the exact fix (`run python
src/rag.py`) is much more useful to whoever hits this.

```python
def retrieve(self, query, top_k=2):
    query_vec = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    scores, indices = self.index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        doc = dict(self.docs[idx])
        doc["relevance_score"] = float(score)
        results.append(doc)
    return results
```

Embeds the *query* the same way the documents were embedded (same model,
same normalization - embeddings from different models or normalization
schemes aren't comparable to each other). `self.model.encode([query], ...)`
wraps the single query in a list because `encode()` is built for batches;
`[0]` on the result would be the one row, but here it's kept as a
single-row array since `index.search()` also expects a batch (even a
batch of one). `if idx == -1: continue` skips the case where FAISS can't
fill the requested `top_k` (won't actually happen with `top_k=2` against
12 documents, but the same defensive pattern shows up in every FAISS
search in this session's projects). `dict(self.docs[idx])` copies the
stored document dict rather than mutating the shared one directly -
otherwise attaching `relevance_score` to it would permanently pollute
`self.docs[idx]` with the score from whichever query happened to run last.

---

### `src/llm_client.py`

The actual generation step - an LLM call grounded in the retrieved policy
text, not a canned lookup.

#### Lines 16-23 — `SYSTEM_PROMPT`

```python
SYSTEM_PROMPT = (
    "You are a banking support assistant. Answer the customer's question "
    "using ONLY the policy information provided below - don't invent "
    "figures, timelines, or rules that aren't in it. Keep the response to "
    "2-4 sentences, direct and reassuring, no preamble like 'Based on the "
    "policy...'. If the customer's tone suggests urgency, acknowledge that "
    "briefly before the practical steps."
)
```

This is the instruction that constrains the LLM to only use what was
actually retrieved - the "using ONLY the policy information provided
below - don't invent figures, timelines, or rules" line is specifically
there to reduce hallucination (the spec's own "Reduced hallucination via
retrieval" expected outcome only actually means something once there's a
real generation step that could hallucinate in the first place - grounding
the prompt like this is what makes that claim meaningful here instead of
trivially true because nothing is generated).

#### Lines 26-39 — `get_client()`

```python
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
```

Same lazy-singleton pattern as `get_embedding_model()` in `rag.py` - built
once on first use, reused after. `if not api_key: raise RuntimeError(...)`
is the deliberate design choice that makes the whole "no API key configured
yet" path work gracefully elsewhere: rather than the `OpenAI(...)`
constructor itself failing with a cryptic auth error the first time an
actual API call is attempted, this fails immediately and clearly, with the
exact fix spelled out - and because it's a `RuntimeError` specifically (not
some more generic exception), `pipeline.py`'s `except RuntimeError` can
catch precisely this case and fall back, without accidentally swallowing
some other unrelated bug. `base_url = os.getenv("LLM_BASE_URL") or None` -
the `or None` matters: an empty string (which is what you'd get from an
`.env` file where `LLM_BASE_URL=` was intentionally left blank, to signal
"use real OpenAI") needs to become Python `None` for the `OpenAI(...)`
client, since passing an empty string as `base_url` isn't the same as not
passing one at all.

#### Lines 42-61 — `generate_response()`

```python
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
```

`context` joins every retrieved document's title and full text into one
block, each one bracketed (`[Title]\ntext`) so the model can see which
passage is which if more than one came back. The user prompt hands the LLM
everything it needs to answer well: the raw query, the intent classifier's
label, the sentiment label, and the actual retrieved policy text - this is
the "context-aware response... based on retrieved data" the spec asks for,
literally assembled here. `os.getenv("LLM_MODEL", "gpt-4o-mini")` defaults
to an OpenAI model id if the env var isn't set, but in practice `.env.example`
always sets `LLM_MODEL` explicitly (to a Gemini model id when using the
free-tier endpoint), so this default is really just a safety net.
`temperature=0.3` keeps the output fairly consistent and low-variance
run-to-run - appropriate for a support-response generator where you want
"consistently accurate," not "creative."

---

### `src/fraud_model.py`

Trains the fraud classifier and turns its probability output into the
spec's three-tier risk label.

#### Lines 20-32 — `add_customer_history()`

```python
def add_customer_history(df):
    """A customer's own historical fraud rate, computed leave-one-out..."""
    totals = df.groupby("customer_id")["is_fraud"].agg(["sum", "count"])
    df = df.merge(totals, on="customer_id", how="left", suffixes=("", "_cust"))
    df["customer_fraud_history_rate"] = (
        (df["sum"] - df["is_fraud"]) / (df["count"] - 1).replace(0, 1)
    ).fillna(0)
    return df.drop(columns=["sum", "count"])
```

`df.groupby("customer_id")["is_fraud"].agg(["sum", "count"])` computes,
per customer, how many of their tickets were fraud (`sum`, since fraud is
0/1) and how many tickets they have total (`count`) - then merges those two
numbers back onto every row for that customer. The key line is the
leave-one-out subtraction: `(df["sum"] - df["is_fraud"]) / (df["count"] - 1)`
- for *this specific row*, it subtracts this row's own outcome from the
numerator and this row itself from the denominator, so a customer's
history feature never includes the very ticket it's being computed for.
Without the leave-one-out adjustment, a customer with exactly one fraud
ticket would have that ticket's own `is_fraud=1` baked directly into its
own "historical rate" feature - which isn't a real historical signal at
all, it's the label leaking into the feature. `.replace(0, 1)` on the
denominator guards against a customer with only one ticket total (`count -
1 = 0`), which would otherwise divide by zero.

#### Lines 35-48 — `engineer_features()`

```python
def engineer_features(df):
    df = add_customer_history(df)
    df["is_night"] = df["hour"].apply(lambda h: 1 if h < 6 or h > 22 else 0)
    df["high_amount"] = df["amount"].apply(lambda a: 1 if a > 15000 else 0)
    df["is_international"] = (~df["location"].isin({...})).astype(int)

    location_encoder = LabelEncoder()
    df["location_enc"] = location_encoder.fit_transform(df["location"])
    txn_encoder = LabelEncoder()
    df["txn_type_enc"] = txn_encoder.fit_transform(df["transaction_type"])

    return df, location_encoder, txn_encoder
```

Builds every column `FRAUD_FEATURES` (in `config.py`) expects: the boolean
flags (`is_night`, `high_amount`, `is_international`) computed the same way
the data generator's own risk factors were defined, plus two
`LabelEncoder`s that turn the text columns `location`/`transaction_type`
into integer codes a model can actually consume. Both encoders are
returned (not just used and discarded) because `train()` below needs to
save them alongside the model - at prediction time, `pipeline.py` has to
run a brand-new location/transaction-type string through the *exact same*
encoding a fresh `LabelEncoder().fit_transform()` would produce different,
inconsistent codes.

#### Lines 51-93 — `train()`

```python
def train(df):
    df, location_encoder, txn_encoder = engineer_features(df)
    X = df[FRAUD_FEATURES]
    y = df["is_fraud"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y
    )
```

`StandardScaler` rescales every feature to zero mean/unit variance before
training - matters most for Logistic Regression (sensitive to features
being on wildly different scales, like `amount` in the thousands next to
`is_night` as 0/1), less critical for the two tree-based models but
harmless either way, so it's applied uniformly to keep one shared
preprocessing path for all three candidates. `stratify=y` on the split
keeps the ~4% fraud rate roughly consistent between the train and test
sets - without it, a plain random split on such an imbalanced target could
easily leave the test set with noticeably more or fewer fraud examples
than the true rate, by chance.

```python
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
}
```

`class_weight="balanced"` on the two classifiers that support it
automatically upweights the minority (fraud) class during training - at a
4% fraud rate, a model trained without this would have every incentive to
just always predict "not fraud" and still score a deceptively high raw
accuracy. `GradientBoostingClassifier` doesn't take a `class_weight`
parameter at all in scikit-learn, which is a real, known limitation of
that estimator - it's included anyway as a candidate since it still ended
up winning on AUC despite that.

```python
best_name = max(results, key=lambda n: results[n]["auc"])
```

Picks the best model by **AUC**, not accuracy - on this imbalanced a
dataset, accuracy is a genuinely misleading metric (a model that always
predicts "not fraud" would score ~96% accuracy while being completely
useless), while AUC measures how well the model ranks fraud cases above
non-fraud cases across every possible decision threshold, which is the
property that actually matters for a risk-scoring system feeding into the
downstream `risk_tier()` thresholds.

#### Lines 96-103 — `risk_tier()`

```python
def risk_tier(fraud_probability):
    if fraud_probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if fraud_probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "Low"
```

A plain threshold ladder, checked from the top down - `>=` on both
comparisons means a probability of exactly 0.70 lands in "High" and
exactly 0.30 lands in "Medium" (the boundary belongs to the higher tier in
both cases, a reasonable and consistent convention). This is the function
that turns the model's continuous 0-1 output into the spec's named
High/Medium/Low tiers.

---

### `src/action_layer.py`

Plain if/else rules mapping (risk tier, intent, urgency) to a suggested
action - the piece that didn't exist at all before.

```python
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

    if intent in DOCUMENT_INTENTS:
        return "Request supporting documents from the customer to proceed"
    if is_urgent:
        return "Respond promptly with standard guidance - customer is frustrated"
    return "Respond with standard guidance, no escalation needed"
```

The module docstring is explicit about why this is plain rules and not a
trained model: the mapping from (risk, intent) to an action is a *business
policy decision* ("what should an agent do when risk is High and the
customer reports fraud" isn't something you'd want a black-box model
inventing), not a pattern that needs to be learned from data. The
structure checks risk tier first (High overrides everything - a High-risk
Fraud Alert gets the most specific, most urgent action: block the card
immediately, not just "escalate"), then Medium (still escalates certain
intents, but with a less drastic action than blocking anything), then
falls through to Low, where the only remaining question is whether the
intent needs documents (loan/KYC) or the customer's tone alone (`is_urgent`)
warrants a faster response than the default.

---

### `src/pipeline.py`

Wires NLP, RAG, the fraud model, and the action layer into one call - the
architecture diagram from the spec, in code.

#### Lines 16-31 — customer history helpers

```python
_history = None  # lazily-loaded customer history, shared across calls

def _load_customer_history():
    global _history
    if _history is None:
        df = pd.read_csv(BANKING_DATA_CSV)
        totals = df.groupby("customer_id")["is_fraud"].agg(["sum", "count"])
        _history = (totals["sum"] / totals["count"]).to_dict()
        _history["__population_avg__"] = df["is_fraud"].mean()
    return _history


def _customer_fraud_history_rate(customer_id):
    history = _load_customer_history()
    return history.get(customer_id, history["__population_avg__"])
```

At training time (`fraud_model.py`), every customer's history is computed
leave-one-out from the training data itself. At *live prediction* time
here, there's no "leave one out" concern - the incoming query isn't part
of the historical dataset at all, so the plain (non-leave-one-out) rate is
the right thing to use. `_history` is loaded once (module-level, lazy) and
reused across every query in the process, rather than re-reading and
re-aggregating the whole CSV on every single call. The dict gets one extra
synthetic key, `"__population_avg__"` - deliberately an invalid customer ID
(real ones look like `"C0001"`) so it can never collide with an actual
customer - storing the dataset-wide average fraud rate, used as a sane
default in `_customer_fraud_history_rate()` for any customer ID that isn't
in the historical data at all (a brand-new customer, or someone testing the
UI with a made-up ID).

#### Lines 40-46 — `BankingAssistant.__init__`

```python
def __init__(self):
    self.fraud_model = joblib.load(FRAUD_MODEL_FILE)
    self.scaler = joblib.load(SCALER_FILE)
    encoders = joblib.load(LOCATION_ENCODER_FILE)
    self.location_encoder = encoders["location"]
    self.txn_encoder = encoders["txn_type"]
    self.retriever = PolicyRetriever()
```

Loads every expensive resource exactly once - the trained fraud model, the
scaler, both label encoders, and the whole `PolicyRetriever` (which itself
loads the FAISS index and the embedding model). This is the same
"expensive setup once in the constructor" shape used by every search-engine-
style class across this session's projects, for the same reason: `app.py`
wraps this in `@st.cache_resource` so none of this reloads on every
Streamlit rerun.

#### Lines 48-72 — `_fraud_probability()`

```python
def _fraud_probability(self, customer_id, amount, location, hour, transaction_type):
    is_night = 1 if (hour < 6 or hour > 22) else 0
    high_amount = 1 if amount > 15000 else 0
    is_international = 0 if location in self.location_encoder.classes_ and location in {
        "Delhi", "Mumbai", ...
    } else 1

    location_enc = (
        self.location_encoder.transform([location])[0]
        if location in self.location_encoder.classes_ else 0
    )
    ...
```

Rebuilds the exact same features `fraud_model.engineer_features()` computed
at training time, but for one live query instead of a whole training
DataFrame. The `location in self.location_encoder.classes_` guard on both
`is_international` and `location_enc` matters because a user could type any
city name into the Streamlit text box - if it's a location the encoder
never saw during training, `.transform([location])` would raise a
`ValueError` rather than silently handling it; checking membership in
`.classes_` first and falling back to `0` avoids that crash for an unknown
location, treating it conservatively as "not obviously international" and
"unknown location code" rather than failing the whole query.

```python
row = pd.DataFrame([{
    "amount": amount, "hour": hour, "location_enc": location_enc,
    "txn_type_enc": txn_enc, "is_night": is_night, "high_amount": high_amount,
    "is_international": is_international,
    "customer_fraud_history_rate": _customer_fraud_history_rate(customer_id),
}])[FRAUD_FEATURES]

scaled = self.scaler.transform(row)
return float(self.fraud_model.predict_proba(scaled)[0][1])
```

Builds a single-row DataFrame with exactly the columns `FRAUD_FEATURES`
lists (the `[FRAUD_FEATURES]` at the end reorders the columns to match
that exact order, since dict key order isn't guaranteed to match), scales
it with the *already-fitted* scaler from training (`self.scaler.transform`,
not `fit_transform` - fitting again on a single new row would compute a
meaningless mean/variance from one data point), and returns just the
fraud-class probability (`[0][1]` - first and only row, second column,
since `predict_proba` returns `[P(not fraud), P(fraud)]` per row).

#### Lines 74-109 — `handle_query()`

```python
def handle_query(self, query, customer_id=None, amount=0, location="Delhi", hour=12,
                  transaction_type="inquiry"):
    intent = classify_intent(query)
    sentiment_label, sentiment_score = analyze_sentiment(query)
    urgent = is_urgent(query, intent)

    fraud_probability = self._fraud_probability(customer_id, amount, location, hour, transaction_type)
    risk = risk_tier(fraud_probability)
    action = suggest_action(intent, risk, urgent)

    retrieved = self.retriever.retrieve(query, top_k=2)

    try:
        response = generate_response(query, intent, sentiment_label, retrieved)
        generation_mode = "llm"
    except RuntimeError as exc:
        response = retrieved[0]["text"] if retrieved else str(exc)
        generation_mode = "retrieval_only"

    return {...}
```

This one method is the entire "User Query -> Intent + Sentiment -> Retriever
-> RAG -> Outputs" diagram from the spec, executed top to bottom: classify
intent, detect sentiment/urgency, score fraud risk, turn that into a risk
tier, decide a suggested action, retrieve the relevant policy passages, and
finally attempt to generate a real response from all of that. The
`try/except RuntimeError` is where `llm_client.get_client()`'s deliberate
`RuntimeError` (raised when no API key is configured) gets caught and
handled gracefully - falling back to the top retrieved passage itself as
the "response," and recording `generation_mode = "retrieval_only"` so
`app.py` and `banking_ai_system.py` can both show an honest note about why
the response isn't LLM-generated, rather than silently presenting a
retrieved passage as if it were a generated one.

---

### `src/load_db.py`

Scores every historical ticket and loads the result into SQLite - runs
once over the whole dataset, not per-query like `pipeline.py`.

#### Lines 25-49 — `score_tickets()`

```python
def score_tickets(df):
    df = add_customer_history(df)
    df["is_night"] = ...
    df["high_amount"] = ...
    df["is_international"] = ...

    fraud_model = joblib.load(FRAUD_MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    encoders = joblib.load(LOCATION_ENCODER_FILE)
    df["location_enc"] = encoders["location"].transform(df["location"])
    df["txn_type_enc"] = encoders["txn_type"].transform(df["transaction_type"])

    scaled = scaler.transform(df[FRAUD_FEATURES])
    df["fraud_probability"] = fraud_model.predict_proba(scaled)[:, 1]
    df["risk_tier"] = df["fraud_probability"].apply(risk_tier)

    sentiments = df["query"].apply(analyze_sentiment)
    df["sentiment"] = sentiments.apply(lambda s: s[0])
    df["suggested_action"] = [
        suggest_action(row.category, row.risk_tier, is_urgent(row.query, row.category))
        for row in df.itertuples()
    ]
    return df
```

Reuses `add_customer_history()` directly from `fraud_model.py` (imported,
not reimplemented) - since this is scoring the *same* historical dataset
the model was trained on, the leave-one-out history calculation applies
here exactly the same way it did during training, unlike `pipeline.py`'s
live-query case which needed the different, non-leave-one-out version.
Because this operates on the whole DataFrame at once rather than one row
at a time, `fraud_model.predict_proba(scaled)[:, 1]` and
`.transform(df[...])` all run vectorized across every row in a single
call - much faster than looping and calling `_fraud_probability()`
2,000 times the way an interactive single-query tool would.
`sentiments.apply(lambda s: s[0])` pulls just the label out of each
`(label, score)` tuple `analyze_sentiment()` returns, discarding the score
since only the label is stored in the database. `suggest_action` is
called in an explicit Python loop over `df.itertuples()` rather than
vectorized, because it's a small pure-Python function with conditional
branching that doesn't have an obvious vectorized equivalent - for 2,000
rows this loop is fast enough that it isn't worth the complexity of
rewriting it as vectorized pandas operations.

#### Lines 52-55 — `build_customers_table()`

```python
def build_customers_table(scored):
    grouped = scored.groupby("customer_id")["is_fraud"].agg(total_tickets="count", fraud_tickets="sum")
    grouped["fraud_history_rate"] = (grouped["fraud_tickets"] / grouped["total_tickets"]).round(4)
    return grouped.reset_index()
```

Builds the `customers` dimension table - one row per customer, with their
*true* observed totals (not leave-one-out, since this is a reporting table
showing "what actually happened for this customer," not a training
feature). `.agg(total_tickets="count", fraud_tickets="sum")` is pandas'
named-aggregation syntax - naming the output columns directly in the
`.agg()` call, rather than computing them separately and renaming
afterward. `.reset_index()` turns `customer_id` (which `groupby` leaves as
the DataFrame's index) back into a regular column, since `to_sql()` later
needs it as an actual column to write into the `customer_id` field.

#### Lines 58-91 — `load_db()`

```python
conn = sqlite3.connect(DB_PATH)
conn.execute("PRAGMA foreign_keys = ON")
try:
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        conn.executescript(f.read())

    conn.execute("DELETE FROM tickets")
    conn.execute("DELETE FROM customers")
    customers.to_sql("customers", conn, if_exists="append", index=False)
    tickets_table.to_sql("tickets", conn, if_exists="append", index=False)
    conn.commit()
except sqlite3.Error as exc:
    conn.rollback()
    print(f"Load failed, rolled back: {exc}")
    raise
finally:
    conn.close()
```

`PRAGMA foreign_keys = ON` is required for SQLite specifically - unlike
most databases, SQLite doesn't enforce foreign-key constraints by default,
so without this line the `tickets.customer_id REFERENCES
customers(customer_id)` constraint in the schema would exist as
documentation only, never actually checked. Clearing `tickets` before
`customers` (child before parent) and inserting `customers` before
`tickets` (parent before child) is the exact same fix applied to
rapido-insights' `load_db.py` after hitting a real bug there: clearing
parent and child tables in the *same* order the schema defines them
breaks on a rerun, because the second run's `DELETE FROM customers` would
fail while `tickets` (from the first run) still references those customer
rows. The `try/except/finally` gives real transaction safety: any failure
triggers a full rollback before the exception propagates, so a failed
reload never leaves the database in a half-updated, inconsistent state,
and `conn.close()` in `finally` always runs regardless of what happened
above it.

---

### `app.py`

The Streamlit interface - the piece that didn't exist at all before (only
a CLI script and a static PNG existed previously).

#### Lines 10-20 — imports and setup

```python
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import DB_PATH  # noqa: E402
from pipeline import BankingAssistant  # noqa: E402
```

`app.py` lives at the project root, but `config.py`/`pipeline.py` live in
`src/` - `sys.path.insert(0, ...)` adds the `src/` folder to Python's
module search path *before* trying to import from it, which is what makes
`from config import DB_PATH` work at all from a file outside that folder
(without this, Python would have no idea where to find a module named
`config`). This has to happen *before* those import lines, which is why
they come after the `sys.path` line despite Python style conventions
normally wanting all imports grouped at the very top - the `# noqa: E402`
comments suppress the linter warning that would otherwise flag "import not
at top of file" for exactly that reason.

#### Lines 27-39 — cached loaders

```python
@st.cache_resource
def load_assistant():
    return BankingAssistant()


@st.cache_data
def load_tickets():
    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM tickets", conn)
    conn.close()
    return df
```

`@st.cache_resource` on `load_assistant` means `BankingAssistant()`'s
expensive constructor (loading the fraud model, the FAISS index, the
embedding model) only actually runs once per Streamlit session, not on
every rerun triggered by a widget interaction - the same reasoning
explained in every other Streamlit app this session. `load_tickets()`
returns an empty DataFrame rather than raising if the database file simply
doesn't exist yet - this is what lets the "Ticket History" page show a
helpful "run load_db.py first" message instead of crashing outright.

#### Lines 42-47 — startup error handling

```python
try:
    assistant = load_assistant()
except FileNotFoundError as exc:
    st.error(f"Missing a required file: {exc}")
    st.error("Run the pipeline first: generate_data.py -> fraud_model.py -> rag.py -> load_db.py")
    st.stop()
```

Runs at module level, so it executes immediately on every script rerun.
If any of the model/index files `BankingAssistant()` tries to load are
missing, this shows a specific, actionable error and calls `st.stop()` to
halt the rest of the script - so nothing further down ever tries to use an
`assistant` object that failed to construct.

#### Lines 53-102 — the Query Assistant page

```python
if st.button("Run Query", type="primary"):
    with st.spinner("Classifying, retrieving policy context, generating response..."):
        result = assistant.handle_query(
            query, customer_id=customer_id or None, amount=amount,
            location=location, hour=hour, transaction_type=transaction_type,
        )
```

Every widget above this (`text_area`, `text_input`, `number_input`,
`slider`, `selectbox`) just collects the user's current input - nothing
actually runs until the button is clicked, same "gate the expensive work
behind a button, not every widget change" pattern used in the other
projects' prediction pages this session. `customer_id or None` converts an
empty string (if the user clears the customer ID field) into `None`,
which is what `_customer_fraud_history_rate()` in `pipeline.py` expects
for "no known customer" (falling back to the population average) rather
than trying to look up the literal empty string as if it were a real
customer ID.

```python
st.subheader("Suggested Response")
st.write(result["response"])
if result["generation_mode"] == "retrieval_only":
    st.caption(
        "⚠️ No LLM_API_KEY configured - showing the raw retrieved policy passage "
        "instead of an LLM-generated response. Add a key to .env to enable generation "
        "(see README)."
    )
```

This is where `pipeline.py`'s `generation_mode` field actually gets used -
if generation fell back to plain retrieval (no API key), the UI says so
explicitly right under the response, rather than silently presenting a raw
policy paragraph as if an LLM had written it.

#### Lines 104-129 — the Ticket History page

```python
elif page == "Ticket History":
    st.subheader("Historical Tickets")
    tickets = load_tickets()

    if tickets.empty:
        st.info("No data yet - run `python src/load_db.py` first.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            category_filter = st.multiselect("Category", sorted(tickets["category"].unique()))
        with col2:
            risk_filter = st.multiselect("Risk tier", sorted(tickets["risk_tier"].unique()))

        filtered = tickets
        if category_filter:
            filtered = filtered[filtered["category"].isin(category_filter)]
        if risk_filter:
            filtered = filtered[filtered["risk_tier"].isin(risk_filter)]
        ...
```

Reads straight from `db/banking.db` (via the cached `load_tickets()`) and
lets you filter the 2,000 historical tickets by category and/or risk tier
- an empty `multiselect` means "no filter on this dimension," the same
`if chosen_list:` guard pattern used for optional filters in every other
Streamlit dashboard this session (an empty list is falsy in Python, so the
filter step is simply skipped rather than matching nothing).

---

### `banking_ai_system.py`

The single-command orchestrator the README's "How to Run" points at -
calls every `src/` module in the right order and runs a few demo queries.

#### Lines 33-45 — `ensure_pipeline_ready()`

```python
def ensure_pipeline_ready():
    if not BANKING_DATA_CSV.exists():
        print("No dataset found - generating one...")
        generate_data()

    if not FRAUD_MODEL_FILE.exists():
        print("\nNo trained fraud model found - training...")
        df = pd.read_csv(BANKING_DATA_CSV)
        train(df)

    if not POLICY_INDEX_FILE.exists():
        print("\nNo policy index found - building...")
        build_policy_index()
```

Checks each pipeline stage's *output file* rather than tracking state some
other way - if `banking_data.csv` already exists, don't regenerate it (and
overwrite whatever's there); same for the fraud model and the policy
index. This is what makes running `banking_ai_system.py` repeatedly safe
and fast after the first run - only genuinely missing pieces get rebuilt,
everything else is left alone.

#### Lines 48-63 — `run_demo_queries()`

```python
def run_demo_queries(assistant):
    ...
    for query, customer_id, amount, location, hour, txn_type in DEMO_QUERIES:
        result = assistant.handle_query(
            query, customer_id=customer_id, amount=amount,
            location=location, hour=hour, transaction_type=txn_type,
        )
        print(f"\nQuery      : {query}")
        print(f"Intent     : {result['intent']}  |  Tone: {result['sentiment']}")
        print(f"Risk       : {result['risk_tier']}  (fraud probability {result['fraud_probability']:.1%})")
        print(f"Action     : {result['suggested_action']}")
        print(f"Response   : {result['response'][:200]}")
        if result["generation_mode"] == "retrieval_only":
            print("             (no LLM_API_KEY set - showing retrieved passage, see README)")
```

`DEMO_QUERIES` (defined just above, lines 25-30) is a fixed list of four
representative queries - a fraud case, a loan question, a KYC question, and
a login-attempts query - covering a spread of intents and risk levels so
the demo output shows the pipeline handling more than just one easy case.
`result['response'][:200]` truncates the printed response to 200
characters - useful for a quick terminal glance without flooding the
console with the full multi-paragraph policy text every time, especially
when falling back to `retrieval_only` mode where the "response" is an
entire policy document rather than a concise generated summary.

#### Lines 66-83 — `save_dashboard()`

```python
def save_dashboard(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    df["is_night"] = (df["hour"] < 6) | (df["hour"] > 22)
    by_hour = df.groupby("hour")["is_fraud"].mean() * 100
    axes[0].bar(by_hour.index, by_hour.values, color="#eb6834")
    ...

    by_category = df["category"].value_counts()
    axes[1].barh(by_category.index[::-1], by_category.values[::-1], color="#2a78d6")
    ...
```

A much smaller replacement for the original 6-panel matplotlib dashboard -
two charts instead of six, since several of the original panels (model
accuracy bar chart, feature importance) are now covered properly by the
persisted training output in the terminal and don't need to be duplicated
as a static image. `by_category.index[::-1]` reverses the category order
before plotting with `barh` - the same "matplotlib draws horizontal bars
bottom-to-top, so reverse a descending-sorted Series first" trick used in
the traffic-insight EDA charts, so the most common category ends up
visually on top instead of on the bottom.

#### Lines 86-98 — `main()`

```python
def main():
    ensure_pipeline_ready()
    assistant = BankingAssistant()

    run_demo_queries(assistant)

    df = pd.read_csv(BANKING_DATA_CSV)
    save_dashboard(df)

    print("\nLoading scored tickets into db/banking.db...")
    load_db()

    print("\nDone. Run `streamlit run app.py` for the interactive interface.")
```

The full orchestration in order: make sure every pipeline stage's output
exists (regenerating only what's missing), construct the assistant once,
run the demo queries through it, rebuild the dashboard image from the raw
dataset, and finally load the scored tickets into SQLite - the same order
a human would sensibly run each step in by hand, just automated into one
command.

---

### `db/schema.sql`

The normalized SQL schema - a `customers` dimension table and a `tickets`
fact table.

```sql
CREATE TABLE IF NOT EXISTS customers (
    customer_id            TEXT PRIMARY KEY,
    total_tickets           INTEGER NOT NULL DEFAULT 0,
    fraud_tickets            INTEGER NOT NULL DEFAULT 0,
    fraud_history_rate       REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS tickets (
    transaction_id      TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    ...
);

CREATE INDEX IF NOT EXISTS idx_tickets_customer_id ON tickets(customer_id);
CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(category);
CREATE INDEX IF NOT EXISTS idx_tickets_risk_tier ON tickets(risk_tier);
```

`IF NOT EXISTS` on every `CREATE TABLE`/`CREATE INDEX` means re-running
this schema against a database that already has these objects is a safe
no-op, not an error - necessary since `load_db.py` calls
`conn.executescript()` with this file's contents on every single run, not
just the first one. `customer_id TEXT NOT NULL REFERENCES
customers(customer_id)` is SQLite's inline shorthand for declaring a
foreign key at the same time as the column - every ticket must reference a
real row in `customers` (enforced only because `load_db.py` explicitly
turns on `PRAGMA foreign_keys = ON`; SQLite ignores this constraint by
default otherwise). The three indexes cover exactly the columns
`app.py`'s Ticket History page filters/groups by (`customer_id` for
lookups, `category` and `risk_tier` for the multiselect filters and the
bar chart) - on a real production-scale ticket volume, these are what
would keep those queries fast instead of scanning every row.
