"""
╔══════════════════════════════════════════════════════════════╗
║   AI-POWERED BANKING SUPPORT & FRAUD INTELLIGENCE SYSTEM    ║
║   Skills: Python · ML · NLP · RAG · FAISS-style Search     ║
║   Domain : Banking & Finance                                 ║
╚══════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import re, os, warnings, textwrap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
warnings.filterwarnings("ignore")

OUTPUT = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────────────────────
# COLOUR HELPERS (terminal + charts)
# ─────────────────────────────────────────────────────────────
G  = "\033[92m";  R = "\033[91m";  Y = "\033[93m"
B  = "\033[94m";  C = "\033[96m";  W = "\033[0m";  M = "\033[95m"

def banner(txt, color=C):
    line = "═" * 62
    print(f"\n{color}{line}\n  {txt}\n{line}{W}")

def section(n, txt):
    print(f"\n{B}{'─'*62}\n  MODULE {n} │ {txt}\n{'─'*62}{W}")

def ok(msg):  print(f"  {G}✅ {msg}{W}")
def warn(msg): print(f"  {Y}⚠️  {msg}{W}")
def info(msg): print(f"  {C}ℹ  {msg}{W}")

# ═══════════════════════════════════════════════════════════════
banner("AI-POWERED BANKING SUPPORT & FRAUD INTELLIGENCE SYSTEM")

# ═══════════════════════════════════════════════════════════════
# MODULE 1 — NLP: Text Preprocessing Pipeline
# ═══════════════════════════════════════════════════════════════
section(1, "NLP Text Preprocessing Pipeline")

def clean_text(text):
    """Lowercase → remove special chars → strip extra spaces."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text):
    return clean_text(text).split()

# Basic stopword removal (no NLTK dependency)
STOPWORDS = {"i","my","the","a","an","is","to","how","do","can",
             "what","in","on","at","for","of","with","not","me",
             "was","were","been","have","has","from","by","after"}

def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS]

df = pd.read_csv("banking_data.csv")

df["cleaned_query"]  = df["query"].apply(clean_text)
df["tokens"]         = df["cleaned_query"].apply(tokenize)
df["filtered_tokens"]= df["tokens"].apply(remove_stopwords)
df["token_count"]    = df["tokens"].apply(len)

print(f"\n  Loaded {len(df)} banking records")
print(f"\n  NLP Preprocessing Sample:")
for _, row in df.head(3).iterrows():
    print(f"\n  Original : {row['query']}")
    print(f"  Cleaned  : {row['cleaned_query']}")
    print(f"  Tokens   : {row['filtered_tokens'][:6]}...")

ok("NLP Preprocessing complete")

# ═══════════════════════════════════════════════════════════════
# MODULE 2 — TF-IDF Vectorization (NLP Feature Extraction)
# ═══════════════════════════════════════════════════════════════
section(2, "TF-IDF Vectorization — NLP Feature Extraction")

vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2),
                              stop_words="english")
tfidf_matrix = vectorizer.fit_transform(df["cleaned_query"])

print(f"\n  Vocabulary size  : {len(vectorizer.vocabulary_)}")
print(f"  TF-IDF shape     : {tfidf_matrix.shape}  (documents × features)")
print(f"  Ngram range      : (1, 2)  → unigrams + bigrams")

# Top TF-IDF keywords per category
fraud_queries   = df[df["is_fraud"]==1]["cleaned_query"]
support_queries = df[df["is_fraud"]==0]["cleaned_query"]

def top_keywords(queries, n=8):
    v = TfidfVectorizer(stop_words="english", max_features=100)
    mat = v.fit_transform(queries)
    scores = mat.sum(axis=0).A1
    words  = v.get_feature_names_out()
    return sorted(zip(words, scores), key=lambda x: -x[1])[:n]

print(f"\n  Top keywords — FRAUD queries :")
print("  " + " | ".join([f"{w}({s:.2f})" for w,s in top_keywords(fraud_queries)]))
print(f"\n  Top keywords — SUPPORT queries :")
print("  " + " | ".join([f"{w}({s:.2f})" for w,s in top_keywords(support_queries)]))

ok("TF-IDF vectorization complete")

# ═══════════════════════════════════════════════════════════════
# MODULE 3 — RAG: Retrieval-Augmented Generation (FAISS-style)
# ═══════════════════════════════════════════════════════════════
section(3, "RAG — Retrieval-Augmented Generation (Cosine Similarity Search)")

# Knowledge Base — Bank FAQ answers
KNOWLEDGE_BASE = {
    "account balance":
        "Your account balance updates within 2 hours of any transaction. "
        "For instant balance, use UPI or ATM. Contact support if delayed beyond 24 hours.",
    "loan apply home":
        "To apply for a home loan: visit branch or go to netbanking → Loans → Home Loan. "
        "Documents needed: ID proof, income proof, property documents. Processing: 7–10 days.",
    "transaction declined":
        "Card declined? Check: (1) sufficient balance (2) card not blocked "
        "(3) daily limit not exceeded (4) merchant accepts your card type. "
        "Call 1800-XXX-XXXX for immediate help.",
    "card blocked unblock":
        "To unblock your debit card: NetBanking → Cards → Manage → Unblock, "
        "or call 1800-XXX-XXXX. Card is blocked after 3 failed PIN attempts.",
    "password reset netbanking":
        "Reset net banking password: visit bank website → Forgot Password → "
        "enter Customer ID + registered mobile → OTP verification → set new password.",
    "upi payment failed":
        "UPI failure: (1) check VPA (2) beneficiary bank status (3) your daily UPI limit. "
        "If deducted but not received, amount auto-reverses in 24–48 hours.",
    "interest rate fixed deposit":
        "Current FD rates: 7 days–1 year: 3.5–6.5%, 1–3 years: 6.5–7.1%, "
        "3–5 years: 6.7–7.0%, 5–10 years: 6.5–6.8%. Senior citizens get 0.5% extra.",
    "fraud unauthorized transaction":
        "IMMEDIATE STEPS: (1) Block your card via app/call (2) Report to bank within 3 days "
        "(3) File police complaint (4) RBI complaint at https://sachet.rbi.org.in. "
        "Zero liability if reported promptly.",
    "minimum balance savings":
        "Minimum balance: Metro/Urban: ₹10,000 | Semi-urban: ₹5,000 | Rural: ₹2,000. "
        "Non-maintenance charges: ₹100–₹600/quarter depending on shortfall.",
    "neft transfer":
        "NEFT operates 24×7. Settlement in 30-min batches. "
        "If not credited within 2 hours, check UTR number and contact beneficiary bank.",
}

# RAG Retrieval function using TF-IDF + Cosine Similarity
kb_keys    = list(KNOWLEDGE_BASE.keys())
kb_vect    = TfidfVectorizer(stop_words="english")
kb_matrix  = kb_vect.fit_transform(kb_keys)

def retrieve_answer(user_query, top_k=1):
    """RAG: retrieve most relevant KB article for a query."""
    q_vec  = kb_vect.transform([clean_text(user_query)])
    scores = cosine_similarity(q_vec, kb_matrix).flatten()
    idx    = scores.argsort()[-top_k:][::-1]
    results = [(kb_keys[i], KNOWLEDGE_BASE[kb_keys[i]], scores[i]) for i in idx]
    return results

print(f"\n  Knowledge Base   : {len(KNOWLEDGE_BASE)} articles")
print(f"  Retrieval method : TF-IDF Cosine Similarity (FAISS-style)")

# Demo RAG queries
rag_demos = [
    "My card is blocked, what should I do?",
    "UPI payment failed but money got deducted",
    "I found an unauthorized transaction on my account",
    "What is the interest rate for FD?",
]

print(f"\n  {'─'*58}")
print(f"  RAG DEMO — Query → Retrieved Answer")
print(f"  {'─'*58}")
for q in rag_demos:
    results = retrieve_answer(q)
    key, answer, score = results[0]
    wrapped = textwrap.fill(answer, width=54, subsequent_indent="              ")
    print(f"\n  Query   : {q}")
    print(f"  Matched : [{key}]  (score: {score:.3f})")
    print(f"  Answer  : {wrapped}")

ok("RAG Retrieval System ready")

# ═══════════════════════════════════════════════════════════════
# MODULE 4 — Fraud Detection ML Model
# ═══════════════════════════════════════════════════════════════
section(4, "Fraud Detection — ML Classification")

# Feature engineering
le_loc  = LabelEncoder()
le_type = LabelEncoder()
df["location_enc"] = le_loc.fit_transform(df["location"])
df["txn_type_enc"] = le_type.fit_transform(df["transaction_type"])

# Fraud-risk features
df["is_night"]         = df["hour"].apply(lambda h: 1 if h < 6 or h > 22 else 0)
df["high_amount"]      = df["amount"].apply(lambda a: 1 if a > 50000 else 0)
df["is_international"] = df["location"].apply(
    lambda l: 0 if l in ["Delhi","Mumbai","Bangalore","Chennai",
                          "Hyderabad","Pune","Kolkata"] else 1)

FRAUD_FEATURES = ["amount","hour","location_enc","txn_type_enc",
                   "is_night","high_amount","is_international","token_count"]

X = df[FRAUD_FEATURES]
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# Train 3 models
models = {
    "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting"   : GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Logistic Regression" : LogisticRegression(max_iter=500, random_state=42),
}

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    preds = model.predict(X_test_sc)
    acc   = accuracy_score(y_test, preds)
    results[name] = {"model": model, "preds": preds, "acc": acc}

print(f"\n  Training rows : {len(X_train)}  |  Test rows : {len(X_test)}")
print(f"\n  {'Model':<24} {'Accuracy':>10}  {'Status'}")
print(f"  {'─'*50}")
best_name = max(results, key=lambda n: results[n]["acc"])
for name, res in results.items():
    star = "⭐ BEST" if name == best_name else ""
    print(f"  {name:<24} {res['acc']*100:>9.1f}%  {star}")

best_model = results[best_name]["model"]
best_preds = results[best_name]["preds"]

print(f"\n  {best_name} — Classification Report:")
print(classification_report(y_test, best_preds,
      target_names=["Legitimate","Fraud"], zero_division=0))

# Feature importance
if hasattr(best_model, "feature_importances_"):
    fi = sorted(zip(FRAUD_FEATURES, best_model.feature_importances_),
                key=lambda x: -x[1])
    print(f"  Feature Importance ({best_name}):")
    for feat, imp in fi:
        bar = "█" * int(imp * 40)
        print(f"    {feat:<22} {bar:<40} {imp*100:.1f}%")

ok(f"Best Fraud Detection Model: {best_name}")

# ═══════════════════════════════════════════════════════════════
# MODULE 5 — Customer Query Classifier (NLP → Category)
# ═══════════════════════════════════════════════════════════════
section(5, "Customer Query Intent Classifier (NLP)")

# Multi-class: classify query into detailed intent
INTENT_MAP = {
    "balance|account.*not.*update|statement": "Account Inquiry",
    "loan|home loan|personal loan|document": "Loan Services",
    "card.*block|unblock|card.*issue":        "Card Management",
    "password|login|net.*bank|forgot":        "NetBanking Support",
    "upi|payment.*fail|transfer.*fail":       "Payment Issue",
    "fraud|unauthorized|suspicious|stolen":   "Fraud Alert",
    "interest|fd|fixed.*deposit|rate":        "Investment Query",
    "neft|imps|rtgs|transfer":               "Fund Transfer",
    "minimum.*balance|charges|fee":           "Account Policy",
    "close.*account|open.*account|joint":     "Account Services",
}

def classify_intent(query):
    q = query.lower()
    for pattern, label in INTENT_MAP.items():
        if re.search(pattern, q):
            return label
    return "General Inquiry"

df["intent"] = df["query"].apply(classify_intent)

# Train NLP intent classifier with TF-IDF features
X_nlp = tfidf_matrix
y_nlp = df["intent"]

# Only train if enough classes have >1 sample
intent_counts = y_nlp.value_counts()
valid_intents = intent_counts[intent_counts >= 2].index
df_nlp = df[df["intent"].isin(valid_intents)]

X_nlp2 = vectorizer.transform(df_nlp["cleaned_query"])
y_nlp2 = df_nlp["intent"]

if len(df_nlp) > 5:
    Xn_tr, Xn_te, yn_tr, yn_te = train_test_split(
        X_nlp2, y_nlp2, test_size=0.25, random_state=42)
    nlp_model = LogisticRegression(max_iter=1000, random_state=42)
    nlp_model.fit(Xn_tr, yn_tr)
    nlp_acc = accuracy_score(yn_te, nlp_model.predict(Xn_te))
    ok(f"Intent Classifier accuracy: {nlp_acc*100:.1f}%")
else:
    nlp_model = None
    warn("Not enough samples for split; using rule-based intent only")

print(f"\n  Intent distribution across {len(df)} queries:")
for intent, cnt in df["intent"].value_counts().items():
    bar = "█" * cnt
    print(f"    {intent:<22} {bar} ({cnt})")

# ═══════════════════════════════════════════════════════════════
# MODULE 6 — Live Chatbot Demo (RAG + Fraud Detection)
# ═══════════════════════════════════════════════════════════════
section(6, "Live Chatbot Demo — RAG + Fraud Intelligence")

def banking_chatbot(query, amount=0, location="Delhi", hour=10):
    """
    Full pipeline:
    1. NLP clean query
    2. Classify intent
    3. Detect fraud risk
    4. RAG retrieve answer
    """
    cleaned = clean_text(query)
    intent  = classify_intent(query)

    # Fraud risk scoring
    loc_enc  = le_loc.transform([location])[0] if location in le_loc.classes_ else 0
    type_enc = 0
    is_night = 1 if hour < 6 or hour > 22 else 0
    high_amt = 1 if amount > 50000 else 0
    is_intl  = 0 if location in ["Delhi","Mumbai","Bangalore","Chennai",
                                   "Hyderabad","Pune","Kolkata"] else 1
    tok_cnt  = len(tokenize(cleaned))

    features = np.array([[amount, hour, loc_enc, type_enc,
                           is_night, high_amt, is_intl, tok_cnt]])
    features_sc = scaler.transform(features)
    fraud_prob  = best_model.predict_proba(features_sc)[0][1]
    fraud_flag  = fraud_prob > 0.5

    # RAG answer
    rag_results  = retrieve_answer(query)
    rag_key, rag_answer, rag_score = rag_results[0]

    return {
        "intent"      : intent,
        "fraud_risk"  : "🔴 HIGH" if fraud_flag else "🟢 LOW",
        "fraud_prob"  : fraud_prob,
        "rag_match"   : rag_key,
        "rag_score"   : rag_score,
        "answer"      : rag_answer,
    }

# Demo conversations
DEMO_QUERIES = [
    ("My UPI payment failed but amount was debited",       3000,  "Delhi",   17),
    ("There is an unauthorized transaction on my card",   45000, "London",   3),
    ("How do I apply for a personal loan?",                   0,  "Mumbai",  11),
    ("I forgot my net banking password",                      0,  "Chennai", 14),
    ("Large transfer to unknown overseas account",       150000, "Nigeria",   1),
]

for q, amt, loc, hr in DEMO_QUERIES:
    res = banking_chatbot(q, amt, loc, hr)
    print(f"\n  {'─'*58}")
    print(f"  Query      : {q}")
    print(f"  Intent     : {res['intent']}")
    print(f"  Fraud Risk : {res['fraud_risk']}  (confidence: {res['fraud_prob']*100:.1f}%)")
    print(f"  KB Match   : [{res['rag_match']}]  (similarity: {res['rag_score']:.3f})")
    wrapped = textwrap.fill(res['answer'], width=54, subsequent_indent="               ")
    print(f"  Response   : {wrapped}")

# ═══════════════════════════════════════════════════════════════
# MODULE 7 — Visualizations Dashboard
# ═══════════════════════════════════════════════════════════════
section(7, "Generating Dashboard Charts")

fig = plt.figure(figsize=(16, 12))
fig.suptitle("AI-Powered Banking Support & Fraud Intelligence — Dashboard",
             fontsize=15, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

PALETTE = {
    "fraud"  : "#E24B4A",
    "legit"  : "#3B6D11",
    "blue"   : "#185FA5",
    "amber"  : "#BA7517",
    "teal"   : "#1D9E75",
    "purple" : "#534AB7",
}

# Chart 1: Fraud vs Legitimate
ax1 = fig.add_subplot(gs[0, 0])
counts = df["is_fraud"].value_counts().reindex([0, 1])
labels = ["Legitimate", "Fraud"]
colors = [PALETTE["legit"], PALETTE["fraud"]]
bars   = ax1.bar(labels, counts.values, color=colors, width=0.5, edgecolor="white")
for b, v in zip(bars, counts.values):
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, str(v),
             ha="center", fontweight="bold")
ax1.set_title("Fraud vs Legitimate", fontweight="bold")
ax1.set_ylabel("Transactions")
ax1.spines[["top","right"]].set_visible(False)

# Chart 2: Intent Distribution
ax2 = fig.add_subplot(gs[0, 1])
intent_data = df["intent"].value_counts()
wedge_colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"],
                PALETTE["purple"], PALETTE["fraud"], PALETTE["legit"],
                "#888780", "#D4537E", "#BA7517", "#185FA5"]
ax2.pie(intent_data.values, labels=intent_data.index,
        colors=wedge_colors[:len(intent_data)],
        autopct="%1.0f%%", startangle=90,
        textprops={"fontsize": 7})
ax2.set_title("Query Intent Distribution", fontweight="bold")

# Chart 3: Model Accuracy Comparison
ax3 = fig.add_subplot(gs[0, 2])
model_names = [n.replace(" ", "\n") for n in results.keys()]
accs = [res["acc"]*100 for res in results.values()]
colors3 = [PALETTE["blue"], PALETTE["teal"], PALETTE["purple"]]
bars3 = ax3.barh(model_names, accs, color=colors3, height=0.4, edgecolor="white")
ax3.set_xlim(0, 115)
for b, v in zip(bars3, accs):
    ax3.text(v+1, b.get_y()+b.get_height()/2, f"{v:.0f}%",
             va="center", fontweight="bold", fontsize=9)
ax3.set_title("Model Accuracy", fontweight="bold")
ax3.set_xlabel("Accuracy (%)")
ax3.spines[["top","right"]].set_visible(False)

# Chart 4: Fraud by Hour (time-of-day risk)
ax4 = fig.add_subplot(gs[1, 0])
fraud_hours  = df[df["is_fraud"]==1]["hour"].values
legit_hours  = df[df["is_fraud"]==0]["hour"].values
ax4.hist(legit_hours, bins=12, alpha=0.7, color=PALETTE["legit"],
         label="Legitimate", range=(0,24))
ax4.hist(fraud_hours, bins=12, alpha=0.8, color=PALETTE["fraud"],
         label="Fraud", range=(0,24))
ax4.set_title("Transaction Hour vs Fraud", fontweight="bold")
ax4.set_xlabel("Hour of Day")
ax4.set_ylabel("Count")
ax4.legend(fontsize=8)
ax4.spines[["top","right"]].set_visible(False)

# Chart 5: Fraud by Amount
ax5 = fig.add_subplot(gs[1, 1])
df["amount_band"] = pd.cut(df["amount"],
    bins=[0,10000,50000,100000,250000],
    labels=["<10k","10k-50k","50k-100k",">100k"])
pivot = df.groupby(["amount_band","is_fraud"]).size().unstack(fill_value=0)
pivot.columns = ["Legitimate","Fraud"]
pivot.plot(kind="bar", ax=ax5, color=[PALETTE["legit"],PALETTE["fraud"]],
           edgecolor="white", width=0.6)
ax5.set_title("Amount Band vs Fraud", fontweight="bold")
ax5.set_xlabel("Amount (₹)")
ax5.set_ylabel("Count")
ax5.tick_params(axis="x", rotation=30)
ax5.legend(fontsize=8)
ax5.spines[["top","right"]].set_visible(False)

# Chart 6: Feature Importance
ax6 = fig.add_subplot(gs[1, 2])
if hasattr(best_model, "feature_importances_"):
    feat_sorted = sorted(zip(FRAUD_FEATURES, best_model.feature_importances_),
                         key=lambda x: x[1])
    fnames, fimps = zip(*feat_sorted)
    colors6 = plt.cm.Blues(np.linspace(0.3, 0.9, len(fnames)))
    ax6.barh(fnames, [i*100 for i in fimps], color=colors6, edgecolor="white")
    for i, (name, imp) in enumerate(zip(fnames, fimps)):
        ax6.text(imp*100+0.3, i, f"{imp*100:.1f}%", va="center", fontsize=8)
ax6.set_title(f"Feature Importance\n({best_name})", fontweight="bold")
ax6.set_xlabel("Importance (%)")
ax6.spines[["top","right"]].set_visible(False)

chart_path = os.path.join(OUTPUT, "banking_dashboard.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.close()
ok("Dashboard saved → banking_dashboard.png")

# ═══════════════════════════════════════════════════════════════
# MODULE 8 — Save Outputs
# ═══════════════════════════════════════════════════════════════
section(8, "Saving Output Files")

df_out = df[["transaction_id","customer_id","query","intent",
             "amount","location","hour","is_fraud",
             "is_night","is_international","high_amount"]].copy()
df_out["fraud_risk_score"] = best_model.predict_proba(
    scaler.transform(df[FRAUD_FEATURES]))[:, 1].round(3)
df_out["risk_label"] = df_out["fraud_risk_score"].apply(
    lambda s: "HIGH" if s > 0.5 else "LOW")

out_csv = os.path.join(OUTPUT, "banking_predictions.csv")
df_out.to_csv(out_csv, index=False)
ok("Predictions saved → banking_predictions.csv")

# Summary report
banner("SYSTEM SUMMARY", G)
print(f"  {'─'*50}")
print(f"  {'Component':<30} {'Status'}")
print(f"  {'─'*50}")
print(f"  {'NLP Preprocessing':<30} ✅ Complete")
print(f"  {'TF-IDF Vectorizer':<30} ✅ {tfidf_matrix.shape[1]} features")
print(f"  {'RAG Knowledge Base':<30} ✅ {len(KNOWLEDGE_BASE)} articles")
print(f"  {'Fraud Detection Model':<30} ✅ {best_name} ({results[best_name]['acc']*100:.0f}%)")
print(f"  {'Intent Classifier':<30} ✅ {len(INTENT_MAP)} intents")
print(f"  {'Dashboard Charts':<30} ✅ banking_dashboard.png")
print(f"  {'Predictions CSV':<30} ✅ banking_predictions.csv")
print(f"  {'─'*50}")
fraud_detected = df_out[df_out["risk_label"]=="HIGH"].shape[0]
print(f"\n  Transactions analysed : {len(df)}")
print(f"  Fraud flagged         : {fraud_detected}")
print(f"  Support queries       : {len(df)-df['is_fraud'].sum()}")
print(f"  Best model accuracy   : {results[best_name]['acc']*100:.1f}%")
print(f"\n  Output folder         : {OUTPUT}")
banner("PIPELINE COMPLETE ✅", G)
