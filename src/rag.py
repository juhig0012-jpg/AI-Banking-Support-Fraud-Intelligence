"""Turns the policy documents into embeddings, indexes them in FAISS, and
retrieves the most relevant passage for a query - the actual RAG "R".

Chunking is simple here (one chunk per document) since each policy file is
short and already focused on one topic - a real policy PDF running to
several pages would need to be split into paragraph-sized chunks first, but
splitting these would just cut a 6-line document in half for no benefit.
"""

import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL_NAME, POLICIES_DIR, POLICY_CHUNKS_FILE,
    POLICY_EMBEDDINGS_FILE, POLICY_INDEX_FILE,
)

_model = None


def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def load_policy_documents():
    docs = []
    for path in sorted(POLICIES_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        title = text.splitlines()[0].replace("Topic:", "").strip()
        docs.append({"source": path.name, "title": title, "text": text})
    if not docs:
        raise ValueError(f"No policy documents found in {POLICIES_DIR}")
    return docs


def build_policy_index():
    docs = load_policy_documents()
    model = get_embedding_model()

    texts = [d["text"] for d in docs]
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    POLICY_INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(POLICY_INDEX_FILE))
    np.save(POLICY_EMBEDDINGS_FILE, embeddings)
    with open(POLICY_CHUNKS_FILE, "wb") as f:
        pickle.dump(docs, f)

    print(f"Indexed {len(docs)} policy documents, embedding dim {dimension}")
    return docs, index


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


if __name__ == "__main__":
    build_policy_index()
