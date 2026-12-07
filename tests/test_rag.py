import faiss
import numpy as np
import pytest

from rag import TicketRetriever, dedupe_by_query


def test_dedupe_keeps_distinct_queries_in_order():
    hits = [{"query": "a", "relevance_score": .9}, {"query": "a", "relevance_score": .8},
            {"query": "b", "relevance_score": .7}, {"query": "c", "relevance_score": .6}]
    assert [h["query"] for h in dedupe_by_query(hits, 2)] == ["a", "b"]


def test_ticket_retriever_missing_index_names_build_command(tmp_path, monkeypatch):
    monkeypatch.setattr("rag.TICKET_INDEX_FILE", tmp_path / "missing.bin")
    with pytest.raises(FileNotFoundError, match="rag.py"):
        TicketRetriever()


class _FixedEncoder:
    def encode(self, texts, **kwargs):
        return np.array([[1, 0, 0, 0]], dtype="float32")


def _unit(v):
    v = np.array(v, dtype="float32")
    return v / np.linalg.norm(v)


def test_ticket_retriever_widens_search_past_repeated_queries():
    # 70 identical tickets outrank everything, so a fixed 60-wide search would only see one query.
    vectors = [_unit([1, 0, 0, 0])] * 70 + [_unit([.9, .1, 0, 0]), _unit([.8, .2, 0, 0]), _unit([0, 1, 0, 0])]
    queries = ["dup"] * 70 + ["b", "c", "d"]
    index = faiss.IndexFlatIP(4)
    index.add(np.stack(vectors))

    retriever = object.__new__(TicketRetriever)
    retriever.index = index
    retriever.records = [{"transaction_id": f"T{i}", "query": q, "category": "X", "resolution": "R"}
                         for i, q in enumerate(queries)]
    retriever.model = _FixedEncoder()

    hits = retriever.retrieve("anything", top_k=3)
    assert [h["query"] for h in hits] == ["dup", "b", "c"]
    assert set(hits[0]) == {"transaction_id", "query", "category", "resolution", "relevance_score"}
