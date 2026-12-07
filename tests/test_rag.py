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
