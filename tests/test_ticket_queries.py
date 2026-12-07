import sqlite3

import pytest

from config import SCHEMA_PATH
from ticket_queries import build_filters, fetch_page, fetch_summary


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA_PATH.read_text())
    conn.execute("INSERT INTO customers (customer_id) VALUES ('C1')")
    rows = [
        (f"T{i:03d}", "C1", f"query {i}", "Loan Services" if i % 2 else "Card Services",
         f"resolution {i}", 100.0, "debit", "Delhi", 12, int(i % 10 == 0), 0.5,
         "High" if i % 4 == 0 else "Low", "neutral", "none")
        for i in range(120)
    ]
    conn.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    yield conn
    conn.close()


def test_filters_are_parameterised():
    sql, params = build_filters(["Loan Services"], ["High", "Low"])
    assert "?" in sql and "Loan" not in sql and params == ["Loan Services", "High", "Low"]


def test_no_filters():
    assert build_filters([], []) == ("", [])


def test_page_size_and_total(conn):
    rows, total = fetch_page(conn, [], [], page=1)
    assert len(rows) == 50 and total == 120


def test_page_past_end_is_clamped(conn):
    rows, _ = fetch_page(conn, [], [], page=99)
    assert len(rows) == 20


def test_no_matches(conn):
    rows, total = fetch_page(conn, ["Nope"], [], page=1)
    assert rows.empty and total == 0


def test_page_includes_resolution(conn):
    rows, _ = fetch_page(conn, [], [], page=1)
    assert "resolution" in rows.columns


def test_summary_uses_filters(conn):
    summary = fetch_summary(conn, ["Card Services"], [])
    assert summary["tickets"] == 60
    assert summary["fraud_rate"] == pytest.approx(12 / 60)
    assert summary["high_risk"] == 30
    assert summary["by_category"].to_dict() == {"Card Services": 60}


def test_missing_column_raises_sqlite_error(conn):
    # A db built before `resolution` existed; the app only catches sqlite3.Error.
    conn.execute("ALTER TABLE tickets DROP COLUMN resolution")
    fetch_summary(conn, [], [])
    with pytest.raises(sqlite3.Error, match="resolution"):
        fetch_page(conn, [], [], page=1)
