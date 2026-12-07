"""SQL-side filtering, paging, and summary stats for the Ticket History page,
so the app never pulls the whole tickets table into memory.
"""

import math

import pandas as pd

PAGE_SIZE = 50

PAGE_COLUMNS = (
    "transaction_id, customer_id, query, category, resolution, amount, "
    "transaction_type, location, hour, is_fraud, fraud_probability, risk_tier, "
    "sentiment, suggested_action"
)


def _query_df(conn, sql, params):
    # Not pd.read_sql: it rewraps sqlite3.Error as pandas DatabaseError, which callers don't catch.
    cur = conn.execute(sql, params)
    return pd.DataFrame(cur.fetchall(), columns=[col[0] for col in cur.description])


def build_filters(categories, risk_tiers):
    clauses, params = [], []
    if categories:
        clauses.append(f"category IN ({','.join('?' * len(categories))})")
        params.extend(categories)
    if risk_tiers:
        clauses.append(f"risk_tier IN ({','.join('?' * len(risk_tiers))})")
        params.extend(risk_tiers)
    if not clauses:
        return "", []
    return "WHERE " + " AND ".join(clauses), params


def fetch_page(conn, categories, risk_tiers, page, page_size=PAGE_SIZE):
    where, params = build_filters(categories, risk_tiers)
    total = conn.execute(f"SELECT COUNT(*) FROM tickets {where}", params).fetchone()[0]
    n_pages = max(1, math.ceil(total / page_size))
    page = min(max(1, page), n_pages)
    rows = _query_df(
        conn,
        f"SELECT {PAGE_COLUMNS} FROM tickets {where} ORDER BY transaction_id LIMIT ? OFFSET ?",
        params + [page_size, (page - 1) * page_size],
    )
    return rows, total


def fetch_summary(conn, categories, risk_tiers):
    where, params = build_filters(categories, risk_tiers)
    tickets, fraud_rate, high_risk = conn.execute(
        "SELECT COUNT(*), AVG(is_fraud), "
        f"COALESCE(SUM(risk_tier = 'High'), 0) FROM tickets {where}",
        params,
    ).fetchone()
    by_category = _query_df(
        conn,
        f"SELECT category, COUNT(*) AS tickets FROM tickets {where} "
        "GROUP BY category ORDER BY tickets DESC",
        params,
    ).set_index("category")["tickets"]
    return {"tickets": tickets, "fraud_rate": fraud_rate, "high_risk": high_risk,
            "by_category": by_category}
