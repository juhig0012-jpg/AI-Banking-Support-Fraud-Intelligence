import sqlite3

import pandas as pd
import pytest

from config import BANKING_DATA_CSV, FRAUD_MODEL_FILE
from load_db import load_db


@pytest.mark.skipif(not FRAUD_MODEL_FILE.exists(), reason="trained models not found; run src/fraud_model.py")
def test_load_db_replaces_old_schema(tmp_path):
    db_path = tmp_path / "b.db"
    # a tickets table from before `resolution` existed; CREATE IF NOT EXISTS alone would keep it
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE tickets (transaction_id TEXT PRIMARY KEY, query TEXT)")
    conn.commit()
    conn.close()

    load_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        columns = [c[1] for c in conn.execute("PRAGMA table_info(tickets)")]
        ticket_count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    finally:
        conn.close()

    assert "resolution" in columns
    assert ticket_count == len(pd.read_csv(BANKING_DATA_CSV))
