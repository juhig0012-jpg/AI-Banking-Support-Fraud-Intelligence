-- Normalized schema for the banking support tickets and their model outputs.
--
-- customers is a dimension table (one row per customer); tickets is the
-- fact table, one row per support query, referencing customers by FK
-- instead of repeating nothing (there's nothing customer-specific to
-- repeat here besides the ID itself, but the FK still documents the
-- relationship and gets enforced).

CREATE TABLE IF NOT EXISTS customers (
    customer_id            TEXT PRIMARY KEY,
    total_tickets           INTEGER NOT NULL DEFAULT 0,
    fraud_tickets            INTEGER NOT NULL DEFAULT 0,
    fraud_history_rate       REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS tickets (
    transaction_id      TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    query                TEXT NOT NULL,
    category             TEXT NOT NULL,
    resolution           TEXT,
    amount               REAL NOT NULL DEFAULT 0,
    transaction_type     TEXT,
    location             TEXT,
    hour                 INTEGER,
    is_fraud             INTEGER NOT NULL DEFAULT 0,
    fraud_probability    REAL,
    risk_tier            TEXT,
    sentiment            TEXT,
    suggested_action     TEXT
);

-- Indexes on the columns the dashboard filters/groups by most.
CREATE INDEX IF NOT EXISTS idx_tickets_customer_id ON tickets(customer_id);
CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(category);
CREATE INDEX IF NOT EXISTS idx_tickets_risk_tier ON tickets(risk_tier);
