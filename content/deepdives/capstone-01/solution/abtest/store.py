"""Load the clean tables into SQLite and ask the business questions.

SQL is the last mile of most data work: the numbers a stakeholder will
query tomorrow should come from the same clean table you analysed.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pandas as pd

SCHEMA = """
CREATE TABLE users (
  user_id TEXT, variant TEXT, country TEXT, device TEXT,
  revenue REAL, orders INTEGER, converted INTEGER
);
CREATE TABLE events (
  event_id TEXT, user_id TEXT, ts TEXT, event_type TEXT, revenue REAL, page TEXT
);
CREATE INDEX idx_events_user ON events(user_id);
CREATE INDEX idx_users_variant ON users(variant);
"""

QUERIES = {
    "conversion_by_device": """
        SELECT variant, device,
               COUNT(*) AS users,
               SUM(converted) AS buyers,
               ROUND(1.0 * SUM(converted) / COUNT(*), 4) AS conversion,
               ROUND(1.0 * SUM(converted) / SUM(SUM(converted)) OVER (PARTITION BY variant), 3)
                   AS share_of_variant_buyers
        FROM users
        GROUP BY variant, device
        ORDER BY variant, conversion DESC
    """,
    "daily_running_revenue": """
        WITH daily AS (
            SELECT date(e.ts) AS day, u.variant, SUM(e.revenue) AS revenue
            FROM events e JOIN users u ON u.user_id = e.user_id
            GROUP BY day, u.variant
        )
        SELECT day, variant,
               ROUND(revenue, 2) AS revenue,
               ROUND(SUM(revenue) OVER (PARTITION BY variant ORDER BY day
                                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW), 2) AS running
        FROM daily
        ORDER BY day, variant
    """,
    "top_buyers": """
        SELECT variant, user_id, ROUND(revenue, 2) AS revenue, rn
        FROM (
            SELECT variant, user_id, revenue,
                   ROW_NUMBER() OVER (PARTITION BY variant ORDER BY revenue DESC, user_id) AS rn
            FROM users
            WHERE converted = 1
        )
        WHERE rn <= 3
        ORDER BY variant, rn
    """,
    "daily_change": """
        WITH daily AS (
            SELECT date(e.ts) AS day, u.variant, SUM(e.revenue) AS revenue
            FROM events e JOIN users u ON u.user_id = e.user_id
            GROUP BY day, u.variant
        )
        SELECT day, variant,
               ROUND(revenue, 2) AS revenue,
               ROUND(revenue - LAG(revenue) OVER (PARTITION BY variant ORDER BY day), 2) AS change
        FROM daily
        ORDER BY variant, day
    """,
}


@contextmanager
def database(path: str | Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def load(conn: sqlite3.Connection, per_user: pd.DataFrame, events: pd.DataFrame) -> None:
    conn.execute("DELETE FROM users")
    conn.execute("DELETE FROM events")
    users = per_user.assign(country=per_user["country"].astype(str), device=per_user["device"].astype(str))
    users.to_sql("users", conn, if_exists="append", index=False)
    cols = ["event_id", "user_id", "ts", "event_type", "revenue", "page"]
    events[cols].assign(ts=events["ts"].dt.strftime("%Y-%m-%dT%H:%M:%S")).to_sql(
        "events", conn, if_exists="append", index=False
    )


def run_queries(conn: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    return {name: pd.read_sql_query(sql, conn) for name, sql in QUERIES.items()}
