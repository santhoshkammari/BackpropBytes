"""SQL tests: the query answers must agree with pandas on the same table."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from abtest.store import database, load, run_queries


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    per_user = pd.DataFrame({
        "user_id": ["u1", "u2", "u3", "u4"],
        "variant": ["A", "A", "B", "B"],
        "country": ["India", "India", "Brazil", "Brazil"],
        "device": ["desktop", "mobile", "desktop", "mobile"],
        "revenue": [20.0, 0.0, 30.0, 5.0],
        "orders": [1.0, 0.0, 1.0, 1.0],
        "converted": [True, False, True, True],
    })
    events = pd.DataFrame({
        "event_id": ["e1", "e2", "e3", "e4"],
        "user_id": ["u1", "u2", "u3", "u4"],
        "ts": pd.to_datetime(["2026-03-03", "2026-03-03", "2026-03-04", "2026-03-04"]),
        "event_type": ["purchase", "view", "purchase", "purchase"],
        "revenue": [20.0, 0.0, 30.0, 5.0],
        "page": ["/checkout", "/home", "/checkout", "/checkout"],
    })
    return per_user, events


def test_queries_agree_with_pandas(tmp_path: Path) -> None:
    per_user, events = _tables()
    with database(tmp_path / "t.sqlite") as conn:
        load(conn, per_user, events)
        out = run_queries(conn)

    got = out["conversion_by_device"].set_index(["variant", "device"])["conversion"]
    want = per_user.groupby(["variant", "device"])["converted"].mean().round(4)
    pd.testing.assert_series_equal(got.sort_index(), want.sort_index(), check_names=False)

    running = out["daily_running_revenue"]
    for _, rows in running.groupby("variant"):
        assert rows["running"].is_monotonic_increasing

    top = out["top_buyers"]
    assert len(top) == 3 and set(top["variant"]) == {"A", "B"} and list(top["rn"]) == [1, 1, 2]
