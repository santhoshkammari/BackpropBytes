"""Reading and cleaning tests: the edge cases that bite in real exports."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from abtest.clean import QualityReport, dedupe_events, per_user
from abtest.io import open_text, read_events


def test_open_text_reads_bom_and_latin1(tmp_path: Path) -> None:
    bom = tmp_path / "bom.csv"
    bom.write_bytes("id,name\n1,ok\n".encode("utf-8-sig"))
    legacy = tmp_path / "legacy.csv"
    legacy.write_bytes("id,city\n1,Türkiye\n".encode("latin-1"))

    with open_text(bom) as fh:
        assert fh.readline().strip() == "id,name"
    with open_text(legacy) as fh:
        assert "Türkiye" in fh.read()


def test_read_events_keeps_good_rows_and_logs_bad(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(
        "event_id,user_id,ts,event_type,revenue,page\n"
        "e1,u1,2026-03-03T10:00:00,view,,/home\n"
        "e2,u1,2026-02-30 25:61:00,view,,/home\n"
        "e3,u1,2026-03-03T10:05:00,purchase,12.50,/checkout\n"
        "e4,u1,2026-03-03T10:06:00,view,,/home,EXTRA\n",
        encoding="utf-8",
    )
    events, log = read_events(path)
    assert [e.event_id for e in events] == ["e1", "e3"]
    assert log.total == 2


def test_dedupe_keeps_latest_and_counts_conflicts() -> None:
    df = pd.DataFrame({
        "event_id": ["e1", "e1", "e2"],
        "ts": pd.to_datetime(["2026-03-03 10:00", "2026-03-03 10:05", "2026-03-03 11:00"]),
        "revenue": [10.0, 12.0, 5.0],
    })
    quality = QualityReport()
    out = dedupe_events(df, quality)
    assert len(out) == 2
    assert out.loc[out.event_id == "e1", "revenue"].item() == 12.0
    assert quality.counts["duplicate event rows dropped"] == 1
    assert quality.counts["event ids whose duplicates disagreed on revenue"] == 1


def test_per_user_includes_users_with_no_events() -> None:
    users = pd.DataFrame({
        "user_id": ["u1", "u2"],
        "variant": pd.Categorical(["A", "B"]),
        "country": pd.Categorical(["India", "Brazil"]),
        "device": pd.Categorical(["desktop", "mobile"]),
    })
    events = pd.DataFrame({
        "event_id": ["e1"], "user_id": ["u1"], "event_type": pd.Categorical(["purchase"]),
        "revenue": [20.0], "ts": [datetime(2026, 3, 3)],
    })
    out = per_user(users, events).set_index("user_id")
    assert out.loc["u1", "revenue"] == 20.0 and out.loc["u1", "converted"]
    assert out.loc["u2", "revenue"] == 0.0 and not out.loc["u2", "converted"]
