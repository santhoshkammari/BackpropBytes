"""From parsed rows to one trustworthy per-user table.

The per-user table is the analysis unit: one row per assigned user,
with zeros for users who never bought anything. That is the
intent-to-treat view. Dropping the zeros would silently change the
question from "revenue per user" to "revenue per buyer".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .schema import Event, Experiment, User, VARIANTS

EVENT_COLUMNS = ["event_id", "user_id", "ts", "event_type", "revenue", "page"]
USER_COLUMNS = ["user_id", "variant", "country", "device", "signup_date"]


@dataclass
class QualityReport:
    """Named checks and the number of rows each one touched."""

    counts: dict[str, int] = field(default_factory=dict)

    def add(self, check: str, n: int = 1) -> None:
        self.counts[check] = self.counts.get(check, 0) + int(n)

    def merge(self, other: "QualityReport") -> None:
        for check, n in other.counts.items():
            self.add(check, n)

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(sorted(self.counts.items()), columns=["check", "rows"])


def events_frame(events: list[Event]) -> pd.DataFrame:
    df = pd.DataFrame(
        [(e.event_id, e.user_id, e.ts, e.kind.value, e.revenue, e.page) for e in events],
        columns=EVENT_COLUMNS,
    )
    df["ts"] = pd.to_datetime(df["ts"])
    df["event_type"] = df["event_type"].astype("category")
    df["page"] = df["page"].astype("category")
    return df


def users_frame(users: list[User]) -> pd.DataFrame:
    df = pd.DataFrame(
        [(u.user_id, u.variant, u.country, u.device, u.signup_date) for u in users],
        columns=USER_COLUMNS,
    )
    df["country"] = df["country"].replace("", "(unknown)").astype("category")
    df["device"] = df["device"].astype("category")
    df["variant"] = df["variant"].astype("category")
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    return df


def dedupe_events(df: pd.DataFrame, quality: QualityReport) -> pd.DataFrame:
    """One row per event_id. Conflicting duplicates keep the latest row."""
    conflicts = df[df.duplicated("event_id", keep=False)].groupby("event_id", observed=True)["revenue"].nunique()
    before = len(df)
    df = df.sort_values(["event_id", "ts"]).drop_duplicates("event_id", keep="last")
    quality.add("duplicate event rows dropped", before - len(df))
    quality.add("event ids whose duplicates disagreed on revenue", int((conflicts > 1).sum()))
    return df.reset_index(drop=True)


def in_window(df: pd.DataFrame, exp: Experiment, quality: QualityReport) -> pd.DataFrame:
    mask = df["ts"].between(exp.started_at, exp.ended_at)
    quality.add("events outside the experiment window", int((~mask).sum()))
    return df[mask]


def quality_notes(df: pd.DataFrame, users: pd.DataFrame, quality: QualityReport) -> None:
    purchases = df[df["event_type"] == "purchase"]
    quality.add("purchase rows with no revenue", int((purchases["revenue"] == 0).sum()))
    quality.add("purchase rows with negative revenue (refunds)", int((purchases["revenue"] < 0).sum()))
    quality.add("users with an unparsed signup date", int(users["signup_date"].isna().sum()))
    quality.add("users with no variant", int(users["variant"].eq("").sum()))


def attach_users(events: pd.DataFrame, users: pd.DataFrame, quality: QualityReport) -> pd.DataFrame:
    """Left join so we can count what we lose before we drop it."""
    merged = events.merge(users, on="user_id", how="left", validate="many_to_one", indicator=True)
    unknown = merged["_merge"].eq("left_only")
    quality.add("events from users not in users.csv", int(unknown.sum()))
    unassigned = merged["variant"].eq("")
    quality.add("events from users with no variant", int(unassigned.sum()))
    keep = merged["_merge"].eq("both") & merged["variant"].isin(VARIANTS)
    return merged[keep].drop(columns="_merge")


def per_user(users: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per assigned user, including users with no events at all."""
    assigned = users[users["variant"].isin(VARIANTS)][["user_id", "variant", "country", "device"]].copy()
    buys = (
        events[events["event_type"] == "purchase"]
        .groupby("user_id", as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("event_id", "count"))
    )
    out = assigned.merge(buys, on="user_id", how="left")
    out[["revenue", "orders"]] = out[["revenue", "orders"]].fillna(0.0)
    out["converted"] = out["orders"] > 0
    for col in ("variant", "country", "device"):
        out[col] = out[col].astype("category")
    return out


def memory_mb(df: pd.DataFrame) -> float:
    return float(df.memory_usage(deep=True).sum() / 1_000_000)
