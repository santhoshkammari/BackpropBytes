"""Domain types: the rows we trust, as real objects.

Every field is named and typed, so a typo shows up at the edge of the
program (parsing) instead of in the middle of the analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum

VARIANTS = ("A", "B")


class EventType(str, Enum):
    VIEW = "view"
    CART = "add_to_cart"
    PURCHASE = "purchase"

    @classmethod
    def parse(cls, raw: str) -> "EventType":
        try:
            return cls(raw.strip().lower())
        except ValueError as exc:
            raise ValueError(f"unknown event_type {raw!r}") from exc


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    user_id: str
    ts: datetime
    kind: EventType
    revenue: float
    page: str


@dataclass(frozen=True, slots=True)
class User:
    user_id: str
    variant: str            # "A", "B", or "" when the export lost the assignment
    country: str
    device: str
    signup_date: date | None


@dataclass(frozen=True, slots=True)
class Experiment:
    exp_id: str
    name: str
    started_at: datetime
    ended_at: datetime
    planned_split: str
