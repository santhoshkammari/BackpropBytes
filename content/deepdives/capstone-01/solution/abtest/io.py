"""Reading the messy exports.

The three rules of this module:
1. Decode at the edge, then work with text (the Unicode sandwich).
2. A bad row must not kill the run; it goes to the reject log.
3. A file that cannot be read at all raises DataQualityError.
"""
from __future__ import annotations

import csv
import io
import math
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Iterator, TextIO

from .schema import Event, EventType, Experiment, User

# utf-8-sig strips a BOM when there is one and behaves like utf-8 otherwise.
# latin-1 never fails to decode, so it is the last resort, never the first guess.
ENCODINGS = ("utf-8-sig", "latin-1")


class DataQualityError(Exception):
    """A file cannot be read at all: missing, empty, or the wrong shape."""


@contextmanager
def open_text(path: str | Path) -> Iterator[TextIO]:
    """Yield a text stream for a CSV, trying the encodings these exports use."""
    path = Path(path)
    if not path.is_file():
        raise DataQualityError(f"{path}: file not found")
    raw = path.read_bytes()
    if not raw:
        raise DataQualityError(f"{path}: file is empty")
    for encoding in ENCODINGS:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        yield io.StringIO(text)
        return
    raise DataQualityError(f"{path}: no known encoding fits")


@dataclass
class RejectLog:
    """Every row we refused to parse, grouped by source and reason."""

    counts: Counter = field(default_factory=Counter)
    examples: dict[str, str] = field(default_factory=dict)

    def add(self, source: str, line: int, reason: str) -> None:
        key = f"{source}: {reason}"
        self.counts[key] += 1
        self.examples.setdefault(key, f"first at line {line}")

    def merge(self, other: "RejectLog") -> None:
        self.counts.update(other.counts)
        for key, example in other.examples.items():
            self.examples.setdefault(key, example)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def rows(self) -> list[tuple[str, int, str]]:
        return [(key, n, self.examples[key]) for key, n in sorted(self.counts.items())]


def parse_ts(raw: str) -> datetime:
    return datetime.fromisoformat(raw.strip())


def parse_money(raw: str) -> float:
    if not raw or not raw.strip():
        return 0.0
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"revenue is not finite: {raw!r}")
    return value


def parse_date(raw: str) -> date | None:
    try:
        return datetime.strptime(raw.strip(), "%d/%m/%Y").date()
    except (AttributeError, ValueError):
        return None


def _fields(row: dict[str, str | None], expected: set[str]) -> None:
    if set(row) != expected or any(v is None for v in row.values()):
        raise ValueError("wrong number of fields")


def parse_event(row: dict[str, str | None]) -> Event:
    _fields(row, {"event_id", "user_id", "ts", "event_type", "revenue", "page"})
    return Event(
        event_id=row["event_id"].strip(),
        user_id=row["user_id"].strip(),
        ts=parse_ts(row["ts"]),
        kind=EventType.parse(row["event_type"]),
        revenue=parse_money(row["revenue"]),
        page=row["page"].strip(),
    )


def read_events(path: str | Path) -> tuple[list[Event], RejectLog]:
    log = RejectLog()
    events: list[Event] = []
    with open_text(path) as fh:
        reader = csv.DictReader(fh)
        if set(reader.fieldnames or []) != {"event_id", "user_id", "ts", "event_type", "revenue", "page"}:
            raise DataQualityError(f"{path}: unexpected columns {reader.fieldnames}")
        for line, row in enumerate(reader, start=2):
            try:
                events.append(parse_event(row))
            except (KeyError, TypeError, ValueError) as exc:
                log.add("events.csv", line, str(exc))
    return events, log


def read_users(path: str | Path) -> tuple[list[User], RejectLog]:
    log = RejectLog()
    users: list[User] = []
    with open_text(path) as fh:
        reader = csv.DictReader(fh)
        if set(reader.fieldnames or []) != {"user_id", "variant", "country", "device", "signup_date"}:
            raise DataQualityError(f"{path}: unexpected columns {reader.fieldnames}")
        for line, row in enumerate(reader, start=2):
            try:
                _fields(row, {"user_id", "variant", "country", "device", "signup_date"})
                users.append(User(
                    user_id=row["user_id"].strip(),
                    variant=(row["variant"] or "").strip().upper(),
                    country=row["country"].strip(),
                    device=row["device"].strip().lower(),
                    signup_date=parse_date(row["signup_date"]),
                ))
            except (KeyError, TypeError, ValueError) as exc:
                log.add("users.csv", line, str(exc))
    return users, log


def read_experiments(path: str | Path) -> Experiment:
    with open_text(path) as fh:
        reader = csv.DictReader(fh)
        row = next(reader, None)
    if row is None:
        raise DataQualityError(f"{path}: no experiment row")
    try:
        return Experiment(
            exp_id=row["exp_id"].strip(),
            name=row["name"].strip(),
            started_at=parse_ts(row["started_at"]),
            ended_at=parse_ts(row["ended_at"]),
            planned_split=row["planned_split"].strip(),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DataQualityError(f"{path}: bad experiment row: {exc}") from exc
