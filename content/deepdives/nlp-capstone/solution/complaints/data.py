"""Loading complaints, de-duplicating them and making a time-based split."""
from __future__ import annotations

import csv
import difflib
import json
import re
from dataclasses import dataclass, field


@dataclass
class Record:
    complaint_id: str
    date_received: str
    product: str
    issue: str
    company: str
    narrative: str
    extra: dict = field(default_factory=dict)


def from_row(row: dict) -> Record:
    """One row of a CFPB CSV or a HF snapshot (column names vary by vintage)."""
    get = lambda *names: next((row[n] for n in names if row.get(n) not in (None, "")), "")
    return Record(
        complaint_id=str(get("complaint_id", "Complaint ID")),
        date_received=str(get("date_received", "Date received"))[:10],
        product=str(get("product", "Product")),
        issue=str(get("issue", "Issue")),
        company=str(get("company", "Company")),
        narrative=str(get("narrative", "consumer_complaint_narrative", "Consumer complaint narrative")),
        extra={"state": get("state", "State"), "sub_product": get("sub_product", "Sub-product")},
    )


def load_jsonl(path: str) -> list[Record]:
    with open(path, encoding="utf-8") as f:
        return [from_row(json.loads(line)) for line in f if line.strip()]


def load_csv(path: str) -> list[Record]:
    with open(path, encoding="utf-8", newline="") as f:
        return [from_row(row) for row in csv.DictReader(f)]


def dedupe(records: list[Record], threshold: float = 0.9) -> list[Record]:
    """Drop exact repeats and near repeats (similarity > threshold, bucketed by
    the first 40 normalised characters so it stays near-linear)."""
    buckets: dict[str, list[str]] = {}
    out = []
    for r in records:
        norm = re.sub(r"\W+", " ", r.narrative.lower()).strip()
        if any(difflib.SequenceMatcher(None, norm, other).ratio() > threshold
               for other in buckets.get(norm[:40], [])):
            continue
        buckets.setdefault(norm[:40], []).append(norm)
        out.append(r)
    return out


def time_split(records: list[Record], test_frac: float = 0.3) -> tuple[list[Record], list[Record]]:
    """Oldest rows train, newest rows test. Never split randomly on time-stamped text:
    the same complaint, template or company policy leaks across the split."""
    rows = sorted(records, key=lambda r: (r.date_received, r.complaint_id))
    cut = max(1, int(len(rows) * (1 - test_frac)))
    return rows[:cut], rows[cut:]
