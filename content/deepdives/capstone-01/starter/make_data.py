#!/usr/bin/env python3
"""Make the messy dataset for Capstone 01: The A/B Test Autopsy.

Usage
    python make_data.py --out data
    python make_data.py --out data --truth     # also print the real effects

The output is deterministic: the same --seed writes the same files.

Files written to --out:
    events.csv        one row per event (UTF-8 with BOM)
    users.csv         one row per assigned user (latin-1, a legacy export)
    experiments.csv   the experiment window and the planned split

The data is synthetic. Defects are planted on purpose so that the
ingest stage has something real to catch. See the capstone page for
the schema and the list of defect kinds.
"""
from __future__ import annotations

import argparse
import csv
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

START = datetime(2026, 3, 2)
END = datetime(2026, 3, 29)
COUNTRIES = [
    ("India", 0.40), ("United States", 0.24), ("Germany", 0.10),
    ("Türkiye", 0.08), ("Brazil", 0.07), ("United Kingdom", 0.06),
]
DEVICES = [("desktop", 0.55), ("mobile", 0.40), ("tablet", 0.05)]
# conversion probability by (variant, device): B wins on desktop, loses on mobile
CONV = {
    "A": {"desktop": 0.080, "mobile": 0.070, "tablet": 0.060},
    "B": {"desktop": 0.115, "mobile": 0.052, "tablet": 0.060},
}
PAGES = ["/home", "/pricing", "/checkout"]


def weighted(rng, options, size=None):
    values = [v for v, _ in options]
    probs = np.array([p for _, p in options], dtype=float)
    return rng.choice(values, size=size, p=probs / probs.sum())


def stamp(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%S")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data", help="output folder (default: data)")
    ap.add_argument("--users", type=int, default=24000, help="number of assigned users")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--truth", action="store_true", help="print the real effect sizes")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n = args.users
    variant = rng.choice(["A", "B"], size=n)
    country = weighted(rng, COUNTRIES, size=n)
    device = weighted(rng, DEVICES, size=n)
    signup = [START - timedelta(days=int(d)) for d in rng.integers(1, 365, size=n)]

    users = []
    events = []
    true_revenue = np.zeros(n)
    true_convert = np.zeros(n, dtype=bool)

    for i in range(n):
        uid = f"u_{i:05d}"
        country_i = country[i]
        users.append([uid, variant[i], country_i, device[i], signup[i].strftime("%d/%m/%Y")])

        conv = rng.random() < CONV[variant[i]][device[i]]
        true_convert[i] = conv
        when = START + timedelta(seconds=int(rng.integers(0, int((END - START).total_seconds()))))
        for v in range(int(rng.integers(1, 5))):
            events.append([f"ev_{i:05d}_{v}", uid, stamp(when + timedelta(minutes=3 * v)),
                           "view", "", PAGES[int(rng.integers(0, len(PAGES)))]])
        if not conv:
            continue
        cart_at = when + timedelta(minutes=20)
        events.append([f"ev_{i:05d}_c", uid, stamp(cart_at), "add_to_cart", "", "/checkout"])
        orders = 2 if rng.random() < 0.05 else 1
        for k in range(orders):
            revenue = round(float(rng.lognormal(3.5, 0.55)), 2)
            true_revenue[i] += revenue
            events.append([f"ev_{i:05d}_p{k}", uid, stamp(cart_at + timedelta(minutes=5 + k)),
                           "purchase", f"{revenue:.2f}", "/checkout"])

    # ---- plant defects -------------------------------------------------
    purchase_idx = [j for j, e in enumerate(events) if e[3] == "purchase"]
    dup_idx = rng.choice(len(events), size=len(events) // 50, replace=False)
    for j in dup_idx:                      # exact duplicate rows
        events.append(list(events[j]))
    for j in rng.choice(purchase_idx, size=25, replace=False):   # same id, other revenue
        row = list(events[j])
        row[4] = f"{float(row[4]) + 10:.2f}"
        events.append(row)
    for j in rng.choice(purchase_idx, size=20, replace=False):   # missing revenue
        events[j][4] = ""
    for j in rng.choice(purchase_idx, size=3, replace=False):    # whale orders
        events[j][4] = f"{float(events[j][4]) * 250:.2f}"
    events.append(["ev_refund_1", events[purchase_idx[0]][1], stamp(START + timedelta(days=3)),
                   "purchase", "-49.99", "/checkout"])           # a refund
    for k in range(12):                                          # broken timestamps
        events.append([f"ev_badts_{k}", f"u_{int(rng.integers(0, n)):05d}", "2026-02-30 25:61:00",
                       "view", "", "/home"])
    for k in range(8):                                           # outside the window
        edge = START - timedelta(days=10) if k % 2 else END + timedelta(days=3)
        events.append([f"ev_edge_{k}", f"u_{int(rng.integers(0, n)):05d}", stamp(edge),
                       "view", "", "/home"])
    for k in range(30):                                          # orphan users
        events.append([f"ev_orphan_{k}", f"u_x{k:03d}", stamp(START + timedelta(days=k)),
                       "view", "", "/home"])
    real_user_rows = [j for j, e in enumerate(events) if e[1][2:].isdigit()]
    for j in rng.choice(real_user_rows, size=300, replace=False):   # inconsistent device case
        users[int(events[j][1].split("_")[1])][3] = users[int(events[j][1].split("_")[1])][3].capitalize()
    for i in rng.choice(n, size=25, replace=False):              # unassigned users
        users[i][1] = ""
    for i in rng.choice(n, size=int(n * 0.05), replace=False):   # missing country
        users[i][2] = ""
    users[int(rng.integers(0, n))][4] = "31/02/2025"             # impossible signup date

    # ---- write ---------------------------------------------------------
    with open(out / "events.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "user_id", "ts", "event_type", "revenue", "page"])
        w.writerows(events)
        w.writerow(["ev_bad_1", "u_00001", stamp(START), "purchase", "12.00", "/checkout", "EXTRA"])
        w.writerow(["ev_bad_2", "u_00002", stamp(START), "view"])
    with open(out / "users.csv", "w", newline="", encoding="latin-1") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "variant", "country", "device", "signup_date"])
        w.writerows(users)
    with open(out / "experiments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["exp_id", "name", "started_at", "ended_at", "planned_split"])
        w.writerow(["exp_pricing_01", "pricing page refresh", stamp(START), stamp(END), "50/50"])

    if args.truth:
        for v in ("A", "B"):
            m = variant == v
            print(f"{v}: users {m.sum():5d}  conversion {true_convert[m].mean():.2%}"
                  f"  revenue/user {true_revenue[m].mean():7.3f}")
        for d in ("desktop", "mobile", "tablet"):
            row = []
            for v in ("A", "B"):
                m = (variant == v) & (device == d)
                row.append(f"{v} {true_convert[m].mean():.2%}")
            print(f"{d:8s} " + "  ".join(row))
    print(f"wrote {len(events)} event rows and {len(users)} users to {out}/")


if __name__ == "__main__":
    main()
