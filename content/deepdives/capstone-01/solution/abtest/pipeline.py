"""The whole analysis as one small pipeline: read, clean, analyse, persist.

Each stage is timed by a decorator, and the heavy blocks inside a stage
are timed by a context manager. Same idea, two tools.
"""
from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
from pathlib import Path
from typing import Callable, Iterator

import pandas as pd

from . import store
from .clean import (QualityReport, attach_users, dedupe_events, events_frame, in_window,
                    memory_mb, per_user, quality_notes, users_frame)
from .io import RejectLog, read_events, read_experiments, read_users
from .metrics import Metric, bootstrap_mean_diff, percentile_ci
from .schema import Event, Experiment, User
from .stats import (TestResult, aa_false_positive_rate, benjamini_hochberg, mann_whitney,
                    srm_pvalue, two_prop, welch)
from .viz import plot_report


@contextmanager
def timer(label: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        print(f"[{label}] {time.perf_counter() - start:.2f}s", file=sys.stderr)


def timed(fn: Callable) -> Callable:
    """Decorator: time a stage and keep its name and docstring."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        with timer(fn.__name__):
            return fn(*args, **kwargs)

    return wrapper


@dataclass(frozen=True)
class Config:
    data: Path = Path("data")
    out: Path = Path("outputs")
    n_resamples: int = 4000
    seed: int = 0

    @property
    def db(self) -> Path:
        return self.out / "abtest.sqlite"


@dataclass
class Analysis:
    metrics: pd.DataFrame
    tests: dict[str, TestResult]
    segments: pd.DataFrame
    srm_p: float
    aa_rate: float


@dataclass
class Artifacts:
    per_user: pd.DataFrame
    events: pd.DataFrame
    quality: pd.DataFrame
    rejects: pd.DataFrame
    analysis: Analysis
    queries: dict[str, pd.DataFrame]
    memo: str


@timed
def read_inputs(cfg: Config) -> tuple[list[Event], list[User], Experiment, RejectLog]:
    events, rejects = read_events(cfg.data / "events.csv")
    users, user_rejects = read_users(cfg.data / "users.csv")
    rejects.merge(user_rejects)
    return events, users, read_experiments(cfg.data / "experiments.csv"), rejects


@timed
def prepare(events_raw: list[Event], users_raw: list[User], exp: Experiment
            ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, QualityReport]:
    quality = QualityReport()
    events = events_frame(events_raw)
    users = users_frame(users_raw)
    events = dedupe_events(events, quality)
    events = in_window(events, exp, quality)
    quality_notes(events, users, quality)
    events = attach_users(events, users, quality)
    per = per_user(users, events)
    quality.add("assigned users in the analysis", len(per))
    print(f"[memory] per-user table {memory_mb(per):.1f} MB, events {memory_mb(events):.1f} MB",
          file=sys.stderr)
    return events, users, per, quality


@timed
def analyse(per: pd.DataFrame, cfg: Config) -> Analysis:
    a = per.loc[per["variant"] == "A", "revenue"].to_numpy()
    b = per.loc[per["variant"] == "B", "revenue"].to_numpy()
    n0, n1 = a.size, b.size
    k0 = int(per.loc[per["variant"] == "A", "converted"].sum())
    k1 = int(per.loc[per["variant"] == "B", "converted"].sum())

    tests = {
        "conversion": two_prop(k1, n1, k0, n0),
        "revenue": welch(b, a),
        "order_value": mann_whitney(b[b > 0], a[a > 0]),
    }
    conv = Metric("conversion", k0 / n0, k1 / n1, k1 / n1 - k0 / n0,
                  tests["conversion"].lo, tests["conversion"].hi)
    boot = bootstrap_mean_diff(b, a, cfg.n_resamples, cfg.seed)
    rev = Metric("revenue per user", float(a.mean()), float(b.mean()), float(b.mean() - a.mean()),
                 *percentile_ci(boot))
    rows = []
    for metric in (conv, rev):
        row = asdict(metric)
        row["relative"] = metric.relative
        row["significant"] = metric.significant
        rows.append(row)

    counts = per["variant"].value_counts().reindex(["A", "B"]).to_numpy()
    segments = []
    for device in ("desktop", "mobile", "tablet"):
        part = per[per["device"] == device]
        ka = int(part.loc[part["variant"] == "A", "converted"].sum())
        kb = int(part.loc[part["variant"] == "B", "converted"].sum())
        na, nb = int((part["variant"] == "A").sum()), int((part["variant"] == "B").sum())
        if min(na, nb) == 0:
            continue
        test = two_prop(kb, nb, ka, na)
        segments.append(dict(device=device, users=na + nb, control=ka / na, treatment=kb / nb,
                             diff=test.effect, lo=test.lo, hi=test.hi, p=test.pvalue))
    seg = pd.DataFrame(segments)
    seg["p_adj"] = benjamini_hochberg(seg["p"])

    return Analysis(pd.DataFrame(rows), tests, seg,
                    srm_pvalue(counts, [counts.sum() / 2] * 2),
                    aa_false_positive_rate(a, n_splits=1000, seed=cfg.seed))


def decide(rev: Metric, conv: Metric, segments: pd.DataFrame) -> str:
    mobile = segments.set_index("device").loc["mobile"]
    if rev.hi < 0 or conv.hi < 0:
        return "KILL"
    if mobile["hi"] < 0 and (conv.lo > 0 or rev.lo > 0):
        return "SHIP TO DESKTOP, HOLD MOBILE"
    if rev.lo > 0 and conv.lo > 0:
        return "SHIP"
    return "RERUN WITH MORE DATA"


def write_memo(cfg: Config, per: pd.DataFrame, quality: QualityReport, rejects: RejectLog,
               analysis: Analysis) -> str:
    metrics = analysis.metrics.set_index("name")
    conv = Metric("conversion", *metrics.loc["conversion", ["control", "treatment", "diff", "lo", "hi"]])
    rev = Metric("revenue per user", *metrics.loc["revenue per user", ["control", "treatment", "diff", "lo", "hi"]])
    decision = decide(rev, conv, analysis.segments)
    lines = [
        "# A/B test autopsy: pricing page",
        "",
        f"**Decision: {decision}.**",
        "",
        f"Experiment ran on {len(per):,} assigned users "
        f"({int((per['variant'] == 'A').sum()):,} A, {int((per['variant'] == 'B').sum()):,} B).",
        "",
        "## Headline numbers",
        "",
        "| metric | A | B | diff | 95% CI |",
        "|---|---|---|---|---|",
        f"| conversion | {conv.control:.2%} | {conv.treatment:.2%} | {conv.diff:+.2%} | "
        f"[{conv.lo:+.2%}, {conv.hi:+.2%}] |",
        f"| revenue/user | {rev.control:.3f} | {rev.treatment:.3f} | {rev.diff:+.3f} | "
        f"[{rev.lo:+.3f}, {rev.hi:+.3f}] |",
        "",
        "## Trust checks (do these before reading the numbers)",
        "",
        f"- Sample ratio mismatch: p = {analysis.srm_p:.3f} "
        f"({'pass' if analysis.srm_p > 0.001 else 'FAIL, stop and debug'}).",
        f"- A/A split false-positive rate at 5%: {analysis.aa_rate:.1%} (1000 random splits of arm A).",
        f"- Rows rejected at ingest: {rejects.total}.",
        f"- Checks with a non-zero count: {sum(v > 0 for v in quality.counts.values())} "
        f"(see quality.csv and rejects.csv).",
        "",
        "## Where the effect lives",
        "",
        "| device | users | A | B | diff | 95% CI | p (BH) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in analysis.segments.itertuples():
        lines.append(f"| {row.device} | {row.users:,} | {row.control:.2%} | {row.treatment:.2%} | "
                     f"{row.diff:+.2%} | [{row.lo:+.2%}, {row.hi:+.2%}] | {row.p_adj:.3f} |")
    lines += [
        "",
        "## What would change my mind",
        "",
        "- A mobile conversion interval that includes zero, or a mobile fix that removes the loss.",
        "- A revenue result that disappears once the whales are winsorised or once CUPED uses "
        "pre-experiment spend as a covariate.",
        "- A sample ratio mismatch, or a reject log that hides a systematic loss of one arm.",
        "",
        "## Next steps",
        "",
        "1. Fix the mobile checkout before rolling B out to phone users.",
        "2. Re-run the mobile segment for two more weeks, or ship a mobile-only patch.",
        "3. Keep A live for 10% of traffic as a holdout.",
        "",
        f"_Generated by `abtest` from {cfg.data}. Numbers are reproducible with seed {cfg.seed}._",
    ]
    return "\n".join(lines) + "\n"


def run(cfg: Config) -> Artifacts:
    cfg.out.mkdir(parents=True, exist_ok=True)
    events_raw, users_raw, exp, rejects = read_inputs(cfg)
    events, _users, per, quality = prepare(events_raw, users_raw, exp)
    analysis = analyse(per, cfg)

    with timer("sql"):
        with store.database(cfg.db) as conn:
            store.load(conn, per, events)
            queries = store.run_queries(conn)

    with timer("write outputs"):
        per.to_csv(cfg.out / "per_user.csv", index=False)
        analysis.metrics.to_csv(cfg.out / "metrics.csv", index=False)
        analysis.segments.to_csv(cfg.out / "segments.csv", index=False)
        quality.as_frame().to_csv(cfg.out / "quality.csv", index=False)
        reject_frame = pd.DataFrame(rejects.rows(), columns=["reason", "rows", "example"])
        reject_frame.to_csv(cfg.out / "rejects.csv", index=False)
        sql_dir = cfg.out / "sql"
        sql_dir.mkdir(exist_ok=True)
        for name, frame in queries.items():
            frame.to_csv(sql_dir / f"{name}.csv", index=False)
        stats = {name: asdict(test) for name, test in analysis.tests.items()}
        stats["srm_p"] = analysis.srm_p
        stats["aa_rate"] = analysis.aa_rate
        (cfg.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        plot_report(per, queries["daily_running_revenue"], analysis.segments, cfg.out / "report.png")
        memo = write_memo(cfg, per, quality, rejects, analysis)
        (cfg.out / "memo.md").write_text(memo)

    return Artifacts(per, events, quality.as_frame(), reject_frame, analysis, queries, memo)
