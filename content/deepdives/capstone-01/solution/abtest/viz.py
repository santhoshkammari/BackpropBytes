"""Four pictures that answer the four questions of the memo.

Every figure is made with the object API (fig, ax), saved, and closed.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import wilson_ci

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


def _conversion(ax, per_user: pd.DataFrame) -> None:
    rates, errs = [], []
    for variant in ("A", "B"):
        rows = per_user["converted"][per_user["variant"] == variant]
        p = float(rows.mean())
        lo, hi = wilson_ci(int(rows.sum()), len(rows))
        rates.append(p)
        errs.append((p - lo, hi - p))
    lo_err, hi_err = zip(*errs)
    ax.bar(["A", "B"], rates, yerr=[lo_err, hi_err], capsize=6, width=0.55)
    ax.set_title("Conversion, assigned users (95% Wilson)")
    ax.set_ylabel("share who bought")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.1%}")


def _order_value(ax, per_user: pd.DataFrame) -> None:
    buyers = per_user[per_user["revenue"] > 0]
    bins = np.logspace(0, np.log10(max(buyers["revenue"].max(), 10) * 1.2), 40)
    for variant in ("A", "B"):
        x = buyers.loc[buyers["variant"] == variant, "revenue"]
        ax.hist(x, bins=bins, alpha=0.55, label=variant)
    ax.set_xscale("log")
    ax.set_title("Order value, buyers only (log bins)")
    ax.set_xlabel("revenue per buyer, log")
    ax.set_ylabel("buyers")
    ax.legend(frameon=False)


def _running_revenue(ax, daily: pd.DataFrame) -> None:
    for variant, rows in daily.groupby("variant"):
        days = pd.to_datetime(rows["day"])
        ax.plot(days, rows["running"], label=variant, linewidth=1.6)
    ax.set_title("Cumulative revenue by arm (from SQL)")
    ax.set_ylabel("running total")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax.legend(frameon=False)


def _segment_lift(ax, segments: pd.DataFrame) -> None:
    y = np.arange(len(segments))
    ax.errorbar(segments["diff"], y, xerr=[segments["diff"] - segments["lo"],
                                         segments["hi"] - segments["diff"]],
                fmt="o", capsize=5, linewidth=1.4)
    ax.axvline(0, linestyle="--", linewidth=1)
    ax.set_yticks(y, segments["device"])
    ax.set_title("Conversion lift by device (95% Newcombe)")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:+.1%}")


def plot_report(per_user: pd.DataFrame, daily: pd.DataFrame, segments: pd.DataFrame, path: str | Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    _conversion(axes[0, 0], per_user)
    _order_value(axes[0, 1], per_user)
    _running_revenue(axes[1, 0], daily)
    _segment_lift(axes[1, 1], segments)
    fig.suptitle("Pricing page A/B test: B vs A", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
