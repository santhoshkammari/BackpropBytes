"""Command line entry point: python -m abtest.cli --data data --out outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import Config, run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="abtest", description="A/B test autopsy for Capstone 01")
    ap.add_argument("--data", type=Path, default=Path("data"), help="folder with the three CSVs")
    ap.add_argument("--out", type=Path, default=Path("outputs"), help="folder for the results")
    ap.add_argument("--boot", type=int, default=4000, dest="n_resamples",
                    help="bootstrap resamples (2000 is enough, 10000 is smoother)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    art = run(Config(args.data, args.out, args.n_resamples, args.seed))
    print(f"users: {len(art.per_user):,}  rejected rows: {int(art.rejects['rows'].sum()):,}  "
          f"SRM p: {art.analysis.srm_p:.3f}")
    for row in art.analysis.metrics.itertuples():
        print(f"{row.name:16s} A {row.control:8.4f}  B {row.treatment:8.4f}  "
              f"diff {row.diff:+8.4f}  95% CI [{row.lo:+.4f}, {row.hi:+.4f}]")
    print(f"wrote {args.out}/memo.md, report.png, metrics.csv, sql/*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
