"""Command line front end.

    python -m minisearch.cli --corpus data/corpus.jsonl search "refund AND card"
    python -m minisearch.cli --corpus data/corpus.jsonl suggest ref
    python -m minisearch.cli --corpus data/corpus.jsonl repl
"""
import argparse
import sys

from .engine import Engine


def show(engine, query, k=5):
    hits = engine.search(query, k)
    if not hits:
        print("(no results)")
    for hit in hits:
        print("%8.3f  [%3d]  %s" % (hit.score, hit.id, hit.title))
        if hit.snippet:
            print("             %s" % hit.snippet)


def main(argv=None):
    p = argparse.ArgumentParser(prog="minisearch", description="A tiny in-memory search engine.")
    p.add_argument("--corpus", default="data/corpus.jsonl", help="JSONL documents")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="run one query")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--from", dest="date_from", metavar="YYYY-MM-DD")
    s.add_argument("--to", dest="date_to", metavar="YYYY-MM-DD")
    s.add_argument("--tag", action="append", default=[])

    g = sub.add_parser("suggest", help="prefix completions and a typo hint")
    g.add_argument("prefix")
    g.add_argument("-k", type=int, default=5)

    sub.add_parser("repl", help="type queries until you quit")

    args = p.parse_args(argv)
    engine = Engine.from_jsonl(args.corpus)

    if args.cmd == "search":
        show(engine, args.query, args.k)
    elif args.cmd == "suggest":
        print(" ".join(engine.suggest(args.prefix, args.k)) or "(no suggestions)")
        hint = engine.did_you_mean(args.prefix)
        if hint:
            print("did you mean:", ", ".join(hint))
    else:
        print("type a query, empty line or 'q' to quit")
        while True:
            try:
                line = input("> ")
            except EOFError:
                break
            if not line.strip() or line.strip() in ("q", "quit"):
                break
            show(engine, line)
        print(engine.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
