"""CLI: python -m desk ask "question" | python -m desk eval [--k 3]"""
import argparse
import json

from .evaluate import load, main as eval_main
from .agents import Supervisor
from .policy import RulePolicy


def ask(question):
    corpus, _ = load()
    answer, trace, _ = Supervisor(RulePolicy(), corpus).answer(question)
    print(answer.answer or "(no answer)")
    print()
    print(json.dumps(dict(status=answer.status, confidence=answer.confidence,
                          citations=[c.doc for c in answer.citations], missing=answer.missing,
                          steps=answer.steps, tool_calls=answer.tool_calls), indent=1))
    print(f"trace: {len(trace.events)} events "
          f"({sum(e['kind'] == 'handoff' for e in trace.events)} handoffs)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="desk")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="answer one question")
    a.add_argument("question")
    e = sub.add_parser("eval", help="run the golden set")
    e.add_argument("--k", type=int, default=3)
    e.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)
    if args.cmd == "ask":
        ask(args.question)
        return 0
    return eval_main(["--k", str(args.k)] + (["--limit", str(args.limit)] if args.limit else []))


if __name__ == "__main__":
    raise SystemExit(main())
