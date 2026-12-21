"""Time index build and query latency on a corpus.

    PYTHONPATH=solution python3.12 bench.py
    PYTHONPATH=solution python3.12 bench.py --corpus /tmp/big.jsonl --repeat 50

Generate a bigger corpus first with:
    python3 data/make_corpus.py --n 100000 --out /tmp/big.jsonl
"""
import argparse
import json
import time

from minisearch import Engine
from minisearch.index import read_docs


def pct(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p / 100 * len(ordered)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    ap.add_argument("--queries", default="data/queries.jsonl")
    ap.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args()

    docs = list(read_docs(args.corpus))
    t0 = time.perf_counter()
    engine = Engine(docs)
    build_ms = (time.perf_counter() - t0) * 1000

    with open(args.queries, encoding="utf-8") as f:
        queries = [json.loads(line)["query"] for line in f if line.strip()]

    times = []
    for _ in range(args.repeat):
        for query in queries:
            t0 = time.perf_counter()
            engine.search(query, use_cache=False)  # measure the engine, not the cache
            times.append((time.perf_counter() - t0) * 1000)

    total_s = sum(times) / 1000
    print(json.dumps({
        "docs": len(docs),
        "terms": len(engine.index.vocab),
        "build_ms": round(build_ms, 1),
        "queries": len(times),
        "p50_ms": round(pct(times, 50), 4),
        "p95_ms": round(pct(times, 95), 4),
        "p99_ms": round(pct(times, 99), 4),
        "qps": round(len(times) / total_s) if total_s else 0,
    }, indent=1))


if __name__ == "__main__":
    main()
