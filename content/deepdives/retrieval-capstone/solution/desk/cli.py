"""The Evidence Desk: one command runs every stage and writes a report."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import text as T
from .answer import AbstainModel, Answerer, BigramLM, numbers
from .bandit import simulate
from .corpus import (audit, chunk_all, dedupe, graph, index_text, load_articles, load_jsonl,
                     load_tickets, redact_articles)
from .evaluate import bootstrap_ci, kappa, mrr, ndcg_at_k, paired_bootstrap, recall_at_k, slice_table
from .index import BM25, IVF, LSA, hybrid_rank, timed
from .rank import ALS, FEATURES, FeatureBuilder, PairwiseRanker, leave_one_out, ndcg

POLICIES = ["bm25", "dense", "hybrid", "hybrid+filter", "filter+rerank", "bm25+spellfix"]


def article_order(chunks, idxs):
    seen = []
    for i in idxs:
        a = chunks[i].article_id
        if a not in seen:
            seen.append(a)
    return seen


def mean(xs):
    return float(np.mean(xs)) if len(xs) else float("nan")


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def md_table(rows, cols=None):
    if not rows:
        return "(none)\n"
    cols = cols or list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("-" for _ in cols) + " |"]
    for r in rows:
        vals = []
        for c in cols:
            v = r[c]
            vals.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--ask", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    D, O = Path(args.data), Path(args.out)
    O.mkdir(parents=True, exist_ok=True)

    articles = load_articles(D / "articles.jsonl")
    tickets = load_tickets(D / "tickets.jsonl")
    evals = load_jsonl(D / "eval_queries.jsonl")
    with open(D / "clicks.csv", encoding="utf-8") as f:
        clicks = list(csv.DictReader(f))
    for c in clicks:
        for k in ("rank", "clicked", "helpful"):
            c[k] = int(c[k])

    # ---------- M1: audit, redact, resolve, chunk, link ----------
    audit_rows = audit(articles, tickets)
    articles, pii_articles = redact_articles(articles)
    kept, clusters = dedupe(articles)
    chunks = chunk_all(kept)
    g = graph(kept, tickets)
    by_id = {a.id: a for a in kept}
    write_csv(O / "data_card.csv", [dict(check=a, count=b, note=c if isinstance(c, str) else json.dumps(c))
                                    for a, b, c in audit_rows])
    with open(O / "clean_articles.jsonl", "w", encoding="utf-8") as f:
        for a in kept:
            f.write(json.dumps(a.__dict__, ensure_ascii=False) + "\n")
    (O / "graph.json").write_text(json.dumps(g, indent=1) + "\n", encoding="utf-8")

    # ---------- M2: three retrievers ----------
    texts = [index_text(c) for c in chunks]
    bm25, lsa = BM25(texts), LSA(texts, dim=32)

    def rank_for(policy, q):
        if policy == "bm25":
            return article_order(chunks, bm25.rank(q["query"], 40))
        if policy == "dense":
            return article_order(chunks, lsa.rank(q["query"], 40))
        if policy == "hybrid":
            return article_order(chunks, hybrid_rank(bm25, lsa, q["query"], 40))
        if policy == "hybrid+filter":
            allowed = {i for i, c in enumerate(chunks) if c.product == q["product"]} if q["product"] else None
            return article_order(chunks, hybrid_rank(bm25, lsa, q["query"], 40, filt=allowed))
        raise ValueError(policy)

    def eval_policy(policy, queries, rank_fn=None):
        rows = []
        for q in queries:
            if not q["answerable"]:
                continue
            ranked = (rank_fn or (lambda x: rank_for(policy, x)))(q)
            rows.append(dict(qid=q["qid"], policy=policy, recall5=recall_at_k(ranked, q["gold_article"], 5),
                             mrr=mrr(ranked, q["gold_article"]),
                             ndcg5=ndcg_at_k(ranked, {q["gold_article"]: 1}, 5),
                             segment=q["segment"], query_type=q["query_type"], product=q["product"]))
        return rows

    dev = [q for q in evals if q["split"] == "dev"]
    test = [q for q in evals if q["split"] == "test"]
    ret_rows = []
    for p in POLICIES[:4]:
        ret_rows += eval_policy(p, test)

    # ---------- M4: learn to rerank ----------
    fb = FeatureBuilder(chunks, kept, clicks)
    pairs = []
    for q in dev:
        if not q["answerable"]:
            continue
        idxs = hybrid_rank(bm25, lsa, q["query"], k=15)
        bm, dn = bm25.scores(q["query"]), lsa.scores(q["query"])
        pos = [i for i in idxs if chunks[i].article_id == q["gold_article"]]
        neg = [i for i in idxs if chunks[i].article_id != q["gold_article"]][:3]
        if not pos or not neg:
            continue
        xp = fb.row(q["query"], max(pos, key=lambda i: dn[i]), bm, dn, q["product"])
        for i in neg:
            pairs.append((xp, fb.row(q["query"], i, bm, dn, q["product"])))
    ranker = PairwiseRanker().fit(pairs)

    def rerank(q):
        allowed = {i for i, c in enumerate(chunks) if c.product == q["product"]} if q["product"] else None
        idxs = hybrid_rank(bm25, lsa, q["query"], k=20, filt=allowed)
        bm, dn = bm25.scores(q["query"]), lsa.scores(q["query"])
        scored = sorted(idxs, key=lambda i: -ranker.score(fb.row(q["query"], i, bm, dn, q["product"])))
        return article_order(chunks, scored)

    ret_rows += eval_policy("filter+rerank", test, rerank)
    vocab = set(w for t in texts for w in T.tokens(t))
    ret_rows += eval_policy("bm25+spellfix", test,
                            lambda q: article_order(chunks, bm25.rank(T.spellfix(q["query"], vocab), 40)))
    ret_summary = []
    for p in POLICIES:
        rs = [r for r in ret_rows if r["policy"] == p]
        v = [r["recall5"] for r in rs]
        lo, hi = bootstrap_ci(v)[1:]
        ret_summary.append(dict(policy=p, n=len(rs), recall5=mean(v), lo=lo, hi=hi,
                                mrr=mean([r["mrr"] for r in rs]), ndcg5=mean([r["ndcg5"] for r in rs])))
    base = [r["recall5"] for r in ret_rows if r["policy"] == "hybrid+filter"]
    rr = [r["recall5"] for r in ret_rows if r["policy"] == "filter+rerank"]
    rerank_gain = paired_bootstrap(rr, base) if len(rr) == len(base) else (0, 0, 0)
    write_csv(O / "retrieval_metrics.csv", ret_rows)
    slices = slice_table([r for r in ret_rows if r["policy"] == "hybrid+filter"], "segment", "recall5")
    slices_type = slice_table([r for r in ret_rows if r["policy"] == "hybrid+filter"], "query_type", "recall5")

    # ---------- M3: the index dial ----------
    qvecs = [lsa.encode(q["query"]) for q in dev if q["answerable"]]
    idx_rows = []
    for nprobe in (1, 2, 4, 8):
        for quant in (False, True):
            ivf = IVF(lsa.emb, nlist=8, quantize=quant)
            rec = ivf.recall(qvecs, k=5, nprobe=nprobe)
            ms = timed(lambda: [ivf.search(qv, k=5, nprobe=nprobe) for qv in qvecs], repeat=3) / len(qvecs)
            idx_rows.append(dict(nprobe=nprobe, int8=quant, recall5=rec, ms_per_query=ms,
                                 vectors=len(lsa.emb)))
    write_csv(O / "index_bench.csv", idx_rows)

    # ---------- M7: the recommender ----------
    items = sorted({c["article_id"] for c in clicks})
    item_ix = {a: i for i, a in enumerate(items)}
    by_user = defaultdict(list)
    for c in clicks:
        if c["clicked"]:
            by_user[c["user_id"]].append(c["article_id"])
    users = sorted(u for u, v in by_user.items() if len(v) >= 2)
    held = {u: by_user[u][-1] for u in users}
    train = {u: {item_ix[a] for a in by_user[u][:-1]} for u in users}  # no held-out item in training
    als = ALS().fit(train, len(items))
    popularity = Counter(a for u in users for a in by_user[u][:-1]).most_common()

    def scores_for(rec):
        rows = []
        for u in users:
            exclude = set(by_user[u][:-1])
            got = rec(u, 5, exclude)
            rows.append(dict(ndcg=ndcg(got, {held[u]: 1}, 5), hit=float(held[u] in got),
                             light=len(exclude) < 3))
        return rows

    r_als = scores_for(lambda u, k, ex: [items[i] for i in als.recommend(u, k, {item_ix[x] for x in ex})])
    r_pop = scores_for(lambda u, k, ex: [a for a, _ in popularity if a not in ex][:k])
    rec_rows = [dict(model="als", n=len(r_als), ndcg5=mean([r["ndcg"] for r in r_als]),
                     hit5=mean([r["hit"] for r in r_als])),
                dict(model="popularity", n=len(r_pop), ndcg5=mean([r["ndcg"] for r in r_pop]),
                     hit5=mean([r["hit"] for r in r_pop]))]
    for light in (True, False):
        sub = [r for r in r_als if r["light"] == light]
        rec_rows.append(dict(model=f"als {'light user' if light else 'heavy user'}", n=len(sub),
                             ndcg5=mean([r["ndcg"] for r in sub]), hit5=mean([r["hit"] for r in sub])))
    write_csv(O / "recommender_metrics.csv", rec_rows)

    # ---------- M5/M6: answers and their evaluation ----------
    all_sents = [s for c in chunks for s, _, _ in c.sentences]
    lm = BigramLM(all_sents)
    answerer = Answerer(chunks, bm25, lsa, ranker, fb, lm)
    X_dev = [answerer.signals(q["query"], q["product"]) for q in dev]
    keep = [i for i, x in enumerate(X_dev) if x is not None]
    answerer.abstain = AbstainModel().fit([X_dev[i] for i in keep],
                                          [1.0 if dev[i]["answerable"] else 0.0 for i in keep])
    grid = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
    cal = []
    for t in grid:
        answerer.threshold = t
        ans = [answerer.answer(q["query"], "extractive", q["product"]) for q in dev]
        ra = mean([(not a.refused) for a, q in zip(ans, dev) if q["answerable"]])
        ru = mean([a.refused for a, q in zip(ans, dev) if not q["answerable"]])
        cal.append(dict(threshold=t, answered_answerable=ra, refused_unanswerable=ru, balanced=0.5 * (ra + ru)))
    best = max(cal, key=lambda r: (r["balanced"], -abs(r["threshold"] - 0.5)))
    answerer.threshold = best["threshold"]
    write_csv(O / "threshold_calibration.csv", cal)

    def correct(q, a):
        if not q["answerable"]:
            return a.refused
        if a.refused:
            return False
        return max(T.word_overlap(g, a.text) for g in q["gold_sentences"]) >= 0.6

    ans_rows, ans_summary = [], []
    for gen in ("extractive", "template", "bigram"):
        got = [(q, answerer.answer(q["query"], gen, q["product"])) for q in test]
        with open(O / f"answers_{gen}.jsonl", "w", encoding="utf-8") as f:
            for q, a in got:
                f.write(json.dumps(dict(qid=q["qid"], query=q["query"], answerable=q["answerable"],
                                        refused=a.refused, text=a.text, citations=a.citations,
                                        confidence=a.confidence, fell_back=a.fell_back,
                                        features=a.features), ensure_ascii=False) + "\n")
        acc = mean([correct(q, a) for q, a in got])
        cite = mean([float(q["gold_article"] in a.citations) for q, a in got if q["answerable"] and not a.refused])
        refu = mean([float(a.refused) for q, a in got if not q["answerable"]])
        fb_rate = mean([float(a.fell_back) for q, a in got])
        toks = [t for _, a in got for t in T.tokens(a.text)]
        ans_summary.append(dict(generator=gen, accuracy=acc, citation_precision=cite,
                                refusal_on_unanswerable=refu, guard_fallbacks=fb_rate,
                                mean_words=mean([len(T.tokens(a.text)) for _, a in got]),
                                distinct2=len(set(zip(toks, toks[1:]))) / max(len(toks) - 1, 1)))
    write_csv(O / "answer_metrics.csv", ans_summary)

    # ---------- M7b: the bandit ----------
    ranked_by_policy = {p: {q["qid"]: rank_for(p, q) for q in evals if q["answerable"]}
                        for p in ("bm25", "dense", "hybrid")}
    sim = simulate(ranked_by_policy, evals, ["bm25", "dense", "hybrid"], rounds=800, context_key="product")
    sim["best_arm"] = dict(sorted(sim["best_arm"].items()))
    (O / "bandit.json").write_text(json.dumps(
        {k: (v if not isinstance(v, list) else [round(x, 1) for x in v[::100]] + [round(v[-1], 1)])
         for k, v in sim.items()}, indent=1) + "\n", encoding="utf-8")

    # ---------- one report ----------
    rep = ["# Evidence Desk report", "",
           "Generated by `python -m desk.cli`; every number here comes from the files next to it.", "",
           "## Data card", "",
           md_table([dict(check=a, count=b, note=(c if isinstance(c, str) else json.dumps(c)))
                     for a, b, c in audit_rows]),
           f"Dedupe merged {sum(len(c['merged']) for c in clusters)} near-duplicate articles into "
           f"{len(clusters)} clusters; {len(kept)} articles and {len(chunks)} chunks remain.", "",
           "## Retrieval", "",
           md_table(ret_summary),
           f"Filter+rerank minus hybrid+filter recall@5: {rerank_gain[0]:+.3f} [{rerank_gain[1]:+.3f}, {rerank_gain[2]:+.3f}].", "",
           "Recall@5 by segment (hybrid+filter):", "",
           md_table([dict(slice=s, n=n, recall5=v) for s, (n, v) in slices.items()]), "",
           "Recall@5 by query type (hybrid+filter):", "",
           md_table([dict(slice=s, n=n, recall5=v) for s, (n, v) in slices_type.items()]), "",
           "Typo repair on the free segment (bm25, before and after spellfix):", "",
           md_table([dict(slice=seg, before=dict(slice_table([r for r in ret_rows if r["policy"] == "bm25"], "segment", "recall5"))[seg][1],
                           after=dict(slice_table([r for r in ret_rows if r["policy"] == "bm25+spellfix"], "segment", "recall5"))[seg][1])
                     for seg in ("free", "enterprise")]), "",
           "## Index dial", "",
           md_table(idx_rows), "",
           "## Recommender", "",
           md_table(rec_rows), "",
           "## Answers", "",
           md_table(ans_summary),
           f"Abstention threshold {answerer.threshold}: answered {best['answered_answerable']:.2f} of answerable dev "
           f"queries, refused {best['refused_unanswerable']:.2f} of unanswerable ones.", "",
           "## Exploration", "",
           md_table([dict(policy="thompson", final_regret=sim["thompson"][-1]),
                     dict(policy="epsilon-greedy", final_regret=sim["epsilon"][-1]),
                     dict(policy="fixed hybrid", final_regret=sim["fixed_hybrid"][-1]),
                     dict(policy="best arm per product (hindsight)", final_regret=sim["oracle"][-1])]),
           "Best arm per product: " + json.dumps(sim["best_arm"]) +
           ". This is a replay on the eval set, not a live experiment.", "",
           "## Ranker weights", "",
           md_table([dict(feature=f, weight=float(w)) for f, w in zip(FEATURES, ranker.w)]),
           f"Trained on {len(pairs)} pairs from {len(dev)} dev queries.", ""]
    (O / "report.md").write_text("\n".join(rep), encoding="utf-8")

    if args.ask:
        a = answerer.answer(args.ask, "extractive")
        print(json.dumps(dict(answer=a.text, citations=a.citations, refused=a.refused,
                              confidence=a.confidence), indent=1))
    print(json.dumps(dict(articles=len(kept), chunks=len(chunks), dedupe_clusters=len(clusters),
                          retrieval={r["policy"]: round(r["recall5"], 3) for r in ret_summary},
                          answers={r["generator"]: round(r["accuracy"], 3) for r in ans_summary},
                          threshold=answerer.threshold)))


if __name__ == "__main__":
    main()
