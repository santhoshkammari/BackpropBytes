"""Exploration on a logged eval set: which retriever should answer the next query?

This is a replay simulation: rewards come from the offline eval queries, not from
real users, so treat the regret numbers as a teaching signal, not a forecast.
"""
import numpy as np


GRADE = {1: 1.0, 2: 0.6, 3: 0.4}


def _rewards(ranked_by_policy, queries, policies, k=5):
    """Graded reward by the rank of the gold article: 1.0 at 1, 0.6 at 2, 0.4 at 3, 0.2 at 4-5, else 0."""
    out = {}
    for q in queries:
        row = {}
        for p in policies:
            ranked = ranked_by_policy[p][q["qid"]]
            r = ranked.index(q["gold_article"]) + 1 if q["gold_article"] in ranked[:k] else 0
            row[p] = GRADE.get(r, 0.2 if r else 0.0)
        out[q["qid"]] = row
    return out


def simulate(ranked_by_policy, queries, policies, rounds=800, seed=7, context_key=None, eps=0.1):
    rw = _rewards(ranked_by_policy, [q for q in queries if q["answerable"]], policies)
    answerable = [q for q in queries if q["answerable"]]
    if not answerable:
        return {}
    ctx = {q["qid"]: (q.get(context_key) or "all") if context_key else "all" for q in answerable}
    best = {c: max(policies, key=lambda p: (np.mean([rw[q["qid"]][p] for q in answerable if ctx[q["qid"]] == c]), -policies.index(p)))
            for c in set(ctx.values())}
    rng = np.random.default_rng(seed)
    out = {}
    for name in ("thompson", "epsilon", "fixed_hybrid", "oracle"):  # oracle = best fixed arm per context, in hindsight
        a = {c: {p: 1.0 for p in policies} for c in set(ctx.values())}
        b = {c: {p: 1.0 for p in policies} for c in set(ctx.values())}
        regret, cum = [], 0.0
        for t in range(rounds):
            q = answerable[rng.integers(0, len(answerable))]
            c = ctx[q["qid"]]
            if name == "thompson":
                p = max(policies, key=lambda x: rng.beta(a[c][x], b[c][x]))
            elif name == "epsilon":
                p = policies[rng.integers(0, len(policies))] if rng.random() < eps else \
                    max(policies, key=lambda x: a[c][x] / (a[c][x] + b[c][x]))
            elif name == "fixed_hybrid":
                p = "hybrid" if "hybrid" in policies else policies[0]
            else:
                p = best[c]
            r = rw[q["qid"]][p]
            cum += max(rw[q["qid"]].values()) - r
            regret.append(cum)
            if name in ("thompson", "epsilon"):
                a[c][p] += r
                b[c][p] += 1 - r
        out[name] = regret
    out["best_arm"] = best
    out["mean_best_reward"] = float(np.mean([max(rw[q["qid"]].values()) for q in answerable]))
    return out
