"""Learned ranking and recommendation on top of the retrievers."""
import math
from collections import Counter, defaultdict

import numpy as np

from . import text as T
from .index import _stem_tokens

FEATURES = ["bm25_norm", "dense_cos", "char_cos", "title_overlap", "product_match",
            "recency", "is_current", "length", "click_prior", "phrase_hit", "best_sent_overlap"]


class FeatureBuilder:
    def __init__(self, chunks, articles, clicks):
        self.chunks = chunks
        self.products = {c.article_id: c.product for c in chunks}
        self.updated = {c.article_id: c.updated_at for c in chunks}
        self.status = {c.article_id: c.status for c in chunks}
        pos, neg = Counter(), Counter()
        for c in clicks:
            if c["clicked"]:
                (pos if c["helpful"] else neg)[c["article_id"]] += 1
        self.prior = {a: (pos[a] + 1) / (pos[a] + neg[a] + 2) for a in set(pos) | set(neg)}
        self.char = [Counter(T.char_ngrams(t)) for t in [c.text for c in chunks]]

    def row(self, query, i, bm25_scores, dense_scores, product_hint=""):
        c = self.chunks[i]
        bm = bm25_scores[i] / max(float(bm25_scores.max()), 1e-9)
        q_t = set(T.stems(T.tokens(query)))
        title = set(T.stems(T.tokens(c.title)))
        qt = sorted(q_t)
        q_bigrams = set(zip(qt, qt[1:])) if len(qt) > 1 else set()
        toks = _stem_tokens(c.text)
        txt_bigrams = set(zip(toks, toks[1:]))
        year_old = (2026 - int(c.updated_at[:4])) + (6 - int(c.updated_at[5:7])) / 12
        return np.array([
            bm, dense_scores[i], _cos_counter(Counter(T.char_ngrams(query)), self.char[i]),
            len(q_t & title) / max(len(q_t), 1), float(bool(product_hint) and product_hint == c.product),
            1 / (1 + year_old), float(c.status == "current"), min(len(toks) / 120, 1),
            self.prior.get(c.article_id, 0.5), len(q_bigrams & txt_bigrams) / max(len(q_bigrams), 1),
            max([T.word_overlap(query, x[0]) for x in c.sentences
                 if not x[0].startswith("#") and T.tokens(x[0])] or [0.0]),
        ])


def _cos_counter(a, b):
    common = set(a) & set(b)
    if not common:
        return 0.0
    num = sum(a[k] * b[k] for k in common)
    den = math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return num / max(den, 1e-12)


class PairwiseRanker:
    """RankNet-style logistic loss on feature differences: simple, deterministic, no library."""

    def __init__(self, dim=len(FEATURES), lr=0.2, epochs=120, l2=1e-3, seed=0):
        self.w = np.zeros(dim)
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.seed = seed

    def fit(self, pairs):
        # pairs: (x_pos, x_neg)
        for _ in range(self.epochs):
            grad = np.zeros_like(self.w)
            for xp, xn in pairs:
                d = xp - xn
                p = 1 / (1 + math.exp(-max(min(float(self.w @ d), 30), -30)))
                grad += (p - 1) * d
            self.w -= self.lr * (grad / max(len(pairs), 1) + self.l2 * self.w)
        return self

    def score(self, x):
        return float(self.w @ x)

    def contributions(self, x):
        return sorted(zip(FEATURES, self.w * x), key=lambda z: -abs(z[1]))


class ALS:
    """Implicit-feedback matrix factorisation (Hu, Koren, Volinsky): confidence = 1 + alpha * clicks."""

    def __init__(self, factors=12, iters=12, reg=0.15, alpha=20.0, seed=0):
        self.k, self.iters, self.reg, self.alpha, self.seed = factors, iters, reg, alpha, seed

    def fit(self, user_items, n_items):
        rng = np.random.default_rng(self.seed)
        users = sorted(user_items)
        self.uidx = {u: i for i, u in enumerate(users)}
        self.n_users, self.n_items = len(users), n_items
        X = np.zeros((self.n_users, self.n_items))
        for u, items in user_items.items():
            for i in items:
                X[self.uidx[u], i] = 1.0
        C = 1 + self.alpha * X
        self.Y = rng.normal(0, 0.01, (self.n_items, self.k))
        self.Xf = rng.normal(0, 0.01, (self.n_users, self.k))
        for _ in range(self.iters):
            YtY = self.Y.T @ self.Y + self.reg * np.eye(self.k)
            for u in range(self.n_users):
                cu = C[u]
                A = YtY + self.Y.T @ ((cu - 1)[:, None] * self.Y)
                self.Xf[u] = np.linalg.solve(A, self.Y.T @ (cu * X[u]))
            XtX = self.Xf.T @ self.Xf + self.reg * np.eye(self.k)
            for i in range(self.n_items):
                ci = C[:, i]
                A = XtX + self.Xf.T @ ((ci - 1)[:, None] * self.Xf)
                self.Y[i] = np.linalg.solve(A, self.Xf.T @ (ci * X[:, i]))
        return self

    def recommend(self, user, k=5, exclude=()):
        if user not in self.uidx:
            return []
        s = self.Y @ self.Xf[self.uidx[user]]
        order = np.argsort(-s)
        return [int(i) for i in order if i not in exclude][:k]


def ndcg(ranked, gains, k=5):
    dcg = sum(gains.get(i, 0) / math.log2(r + 2) for r, i in enumerate(ranked[:k]))
    ideal = sum(g / math.log2(r + 2) for r, g in enumerate(sorted(gains.values(), reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def leave_one_out(clicks, recommend, k=5):
    """Rank the held-out article among all items; report nDCG@k, hit@k, by user activity slice."""
    by_user = defaultdict(list)
    for c in clicks:
        if c["clicked"]:
            by_user[c["user_id"]].append(c["article_id"])
    rows = []
    for u, items in sorted(by_user.items()):
        if len(items) < 2:
            continue
        held = items[-1]
        train = set(items[:-1])
        rec = recommend(u, k=k, exclude=train)
        gains = {held: 1}
        rows.append(dict(user=u, ndcg=ndcg(rec, gains, k), hit=float(held in rec),
                         cold=len(train) < 3))
    return rows
