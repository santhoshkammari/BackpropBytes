"""Three retrievers (lexical, dense, hybrid) and one approximate index over them."""
import math
import time
from collections import Counter

import numpy as np

from . import text as T


def _stem_tokens(s):
    return T.stems(T.tokens(s))


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [_stem_tokens(t) for t in texts]
        self.tf = [Counter(d) for d in self.docs]
        self.df = Counter(w for d in self.docs for w in set(d))
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(self.N, 1)
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in self.df.items()}

    def scores(self, query):
        q = _stem_tokens(query)
        out = np.zeros(self.N)
        for w in q:
            if w not in self.idf:
                continue
            idf = self.idf[w]
            for i, tf in enumerate(self.tf):
                f = tf.get(w, 0)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(self.docs[i]) / max(self.avgdl, 1)))
        return out

    def rank(self, query, k=10):
        return list(np.argsort(-self.scores(query), kind="stable")[:k])


class LSA:
    """Dense embeddings from a truncated SVD of TF-IDF: no download, fully deterministic."""

    def __init__(self, texts, dim=32):
        self.docs = [_stem_tokens(t) for t in texts]
        self.df = Counter(w for d in self.docs for w in set(d))
        self.N = len(self.docs)
        self.idf = {w: math.log((1 + self.N) / (1 + n)) + 1 for w, n in self.df.items()}
        self.vocab = {w: i for i, w in enumerate(sorted(self.idf))}
        X = self._matrix(self.docs)
        _, S, Vt = np.linalg.svd(X, full_matrices=False)
        k = min(dim, len(S))
        V = Vt[:k].T
        for j in range(k):  # deterministic sign: the largest entry of each component is positive
            if V[np.argmax(np.abs(V[:, j])), j] < 0:
                V[:, j] *= -1
        self.proj = V
        self.dim = k
        self.emb = self._normalise(X @ V)

    def _matrix(self, docs):
        X = np.zeros((len(docs), max(len(self.vocab), 1)))
        for i, d in enumerate(docs):
            for w, c in Counter(d).items():
                j = self.vocab.get(w)
                if j is not None:
                    X[i, j] = (1 + math.log(c)) * self.idf[w]
        return X

    @staticmethod
    def _normalise(X):
        n = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.maximum(n, 1e-12)

    def encode(self, text):
        v = self._matrix([_stem_tokens(text)])[0] @ self.proj
        n = np.linalg.norm(v)
        return v / n if n else v

    def scores(self, query):
        return self.emb @ self.encode(query)

    def rank(self, query, k=10):
        return list(np.argsort(-self.scores(query), kind="stable")[:k])


def rrf(rank_lists, k=60):
    score = {}
    for ranks in rank_lists:
        for r, i in enumerate(ranks):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
    return score


def hybrid_rank(bm25, lsa, query, k=10, filt=None):
    a, b = bm25.rank(query, k=max(k * 4, 40)), lsa.rank(query, k=max(k * 4, 40))
    if filt:
        a = [i for i in a if i in filt]
        b = [i for i in b if i in filt]
    fused = sorted(rrf([a, b]).items(), key=lambda x: (-x[1], x[0]))
    return [i for i, _ in fused[:k]]


class IVF:
    """IVF flat index with optional int8 codes: the recall / latency dial."""

    def __init__(self, vectors, nlist=8, quantize=False, seed=0, iters=25):
        self.X = np.asarray(vectors, dtype=float)
        self.X = self.X / np.maximum(np.linalg.norm(self.X, axis=1, keepdims=True), 1e-12)
        self.nlist, self.quantize = min(nlist, len(self.X)), quantize
        rng = np.random.default_rng(seed)
        self.cent = self.X[rng.choice(len(self.X), self.nlist, replace=False)].copy()
        for _ in range(iters):
            assign = np.argmax(self.X @ self.cent.T, axis=1)
            for c in range(self.nlist):
                members = self.X[assign == c]
                if len(members):
                    v = members.mean(0)
                    self.cent[c] = v / max(np.linalg.norm(v), 1e-12)
        self.assign = np.argmax(self.X @ self.cent.T, axis=1)
        self.lists = [np.where(self.assign == c)[0] for c in range(self.nlist)]
        self.codes, self.scales = {}, {}
        if quantize:
            for c, ids in enumerate(self.lists):
                for i in ids:
                    scale = np.abs(self.X[i]).max() or 1.0
                    self.codes[int(i)] = np.round(self.X[i] / scale * 127).astype(np.int8)
                    self.scales[int(i)] = scale

    def _vec(self, i):
        return self.codes[i].astype(float) * self.scales[i] / 127 if self.quantize else self.X[i]

    def search(self, q, k=5, allowed=None, nprobe=None):
        q = np.asarray(q, float)
        q = q / max(np.linalg.norm(q), 1e-12)
        nprobe = nprobe or self.nlist
        probes = np.argsort(-(self.cent @ q))[:nprobe]
        cand = np.concatenate([self.lists[c] for c in probes]) if len(probes) else np.array([], int)
        if allowed is not None:
            cand = np.array([i for i in cand if int(i) in allowed], dtype=int)
        if not len(cand):
            return []
        s = np.array([np.dot(self._vec(int(i)), q) for i in cand])
        return [int(i) for i in cand[np.argsort(-s, kind="stable")[:k]]]

    def recall(self, queries, k=5, nprobe=None, allowed=None):
        hits = 0.0
        for q in queries:
            exact = set(np.argsort(-(self.X @ (np.asarray(q) / max(np.linalg.norm(q), 1e-12))), kind="stable")[:k])
            found = set(self.search(q, k, allowed=allowed, nprobe=nprobe))
            hits += len(exact & found) / k
        return hits / max(len(queries), 1)


def timed(fn, repeat=5):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return best * 1000  # ms
