"""Routing: a TF-IDF baseline, two small classifiers, and honest metrics.

The point is the order: a dumb baseline first, then the simplest classifier,
then (on real data) an encoder. Every model is scored on the same time split.
"""
from __future__ import annotations

import math

import numpy as np

from .text import tokens


def words(text: str) -> list[str]:
    return [t.text.lower() for t in tokens(text) if t.text.isalnum()]


class Tfidf:
    """TF-IDF with unigrams and bigrams, sublinear tf, L2 rows.

    Dense on purpose: it is fine up to a few thousand documents. On the full
    snapshot use scikit-learn's TfidfVectorizer with a sparse matrix.
    """

    def __init__(self, min_df: int = 1, max_features: int = 4000):
        self.min_df, self.max_features = min_df, max_features

    def _ngrams(self, text: str) -> list[str]:
        w = words(text)
        return w + [a + " " + b for a, b in zip(w, w[1:])]

    def fit(self, docs: list[str]) -> "Tfidf":
        df: dict[str, int] = {}
        for d in docs:
            for g in set(self._ngrams(d)):
                df[g] = df.get(g, 0) + 1
        keep = [(g, n) for g, n in df.items() if n >= self.min_df]
        keep.sort(key=lambda x: (-x[1], x[0]))
        self.vocab = {g: i for i, (g, _) in enumerate(keep[: self.max_features])}
        n = len(docs)
        self.idf = np.array([math.log((1 + n) / (1 + df[g])) + 1 for g in self.vocab], dtype=np.float32)
        return self

    def transform(self, docs: list[str]) -> np.ndarray:
        X = np.zeros((len(docs), len(self.vocab)), dtype=np.float32)
        for i, d in enumerate(docs):
            for g in self._ngrams(d):
                j = self.vocab.get(g)
                if j is not None:
                    X[i, j] += 1
        np.log1p(X, out=X)
        X *= self.idf
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        np.divide(X, np.where(norm == 0, 1, norm), out=X)
        return X


class MultinomialNB:
    """Multinomial naive Bayes with Laplace smoothing (the baseline to beat)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: list[str]) -> "MultinomialNB":
        self.classes = sorted(set(y))
        idx = {c: i for i, c in enumerate(self.classes)}
        Y = np.zeros((len(y), len(self.classes)))
        for i, c in enumerate(y):
            Y[i, idx[c]] = 1
        counts = Y.T @ X + self.alpha
        self.log_prob = np.log(counts / counts.sum(axis=1, keepdims=True))
        self.log_prior = np.log(Y.mean(axis=0) + 1e-12)
        return self

    def predict(self, X: np.ndarray) -> list[str]:
        scores = X @ self.log_prob.T + self.log_prior
        return [self.classes[i] for i in scores.argmax(axis=1)]


class SoftmaxRegression:
    """Multinomial logistic regression trained with full-batch gradient descent.

    Small and readable, not fast. On the full snapshot use scikit-learn.
    """

    def __init__(self, lr: float = 0.5, epochs: int = 300, l2: float = 1e-3, seed: int = 0):
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed

    def fit(self, X: np.ndarray, y: list[str]) -> "SoftmaxRegression":
        rng = np.random.default_rng(self.seed)
        self.classes = sorted(set(y))
        idx = {c: i for i, c in enumerate(self.classes)}
        Y = np.zeros((len(y), len(self.classes)))
        for i, c in enumerate(y):
            Y[i, idx[c]] = 1
        self.W = rng.normal(0, 0.01, (X.shape[1], len(self.classes)))
        self.b = np.zeros(len(self.classes))
        for _ in range(self.epochs):
            P = self._softmax(X @ self.W + self.b)
            G = (P - Y) / len(y)
            self.W -= self.lr * (X.T @ G + self.l2 * self.W)
            self.b -= self.lr * G.sum(axis=0)
        return self

    @staticmethod
    def _softmax(Z: np.ndarray) -> np.ndarray:
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> list[str]:
        P = self._softmax(X @ self.W + self.b)
        return [self.classes[i] for i in P.argmax(axis=1)]


def confusion(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    labels = labels or sorted(set(y_true) | set(y_pred))
    idx = {c: i for i, c in enumerate(labels)}
    C = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        C[idx[t], idx[p]] += 1
    return C, labels


def per_class(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> dict:
    C, labels = confusion(y_true, y_pred, labels)
    rows = {}
    for i, c in enumerate(labels):
        tp = C[i, i]
        fp = C[:, i].sum() - tp
        fn = C[i, :].sum() - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        rows[c] = dict(precision=pr, recall=rc, f1=f1, support=int(C[i, :].sum()))
    return rows


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    rows = per_class(y_true, y_pred)
    return float(np.mean([r["f1"] for r in rows.values()]))


def most_confused(y_true: list[str], y_pred: list[str], k: int = 5) -> list[tuple[str, str, int]]:
    C, labels = confusion(y_true, y_pred)
    pairs = [(labels[i], labels[j], int(C[i, j])) for i in range(len(labels))
             for j in range(len(labels)) if i != j and C[i, j]]
    return sorted(pairs, key=lambda x: -x[2])[:k]
