"""Answer with evidence, or refuse. Three generator families behind one guard."""
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from . import text as T
from .index import hybrid_rank

NUM = re.compile(r"\d+(?:[.,]\d+)?")
ACTION = {"open", "update", "check", "use", "ask", "wait", "create", "deploy", "split", "clear",
          "compare", "merge", "pause", "delete", "pack", "turn", "fix", "remove", "set", "download"}


@dataclass
class Answer:
    query: str
    text: str
    citations: list = field(default_factory=list)
    evidence: str = ""
    refused: bool = False
    generator: str = "extractive"
    sentence: str = ""
    confidence: float = 0.0
    features: list = field(default_factory=list)
    fell_back: bool = False


class BigramLM:
    """A tiny generative baseline: bigram counts with stupid backoff, greedy decoding."""

    def __init__(self, sentences):
        self.bi = defaultdict(Counter)
        self.uni = Counter()
        for s in sentences:
            ws = ["<s>"] + T.tokens(s) + ["</s>"]
            for a, b in zip(ws, ws[1:]):
                self.bi[a][b] += 1
                self.uni[b] += 1
        self.total = sum(self.uni.values())
        self.bi["<s>"] = self.uni

    def generate(self, seed, n=14):
        w = (T.tokens(seed) or ["<s>"])[-1]
        out = []
        for _ in range(n):
            nxt = self.bi[w].most_common(1)[0][0] if self.bi[w] else self.uni.most_common(1)[0][0]
            if nxt == "</s>":
                break
            out.append(nxt)
            w = nxt
        return " ".join(out)

    def perplexity(self, sentences):
        lp, n = 0.0, 0
        for s in sentences:
            ws = ["<s>"] + T.tokens(s) + ["</s>"]
            for a, b in zip(ws, ws[1:]):
                p = (self.bi[a][b] + 1) / (sum(self.bi[a].values()) + self.total + 1)
                lp += -math.log(p)
                n += 1
        return math.exp(lp / max(n, 1))


class AbstainModel:
    """Logistic regression on evidence signals: 'is this query answerable from the KB at all?'"""

    def __init__(self, lr=0.3, epochs=400, l2=1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.w = None

    @staticmethod
    def _aug(X):
        X = np.atleast_2d(np.asarray(X, float))
        return np.hstack([X, np.ones((len(X), 1))])

    def fit(self, X, y):
        X, y = self._aug(X), np.asarray(y, float)
        self.w = np.zeros(X.shape[1])
        for _ in range(self.epochs):
            p = 1 / (1 + np.exp(-np.clip(X @ self.w, -30, 30)))
            self.w -= self.lr * (X.T @ (p - y) / len(y) + self.l2 * self.w)
        return self

    def prob(self, x):
        if self.w is None:
            return 0.5
        z = float(self._aug(x)[0] @ self.w)
        return float(1 / (1 + math.exp(-max(min(z, 30), -30))))


def numbers(text):
    return set(NUM.findall(text))


class Answerer:
    def __init__(self, chunks, bm25, lsa, ranker, features, lm, abstain=None, threshold=0.5):
        self.chunks = chunks
        self.bm25, self.lsa, self.ranker, self.fb = bm25, lsa, ranker, features
        self.lm = lm
        self.abstain = abstain
        self.threshold = threshold
        self._enc = {}

    def _candidates(self, query, k=20, product=""):
        idxs = hybrid_rank(self.bm25, self.lsa, query, k=k)
        if product:
            keep = [i for i in idxs if self.chunks[i].product == product]
            idxs = keep or idxs
        bm, dn = self.bm25.scores(query), self.lsa.scores(query)
        rows = [self.fb.row(query, i, bm, dn, product) for i in idxs]
        scores = [self.ranker.score(r) for r in rows]
        order = sorted(range(len(idxs)), key=lambda j: (-scores[j], idxs[j]))
        return [(idxs[j], rows[j], scores[j]) for j in order]

    def _sent_vec(self, s):
        if s not in self._enc:
            self._enc[s] = self.lsa.encode(s)
        return self._enc[s]

    def _best_sentence(self, query, chunk):
        q = self.lsa.encode(query)
        wants_how = any(w in query.lower() for w in ("how", "fix", "do", "should", "where", "steps"))
        best = ("", -9.0, 0.0)
        for s, _, _ in chunk.sentences:
            if s.startswith("#") or s.startswith("Product:") or not T.tokens(s):
                continue
            ov = T.word_overlap(query, s)
            den = max(float(q @ self._sent_vec(s)), 0.0)
            score = 0.55 * den + 0.45 * ov
            if wants_how and s.split()[0].lower().strip(":") in ACTION:
                score += 0.2
            if s.lower().startswith("fix:"):
                score += 0.1
            if score > best[1]:
                best = (s, score, ov)
        return best

    def _top(self, query, product=""):
        """Retrieve, rerank, then pick the best (chunk, sentence) pair, not just the best chunk."""
        cands = self._candidates(query, product=product)
        if not cands:
            return None
        best = None
        for j, (i, row, _) in enumerate(cands[:8]):
            sent, ss, ov = self._best_sentence(query, self.chunks[i])
            if not sent:
                continue
            combined = ss + 0.02 * (8 - j) / 8
            if best is None or combined > best[0]:
                best = (combined, i, row, sent, ov)
        if best is None:
            return None
        _, i, row, sent, ov = best
        dn = self.lsa.scores(query)
        margin = float(dn[i] - dn[cands[1][0]]) if len(cands) > 1 else float(dn[i])
        x = np.array([float(dn[i]), ov, row[0], row[3], row[4], row[9], margin, row[1], row[10]])
        return i, row, self.chunks[i], sent, ov, x

    def signals(self, query, product=""):
        """The evidence vector an abstention model sees, or None when nothing was retrieved."""
        t = self._top(query, product)
        return None if t is None else t[-1]

    def answer(self, query, generator="extractive", product=""):
        t = self._top(query, product)
        if t is None:
            return Answer(query, "No evidence found in the knowledge base.", refused=True, generator=generator)
        i, row, chunk, sent, overlap, x = t
        conf = self.abstain.prob(x) if self.abstain else min(max(0.6 * float(self.lsa.scores(query)[i]) + 0.4 * overlap, 0), 1)
        if conf < self.threshold or not sent:
            return Answer(query, "The knowledge base does not answer this. Escalate to a human.",
                          refused=True, generator=generator, confidence=round(conf, 3),
                          features=self.ranker.contributions(row)[:3])
        shown = re.sub(r"^Fix:\s*", "", sent)
        if generator == "extractive":
            text = shown
        elif generator == "template":
            second = next((s for s, _, _ in chunk.sentences
                           if s != sent and not s.startswith("#") and not numbers(s) and T.tokens(s)), "")
            text = f'From "{chunk.title}": {shown}' + (f" {second}" if second else "")
        else:
            text = self.lm.generate(query)
        raw = text
        text, ok = self.guard(text, chunk.title + " " + chunk.text)
        fell_back = not ok
        if fell_back:
            text = shown  # a generator that cannot stay grounded falls back to the extractive answer
        return Answer(query, text, citations=[chunk.article_id], evidence=chunk.text,
                      generator=generator, sentence=shown, confidence=round(conf, 3),
                      features=self.ranker.contributions(row)[:3], fell_back=fell_back and raw != shown)

    @staticmethod
    def guard(text, evidence):
        """Every number and almost every content word in the answer must exist in the cited evidence."""
        if not text.strip():
            return text, False
        if numbers(text) - numbers(evidence):
            return text, False
        ev = set(T.stems(T.tokens(evidence)))
        missing = [w for w in T.stems(T.tokens(text)) if w not in ev]
        return text, len(missing) <= 2
