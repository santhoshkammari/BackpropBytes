"""Retrieval: a TF-IDF index, a hidden-state index, and extractive answers with citations."""
import math
import re
from collections import Counter

import torch

WORD = re.compile(r"[a-z0-9']+")
SENT = re.compile(r"[^.!?]+[.!?]")


def words(text):
    return WORD.findall(text.lower())


class TfidfIndex:
    """Cosine similarity over l2-normalised tf-idf vectors. No dependencies."""

    def __init__(self, docs):
        self.docs = docs                      # [{"id": ..., "text": ...}]
        counts = [Counter(words(d["text"])) for d in docs]
        df = Counter()
        for c in counts:
            df.update(c.keys())
        self.idf = {w: math.log((1 + len(docs)) / (1 + n)) + 1 for w, n in df.items()}
        self.vectors = [self._normalise({w: tf * self.idf[w] for w, tf in c.items()}) for c in counts]

    @staticmethod
    def _normalise(vec):
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def _vector(self, text):
        c = Counter(words(text))
        return self._normalise({w: tf * self.idf.get(w, 1.0) for w, tf in c.items()})

    def search(self, query, k=3):
        q = self._vector(query)
        scored = [(sum(q.get(w, 0) * v.get(w, 0) for w in q), i) for i, v in enumerate(self.vectors)]
        scored.sort(reverse=True)
        return [{"id": self.docs[i]["id"], "text": self.docs[i]["text"], "score": s}
                for s, i in scored[:k]]


class HiddenStateIndex:
    """Mean-pooled last hidden state from the model, l2-normalised (the learned alternative)."""

    def __init__(self, model, tok, docs, block=128):
        self.docs = docs
        vecs = []
        model.eval()
        with torch.no_grad():
            for d in docs:
                ids = torch.tensor(tok.encode(d["text"])[:block] or [0])
                h = model.hidden_states(ids[None])[-1][0]
                v = h.mean(0)
                vecs.append(v / (v.norm() + 1e-8))
        self.matrix = torch.stack(vecs)
        self.model, self.tok, self.block = model, tok, block

    def search(self, query, k=3):
        with torch.no_grad():
            ids = torch.tensor(self.tok.encode(query)[:self.block] or [0])
            q = self.model.hidden_states(ids[None])[-1][0].mean(0)
            q = q / (q.norm() + 1e-8)
            scores = self.matrix @ q
        order = torch.argsort(scores, descending=True)[:k]
        return [{"id": self.docs[i]["id"], "text": self.docs[i]["text"], "score": float(scores[i])}
                for i in order]


def recall_at_k(index, queries, k=5):
    """queries: [(query text, target doc id)]. Fraction whose target is in the top k."""
    hits = 0
    for text, target in queries:
        hits += any(r["id"] == target for r in index.search(text, k))
    return hits / len(queries)


def best_sentence(text, query):
    """The sentence in text with the most query words; returns its text and char span."""
    q = set(words(query))
    best = None
    for m in SENT.finditer(text):
        s = m.group().strip()
        if not s:
            continue
        score = len(q & set(words(s)))
        if best is None or score > best["score"]:
            start = m.start() + m.group().index(s)
            best = {"text": s, "start": start, "end": start + len(s), "score": score}
    return best


def answer(index, question, k=3, min_score=0.05):
    """Retrieve, then answer by extraction. Abstains when nothing is close enough."""
    hits = index.search(question, k)
    if not hits or hits[0]["score"] < min_score:
        return {"answer": None, "reason": "no document is close enough", "retrieved": hits}
    top = hits[0]
    sent = best_sentence(top["text"], question)
    return {"answer": sent["text"], "doc": top["id"], "span": (sent["start"], sent["end"]),
            "source": top["text"][sent["start"]:sent["end"]], "retrieved": hits}
