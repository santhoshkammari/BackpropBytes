"""Engine: ties the index, the query language, ranking and the speed features together."""
import random
import time
from collections import deque
from dataclasses import dataclass

from .autocomplete import Trie, by_length, did_you_mean
from .cache import LRU
from .index import Index, read_docs
from .metrics import ReservoirSampler, SlidingWindowMax
from .ops import intersect
from .query import evaluate, parse, terms_of
from .rank import bm25, snippet, top_k


@dataclass
class Hit:
    id: int
    title: str
    score: float
    snippet: str


class Engine:
    """The public API: search, suggest, did_you_mean, stats.

    Everything is in memory and built once in __init__; the only mutable state
    is the LRU cache and the telemetry.
    """

    def __init__(self, docs, cache_size=128):
        self.index = Index()
        for doc in docs:
            self.index.add(doc)
        self.index.finish()
        self.trie = Trie()
        for term in self.index.vocab:
            self.trie.insert(term, self.index.df(term))
        self.buckets = by_length(self.index.vocab)
        self.cache = LRU(cache_size)
        self.hits = self.misses = 0
        self.latency = SlidingWindowMax(200)
        self.recent = deque(maxlen=200)
        self.sample = ReservoirSampler(20, rng=random.Random(7))

    @classmethod
    def from_jsonl(cls, path, **kwargs):
        return cls(read_docs(path), **kwargs)

    def search(self, query, k=10, date_from=None, date_to=None, tags=(), use_cache=True):
        """Boolean query -> top-k Hits. The same query twice is served from the LRU cache."""
        key = (query, k, date_from, date_to, tuple(tags))
        if use_cache:
            cached = self.cache.get(key)
            if cached is not None:
                self.hits += 1
                return cached
            self.misses += 1
        t0 = time.perf_counter()
        try:
            rpn = parse(query)
            terms = terms_of(rpn)
            cands = evaluate(rpn, self.index) if rpn else list(range(self.index.n))
            if date_from or date_to:
                cands = intersect(cands, self.index.docs_between(date_from, date_to))
            if tags:
                cands = intersect(cands, self.index.docs_with_tags(tags))
            ranked = top_k(cands, lambda doc: bm25(self.index, terms, doc), k)
            results = [Hit(self.index.docs[doc].id, self.index.docs[doc].title,
                           round(score, 4), snippet(self.index.docs[doc].body, terms))
                       for doc, score in ranked]
        finally:
            elapsed = (time.perf_counter() - t0) * 1000
            self.latency.push(elapsed)
            self.recent.append(elapsed)
            self.sample.add(query)
        if use_cache:
            self.cache.put(key, results)
        return results

    def suggest(self, prefix, k=5):
        return self.trie.suggest(prefix.lower(), k)

    def did_you_mean(self, word, k=3, maxd=2):
        return did_you_mean(word.lower(), self.buckets, self.index.df, k, maxd)

    def stats(self):
        """Cache hit rate and latency over the last 200 queries."""
        seen = sorted(self.recent)
        p95 = seen[min(len(seen) - 1, int(0.95 * len(seen)))] if seen else 0.0
        total = self.hits + self.misses
        return {
            "queries": total,
            "cache_hits": self.hits,
            "cache_hit_rate": round(self.hits / total, 3) if total else 0.0,
            "mean_ms": round(sum(seen) / len(seen), 4) if seen else 0.0,
            "p95_ms": round(p95, 4),
            "peak_ms": round(self.latency.max or 0.0, 4),
            "sampled_queries": self.sample.sample(),
        }
