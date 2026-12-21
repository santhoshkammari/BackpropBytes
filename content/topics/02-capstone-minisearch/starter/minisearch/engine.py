"""Engine: ties the index, query language, ranking and speed features together. M2-M5."""
import random
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class Hit:
    id: int
    title: str
    score: float
    snippet: str


class Engine:
    """The public API: search, suggest, did_you_mean, stats."""

    def __init__(self, docs, cache_size=128):
        """Index the docs once, then build the trie, length buckets, LRU and telemetry."""
        raise NotImplementedError("TODO M1/M4")

    @classmethod
    def from_jsonl(cls, path, **kwargs):
        from .index import read_docs
        return cls(read_docs(path), **kwargs)

    def search(self, query, k=10, date_from=None, date_to=None, tags=(), use_cache=True):
        """Boolean query -> top-k Hits; the same query twice is served from the LRU cache."""
        raise NotImplementedError("TODO M2-M4")

    def suggest(self, prefix, k=5):
        """Trie completions of prefix."""
        raise NotImplementedError("TODO M4")

    def did_you_mean(self, word, k=3, maxd=2):
        """Closest vocabulary words, excluding the word itself."""
        raise NotImplementedError("TODO M4")

    def stats(self):
        """Cache hit rate and latency percentiles over the last 200 queries."""
        raise NotImplementedError("TODO M5")
