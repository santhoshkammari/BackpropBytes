"""Inverted index: postings, positions, lengths, dates, tags and a Bloom filter. M1."""
import json
from dataclasses import dataclass


@dataclass
class Document:
    id: int
    title: str
    body: str = ""
    date: str = ""          # ISO date, "YYYY-MM-DD", so plain string order is date order
    tags: tuple = ()


def read_docs(path):
    """One JSON object per line -> Document. Blank lines are skipped. (Given.)"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Document(**json.loads(line))


class Index:
    """See the reference docstring: postings, positions, lengths, by_date, by_tag, bloom, avgdl."""

    def __init__(self):
        # TODO M1: the fields. Hint: defaultdict(list) and defaultdict(lambda: defaultdict(list)).
        raise NotImplementedError("TODO M1")

    def add(self, doc):
        """Index one document: postings, positions, lengths, by_date, by_tag. O(tokens)."""
        raise NotImplementedError("TODO M1")

    def finish(self):
        """Sort by_date, build vocab, avgdl and the Bloom filter. Call once after add()."""
        raise NotImplementedError("TODO M1")

    @classmethod
    def from_jsonl(cls, path):
        raise NotImplementedError("TODO M1")

    @property
    def n(self):
        """Number of documents."""
        raise NotImplementedError("TODO M1")

    def postings_of(self, term):
        """Sorted doc ids for a term; [] if absent. Bloom check first, then the hash map."""
        raise NotImplementedError("TODO M1/M5")

    def tf(self, term, doc):
        raise NotImplementedError("TODO M1")

    def df(self, term):
        raise NotImplementedError("TODO M1")

    def phrase(self, words):
        """Docs where the words appear consecutively, in order. Intersect shifted position sets."""
        raise NotImplementedError("TODO M1")

    def docs_between(self, start=None, end=None):
        """Doc ids with start <= date <= end, by binary search over the sorted by_date."""
        raise NotImplementedError("TODO M1")

    def docs_with_tags(self, tags):
        """Doc ids carrying every tag (AND), or [] when a tag is unknown."""
        raise NotImplementedError("TODO M1")
