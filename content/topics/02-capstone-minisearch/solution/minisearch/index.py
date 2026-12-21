"""Inverted index: postings, positions, lengths, dates, tags and a Bloom filter."""
import bisect
import json
from collections import defaultdict
from dataclasses import dataclass

from .bloom import Bloom
from .ops import intersect
from .tokenize import tokenize


@dataclass
class Document:
    id: int
    title: str
    body: str = ""
    date: str = ""          # ISO date, "YYYY-MM-DD", so plain string order is date order
    tags: tuple = ()


def read_docs(path):
    """One JSON object per line -> Document. Blank lines are skipped."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Document(**json.loads(line))


class Index:
    """One pass over the documents builds everything the query engine needs.

    postings[term] -> sorted doc ids          the inverted index
    positions[term][doc] -> token positions   phrase queries
    lengths[doc] -> token count              BM25 length normalization
    by_date -> sorted (date, doc)            date-range filters, binary search
    by_tag -> tag -> sorted doc ids          tag filters
    bloom -> set of terms                   O(1) reject of terms that cannot exist
    """

    def __init__(self):
        self.docs = []
        self.postings = defaultdict(list)
        self.positions = defaultdict(lambda: defaultdict(list))
        self.lengths = []
        self.by_date = []
        self.by_tag = defaultdict(list)
        self.vocab = []
        self.bloom = None
        self.avgdl = 0.0  # computed once in finish(): a property here would make BM25 O(n^2)

    def add(self, doc):
        doc_id = len(self.docs)
        self.docs.append(doc)
        tokens = tokenize(doc.title + " " + doc.body)
        self.lengths.append(len(tokens))
        for pos, term in enumerate(tokens):
            postings = self.postings[term]
            if not postings or postings[-1] != doc_id:  # one entry per doc, sorted
                postings.append(doc_id)
            self.positions[term][doc_id].append(pos)
        if doc.date:
            self.by_date.append((doc.date, doc_id))
        for tag in doc.tags:
            self.by_tag[tag].append(doc_id)

    def finish(self):
        """Sort the derived structures and build the vocabulary + Bloom filter."""
        self.by_date.sort()
        self.vocab = sorted(self.postings)
        self.avgdl = sum(self.lengths) / self.n if self.n else 0.0
        self.bloom = Bloom(n_items=max(1, len(self.vocab)))
        for term in self.vocab:
            self.bloom.add(term)

    @classmethod
    def from_jsonl(cls, path):
        idx = cls()
        for doc in read_docs(path):
            idx.add(doc)
        idx.finish()
        return idx

    @property
    def n(self):
        return len(self.docs)

    def postings_of(self, term):
        """Sorted doc ids for a term. The Bloom filter answers most misses in O(k)."""
        if self.bloom is not None and term not in self.bloom:
            return []
        return self.postings.get(term, [])

    def tf(self, term, doc):
        return len(self.positions.get(term, {}).get(doc, ()))

    def df(self, term):
        return len(self.postings.get(term, ()))

    def phrase(self, words):
        """Docs where `words` appear consecutively and in order.

        For each doc we keep the set of start positions of word 0 and intersect it
        with the positions of word i shifted by i: a set intersection, not a scan
        of every window.
        """
        if not words:
            return []
        docs = self.postings_of(words[0])
        if len(words) == 1:
            return docs
        out = []
        for doc in docs:
            starts = set(self.positions[words[0]].get(doc, ()))
            for offset, word in enumerate(words[1:], 1):
                starts &= {p - offset for p in self.positions.get(word, {}).get(doc, ())}
                if not starts:
                    break
            if starts:
                out.append(doc)
        return out

    def docs_between(self, start=None, end=None):
        """Doc ids whose date is in [start, end]. ISO strings compare like dates."""
        lo = bisect.bisect_left(self.by_date, (start, -1)) if start else 0
        hi = bisect.bisect_right(self.by_date, (end, 10 ** 9)) if end else len(self.by_date)
        return sorted(doc for _, doc in self.by_date[lo:hi])

    def docs_with_tags(self, tags):
        """Doc ids carrying every tag (AND), or [] when a tag is unknown."""
        out = None
        for tag in tags:
            ids = self.by_tag.get(tag, [])
            out = ids if out is None else intersect(out, ids)
            if not out:
                return []
        return out or []
