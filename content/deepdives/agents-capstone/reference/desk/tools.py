"""Tools: the only way the agent touches the world.

Every tool has a schema, every argument is validated, every call spends budget,
and every result comes back as untrusted data. Tool output is never an instruction.
"""
import math
import re
import zlib
from collections import Counter

from .core import Observation, Note
from .text import terms, sentences, overlap

# name -> {"description": ..., "parameters": {arg: "type" or "type?"}}
SCHEMAS = {
    "search": {
        "description": "Keyword search over the corpus. Returns document ids, titles and snippets.",
        "parameters": {"query": "string", "k": "integer?"},
    },
    "open": {
        "description": "Read one document in full by id.",
        "parameters": {"doc_id": "string"},
    },
    "quote": {
        "description": "Return an exact sentence from a document. The text must already exist in it.",
        "parameters": {"doc_id": "string", "text": "string"},
    },
    "note": {
        "description": "Save a verified quote to long-term memory under a sub-question.",
        "parameters": {"doc_id": "string", "text": "string", "subq": "string?"},
    },
    "finish": {
        "description": "Stop working on this sub-question.",
        "parameters": {},
    },
}

TYPES = {"string": str, "integer": int}
K1, B = 1.4, 0.75


def content(text):
    """Quotable text: HTML comments are metadata, not content, so they are removed."""
    return re.sub(r"<!--.*?-->", "", text, flags=re.S)


def validate(tool, args):
    """Check a proposed call against its schema. Returns an error string or ''."""
    schema = SCHEMAS.get(tool)
    if schema is None:
        return f"unknown tool {tool!r}; available: {', '.join(SCHEMAS)}"
    params = schema["parameters"]
    for name in args:
        if name not in params:
            return f"{tool}: unexpected argument {name!r}"
    for name, kind in params.items():
        base, optional = kind.rstrip("?"), kind.endswith("?")
        if name not in args:
            if optional:
                continue
            return f"{tool}: missing argument {name!r}"
        ok = isinstance(args[name], TYPES[base]) and not (base == "integer" and isinstance(args[name], bool))
        if not ok:
            return f"{tool}: {name} must be {base}"
    return ""


class Corpus:
    """A read-only set of documents with BM25 search. No network, no writes."""

    def __init__(self, docs):
        self.docs = {d["id"]: d for d in docs}
        self.tokens = {i: terms(d["title"]) * 2 + terms(d["text"]) for i, d in self.docs.items()}
        self.df = Counter(t for ts in self.tokens.values() for t in set(ts))
        self.avg = sum(len(ts) for ts in self.tokens.values()) / max(len(self.tokens), 1)

    def search(self, query, k=6, seed=0):
        q = terms(query)
        hits = []
        for i, ts in self.tokens.items():
            score = self._score(q, Counter(ts), len(ts))
            if score > 0:
                hits.append((score, i))
        # Ties are broken by a seed-dependent hash, so repeated runs differ.
        hits.sort(key=lambda h: (-h[0], zlib.crc32(f"{seed}:{h[1]}".encode())))
        return [dict(id=i, title=self.docs[i]["title"], score=round(s, 3), snippet=self._snippet(i, q))
                for s, i in hits[:k]]

    def _score(self, q, tf, dl):
        n = len(self.tokens)
        out = 0.0
        for t in q:
            f = tf[t]
            if not f:
                continue
            idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
            out += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / self.avg))
        return out

    def _snippet(self, doc_id, q):
        text = self.docs[doc_id]["text"]
        best = max(sentences(text) or [text], key=lambda s: overlap(s, q))
        return best if len(best) <= 160 else best[:157] + "..."


class Tools:
    """Dispatches actions to the corpus, enforces budget, and records notes."""

    def __init__(self, corpus, memory=None, budget=None, seed=0):
        self.corpus = corpus
        self.memory = memory
        self.budget = budget
        self.seed = seed

    def call(self, action):
        err = validate(action.tool, action.args)
        if err:
            return Observation(action.tool, action.args, ok=False, error=err)
        if self.budget and not self.budget.can_act():
            return Observation(action.tool, action.args, ok=False, error="budget exhausted")
        handler = getattr(self, "_" + action.tool)
        obs = handler(action.args)
        if self.budget:
            self.budget.spend_call(len(str(obs.data)))
        return obs

    def _search(self, args):
        hits = self.corpus.search(args["query"], args.get("k", 6), self.seed)
        return Observation("search", args, ok=True, data=hits)

    def _open(self, args):
        doc = self.corpus.docs.get(args["doc_id"])
        if doc is None:
            return Observation("open", args, ok=False, error=f"unknown doc_id {args['doc_id']!r}; ids look like D01")
        return Observation("open", args, ok=True, data=doc)

    def _quote(self, args):
        doc = self.corpus.docs.get(args["doc_id"])
        if doc is None:
            return Observation("quote", args, ok=False, error=f"unknown doc_id {args['doc_id']!r}")
        text = args["text"].strip()
        if text not in content(doc["text"]):
            return Observation("quote", args, ok=False,
                               error="rejected: that text is not in the document's content. Quote it exactly.")
        return Observation("quote", args, ok=True, data={"doc_id": doc["id"], "text": text})

    def _note(self, args):
        doc = self.corpus.docs.get(args["doc_id"])
        if doc is None:
            return Observation("note", args, ok=False, error=f"unknown doc_id {args['doc_id']!r}")
        text = args["text"].strip()
        if text not in content(doc["text"]):
            return Observation("note", args, ok=False,
                               error="rejected: notes must be quotes from a document's content")
        saved = self.memory.remember(Note(doc["id"], text, args.get("subq", ""))) if self.memory else False
        return Observation("note", args, ok=True, data={"saved": saved})

    def _finish(self, args):
        return Observation("finish", args, ok=True, data={})
