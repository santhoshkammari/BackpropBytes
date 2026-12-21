"""The model-shaped part of the agent, behind one interface.

Every agent asks its policy four things:
    plan(question)                 -> which sub-questions does this need?
    act(question, subq, history)    -> what is the next tool call?
    verify(draft, notes)           -> is the draft supported by the notes?
    write(question, notes)         -> what is the final answer?

RulePolicy is a deterministic stand-in so the whole system runs offline.
A real deployment implements the same four methods over an LLM; the rest of
the system (tools, memory, loop, evaluation) does not change.
"""
import re

from .core import Action
from .text import terms, sentences, overlap


class Policy:
    """The interface. Subclass it, or duck-type it with an LLM-backed class."""

    def plan(self, question, memory=()):
        raise NotImplementedError

    def act(self, question, subq, history):
        raise NotImplementedError

    def verify(self, question, notes):
        return True, []

    def write(self, question, notes):
        raise NotImplementedError


class RulePolicy(Policy):
    """A transparent, greedy policy: search, open, quote, stop.

    It is not smart. It is predictable, which is what a reference solution needs:
    every number in the evaluation comes from these rules plus the corpus.
    """

    def __init__(self, max_opens=2, max_quotes=4):
        self.max_opens = max_opens
        self.max_quotes = max_quotes

    def plan(self, question, memory=()):
        # Split a two-part question on "and" / ";" and keep the parts self-contained
        # by searching with the whole question as well (see act()).
        body = question.strip().rstrip("?")
        parts = [p.strip() for p in re.split(r",?\s+and\s+|;\s*", body) if len(p.strip()) > 8]
        return (parts or [body])[:3]

    def act(self, question, subq, history):
        words = terms(question) + terms(subq)
        searches = [h for h in history if h.tool == "search" and h.ok]
        opened = [h for h in history if h.tool == "open" and h.ok]
        quotes = [h for h in history if h.tool == "quote" and h.ok]
        noted = [h for h in history if h.tool == "note" and h.ok]

        if not searches:
            return Action("search", {"query": subq, "k": 6})
        if not searches[-1].data:
            return Action("finish", {})

        seen = {h.args.get("doc_id") for h in history if h.tool == "open"}
        if len(opened) < self.max_opens:
            nxt = next((r["id"] for r in searches[-1].data if r["id"] not in seen), None)
            if nxt:
                return Action("open", {"doc_id": nxt})

        # Quote the best sentence not quoted yet. A weak match is only trusted
        # from the top search hit; for the rest we need two shared words.
        done = {h.args.get("text") for h in history if h.tool == "quote"}  # failures count too
        top = {r["id"] for r in searches[-1].data[:2]}
        best = None
        for h in opened:
            need = 1 if h.args["doc_id"] in top else 2
            for s in sentences(h.data["text"]):
                if s in done or len(s) < 20:
                    continue
                k = overlap(s, words)
                if k >= need and (best is None or k > best[0]):
                    best = (k, h.args["doc_id"], s)
        if best and len(quotes) < self.max_quotes:
            return Action("quote", {"doc_id": best[1], "text": best[2]})

        # Keep the last quote in long-term memory, tagged with its sub-question.
        if quotes and not noted:
            q = quotes[0]
            return Action("note", {"doc_id": q.args["doc_id"], "text": q.args["text"], "subq": subq})
        return Action("finish", {})

    def verify(self, question, notes):
        docs = {n.doc for n in notes}
        return len(docs) >= 1, sorted(docs)

    def write(self, question, notes):
        seen, out = set(), []
        for n in notes:
            if n.quote not in seen:
                seen.add(n.quote)
                out.append(n.quote)
        return " ".join(out)
