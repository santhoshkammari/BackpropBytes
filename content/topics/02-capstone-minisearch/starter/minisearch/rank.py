"""BM25 scoring, top-k with a heap, snippets with a sliding window. M3."""
K1, B = 1.2, 0.75  # Lucene's defaults


def idf(n, df):
    """ln(1 + (N - df + 0.5) / (df + 0.5)): positive even for a term in every doc."""
    raise NotImplementedError("TODO M3")


def bm25(index, terms, doc):
    """Sum one term's contribution per query word. O(len(terms)) per doc."""
    raise NotImplementedError("TODO M3")


def top_k(candidates, score, k):
    """The k best (doc, score) pairs, best first, with a min-heap of size k: O(n log k)."""
    raise NotImplementedError("TODO M3")


def best_window(tokens, terms, width=12):
    """(start, end) of the width-token window with the most query-term hits. Sliding window, O(n)."""
    raise NotImplementedError("TODO M3")


def snippet(text, terms, width=12):
    """A short slice of the body around the densest cluster of query words."""
    raise NotImplementedError("TODO M3")
