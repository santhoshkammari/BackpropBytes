"""BM25 scoring, top-k with a heap, and snippets with a sliding window."""
import heapq
import math

K1, B = 1.2, 0.75  # Lucene's defaults: tf saturation and length normalization


def idf(n, df):
    """ln(1 + (N - df + 0.5) / (df + 0.5)) - always positive, even for a term in every doc."""
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def bm25(index, terms, doc):
    """Sum one term's contribution per query word: rare words and repeated hits score more, long docs less."""
    dl = index.lengths[doc]
    avg = index.avgdl or 1.0
    score = 0.0
    for term in terms:
        tf = index.tf(term, doc)
        if tf:
            score += idf(index.n, index.df(term)) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / avg))
    return score


def top_k(candidates, score, k):
    """The k best (doc, score) pairs, best first, with a min-heap of size k: O(n log k), O(k) memory."""
    heap = []
    for doc in candidates:
        item = (score(doc), -doc)  # ties: smaller doc id wins
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return [(-neg, s) for s, neg in sorted(heap, reverse=True)]


def best_window(tokens, terms, width=12):
    """(start, end) of the width-token window with the most query-term hits: sliding window, O(n)."""
    if not tokens:
        return 0, 0
    wanted = set(terms)
    hits, best_hits, best = 0, -1, (0, min(width, len(tokens)))
    for i, tok in enumerate(tokens):
        hits += tok in wanted
        if i >= width:
            hits -= tokens[i - width] in wanted
        if i >= width - 1 or i == len(tokens) - 1:
            if hits > best_hits:
                best_hits, best = hits, (max(0, i - width + 1), i + 1)
    return best


def snippet(text, terms, width=12):
    """A short slice of the body around the densest cluster of query words."""
    tokens = text.split()
    start, end = best_window([t.lower().strip(".,;:!?()[]\"'") for t in tokens], terms, width)
    return ("… " if start else "") + " ".join(tokens[start:end]) + (" …" if end < len(tokens) else "")
