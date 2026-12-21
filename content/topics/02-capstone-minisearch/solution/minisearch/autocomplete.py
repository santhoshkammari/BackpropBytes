"""Prefix autocomplete (trie) and typo correction (banded edit distance)."""
import heapq
from collections import defaultdict


class TrieNode:
    __slots__ = ("children", "count")

    def __init__(self):
        self.children = {}
        self.count = 0  # how many documents used this word


class Trie:
    """A prefix tree: shared prefixes are stored once, so a lookup costs O(len(prefix))."""

    def __init__(self, words=()):
        self.root = TrieNode()
        for word in words:
            self.insert(word)

    def insert(self, word, count=1):
        node = self.root
        for ch in word:
            node = node.children.setdefault(ch, TrieNode())
        node.count += count

    def suggest(self, prefix, k=5):
        """Up to k completions of prefix, most frequent first.

        Walk to the prefix node, then DFS the subtree while a min-heap of size k
        keeps the k largest counts: O(len(prefix) + subtree) time, O(k) extra memory.
        Storing the top-k at every node would make queries O(len(prefix)) but cost
        O(nodes * k) memory and a rebuild on every insert.
        """
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return []
        heap, stack = [], [(node, prefix)]
        while stack:
            node, word = stack.pop()
            if node.count:
                item = (node.count, word)
                if len(heap) < k:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
            for ch, child in node.children.items():
                stack.append((child, word + ch))
        return [word for _, word in sorted(heap, key=lambda x: (-x[0], x[1]))]


def edit_distance(a, b, maxd=2):
    """Levenshtein distance (insert, delete, substitute), computed only in a band of width 2*maxd.

    Returns maxd + 1 as soon as the true distance must exceed maxd: a full
    O(len(a) * len(b)) table is never built for hopeless candidates.
    """
    la, lb = len(a), len(b)
    if abs(la - lb) > maxd:
        return maxd + 1
    inf = maxd + 1
    prev = [inf] * (lb + 1)
    for j in range(min(lb, maxd) + 1):
        prev[j] = j
    for i in range(1, la + 1):
        cur = [inf] * (lb + 1)
        if i <= maxd:
            cur[0] = i
        lo, hi = max(1, i - maxd), min(lb, i + maxd)
        row_best = cur[0]
        for j in range(lo, hi + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            row_best = min(row_best, cur[j])
        if row_best > maxd:
            return maxd + 1
        prev = cur
    return prev[lb]


def by_length(vocab):
    """length -> sorted words: the hash-map bucket that keeps typo search off the whole vocabulary."""
    out = defaultdict(list)
    for word in vocab:
        out[len(word)].append(word)
    return out


def did_you_mean(word, buckets, freq, k=3, maxd=2):
    """Vocabulary words within maxd edits of `word`, closest then most frequent first.

    Only words whose length is within maxd are tried (a length-difference is at
    least that many inserts/deletes), then the banded DP rejects the rest.
    """
    hits = []
    for length in range(max(1, len(word) - maxd), len(word) + maxd + 1):
        for cand in buckets.get(length, ()):
            if cand == word:
                continue  # the user typed it; matching it again teaches nothing
            d = edit_distance(word, cand, maxd)
            if d <= maxd:
                hits.append((d, -freq(cand), cand))
    hits.sort()
    return [cand for _, _, cand in hits[:k]]
