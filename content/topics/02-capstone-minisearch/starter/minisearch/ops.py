"""Set operations on sorted doc-id lists (posting lists). M2."""


def intersect(a, b):
    """Docs in both sorted lists. O(len(a) + len(b)), two pointers, no sets."""
    raise NotImplementedError("TODO M2")


def union(a, b):
    """Docs in either sorted list. O(len(a) + len(b))."""
    raise NotImplementedError("TODO M2")


def difference(a, b):
    """Docs in a but not in b (= a AND NOT b). O(len(a) + len(b))."""
    raise NotImplementedError("TODO M2")


def complement(a, n):
    """Every doc id 0..n-1 that is not in a. O(n), so NOT is the expensive operator."""
    raise NotImplementedError("TODO M2")
