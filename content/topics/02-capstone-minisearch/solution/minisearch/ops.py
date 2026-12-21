"""Set operations on sorted doc-id lists (posting lists).

Every function takes sorted lists without duplicates and returns one.
Two pointers, so each is O(len(a) + len(b)) - never a `set` copy per term.
"""


def intersect(a, b):
    """Docs in both lists."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def union(a, b):
    """Docs in either list."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    return out + a[i:] + b[j:]


def difference(a, b):
    """Docs in a but not in b (= a AND NOT b)."""
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            j += 1
    return out + a[i:]


def complement(a, n):
    """All doc ids 0..n-1 that are not in a. O(n), so NOT is the expensive operator."""
    out, i = [], 0
    for doc in range(n):
        if i < len(a) and a[i] == doc:
            i += 1
        else:
            out.append(doc)
    return out
