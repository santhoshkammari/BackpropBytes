"""LRU cache: a hash map for O(1) lookup plus a doubly linked list for O(1) recency. M4."""


class Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key, self.value = key, value
        self.prev = self.next = None


class LRU:
    """get and put in O(1). The two sentinels remove every head/tail special case."""

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.map = {}
        self.head, self.tail = Node(), Node()
        self.head.next, self.tail.prev = self.tail, self.head

    def __len__(self):
        return len(self.map)

    def get(self, key):
        """Value and mark as most recent, or None."""
        raise NotImplementedError("TODO M4")

    def put(self, key, value):
        """Insert or update, move to the front, evict the least recent when full."""
        raise NotImplementedError("TODO M4")

    def keys(self):
        """Keys from most to least recently used (tests and debugging)."""
        raise NotImplementedError("TODO M4")
