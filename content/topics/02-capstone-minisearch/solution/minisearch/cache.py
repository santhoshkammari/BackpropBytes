"""LRU cache: a hash map for O(1) lookup plus a doubly linked list for O(1) recency."""


class Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key, self.value = key, value
        self.prev = self.next = None


class LRU:
    """get and put are O(1): the map finds the node, the list moves it to the front.

    The two sentinels remove every "is it the head/tail?" special case.
    """

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.map = {}
        self.head, self.tail = Node(), Node()
        self.head.next, self.tail.prev = self.tail, self.head

    def __len__(self):
        return len(self.map)

    def _unlink(self, node):
        node.prev.next, node.next.prev = node.next, node.prev

    def _front(self, node):
        node.prev, node.next = self.head, self.head.next
        self.head.next.prev = node
        self.head.next = node

    def get(self, key):
        node = self.map.get(key)
        if node is None:
            return None
        self._unlink(node)
        self._front(node)
        return node.value

    def put(self, key, value):
        node = self.map.get(key)
        if node is not None:
            node.value = value
            self._unlink(node)
            self._front(node)
            return
        if len(self.map) == self.capacity:  # evict the least recently used: just before the tail
            old = self.tail.prev
            self._unlink(old)
            del self.map[old.key]
        node = Node(key, value)
        self.map[key] = node
        self._front(node)

    def keys(self):
        """Keys from most to least recently used (for tests and debugging)."""
        out, node = [], self.head.next
        while node is not self.tail:
            out.append(node.key)
            node = node.next
        return out
