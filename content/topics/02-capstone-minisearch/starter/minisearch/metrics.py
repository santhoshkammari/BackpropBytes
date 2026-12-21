"""Sliding-window maximum and reservoir sampling. M5."""
from collections import deque


class SlidingWindowMax:
    """Maximum of the last `window` values in amortized O(1), with a monotonic deque."""

    def __init__(self, window):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.q = deque()  # (seq, value), values decreasing
        self.n = 0

    def push(self, value):
        """Add a value, return the max of the current window."""
        raise NotImplementedError("TODO M5")

    @property
    def max(self):
        raise NotImplementedError("TODO M5")


class ReservoirSampler:
    """A uniform sample of k items from a stream of unknown length, in O(k) memory."""

    def __init__(self, k, rng=None):
        self.k = k
        self.rng = rng
        self.n = 0
        self.items = []

    def add(self, item):
        """Keep every item until the reservoir is full, then swap one slot with k/(n) probability."""
        raise NotImplementedError("TODO M5")

    def sample(self):
        raise NotImplementedError("TODO M5")
