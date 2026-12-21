"""Two one-pass tricks for search telemetry: a sliding-window maximum and reservoir sampling."""
import random
from collections import deque


class SlidingWindowMax:
    """Maximum of the last `window` pushed values in amortized O(1).

    A monotonic deque keeps candidates in decreasing order: a new value pops
    everything smaller (they can never be the max again), and the front is
    dropped once it slides out of the window.
    """

    def __init__(self, window):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.q = deque()  # (seq, value), values decreasing
        self.n = 0

    def push(self, value):
        while self.q and self.q[-1][1] <= value:
            self.q.pop()
        self.q.append((self.n, value))
        while self.q[0][0] <= self.n - self.window:
            self.q.popleft()
        self.n += 1
        return self.q[0][1]

    @property
    def max(self):
        return self.q[0][1] if self.q else None


class ReservoirSampler:
    """A uniform sample of k items from a stream of unknown length, in O(k) memory.

    Item i (0-based) replaces a random reservoir slot with probability k/(i+1);
    every item ends up in the sample with probability k/n.
    """

    def __init__(self, k, rng=None):
        self.k = k
        self.rng = rng or random.Random()
        self.n = 0
        self.items = []

    def add(self, item):
        self.n += 1
        if len(self.items) < self.k:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.n)  # 0..n-1, so exactly k of n slots are kept
            if j < self.k:
                self.items[j] = item

    def sample(self):
        return list(self.items)
