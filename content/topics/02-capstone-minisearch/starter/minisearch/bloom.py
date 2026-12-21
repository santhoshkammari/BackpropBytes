"""A Bloom filter: a bit array plus k hashes. M5."""


class Bloom:
    """Answers "is this word possibly in the set?" in O(k).

    No false negatives (a present word always says yes), a few false positives
    (an absent word may say yes), which is what makes it safe as a pre-check.
    """

    def __init__(self, n_items=1000, fp_rate=0.01):
        """Size the array: m = -n ln(p) / (ln 2)^2 bits, k = (m/n) ln 2 hashes."""
        raise NotImplementedError("TODO M5")

    def add(self, item):
        raise NotImplementedError("TODO M5")

    def __contains__(self, item):
        raise NotImplementedError("TODO M5")

    def fill(self):
        """Fraction of bits set."""
        raise NotImplementedError("TODO M5")
