"""A Bloom filter: a bit array plus k hashes.

It answers "is this word possibly in the set?" in O(k) with a few bytes per
word. It can say yes for a word that is absent (a false positive) but never
says no for a word that is present (no false negatives) - which is what makes
it safe as a pre-check in front of a hash map or a disk index.
"""
import math


class Bloom:
    def __init__(self, n_items=1000, fp_rate=0.01):
        # m = -n ln p / (ln 2)^2 bits, k = (m/n) ln 2 hashes: the standard sizing.
        ln2 = 0.6931471805599453
        self.m = max(8, int(-n_items * math.log(fp_rate) / (ln2 * ln2)))
        self.k = max(1, round(self.m / n_items * ln2))
        self.bits = bytearray((self.m + 7) // 8)
        self.items = 0

    @staticmethod
    def _h(text):
        """Two independent-ish hashes: FNV-1a, and a second seeded variant."""
        h1 = 2166136261
        h2 = 0x9E3779B9
        for ch in text.encode("utf-8"):
            h1 = ((h1 ^ ch) * 16777619) & 0xFFFFFFFF
            h2 = ((h2 ^ ch) * 2246822519) & 0xFFFFFFFF
        return h1, h2 | 1  # odd step, so the k probes spread over the array

    def _probes(self, item):
        h1, h2 = self._h(item)
        for i in range(self.k):
            yield (h1 + i * h2) % self.m

    def add(self, item):
        for pos in self._probes(item):
            self.bits[pos >> 3] |= 1 << (pos & 7)
        self.items += 1

    def __contains__(self, item):
        return all(self.bits[pos >> 3] & (1 << (pos & 7)) for pos in self._probes(item))

    def fill(self):
        """Fraction of bits set; useful to see when a filter is too full to help."""
        return sum(bin(b).count("1") for b in self.bits) / self.m
