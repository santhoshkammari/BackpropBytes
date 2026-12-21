"""Byte-level BPE tokenizer: train, encode, decode, save, load.

Byte level means every input can be encoded (no unknown tokens): the base
vocabulary is the 256 byte values and merges only ever join existing tokens.
Training is the simple O(corpus x merges) version: count adjacent pairs, merge
the most frequent one, repeat. It is slow on gigabytes and fine on this sample.
"""
import json
from collections import Counter


class BPETokenizer:
    def __init__(self, merges=()):
        self.merges = [tuple(m) for m in merges]      # [(left_id, right_id), ...] in learned order
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}

    @classmethod
    def train(cls, text, vocab_size):
        """Learn vocab_size - 256 merges from text. Deterministic: ties go to the smaller pair."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        ids = list(text.encode("utf-8"))
        merges = []
        for _ in range(vocab_size - 256):
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            pair = min(counts, key=lambda p: (-counts[p], p))
            a, b = pair
            merges.append(pair)
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    out.append(256 + len(merges) - 1)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return cls(merges)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) > 1:
            pairs = set(zip(ids, ids[1:]))
            pair = min(pairs, key=lambda p: self.ranks.get(p, len(self.merges)))
            if pair not in self.ranks:
                break
            a, b = pair
            new_id, out, i = 256 + self.ranks[pair], [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def token_bytes(self, i):
        """The raw bytes behind one token id."""
        if i < 256:
            return bytes([i])
        a, b = self.merges[i - 256]
        return self.token_bytes(a) + self.token_bytes(b)

    def decode(self, ids):
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors="replace")

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["merges"])
