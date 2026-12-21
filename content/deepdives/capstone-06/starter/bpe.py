"""Starter BPE. Implement `merge`, `train` and `encode`, then check the round trip."""
from collections import Counter


def merge(ids, pair, new_id):
    """Replace every adjacent occurrence of `pair` in `ids` with `new_id`."""
    # TODO
    raise NotImplementedError


def train(text, vocab_size):
    """Learn {pair: new_id} merges from the bytes of `text`, most frequent pair first."""
    ids = list(text.encode("utf-8"))
    merges = {}
    for new_id in range(256, vocab_size):
        # TODO: count adjacent pairs, take the most common, stop if it occurs < 2 times,
        #       record it and rewrite ids with the new token
        raise NotImplementedError
    return merges


def encode(text, merges):
    """Apply the learned merges to new text, always merging the pair with the lowest rank."""
    ids = list(text.encode("utf-8"))
    # TODO
    raise NotImplementedError


if __name__ == "__main__":
    text = open("data/tinyshakespeare.txt", encoding="utf-8").read()[:20000]
    merges = train(text, 512)
    ids = encode(text, merges)
    print(len(text), "chars ->", len(ids), "tokens,", len(merges), "merges")
