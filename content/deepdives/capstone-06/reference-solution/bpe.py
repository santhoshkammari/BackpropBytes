"""Byte-level BPE, two ways.

`train`/`encode` are a pure-Python toy so every step is visible (slow: encode is
O(n * merges)). `FastBPE` wraps the Rust `tokenizers` library for the real run.

    python bpe.py /tmp/tinyshakespeare.txt --vocab 1024
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(text, vocab_size):
    """Learn merges from bytes: repeatedly fuse the most frequent pair."""
    ids = list(text.encode("utf-8"))
    merges = {}
    for new_id in range(256, vocab_size):
        counts = Counter(zip(ids, ids[1:]))
        if not counts:
            break
        pair, n = counts.most_common(1)[0]
        if n < 2:
            break
        merges[pair] = new_id
        ids = merge(ids, pair, new_id)
    return merges


def encode(text, merges):
    """Apply learned merges to new text, lowest merge rank first."""
    ids = list(text.encode("utf-8"))
    while len(ids) > 1:
        counts = Counter(zip(ids, ids[1:]))
        pair = min(counts, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return ids


class FastBPE:
    """Byte-level BPE through HuggingFace `tokenizers` (fast enough for 1 MB)."""

    def __init__(self, vocab_size=1024):
        from tokenizers import Tokenizer, decoders, models, trainers

        self.tok = Tokenizer(models.BPE())
        self.tok.decoder = decoders.ByteLevel()
        self.vocab_size = vocab_size
        self._trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            initial_alphabet=[bytes([b]).decode("latin-1") for b in range(256)],
            special_tokens=[],
            show_progress=False,
        )

    def train(self, text):
        from tokenizers import pre_tokenizers

        self.tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.tok.train_from_iterator([text], trainer=self._trainer)
        return self

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids)

    def save(self, path):
        self.tok.save(path)

    @classmethod
    def load(cls, path):
        from tokenizers import Tokenizer

        self = cls.__new__(cls)
        self.tok = Tokenizer.from_file(path)
        self.vocab_size = self.tok.get_vocab_size()
        return self


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text_file")
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--toy-chars", type=int, default=20000, help="pure-Python BPE is slow; train it on a slice")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    text = Path(args.text_file).read_text(encoding="utf-8")
    sample = text[: args.toy_chars]

    merges = train(sample, args.vocab)
    toy_ids = encode(sample, merges)

    fast = FastBPE(args.vocab).train(text)
    ids = fast.encode(text)
    Path(args.out).mkdir(exist_ok=True)
    fast.save(str(Path(args.out) / "bpe.json"))

    result = {
        "text_chars": len(text),
        "toy_chars": len(sample),
        "vocab_size": len(fast.tok.get_vocab()),
        "toy_merges": len(merges),
        "toy_tokens": len(toy_ids),
        "toy_chars_per_token": round(len(sample) / len(toy_ids), 3),
        "fast_tokens": len(ids),
        "fast_chars_per_token": round(len(text) / len(ids), 3),
        "roundtrip_ok": fast.decode(ids) == text,
    }
    print(json.dumps(result, indent=1))
    Path(args.out, "bpe_metrics.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
