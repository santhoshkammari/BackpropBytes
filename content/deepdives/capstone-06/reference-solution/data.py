"""Text -> token ids -> batches. Character-level by default, BPE optional."""
from pathlib import Path

import torch

TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text(path="data/tinyshakespeare.txt"):
    path = Path(path)
    if not path.exists():
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)
    return path.read_text(encoding="utf-8")


class CharTokenizer:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(self.chars)

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def save(self, path):
        Path(path).write_text("".join(self.chars), encoding="utf-8")

    @classmethod
    def load(cls, path):
        self = cls.__new__(cls)
        self.chars = Path(path).read_text(encoding="utf-8")
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(self.chars)
        return self


def split(ids, val_frac=0.1):
    n = int(len(ids) * (1 - val_frac))
    return ids[:n], ids[n:]


def get_batch(ids, block_size, batch_size, generator=None):
    data = torch.tensor(ids, dtype=torch.long)
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x, y


def bits_per_char(loss, tokens_per_char):
    """Cross-entropy (nats/token) -> bits per character, so tokenizers compare."""
    return loss / torch.log(torch.tensor(2.0)) * tokens_per_char
