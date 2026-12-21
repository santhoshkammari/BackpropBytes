"""Corpus loading, splits, token windows, and the small instruction / preference sets."""
import pathlib
import random
import re

import torch

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


def load_stories(path=None):
    text = (pathlib.Path(path) if path else DATA / "stories.txt").read_text(encoding="utf-8")
    return [s.strip() for s in text.split("\n\n") if s.strip()]


def split_stories(stories, val_frac=0.1, seed=0):
    shuffled = list(stories)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_frac))
    return shuffled[n_val:], shuffled[:n_val]


def encode_corpus(tok, stories):
    ids = []
    for s in stories:
        ids += tok.encode(s) + tok.encode("\n\n")
    return torch.tensor(ids, dtype=torch.long)


def get_batch(tokens, block, batch, generator=None):
    ix = torch.randint(len(tokens) - block - 1, (batch,), generator=generator)
    x = torch.stack([tokens[i:i + block] for i in ix])
    y = torch.stack([tokens[i + 1:i + block + 1] for i in ix])
    return x, y


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def make_sft_pairs(stories, n=96, seed=0):
    """Three programmatically checkable instruction types, so every target is exact."""
    rng = random.Random(seed)
    pairs = []
    for story in stories[:n]:
        sents = sentences(story)
        if len(sents) < 2:
            continue
        first, rest = sents[0], " ".join(sents[1:])
        pairs.append({"instruction": "Copy the first sentence of this story:\n" + story,
                      "response": first})
        pairs.append({"instruction": "Complete the story:\n" + first + " " + rest[:len(rest) // 2],
                      "response": rest[len(rest) // 2:]})
        words = first.split()
        pairs.append({"instruction": "Reverse the words in this sentence:\n" + first,
                      "response": " ".join(reversed(words))})
        pairs.append({"instruction": "How many words are in this sentence?\n" + first,
                      "response": str(len(words))})
    rng.shuffle(pairs)
    return pairs


def make_pref_pairs(stories, n=64, seed=0):
    """chosen = the real continuation; rejected = a continuation from another story."""
    rng = random.Random(seed)
    pairs = []
    usable = [sentences(s) for s in stories if len(sentences(s)) >= 3]
    for i, sents in enumerate(usable[:n]):
        other = usable[(i + 1) % len(usable)]
        cut = max(1, len(sents) // 2)
        pairs.append({"prompt": "Continue the story:\n" + " ".join(sents[:cut]),
                      "chosen": " ".join(sents[cut:cut + 2]),
                      "rejected": " ".join(other[cut:cut + 2])})
    rng.shuffle(pairs)
    return pairs


def sft_example(tok, pair, block=128):
    """Token ids, next-token targets, and a loss mask that is 1 only on the response.

    Long prompts are cut from the left so the response always survives truncation.
    """
    prompt = "### Instruction:\n%s\n### Response:\n" % pair["instruction"]
    p = tok.encode(prompt)
    r = tok.encode(pair["response"] + "\n")
    keep = max(0, block + 1 - len(r))
    p = p[-keep:] if keep else []
    ids = (p + r)[:block + 1]
    x = torch.tensor(ids[:-1])
    y = torch.tensor(ids[1:])
    mask = torch.tensor([int(i >= len(p) - 1) for i in range(len(ids) - 1)])
    return x, y, mask


def pref_example(tok, pair, block=128):
    """Prompt ids and the two response ids, for DPO."""
    p = tok.encode("### Instruction:\n%s\n### Response:\n" % pair["prompt"])
    return (torch.tensor(p[:block]),
            torch.tensor(tok.encode(pair["chosen"] + "\n")[:block]),
            torch.tensor(tok.encode(pair["rejected"] + "\n")[:block]))
