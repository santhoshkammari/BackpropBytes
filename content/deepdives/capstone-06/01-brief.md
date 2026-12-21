# Capstone: Build and Serve a Tiny GPT

> Part 06 ends here. This is one project that uses most of the part: recurrence, attention,
> tokenization, the transformer block, positional encodings, efficient attention, KV caching,
> decoding and serving. You build a small language model from scratch, train it, and serve it
> over HTTP. Everything runs on a CPU in minutes.

## The brief

Train a character-level (then optionally BPE) language model on Tiny Shakespeare and serve it.
The model is small on purpose: the point is that every tensor, every loss value and every
millisecond of the server is something you can explain.

```mermaid
flowchart LR
    T["Tiny Shakespeare<br/>1.1 MB text"] --> TOK["Tokenizer<br/>char, then BPE"]
    TOK --> D["Train / val split<br/>90 / 10"]
    D --> RNN["Baseline<br/>LSTM language model"]
    D --> GPT["Your GPT<br/>attention + blocks"]
    RNN --> L["Validation loss<br/>and perplexity"]
    GPT --> L
    GPT --> S["Sampling<br/>temperature, top-k, top-p"]
    GPT --> KV["KV cache<br/>prefill then decode"]
    KV --> API["FastAPI server<br/>SSE token stream"]
    S --> API
```

## Dataset

[Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt),
the file Andrej Karpathy used in *The Unreasonable Effectiveness of Recurrent Neural Networks*:

| Property | Value |
|---|---|
| Size | 1,115,394 characters (about 1.1 MB) |
| Lines | 40,000 |
| Vocabulary | 65 unique characters (letters, punctuation, newline) |
| License | public domain (Shakespeare) |

Download it once into `data/tinyshakespeare.txt`; every script takes that path.

```bash
curl -sL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
     -o data/tinyshakespeare.txt
```

Do not train on the validation split, and do not tune on the test set you report.

## Starter and reference solution

Both live next to this guide in the repo:

| Folder | What is in it |
|---|---|
| [`starter/`](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/deepdives/capstone-06/starter) | skeletons with `TODO`s: `model.py`, `train.py`, `bpe.py`, `serve.py` |
| [`reference-solution/`](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/deepdives/capstone-06/reference-solution) | a complete, runnable version with tests, benchmarks and measured results |

Use the starter if you want a shape to fill in; use the reference only after you have tried.
The reference tests (`reference-solution/tests/test_model.py`) are the behaviour contract:
copy them into your project and make them pass.

## What you deliver

1. **Code** in one folder: tokenizer, model, training script, sampling script, server, tests.
2. **A results table** with real numbers: parameters, validation loss and perplexity for the
   LSTM baseline and your GPT, tokens/sec, and the KV-cache speedup. Every number must come
   from a run, not from a guess.
3. **A short write-up** (half a page): what you changed, what helped, what did not, and what
   you would do with 100x more compute.
4. **A demo**: `uvicorn serve:app` and a `curl -N` transcript showing tokens arriving one at a time.

## Ground rules

- Build it yourself. You may read nanoGPT, the GPT-2 paper or any reference, but you must be
  able to explain every line you keep. Copying a whole model file is not the exercise.
- Keep it small: `d_model=128`, 4 layers, 4 heads, context 128 is enough to beat the baseline.
- Report honest numbers, including runs that failed or did not help.
- CPU only is fine. If you use a GPU, seed everything and say so.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch numpy fastapi uvicorn pytest
mkdir -p data
curl -sL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
     -o data/tinyshakespeare.txt
```
