# TinyLM reference solution

A small, complete language-model stack for the part 09 capstone: tokenizer, pretraining,
scaling study, retrieval, LoRA SFT, DPO, int8 quantization, pruning, distillation, KV-cached
and speculative serving, schema-constrained JSON, and evaluation probes. Pure PyTorch on CPU.

The bundled corpus is 400 TinyStories so the tests and the demo run offline in about 20 seconds.
The capstone brief asks you to use the real datasets it links; this folder shows the mechanics
at a size that fits in a test run.

## Run it

```bash
python -m pytest -q     # 36 tests, about 2 seconds
python demo.py          # the full pipeline, about 25 seconds, prints every number quoted in the notes
```

`data/stories.txt` is already committed. To fetch it again (network once):

```bash
python data/fetch_sample.py
```

## Layout

```
tinylm/tokenizer.py   byte-level BPE: train, encode, decode, save, load
tinylm/model.py       decoder-only transformer: RMSNorm, RoPE, SwiGLU, GQA, KV cache
tinylm/data.py        corpus, splits, token windows, SFT and preference pairs
tinylm/train.py       pretraining loop, LR schedule, evaluation, checkpoints
tinylm/scaling.py     fit L(N) = E + A*N^-alpha and predict a held-out size
tinylm/posttrain.py   LoRA, masked SFT loss, DPO loss and training
tinylm/compress.py    int8 quantization, magnitude pruning, distillation
tinylm/generate.py    sampling, KV-cached generation, batched generation, speculative decoding
tinylm/rag.py         TF-IDF and hidden-state indexes, extractive answers with citations
tinylm/structured.py  JSON-schema NFA and constrained decoding
tinylm/evaluate.py    perplexity, multiple choice, safety patterns, logit lens, attention entropy
tests/                one file per area, 36 tests
demo.py               the end-to-end run whose numbers the notes quote
```

## Data

`data/stories.txt` is a 400-story sample of
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and
Yuanzhi Li, licensed
[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). It is used here only as a small offline
sample; the capstone brief points at the full datasets.

## Honest limits

The model is about 107k parameters and trains for a few seconds, so its samples are rough.
The demo reports what it measures, including the results that are not flattering: the KV cache
does not beat recomputation at this size, speculative decoding does not pay off with a
poorly matched draft, and the multiple-choice score is at chance. Those are the lessons, not
bugs. A real capstone uses a bigger budget and the real datasets.
