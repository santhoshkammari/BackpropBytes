# Reference solution

A complete implementation of the Part 06 capstone: a tiny GPT trained on Tiny Shakespeare and
served over HTTP. CPU only; every training run finishes in under two minutes.

Read the guide pages next to this folder on the site: brief, milestones, rubric, reference
solution walkthrough.

## Layout

```
data.py                 text loading, char tokenizer, split, batches
bpe.py                  byte-level BPE: pure-Python toy + fast tokenizers version
model.py                GPT (RMSNorm, RoPE/learned, GQA, KV cache, SDPA/manual) + LSTM baseline
train.py                training loop: AdamW, warmup+cosine, clipping, eval, checkpoint
sample.py               temperature / top-k / top-p, cached vs uncached timing
bench.py                attention timing, KV-cache memory formula check
serve.py                FastAPI /health and streaming /generate (SSE)
tests/test_model.py     7 property tests
results/                measured JSON outputs (checkpoints are git-ignored)
```

## Quickstart

```bash
pip install -r requirements.txt
mkdir -p data
curl -sL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
     -o data/tinyshakespeare.txt

pytest tests -q
python bench.py
python train.py --model rnn --steps 500 --out results/train_rnn.json --ckpt results/rnn.pt
python train.py --model gpt --steps 500 --out results/train_gpt_rope.json --ckpt results/gpt.pt
python sample.py --ckpt results/gpt.pt --prompt "ROMEO:" --tokens 300 --compare-cache
uvicorn serve:app --port 8000
curl -N -X POST localhost:8000/generate -H 'content-type: application/json' \
     -d '{"prompt": "ROMEO:", "max_tokens": 40}'
```

## Measured results

See `results.md` and the JSON files in `results/` for the numbers this machine produced:
validation loss and perplexity for the LSTM baseline and the GPT, SDPA vs manual attention
timings, KV-cache memory, and the cached/uncached decode speedup. Rerun the commands above
if your hardware differs; the numbers will move, the comparisons should not.
