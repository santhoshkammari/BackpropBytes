# 02. Tokenizer and data preparation

> Scope: `data/shakespeare_char/prepare.py`, `data/shakespeare/prepare.py`, `data/openwebtext/prepare.py` in nanoGPT; `nanochat/tokenizer.py`, `scripts/tok_train.py`, `nanochat/dataset.py` in nanochat. Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart LR
    A["Raw text or parquet shards"] --> B{"Which tokenizer?"}
    B -->|"char level"| C["Sorted unique characters to stoi and itos"]
    B -->|"GPT-2 BPE"| D["tiktoken gpt2 encode_ordinary"]
    B -->|"nanochat own BPE"| E["rustbpe trains merges"]
    E --> F["tiktoken Encoding built from merges and 9 specials"]
    C --> G["uint16 token ids"]
    D --> G
    F --> H["tokenizer.pkl plus token_bytes.pt"]
    G --> I["train.bin and val.bin memmap files"]
    I --> J["Training loop reads random windows"]
    H --> K["Training and chat scripts"]
```

```mermaid
sequenceDiagram
    participant S as tok_train.py
    participant D as dataset.py
    participant R as rustbpe
    participant T as tiktoken
    participant K as tokenizer.pkl
    S->>D: parquets_iter_batched("train")
    D-->>S: batches of documents
    S->>S: crop to doc_cap, stop at max_chars
    S->>R: train_from_iterator(texts, vocab - 9, pattern)
    R-->>S: merges and split pattern
    S->>T: Encoding(ranks, specials)
    T-->>S: enc (fast inference)
    S->>K: pickle enc
    S->>S: round-trip assert on a test string
    S->>K: token_bytes.pt from decode_single_token_bytes
    Note over K: base_train and chat_sft load it later
```

## What this part does

Before a model can learn, text must become integers, and those integers must be stored in a form the training loop can read fast.

- Input: a text corpus (Tiny Shakespeare, OpenWebText, ClimbMix parquet shards).
- Output:
  - nanoGPT: `train.bin`, `val.bin` (raw `uint16` token ids) and, for the character model, `meta.pkl` (the character maps and vocab size).
  - nanochat: `tokenizer.pkl` (a tiktoken encoding), `token_bytes.pt` (byte length of every token), and the parquet shards themselves.

The two repos split the work differently. nanoGPT ships three small "prepare" scripts, one per dataset. nanochat trains its own tokenizer with a Rust BPE library and keeps the data as parquet files that are read on demand.

## File map

| Path | What it is |
| - | - |
| `data/shakespeare_char/prepare.py` | Character-level tokenizer. 65 symbols. Writes `train.bin`, `val.bin`, `meta.pkl`. |
| `data/shakespeare/prepare.py` | GPT-2 BPE over Tiny Shakespeare. Writes only the two `.bin` files. |
| `data/openwebtext/prepare.py` | Downloads OpenWebText, splits train/val, tokenizes with GPT-2 BPE, appends the end-of-text token, writes `uint16` memmaps. |
| `data/*/readme.md` | Short notes on how to run each script. |
| `nanochat/tokenizer.py` | `RustBPETokenizer`: train, load, encode, decode, render conversations. |
| `scripts/tok_train.py` | Trains the tokenizer and writes `token_bytes.pt`. |
| `nanochat/dataset.py` | ClimbMix shard listing and download. |
| `scripts/tok_eval.py` | Compression ratio and round-trip checks of the tokenizer. |

## How it works, step by step

### 1. nanoGPT, character level

`data/shakespeare_char/prepare.py` is the simplest possible tokenizer:

```python
chars = sorted(list(set(data)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
```

The vocabulary is every character that appears. The script splits 90/10 into train and val, maps each character to its index, casts to `np.uint16` and writes the arrays with `.tofile()`. `meta.pkl` stores `vocab_size`, `itos` and `stoi`, because `train.py` needs the vocab size and `sample.py` needs both maps to decode.

`uint16` is enough because the vocab is 65. It is also a deliberate memory saving: one token costs two bytes on disk.

The 65 symbols are the unique characters in Tiny Shakespeare: letters, punctuation, newline, and a few others. The exact set is whatever `set(data)` finds, so it depends on the input file. `meta.pkl` is what makes the two ends agree: `train.py` reads `vocab_size` to size the embedding, and `sample.py` reads `itos` to turn generated ids back into characters.

The character model in `config/train_shakespeare_char.py` is a small run on purpose: 6 layers, 6 heads, 384 width, block size 256, dropout 0.2. It trains on one GPU in minutes, which makes it the standard smoke test for a fresh install.

### 2. nanoGPT, GPT-2 BPE

`data/shakespeare/prepare.py` and `data/openwebtext/prepare.py` use `tiktoken.get_encoding("gpt2")`.

- Shakespeare: `encode_ordinary` on each split, then the same `uint16` write. No `meta.pkl`, so training falls back to the padded GPT-2 vocab size.
- OpenWebText: the HF `datasets` loader gives 8,013,769 documents. A 0.05% slice becomes validation. Each document is tokenized and `enc.eot_token` is appended. Then the script writes one flat array per split with a `np.memmap` of the exact total length, in 1024 shards, to avoid holding 9B ids in RAM. Commented numbers in the file: `train.bin` ~17 GB with ~9.0B tokens, `val.bin` ~8.5 MB with ~4.4M tokens.

Why `uint16`? The GPT-2 BPE max token id is 50256, which is below 65536. The comment in the script says exactly that.

`train.py` then looks for `meta.pkl`. If it exists, it uses its `vocab_size`. If not, it defaults to 50304, which is 50257 rounded up to a multiple of 64. The padding rows are never produced by the tokenizer; they only make the matrix multiplications nicer.

The GPT-2 vocabulary has 50257 entries: 256 byte tokens, 50000 merges, and the `<|endoftext|>` token. The OpenWebText script appends `enc.eot_token` (50256) after every document, so the model learns where a document ends. The Shakespeare script does not, because the whole play is treated as one stream.

Rounding 50257 up to 50304 costs 47 embedding rows. At width 768 that is 36,096 parameters, and because nanoGPT ties the embedding and the lm head, it is stored once. The gain is that 50304 = 64 x 786, so every tensor-core tile is full. The README and the code comment both present this as a speed choice, not an accuracy choice.

One more detail: `np.memmap` is recreated on every `get_batch`, with a comment explaining why (a known memory leak when a memmap is kept alive). The file is not copied; the OS page cache holds the hot pages.

### 3. nanochat: special tokens first

`nanochat/tokenizer.py` defines nine special tokens:

```python
SPECIAL_TOKENS = ["<|bos|>", "<|user_start|>", "<|user_end|>",
                  "<|assistant_start|>", "<|assistant_end|>",
                  "<|python_start|>", "<|python_end|>",
                  "<|output_start|>", "<|output_end|>"]
```

They are not trained as text. They are added after the BPE merges, with ids above the mergeable tokens. `<|bos|>` starts every document. The other eight mark chat turns and tool calls, so the model can learn exactly where a user message ends and an assistant answer begins.

With `vocab_size=32768`, the mergeable vocabulary is 32768 - 9 = 32759 tokens, so the specials occupy ids 32759 to 32767. `bos_token_id` is looked up once in `__init__`. `get_vocab_size()` returns `enc.n_vocab`, which includes the specials, so the model's embedding has exactly 32768 rows.

The split pattern is the GPT-4 style regex, with one deliberate change: numbers are cut in groups of at most 2 digits (`\p{N}{1,2}`) instead of 3. The comment says this was measured: for a 32K vocab, 2 was the sweet spot, 1 and 3 were worse.

### 4. nanochat: train in Rust, infer in tiktoken

`RustBPETokenizer.train_from_iterator(text_iterator, vocab_size)`:

1. `rustbpe.Tokenizer()` is trained with `vocab_size - len(SPECIAL_TOKENS)` merges and the split pattern. Training is fast because it is Rust.
2. The resulting merges are turned into `{bytes: rank}` and handed to `tiktoken.Encoding`, together with the special token table.
3. The encoding object is what gets pickled and reloaded. Inference is then plain tiktoken.

`scripts/tok_train.py` feeds it text from the parquet shards: each document is capped at 10,000 characters, and the loop stops after 2B characters by default. The vocab size is 32768. After training it runs a round-trip assert on a test string, then writes `token_bytes.pt`:

- 0 bytes for special tokens (they are excluded from the metric).
- Otherwise the byte length of the token, taken from `decode_single_token_bytes`, not from decoding to a string. A token can be half a UTF-8 character, and decoding it to text would corrupt it.

### 5. Rendering a conversation

`render_conversation` turns a chat example into `(ids, mask)`:

- Start with BOS, mask 0.
- A system message is merged into the first user message, with two newlines between them.
- Roles must alternate user, assistant, user, ...
- User turn: `<|user_start|>`, the text, `<|user_end|>`. All mask 0.
- Assistant turn: `<|assistant_start|>`, then the content. Plain text gets mask 1. A `python` part is wrapped in `<|python_start|>` ... `<|python_end|>` with mask 1. A `python_output` part is wrapped in `<|output_start|>` ... `<|output_end|>` with mask 0, because those tokens come from the interpreter at test time, not from the model. Finally `<|assistant_end|>` with mask 1.
- The result is cut to `max_tokens`.

So mask 1 means "the model should predict this token", and the training loss ignores mask 0.

Four details are easy to miss:

- The role assert (`must_be_from = "user" if i % 2 == 0 else "assistant"`) enforces alternation. A conversation with two user turns in a row raises instead of training on a malformed example.
- A system message is merged into the first user message with `\n\n`, and the original conversation is deep-copied first, so the caller's dict is not changed.
- `assistant_start` itself has mask 0. The model must not be trained to emit the start token; it is given as context. `assistant_end` has mask 1, so the model learns to stop.
- Truncation is a plain slice to `max_tokens`. It can cut a turn in the middle, and it can drop the final `assistant_end`. The comment says it is there to prevent OOMs, not to make examples pretty.

`render_for_completion` is the RL variant: it drops the last assistant message and appends `<|assistant_start|>`, so the model is primed to write the answer itself. It asserts that the last message is from the assistant before popping it.

### 6. The dataset

`nanochat/dataset.py` does not tokenize. It points at `karpathy/climbmix-400b-shuffle` on Hugging Face, downloads shards on demand (with retries and a `.tmp` file, then `os.rename`), and lists them. The last shard is the validation set by convention. `parquets_iter_batched(split, start, step)` walks row groups, which the DDP loader uses to shard work (§03).

### 7. tiktoken: merge ranks and specials are different namespaces

A tiktoken `Encoding` is built from three things:

- `mergeable_ranks`: `dict[bytes, int]`. Every ordinary token is a byte string (one or more bytes) mapped to its id. BPE training produces this dict.
- `special_tokens`: `dict[str, int]`. These are matched as exact strings, before the split pattern runs, and only by `encode`, not by `encode_ordinary`.
- `pat_str`: the regex that cuts text into pieces before BPE.

The two namespaces are disjoint. A special token has an id above every mergeable token, and its text is never produced by merges. This is why `encode_ordinary` is the right call for plain text: it cannot accidentally turn the literal string `<|assistant_start|>` into a control token. `encode` is the right call when the string may contain specials, which is why the conversation renderer uses `encode_special` explicitly and `encode` for message text.

`encode_special` is wrapped in `lru_cache(maxsize=32)`. There are only nine specials, so after the first use every lookup is a dict hit.

### 8. encode, decode and the batch path

`RustBPETokenizer.encode(text, prepend=None, append=None)` has two branches:

- a string: `enc.encode_ordinary(text)`, then insert or append the optional ids;
- a list of strings: `enc.encode_ordinary_batch(text, num_threads=8)`, then the same insert or append per row.

The list branch is what makes preprocessing fast: tiktoken releases the GIL and runs the batch in parallel. The default is 8 threads.

`decode(ids)` is `enc.decode(ids)`, which turns ids back into text. `decode_single_token_bytes(id)` is the lower-level call. It returns the raw bytes of one token, which may not be valid UTF-8 on its own. The `token_bytes.pt` code uses it for exactly that reason.

### 9. tok_eval: is the tokenizer any good?

`scripts/tok_eval.py` measures compression, not accuracy. It takes six kinds of text (news, Korean, code, LaTeX math, a science paragraph, and samples from the ClimbMix train and val splits) and compares three tokenizers: GPT-2, GPT-4 (`cl100k_base`) and ours.

For each pair it asserts that `decode(encode(text)) == text`, then computes:

```python
ratio = len(text.encode("utf-8")) / len(encoded)   # bytes per token
```

A higher ratio is better: more bytes fit in each token, so the model sees fewer tokens for the same text. The script prints a colored table of tokens, ratios and the relative difference. This is how the "2-digit numbers are the sweet spot" claim was checked: train variants, compare ratios.

The round-trip assert is the important safety check. A tokenizer that compresses well but loses text is useless, and the assert catches it on every text type.

### 10. The dataset shards

`nanochat/dataset.py` is the data side of the tokenizer input:

- `BASE_URL` points at `karpathy/climbmix-400b-shuffle` on Hugging Face.
- `MAX_SHARD = 6542`; files are `shard_00000.parquet` and so on.
- `DATA_DIR` is `$NANOCHAT_BASE_DIR/base_data_climbmix`.
- `download_single_file(index)` skips existing files, streams to a `.tmp` file in 1 MB chunks, renames it into place, and retries 5 times with exponential backoff. A failed download deletes the partial file.
- `python -m nanochat.dataset -n 170` downloads shards 0..169 plus the last shard, which is the validation set. `-w` sets the worker count.
- `parquets_iter_batched(split, start, step)` reads row groups, not rows. `start` and `step` let each DDP rank take every `step`-th row group. This is the same sharding idea as the nanoGPT loader, one level up.

Row groups are the unit because a parquet row group is already a contiguous block on disk. Reading one row group is one seek, and skipping row groups costs nothing.

### 11. token_bytes and bits per byte

The last output of `tok_train.py` is `token_bytes.pt`, a tensor of shape `(vocab_size,)`:

- 0 for every special token,
- else the number of raw bytes in the token.

`evaluate_bpb` in `nanochat/loss_eval.py` uses it. Instead of averaging the loss per token, it sums the loss in nats and divides by the total bytes of the target tokens:

```python
bpb = total_nats / (math.log(2) * total_bytes)
```

Targets with `token_bytes == 0` (specials) and negative targets (masked with `-1`) add nothing to either sum. That is why the result does not depend on the vocabulary size: a 32K tokenizer and a 50K tokenizer are compared on the same byte scale.

The two sums are all-reduced across ranks, so every rank reports the same number.

### 12. The split pattern, piece by piece

`SPLIT_PATTERN` is the GPT-4 regex with `\p{N}{1,2}` instead of `\p{N}{1,3}`. Reading the branches left to right:

| Branch | Matches | Example |
| - | - | - |
| `'(?i:[sdmt]|ll|ve|re)` | English contractions | `'s`, `'ll`, `'VE` |
| `[^\r\n\p{L}\p{N}]?+\p{L}+` | optional prefix, then letters | ` hello`, `Hello` |
| `\p{N}{1,2}` | 1 or 2 digits | `12`, then `34` |
| ` ?[^\s\p{L}\p{N}]++[\r\n]*` | punctuation run and trailing newlines | ` ...`, `!\n` |
| `\s*[\r\n]` | whitespace up to a newline | `  \n` |
| `\s+(?!\S)` | trailing whitespace | the spaces at the end |
| `\s+` | any other whitespace | `  ` |

The possessive quantifiers (`?+`, `++`) prevent backtracking, which keeps the split fast and unambiguous. The branches are tried in order, so whitespace is attached to the following word when possible, and left alone at the end of the text.

The point of the pattern is that BPE never merges across a boundary it creates. Numbers are cut into small groups, so a 7-digit number is a few tokens instead of a rare whole. Letters and punctuation are separated, so `hello!` and `hello` share the `hello` token.

## Key data structures

| Thing | Fields / meaning |
| - | - |
| `meta.pkl` (nanoGPT) | `vocab_size`, `stoi` (char to int), `itos` (int to char). Only for the char dataset. |
| `train.bin` / `val.bin` | Flat `uint16` array of token ids. Read as a memmap. No header, no index. |
| `RustBPETokenizer` | `enc` (a tiktoken `Encoding`), `bos_token_id`. |
| tiktoken `Encoding` | `n_vocab`, mergeable ranks, special token set, split pattern. |
| `token_bytes.pt` | `int32` tensor of shape `(vocab_size,)`. Bytes per token, 0 for specials. |
| ClimbMix shards | `shard_00000.parquet` ... `shard_06542.parquet`, one `text` column. |

## Pseudocode

Simplified nanoGPT prepare:

```python
data = open("input.txt").read()
train, val = data[:int(0.9 * len(data))], data[int(0.9 * len(data)):]
enc = tiktoken.get_encoding("gpt2")
np.array(enc.encode_ordinary(train), dtype=np.uint16).tofile("train.bin")
np.array(enc.encode_ordinary(val), dtype=np.uint16).tofile("val.bin")
```

Simplified nanochat tokenizer training:

```python
tok = rustbpe.Tokenizer()
tok.train_from_iterator(texts, vocab_size=32768 - 9, pattern=SPLIT_PATTERN)
ranks = {bytes(k): v for k, v in tok.get_mergeable_ranks()}
specials = {name: len(ranks) + i for i, name in enumerate(SPECIAL_TOKENS)}
enc = tiktoken.Encoding("rustbpe", tok.get_pattern(), ranks, specials)
pickle.dump(enc, open("tokenizer/tokenizer.pkl", "wb"))
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `--max-chars` | `tok_train.py` | Text budget for tokenizer training. Default 2B. |
| `--doc-cap` | `tok_train.py` | Max characters per document. Default 10,000. |
| `--vocab-size` | `tok_train.py` | Default 32768. Specials are subtracted before training. |
| `num_proc`, `num_proc_load_dataset` | `openwebtext/prepare.py` | CPU workers for tokenizing and loading. |
| `-n`, `--num-files` | `python -m nanochat.dataset` | Number of train shards to download; the validation shard is always included. |
| `-w`, `--num-workers` | `python -m nanochat.dataset` | Parallel download workers. |
| `meta_vocab_size` | `train.py` | From `meta.pkl` if present, else 50304. |
| `NANOCHAT_BASE_DIR` | `common.get_base_dir()` | Where `tokenizer/` and `base_data_climbmix/` live. |

## How it connects

- The tokenizer fixes the vocabulary size, which is a model config field used by the embedding and the lm head (§04, §06).
- The `.bin` / parquet outputs are read by the data loader (§03).
- The conversation renderer is used by SFT and RL (§14) and by the chat evaluation.
- `token_bytes.pt` is needed by the bits-per-byte metric (§10).
- The special token ids are hard-coded into the conversation format that SFT, RL and the engine all share (§12, §14). A tokenizer change would break all three at once, which is why the model config records the vocab size and `checkpoint_manager.build_model` asserts that it matches the tokenizer on disk.
- The dataset shard count sets how much text is available, and the training script's token budget is chosen against it (§08).

## Not confirmed

None.
