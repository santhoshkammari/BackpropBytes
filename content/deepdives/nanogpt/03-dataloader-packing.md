# 03. Data loading and packing

> Scope: `get_batch` in `train.py` and `bench.py` (nanoGPT); `nanochat/dataset.py`, `nanochat/dataloader.py`, and the SFT data generator in `scripts/chat_sft.py` (nanochat). Source: nanoGPT commit 3adf61e, nanochat commit 92d63d4.

## In one picture

```mermaid
flowchart TD
    A["Corpus on disk"] --> B{"Format"}
    B -->|"nanoGPT .bin"| C["np.memmap of uint16"]
    C --> D["Pick random start i per row"]
    D --> E["x = ids i to i+T"]
    E --> F["y = ids i+1 to i+1+T"]
    F --> G["Stack B rows"]
    G --> H["pin_memory then non_blocking copy to GPU"]
    B -->|"nanochat parquet"| I["Row groups read by pyarrow"]
    I --> J["Documents to token ids with BOS prepended"]
    J --> K["Best-fit packing into rows of T+1"]
    K --> L["One pinned buffer inputs plus targets"]
    L --> M["Single copy to GPU"]
    H --> N["Model forward"]
    M --> N
```

```mermaid
sequenceDiagram
    participant L as Loader
    participant B as _document_batches
    participant T as tokenizer
    participant R as row_buffer
    participant P as pinned cpu_buffer
    participant G as gpu_buffer
    L->>B: next document batch
    B-->>L: texts plus (pq_idx, rg_idx, epoch)
    L->>T: encode(texts, prepend=BOS)
    T-->>L: token lists
    L->>L: append to doc_buffer
    loop until row is full
        L->>L: largest doc that fits
        alt one fits
            L->>R: copy the whole doc
        else none fits
            L->>R: copy the shortest doc, cropped
        end
    end
    L->>P: inputs = rows[:-1], targets = rows[1:]
    L->>G: one non_blocking copy
    G-->>L: inputs, targets, state_dict
```

## What this part does

The model never sees text. It sees `(x, y)` pairs of shape `(B, T)` of token ids, where `y` is `x` shifted by one position. This part turns a corpus into those pairs, forever, as fast as possible.

- Input: a flat token array (nanoGPT) or parquet documents (nanochat).
- Output: a batch `x` of `B` sequences of length `T`, and the targets `y`.

The two repos answer the same question with different trade-offs:

- nanoGPT: random windows over one long stream. Simple, no padding, but a window can start in the middle of a document.
- nanochat: pack whole documents, each row starting with BOS. More context is "clean", at the cost of cropping some tokens.

## File map

| Path | What it is |
| - | - |
| `train.py` `get_batch(split)` | Re-opens the memmap, samples `B` random offsets, builds `x` and `y`, moves to the device. |
| `bench.py` `get_batch` | Same idea, but optionally fixed random tensors so timing is not about I/O. |
| `nanochat/dataset.py` | Lists parquet shards, downloads them, iterates row groups by split. |
| `nanochat/dataloader.py` | `_document_batches` (shard + resume) and the BOS-aligned best-fit loader. |
| `scripts/chat_sft.py` `sft_data_generator_bos_bestfit` | The SFT version: conversations, loss mask, padding instead of cropping. |

## How it works, step by step

### 1. nanoGPT: a memmap and two slices

```python
data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
ix = torch.randint(len(data) - block_size, (batch_size,))
x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
```

Three details matter:

- The memmap is recreated on every call. The comment points at a known numpy memory-leak workaround on Stack Overflow. The file is not loaded into RAM; the OS page cache does the caching.
- `uint16` is cast to `int64` because the embedding expects long indices.
- `pin_memory` puts the batch in page-locked host memory, so the copy to the GPU can run asynchronously (`non_blocking=True`). The next batch is fetched right after the forward pass, while the GPU is busy with the backward pass.

One consequence of random windows: `y` at position `t` is simply the next token in the stream, so a row can span a document boundary. For a byte stream that is acceptable; the model learns the boundary from context.

`bench.py` adds a `real_data` switch. If false, it builds `x` and `y` once with `torch.randint(50304, ...)` and returns them forever, so the benchmark measures the model, not the loader.

### 2. nanochat: shards, ranks and resume state

`_document_batches(split, resume_state_dict, tokenizer_batch_size)` is an infinite generator of document batches:

- All shards except the last are training; the last one is validation.
- Each rank reads a different row group: `rg_idx` starts at `ddp_rank` and grows by `ddp_world_size`. So 8 GPUs read 8 different row groups of the same file.
- Resume: the state dict stores `{pq_idx, rg_idx, epoch}`. On the first pass after a resume the loader jumps to the saved row group plus one, so no data repeats.
- After the last shard it wraps to shard 0 and increments `epoch`.

Each yield is `(list of document strings, (pq_idx, rg_idx, epoch))`.

### 3. nanochat: best-fit packing

The function `tokenizing_distributed_data_loader_with_state_bos_bestfit` builds `B` rows of `T+1` tokens. For each row:

1. Keep a buffer of at least `buffer_size` (default 1000) tokenized documents. Each document starts with BOS.
2. Find the largest buffered document that fits in the remaining space. Put it in the row. Repeat.
3. If nothing fits, take the shortest document, cut it to the remaining space, and put it in. The row is now full.

Then the row is split: the first `T` tokens are inputs, the last `T` tokens (positions 1..T) are targets. The docstring states the trade-off:

- Every row starts with BOS, so every token can attend back to the start of its document and sees a full document context.
- Utilization is 100%: no padding.
- About 35% of all tokens are thrown away by cropping at `T=2048`.

The buffers are pre-allocated once: a `row_buffer` of shape `(B, T+1)`, a pinned `cpu_buffer` holding `[inputs | targets]` (2*B*T longs), and a `gpu_buffer` of the same size. Copying `row_buffer[:, :-1]` and `row_buffer[:, 1:]` into the two halves of the CPU buffer, then doing one `gpu_buffer.copy_(cpu_buffer, non_blocking=True)`, is much faster than `B` small transfers.

### 5. Why BOS alignment matters

In a causal transformer, a token attends to everything before it in the row. In nanoGPT's random windows, that "before" may include the tail of a different document. The model then spends capacity predicting a token whose context is unrelated. With BOS at the start of every document and every row starting with BOS, the attention from a token back to its document start is always valid, and the model sees one coherent document context.

The price is cropping. A row is exactly `T+1` tokens, and documents are packed whole until none fits, then one is cut. The docstring estimates ~35% of all tokens are discarded at `T=2048`. That is a lot: a third of the data is read, tokenized, and never trained on. The comment says the trade is worth it because the remaining tokens are less confusing, and it points to the older loader for the case of very limited data with very long documents.

This is a real design choice, not a detail. If your documents are short relative to `T`, few are cropped. If they are long, most rows end with a cut document.

### 6. Memory layout: one transfer instead of B rows

The loader pre-allocates three buffers once:

- `row_buffer` `(B, T+1)` on CPU: rows are built here token by token.
- `cpu_buffer` `2 * B * T` pinned longs: the first half is inputs, the second half targets.
- `gpu_buffer` the same size on the device.

Four views (`cpu_inputs`, `cpu_targets`, `inputs`, `targets`) make the halves look like `(B, T)` matrices. Each step does:

```python
cpu_inputs.copy_(row_buffer[:, :-1])
cpu_targets.copy_(row_buffer[:, 1:])
gpu_buffer.copy_(cpu_buffer, non_blocking=True)
```

That is three large contiguous copies instead of `2B` small ones. Pinned memory lets the HtoD copy overlap with the next row-building work. The buffers never change shape, so there is no allocator churn.

### 7. Resume is approximate, on purpose

`resume_state_dict` is `{"pq_idx", "rg_idx", "epoch"}`. It records the row group of the most recent refill, not the exact document consumed. On resume:

1. `pq_idx` is the shard to continue in.
2. `base_idx = resume_rg_idx // ddp_world_size`, then `+ 1`, then `rg_idx = base_idx * world + rank`. So each rank skips to the next row group it would have read.
3. The resume point is used once (`first_pass`), then the loader wraps to shard 0 and increments `epoch`.

Some documents that were buffered but not consumed are lost. That is accepted: the state is a position in the stream, not a replay log. The alternative would be saving the whole document buffer, which is large and not worth it.

### 7b. A worked packing example

Take `T + 1 = 20` and a buffer of tokenized documents with lengths `[5, 12, 3, 8, 9]`:

| Step | Remaining | Buffer | Action | Row so far |
| - | - | - | - | - |
| 1 | 20 | 5, 12, 3, 8, 9 | largest that fits: 12 | 12 |
| 2 | 8 | 5, 3, 8, 9 | largest that fits: 8 | 20 |

The row is full with zero waste. Now take `[12, 9, 10]`:

| Step | Remaining | Buffer | Action | Row so far |
| - | - | - | - | - |
| 1 | 20 | 12, 9, 10 | largest that fits: 12 | 12 |
| 2 | 8 | 9, 10 | none fits: crop shortest (9) to 8 | 20 |

At step 2 every document is longer than the remaining space. The algorithm cuts the shortest one, 9, because that loses the fewest tokens. It does not cut 10 just because it is first, and it does not drop the row. The heuristic is greedy, not optimal, which is why the docstring says "approximately 35%".

### 7c. Tokenization inside the loader

Documents are tokenized in batches of `tokenizer_batch_size` (default 128) with `tokenizer_threads` (default 4) threads. `encode(doc_batch, prepend=bos_token)` uses the batch path of the tokenizer (§02), which releases the GIL inside tiktoken. So the CPU work overlaps across threads while the GPU trains.

The buffer refill loop is `while len(doc_buffer) < buffer_size: refill_buffer()`. It can overshoot `buffer_size`, because a refill adds a whole tokenizer batch. That is harmless: the buffer is a list, and the best-fit search simply has more candidates.

The validation split is the last parquet shard, by convention. `list_parquet_files()` sorts by name, and `_document_batches` slices `[:-1]` for train and `[-1:]` for val. There is no separate val file to configure.

One subtlety: `epoch` starts at 1, not 0, and `resume_state_dict.get("epoch", 1)` keeps old checkpoints compatible.

### 8. The SFT loader

`chat_sft.py` reuses the best-fit idea but packs *conversations*, each one already `(ids, mask)` from `render_conversation` (§02). Two differences:

- Instead of cropping, the rest of the row is padded with BOS and mask 0. No SFT token is ever discarded.
- Targets at mask 0 and at padding positions are set to `-1`, the `ignore_index` of cross-entropy, so they do not contribute to the loss.

The stopping rule is based on tokens *consumed*, not on the fetch cursor, because the buffer runs ahead of the training. `last_step` is then all-reduced across ranks so every process stops at the same time.

### 9. nanoGPT: prefetch and the DDP no-sync trick

In `train.py` the first batch is fetched before the loop. Inside each micro step:

```python
with ctx:
    logits, loss = model(X, Y)
    loss = loss / gradient_accumulation_steps
X, Y = get_batch('train')          # prefetch while the GPU runs the forward
scaler.scale(loss).backward()
```

`get_batch` runs on the CPU right after the forward is queued. The GPU is still busy with the forward and then the backward, so the next batch is ready by the time the loop needs it. The pinning and `non_blocking=True` from section 1 are what make this overlap real.

For DDP, the code sets `model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)`. DDP all-reduces gradients during the backward pass; this flag turns that off for all but the last micro step, so the expensive all-reduce happens once per optimizer step instead of once per micro step. The comment notes that `model.no_sync()` is the official way, but this one-liner avoids repeating the loop body.

## Key data structures

| Thing | Fields / meaning |
| - | - |
| nanoGPT batch | `x`: `(B, T)` int64; `y`: `(B, T)` int64, shifted by one. |
| `data` memmap | Flat `uint16` array. `len(data)` is the token count. |
| nanochat shard | One parquet file with a `text` column, split into row groups. |
| `resume_state_dict` | `{"pq_idx": int, "rg_idx": int, "epoch": int}`. |
| `doc_buffer` | List of token lists, one per document, each starting with BOS. |
| `row_buffer` | `(B, T+1)` CPU longs, one row built at a time. |
| `cpu_buffer` | `2 * B * T` pinned longs: `[inputs | targets]`. |
| `gpu_buffer` | The same layout on the device, filled by one copy. |
| SFT conversation buffer | List of `(ids, mask)` pairs. |

## Pseudocode

Simplified best-fit row builder:

```python
row = []
while len(row) < T + 1:
    while len(buffer) < buffer_size:
        buffer += tokenize(next_documents(), prepend=BOS)
    remaining = T + 1 - len(row)
    best = argmax((len(d) for d in buffer if len(d) <= remaining), default=-1)
    if best >= 0:
        row += buffer.pop(best)
    else:
        shortest = min(buffer, key=len)
        row += buffer.pop(shortest)[:remaining]
x, y = row[:-1], row[1:]
```

Simplified nanoGPT batch:

```python
i = random_offset(B)                       # one per row
x = stack(data[i : i + T].astype(int64))
y = stack(data[i + 1: i + 1 + T].astype(int64))
x, y = to_gpu_async(pin(x)), to_gpu_async(pin(y))
```

## Knobs

| Knob | Where | Effect |
| - | - | - |
| `dataset` | `train.py` | Folder name under `data/`. |
| `batch_size`, `block_size` | `train.py` | Rows per micro-batch and context length. |
| `gradient_accumulation_steps` | `train.py` | Number of micro-batches per optimizer step. |
| `buffer_size` | `dataloader.py` | Documents held for best-fit search. Default 1000. |
| `tokenizer_batch_size`, `tokenizer_threads` | `dataloader.py` | Batch and thread count for parallel encoding. |
| `split` | `dataloader.py` | `train` uses all but the last shard; `val` uses the last. |

## How it connects

- Consumes the tokenizer output (§02).
- Feeds the training loop (§08) and the evaluation loop (§10).
- The SFT/RL loaders also depend on the conversation renderer and the loss mask (§14).
- Resume state is saved into the checkpoint metadata (§09).

## Not confirmed

None.
