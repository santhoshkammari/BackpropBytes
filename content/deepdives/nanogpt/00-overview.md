# nanoGPT and nanochat, the whole system: a deep dive from the code

> Source: nanoGPT `master` at commit 3adf61e (`3adf61e154c3fe3fca428ad6bc3818b27a3b8291`) and nanochat at commit 92d63d4 (`92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`). Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says "(not confirmed)".

## How this guide was made

1. We cloned both repos at their pinned commits and measured every folder.
2. We cut the code into 14 subsystems.
3. Each subsystem got its own section: it reads the code in depth and writes one file.
4. A 15th section builds the full source tree of both repos.
5. The sections are stitched here **whole**. Nothing is summarized or merged. Each section keeps its own diagrams, file map, pseudocode, knobs and open questions.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What these two repos are, in one line

nanoGPT is the smallest complete GPT: one model file and one training script. nanochat is its newer cousin: the same idea grown into a full LLM pipeline, from tokenizer training through pretraining, fine-tuning, RL and a chat engine.

The nanoGPT README says it itself: as of November 2025 nanoGPT is deprecated, and "it is very likely you meant to use/find nanochat instead". So this guide reads nanoGPT as the clean minimal reference, and nanochat as the real system.

## The big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **The config is the module's globals** | nanoGPT has no config library. A Python file assigns variables, `exec` runs it inside `train.py`, and the command line overrides them. | §01 |
| **Data is one flat stream** | A corpus becomes a `uint16` array. A batch is `B` random windows plus the same windows shifted by one. | §02, §03 |
| **Pre-norm residual blocks** | Every block is `x + attn(norm(x))` then `x + mlp(norm(x))`. Gradients flow along the residual path. | §04 |
| **Causal attention is the only mixer** | Tokens exchange information only in attention, with a triangular mask. nanochat swaps in RoPE, QK norm, GQA and sliding windows. | §05 |
| **Two parameter groups** | Weight decay only on matrices (`dim >= 2`). In nanochat: Muon for block matrices, AdamW for embeddings, head and scalars. | §07 |
| **Gradient accumulation** | Many micro-batches make one big batch. The loss is divided by the count, so gradients add up to the mean. | §08 |
| **Checkpoint everything** | Model, optimizer, config, iteration, data position. Resume must reproduce the run, not just the weights. | §09 |
| **The KV cache is the speedup that matters** | Naive sampling re-runs the whole prefix per token. The engine stores keys and values, so each step is one token. | §11, §12 |

<figure class="dg">
<svg viewBox="0 0 560 300" role="img" aria-label="One pipeline from raw text to chat: tokenizer, packed batches, GPT blocks with attention and MLP, loss and optimizer, then the inference engine. nanoGPT stops after sampling. nanochat continues to SFT and RL.">
<defs><marker id="ng00a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="ng00b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One pipeline, two repos</text>
<rect class="bxo" x="20" y="44" width="96" height="40" rx="5"/>
<text class="s" x="68" y="69" text-anchor="middle">text corpus</text>
<rect class="bxo" x="136" y="44" width="96" height="40" rx="5"/>
<text class="s" x="184" y="69" text-anchor="middle">tokenizer</text>
<rect class="bxo" x="252" y="44" width="96" height="40" rx="5"/>
<text class="s" x="300" y="69" text-anchor="middle">packed batch</text>
<rect class="bxa" x="368" y="44" width="172" height="40" rx="5"/>
<text class="s" x="454" y="69" text-anchor="middle">GPT blocks: attention + MLP</text>
<path class="ao" d="M116,64H136" marker-end="url(#ng00a)"/>
<path class="ao" d="M232,64H252" marker-end="url(#ng00a)"/>
<path class="ao" d="M348,64H368" marker-end="url(#ng00a)"/>
<rect class="bx" x="368" y="110" width="172" height="40" rx="5"/>
<text class="s" x="454" y="135" text-anchor="middle">logits, cross-entropy loss</text>
<path class="ao" d="M454,84V110" marker-end="url(#ng00a)"/>
<rect class="bx" x="368" y="176" width="172" height="40" rx="5"/>
<text class="s" x="454" y="201" text-anchor="middle">backward, optimizer step</text>
<path class="ao" d="M454,150V176" marker-end="url(#ng00a)"/>
<path class="ao" d="M368,196H60V232" marker-end="url(#ng00a)"/>
<text class="s m" x="70" y="222">repeat, or checkpoint</text>
<rect class="bxo" x="20" y="232" width="152" height="40" rx="5"/>
<text class="s" x="96" y="257" text-anchor="middle">sampling, naive loop</text>
<rect class="bxa" x="188" y="232" width="152" height="40" rx="5"/>
<text class="s" x="264" y="257" text-anchor="middle">engine with KV cache</text>
<rect class="bx" x="356" y="232" width="184" height="40" rx="5"/>
<text class="s" x="448" y="257" text-anchor="middle">SFT, RL, chat eval</text>
<path class="ao" d="M172,252H188" marker-end="url(#ng00b)"/>
<path class="ao" d="M340,252H356" marker-end="url(#ng00b)"/>
<text class="s m" x="20" y="292">nanoGPT covers the left and the naive sampler. nanochat covers all of it.</text>
</svg>
<figcaption>The same pipeline in both repos. The last box only exists in nanochat.</figcaption>
</figure>

## The system in one picture

```mermaid
flowchart TD
    A["Text and parquet shards"] --> B["Tokenizer: char, GPT-2 BPE or trained BPE"]
    B --> C["Token ids in flat files or parquet"]
    C --> D["Dataloader: random windows or best-fit packing"]
    D --> E["GPT: embeddings, blocks, head"]
    E --> F["Loss: cross entropy, mean or per token"]
    F --> G["Backward and optimizer"]
    G --> H["Checkpoint: model, optimizer, metadata"]
    H --> I["Base model"]
    I --> J["Engine: KV cache, batched rows, tool use"]
    I --> K["SFT: conversations with a loss mask"]
    K --> L["RL: sample, reward, advantage"]
    J --> M["Chat CLI and chat evaluation"]
    L --> M
```

## Life of one training step

1. The loop sets the learning rate for this iteration from the schedule (§07).
2. On an eval step it measures val loss or bpb and may save a checkpoint (§09, §10).
3. For each micro step it fetches a batch (§03), runs the forward pass (§04-§06) and calls `backward`, scaling the loss by 1/accum (§08).
4. The next batch is fetched during the backward pass, so the CPU and GPU work at the same time.
5. After the last micro step the gradients are clipped, the optimizer updates the weights (§07) and the gradients are zeroed.
6. Timing, tokens per second and MFU are logged.

## One main-loop step, as pseudocode

```python
lr = schedule(iter_num)
set_lr(optimizer, lr)

if iter_num % eval_interval == 0 and master:
    losses = estimate_loss()                 # no_grad, model.eval, mean over eval_iters
    if losses["val"] < best_val_loss or always_save:
        save_checkpoint(model, optimizer, config, iter_num)

for micro in range(grad_accum_steps):
    sync_grads = (micro == grad_accum_steps - 1)
    with autocast(dtype):
        logits, loss = model(X, Y)
        loss = loss / grad_accum_steps
    X, Y = get_batch("train")                # prefetch
    scaler.scale(loss).backward()           # all-reduce only when sync_grads

clip_grad_norm_(model.parameters(), grad_clip)
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad(set_to_none=True)
iter_num += 1
```

## Section map

| Section | Question it answers |
| - | - |
| §01 Entry points and configuration | How does a run start, and where do the settings come from? |
| §02 Tokenizer and data preparation | How does text become ids, and what is stored on disk? |
| §03 Data loading and packing | How does a batch get built, and why best-fit? |
| §04 Model core | What is inside one block? |
| §05 Causal self-attention | How do tokens look at each other, and how fast? |
| §06 The GPT container | How do ids become a loss, and how are weights loaded? |
| §07 Optimizers and schedules | How are updates computed and scaled? |
| §08 The training loop | In what order does everything happen? |
| §09 Checkpoints and distributed state | How does a run survive a restart, and how do ranks split? |
| §10 Evaluation and metrics | What numbers are reported, and what do they mean? |
| §11 Sampling | How does a model produce text, naively? |
| §12 The inference engine | How does a KV cache and batched rows make it fast? |
| §13 Speed and precision | Where do the milliseconds go, and what does FP8 change? |
| §14 Post-training | How does a base model become a chat model that uses tools? |
| §15 The full source tree | Where is everything? |

## Things that surprise readers

These are all visible in the code and are easy to get wrong from memory or from old summaries:

- nanoGPT is not GPT-2 exactly. It uses pre-norm blocks and a `bias` switch that defaults to `False` in `train.py`, while GPT-2 has biases everywhere (§04).
- nanoGPT ties the token embedding and the lm head; nanochat does not, and initializes the head at std 0.001 (§04, §06).
- nanochat has no positional embedding table at all. Position comes only from RoPE inside attention (§04, §05).
- The nanoGPT vocab size in training is 50304, not 50257: the GPT-2 vocab padded to a multiple of 64. Loading OpenAI weights uses 50257 exactly (§02, §06).
- nanochat's optimizer is not AdamW. It is `MuonAdamW`, a hybrid with a sharded, communication-overlapped step (§07).
- nanochat does not wrap the model in `DistributedDataParallel`. Gradient reduction happens inside the optimizer step (§07, §09).
- The KV cache layout in nanochat is `(layers, B, T, heads, head_dim)`, not the older FA2 `(layers, B, heads, T, head_dim)` (§12).
- The best-fit dataloader has 100% row utilization, yet still throws away about 35% of tokens by cropping at T=2048 (§03).
- `model.generate` in both repos is the slow path: no KV cache. The engine is the fast path (§11, §12).
- nanochat's logits are soft-capped with `15 * tanh(logits/15)` before the loss, so the loss never sees raw logits (§06).
- The attention in nanochat scales q and k by 1.2 after QK norm, and the RoPE rotates by `-theta`. Both are commented in the code as deliberate or as open questions (§05).

## Glossary

| Term | Meaning |
| - | - |
| **Token** | One integer id from the tokenizer's vocabulary. |
| **Logits** | Raw scores, one per vocabulary entry, before softmax. |
| **Cross-entropy** | `-log p(correct token)`, averaged over positions. |
| **bpb** | Bits per byte: loss normalized by the bytes of the target tokens, so it does not depend on the vocab. |
| **CORE** | A set of in-context-learning tasks, scored and centered by random baselines (DCLM). |
| **MFU** | Model FLOPs Utilization: achieved FLOPs per second divided by hardware peak. |
| **KV cache** | Stored keys and values of past tokens, so decode does not recompute them. |
| **Prefill / decode** | Processing the prompt once / producing one token at a time. |
| **GQA** | Grouped-query attention: fewer KV heads than query heads. |
| **RoPE** | Rotary position embedding: rotate q and k by an angle that depends on position. |
| **Muon** | An optimizer that orthogonalizes the momentum update for 2D matrices. |
| **ZeRO-2** | Sharding optimizer state (and gradients) across ranks. |
| **SFT / RL** | Supervised fine-tuning on conversations / reinforcement learning from a reward. |
| **GRPO** | Group relative policy optimization: compare samples of the same prompt against their group mean. |
| **BF16 / FP8** | Low-precision number formats used for faster matmuls. |
| **Meta device** | A PyTorch device where tensors have shapes and dtypes but no data. |
