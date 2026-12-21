# Hugging Face Transformers, the whole system: a deep dive from the code

> Source: Transformers `main` at commit 810061e (`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`, 20 Dec 2026, version `5.28.0.dev0`). Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says "(not confirmed)".

## How this guide was made

1. We cloned the Transformers repo and measured every folder.
2. We cut the code into 14 subsystems.
3. One writer agent took each subsystem. It read the code in depth and wrote one section.
4. A 15th writer built the full source tree.
5. The sections are stitched here **whole**. Nothing is summarized or merged. Each section keeps its own diagrams, file map, pseudocode, knobs and open questions.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What Transformers is, in one line

Transformers is the Python library that defines model architectures, loads pretrained weights from the Hugging Face Hub, and gives them tokenizers, processors, generation, training and export tools.

## The 7 big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **One class per architecture, one base class** | Every model is a `PreTrainedModel` subclass. The base class owns config, devices, weight init, tying, saving and loading. A model folder only writes its layers. | §02, §06 |
| **Config-driven construction** | A JSON config says `model_type` and the dimensions. Classes are built from the config, not from hard-coded model names. | §01, §04 |
| **Lazy everything** | `import transformers` loads almost nothing. A name is imported on first touch. A model class is imported only when its mapping entry is used. | §01, §04 |
| **`from_pretrained` is a conversion, not a copy** | The checkpoint rarely matches the model layout. A converter pipeline reshapes, merges and splits tensors while loading them on the `meta` device. | §03 |
| **Attention is a pluggable function** | A model calls a registered function (`eager`, `sdpa`, `flash_attention_2`, `flex_attention`, ...) with a standard signature. The mask is built separately. | §05 |
| **`generate()` is a loop over processors and a cache** | The model produces logits. Logits processors change them. A sampler picks a token. A KV cache avoids recomputing the past. Stopping criteria end the loop. | §09, §10, §11 |
| **Tokenizers and processors are backends** | A tokenizer class picks a backend (`tokenizers`, SentencePiece, Python, Mistral). A processor composes a tokenizer with image, video and audio handlers. | §07, §08 |

## The system in one picture

```mermaid
flowchart TD
    U["Your Python code"] --> AUTO["Auto classes (§04)"]
    AUTO --> CFG["PreTrainedConfig from config.json (§01)"]
    AUTO --> CLS["Model class, e.g. Qwen3ForCausalLM (§06)"]
    CLS --> LOAD["from_pretrained: resolve, convert, load weights (§03)"]
    HUB["Hub or local checkpoint: safetensors shards"] --> LOAD
    LOAD --> MODEL["Model on device: embeddings, layers, attention (§02, §05)"]
    TOK["Tokenizer (§07) or Processor (§08)"] --> INPUTS["input_ids, attention_mask, pixel_values"]
    INPUTS --> GEN["generate() (§09)"]
    MODEL --> GEN
    GEN --> LOOP["decode loop: logits processors (§10), KV cache (§11)"]
    LOOP --> IDS["new token ids"]
    IDS --> DEC["tokenizer.decode()"]
    DEC --> TXT["text"]
    MODEL --> TRAIN["Trainer (§12)"]
    MODEL --> QUANT["quantizers and integrations (§13)"]
    GEN --> PIPE["pipeline() and CLI (§14)"]
    MODEL --> EXPORT["exporters: ONNX, ExecuTorch, OpenVINO (§14)"]
```

The library is layered. The bottom is PyTorch plus `huggingface_hub`. Above it sit the shared utilities and the config. Above that sit the model classes and the loading engine. The top layers are the user-facing tools: Auto classes, tokenizers, processors, `generate`, pipelines, Trainer and the CLI.

## Life of one request

This is the path of the most common user code:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
inputs = tokenizer("The capital of France is", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=8)
print(tokenizer.decode(output[0]))
```

1. **Tokenizer.** `AutoTokenizer.from_pretrained` reads `tokenizer_config.json` and picks a tokenizer class and its backend (§04, §07). `tokenizer(text)` runs the normalizer, the pre-tokenizer, the model and the post-processor, then pads and truncates. It returns a `BatchEncoding` with `input_ids` and `attention_mask` (§07).
2. **Model class.** `AutoModelForCausalLM.from_pretrained` first asks `AutoConfig` for a config. `config.model_type` (`"qwen3"`) selects `Qwen3ForCausalLM` from a lazy mapping (§04).
3. **Weights.** `Qwen3ForCausalLM.from_pretrained` resolves the checkpoint files, builds the model on the `meta` device, matches every checkpoint key to a parameter through a `WeightConverter`, materializes the tensors, ties the weights and reports missing or unexpected keys (§03).
4. **Generation.** `generate()` merges your kwargs into a `GenerationConfig`, prepares the attention mask and the cache, builds the logits processors and stopping criteria, then runs the decoding loop (§09, §10, §11).
5. **Forward.** At each step the model embeds the new token, runs every decoder layer, and each layer builds a mask and calls the attention function (§05, §06). The KV cache keeps the past keys and values (§11).
6. **Decode.** The tokenizer turns the ids back into text (§07).

## One step of the main loop

This is a simplified version of the sampling loop (`GenerationMixin._sample` in `generation/utils.py`):

```python
# Simplified. The real loop handles beams, assisted decoding, synced GPUs and streamers.
model_kwargs = generation_config.update(**model_kwargs)
this_peer_finished = False
while not this_peer_finished:
    # 1. Forward. The model reads only the new tokens when a cache is present.
    outputs = self(**model_inputs, return_dict=True)
    next_token_logits = outputs.logits[:, -1, :].clone()

    # 2. Processors and warpers change the scores.
    next_token_scores = logits_processor(input_ids, next_token_logits)
    next_token_scores = logits_warper(input_ids, next_token_scores)

    # 3. Pick one token per batch row.
    probs = nn.functional.softmax(next_token_scores, dim=-1)
    next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)

    # 4. Append and grow the cache.
    input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
    cache_position = cache_position[-1:] + 1
    model_kwargs = self._update_model_kwargs_for_generation(outputs, model_kwargs)

    # 5. Stop when every row is finished.
    if stopping_criteria(input_ids, scores):
        this_peer_finished = True
```

## The sections

| # | Section | What it answers |
| - | - | - |
| 00 | This overview | The whole system, the big ideas, the section map. |
| 01 | Entrypoints, lazy imports and configuration | What `import transformers` does, and how `PreTrainedConfig` works. |
| 02 | PreTrainedModel and the modeling core | The base class, `ModelOutput`, init and tying, the attention registry. |
| 03 | Loading a checkpoint | How `from_pretrained` turns shards into parameters with `WeightConverter`. |
| 04 | Auto classes and the model registry | How `model_type` becomes a class, lazily. |
| 05 | Attention, backends and masks | The attention function contract and how masks are built. |
| 06 | One model family end to end | Qwen3 and Qwen3-MoE, and modular files that generate modeling files. |
| 07 | Tokenizers | The backend classes, encode/decode, padding, chat templates. |
| 08 | Processors and multimodal inputs | Images, video, audio, and how they join text tokens. |
| 09 | Generation | The `generate()` orchestration and `GenerationConfig`. |
| 10 | Decoding strategies and continuous batching | Logits processors, stopping, assisted decoding, streamers, the continuous batching server. |
| 11 | KV caches | The cache and layer classes, and how generation picks one. |
| 12 | Training | Trainer, TrainingArguments, the loop, optimizers, losses. |
| 13 | Quantization and integrations | The quantizer lifecycle and the hardware/library integrations. |
| 14 | Pipelines, CLI, distributed, exporters and edges | The remaining user-facing and infrastructure parts. |
| 15 | The full source tree | Every important folder and file, with pointers back here. |

## Facts older posts get wrong

The library changed a lot in version 5. Each item below is a common stale claim.

- **"Transformers also runs TensorFlow and JAX."** No. v5 is PyTorch only. The TF and JAX code was removed.
- **"The config class is `PretrainedConfig`."** In v5 the class is `PreTrainedConfig` (`configuration_utils.py`).
- **"There is a slow tokenizer file and a fast one per model."** No. v5 has one `tokenization_<model>.py`. It picks a backend: `TokenizersBackend` (preferred), `SentencePieceBackend`, `PythonBackend` or `MistralCommonBackend` (§07).
- **"`encode_plus` is the way to encode."** It is deprecated. Call the tokenizer: `tokenizer(...)`.
- **"`apply_chat_template` returns input ids."** It returns a `BatchEncoding` in v5.
- **"Image processors take `use_fast=True`."** They take `backend="torchvision"` or `backend="pil"` (§08).
- **"Generation parameters live on `model.config`."** They live on `model.generation_config` (§09).
- **"The default KV cache is always `DynamicCache`."** The model can define its own default cache class (§11).
- **"Use `load_in_4bit=True`."** That argument is gone. Pass a `quantization_config` object (§13).
- **"`AutoModelWithLMHead` exists."** Removed. Use the task-specific Auto class for your task.
- **"Set `TRANSFORMERS_CACHE`."** Removed. Use `HF_HOME`.
- **"Weights can be saved as `pytorch_model.bin` by default."** Saving is safetensors only now, with 50 GB default shards. Old `.bin` checkpoints can still be loaded and converted (§03).
- **"The Trainer caches during training by default."** `use_cache` is set to `False` in the model config during training, unless you ask otherwise (§12).
- **"`special_tokens_map.json` is the place for special tokens."** v5 stores them in `tokenizer_config.json`.

## Glossary

- **Checkpoint**: the saved files of a trained model: `config.json` plus one or more weight shards (`*.safetensors`).
- **State dict**: a Python dict from parameter name to tensor.
- **Shard**: one file of a checkpoint that was split because it is large.
- **Meta device**: a fake PyTorch device that holds shapes and dtypes but no memory. The loader builds the model there first.
- **Auto class**: a factory such as `AutoModel` or `AutoTokenizer` that reads the config and picks the real class.
- **Lazy import**: a module that records names but imports the code only when a name is first used.
- **Tokenizer**: turns text into token ids and back. **Processor**: a tokenizer plus image, video or audio handling.
- **Logits processor**: a callable that changes the score vector before sampling (temperature, top-p, repetition penalty, ...).
- **Attention backend**: the implementation behind one attention call (eager, SDPA, Flash Attention, FlexAttention).
- **KV cache**: the stored keys and values of past tokens, so each new token costs one step instead of a full pass.
- **Modular file**: `modular_<model>.py`, the hand-written source that a converter expands into `modeling_<model>.py` (§06).
- **Quantization**: storing weights in fewer bits. A `HfQuantizer` hooks the loading path (§13).
- **Pipeline**: a task-level wrapper around a model, a tokenizer and pre/post-processing (§14).
- **Trainer**: the training and evaluation loop built on `TrainingArguments` and accelerate (§12).
