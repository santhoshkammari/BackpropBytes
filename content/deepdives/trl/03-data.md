# 03. The data pipeline: chat templates, tokenization and packing

> Scope: `trl/data_utils.py`, `trl/chat_template_utils.py`, `trl/chat_templates/` (resources). Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    RAW["raw dataset row: messages / prompt / chosen+rejected / prompt+completion"] --> CONV{"is_conversational()?"}
    CONV -->|"no: plain text"| TOK["tokenizer(text)"]
    CONV -->|"yes"| TPL{"which chat template?"}
    TPL --> GTT["get_training_chat_template(): a training template if the model's own template is not safe"]
    TPL --> OWN["tokenizer's own template"]
    GTT --> APPLY["apply_chat_template(): render prompt, chosen, rejected, completion"]
    OWN --> APPLY
    APPLY --> PRE["split at the common prefix so the completion starts right after the prompt"]
    PRE --> TOK2["tokenize, assistant mask via generation markers"]
    TOK2 --> PACK{"packing?"}
    TOK["packing?"] --> PACK
    PACK -->|"bfd / bfd_split / wrapped"| EX["pack_dataset(): pyarrow tables, seq_lengths column"]
    PACK -->|"no"| OUT["trainer collator: pad, flush_left"]
    EX --> OUT
```

The data layer turns a dataset of conversations, prompts and preference pairs into tokenized, padded batches. It also decides which chat template is used, and it never silently drops the assistant's end-of-turn token.

## What this part does

TRL supports many dataset formats. Each trainer expects one of them:

| Format | Columns | Used by |
| - | - | - |
| Language modeling | `messages` (or `text`) | SFT |
| Prompt only | `prompt` | GRPO, RLOO, generation |
| Prompt + completion | `prompt`, `completion` | SFT, distillation |
| Preference | `prompt`, `chosen`, `rejected` | DPO, ORPO, CPO |
| Implicit-prompt preference | `chosen`, `rejected` | DPO |
| Unpaired preference | `prompt`, `completion`, `label` | KTO |

The code has to do the same work for all of them: detect the format, render the chat template, tokenize, keep the assistant's tokens for the loss mask, and optionally pack many short examples into one long sequence.

Input: Hugging Face `Dataset`/`DatasetDict`/`IterableDataset` rows with those columns.
Output: tokenized rows, and packed rows with `seq_lengths`, ready for a trainer's collator.

## File map

| Path | What it is |
| - | - |
| `trl/data_utils.py` | Format detection, chat-template application, tokenization, preference unpairing, prompt extraction, packing. |
| `trl/chat_template_utils.py` | Chat-template safety: clone a template, add response schemas, check tool calling, check prefix preservation, check the end-of-turn token, choose a training template, parse model output. |
| `trl/chat_templates/*.jinja` | Stored templates, about 180 files. Each model family has a base template and a `_training` variant with `{% generation %}` markers and fixed tool rendering. |

## How it works, step by step

### 1. Detecting the format

`is_conversational(example)` looks at the supported keys (`prompt`, `chosen`, `rejected`, `completion`, `messages`). It returns True when the first value is a list whose first element is a dict with a `role` key.

`is_conversational_from_value(example)` recognizes the older ShareGPT shape (`conversations` with `from`/`value`). `maybe_convert_to_chatml(example)` converts it in place: `from` → `role`, `value` → `content`, and renames `conversations` → `messages`.

### 2. Rendering the prompt and the answers

`apply_chat_template(example, processing_class, tools=None, **template_kwargs)` accepts exactly these key sets:

```python
{"messages"}                            # language modeling
{"prompt"}                              # prompt only
{"prompt", "completion"}                 # prompt-completion
{"prompt", "chosen", "rejected"}         # preference
{"chosen", "rejected"}                   # preference with implicit prompt
{"prompt", "completion", "label"}        # unpaired preference
```

Anything else raises `KeyError`. Then:

- `messages` → rendered whole, output key `text`.
- `prompt` → rendered alone. If the last role is `user` or `tool`, `add_generation_prompt=True`. If it is `assistant`, `continue_final_message=True`. Any other role is an error.
- `chosen` / `rejected` / `completion` → rendered together with the prompt (`example["prompt"] + example["chosen"]`), then the prompt part is cut off.

The cut is not a simple string removal. A template can render the prompt differently when a completion follows (for example, a reasoning model opens an empty think block only in the generation prompt). So the code takes the longest common prefix between the prompt alone and prompt+answer, and keeps only what follows:

```python
prompt = "".join(x for x, _ in takewhile(lambda x: x[0] == x[1], zip(prompt, prompt_chosen, strict=False)))
chosen = prompt_chosen[len(prompt):]
```

The same logic appears at the token level in `common_prefix_length(ids, other_ids)`.

`maybe_apply_chat_template()` is the wrapper: it applies the template only if the example is conversational, else returns the example unchanged.

### 3. Tokenizing

`_tokenize(processing_class, input, **kwargs)` handles one example:
- conversational input (a list of messages) → for VLM processors, `prepare_multimodal_messages()` first, then `processing_class.apply_chat_template(input, tokenize=True, return_dict=True, ...)`;
- plain string input → `processing_class(text=input)`;
- for VLM processors, which add a batch dimension even for one example, it unwraps `v[0]` from every output.

`prepare_multimodal_messages(messages, images)` normalizes content to a list of blocks (`{"type": "text", "text": ...}` / `{"type": "image"}`), inserts one image placeholder per image before the first user message, checks that the number of placeholders equals the number of images, then fills the placeholders with the image objects.

### 4. Preference helpers

- `unpair_preference_dataset(dataset)` turns one `chosen`/`rejected` row into two rows: `completion` = chosen or rejected, `label` = True or False. Other columns are duplicated.
- `maybe_unpair_preference_dataset()` does it only when both columns exist. KTO uses it.
- `extract_prompt(example)` finds the first index where chosen and rejected differ, and returns `prompt = chosen[:idx]`, `chosen[idx:]`, `rejected[idx:]`. It also drops a leading space before the prompt.
- `maybe_extract_prompt()` skips the extraction when the example already has a prompt of the same kind (conversational or not).

### 5. Packing

`pack_dataset(dataset, seq_length, strategy="bfd", map_kwargs=None)` switches the dataset to the Arrow format and maps a batched function over pyarrow tables. All columns must be lists of lists with identical offsets (`_check_if_columns_can_be_packed`).

| Strategy | What it does | Trade-off |
| - | - | - |
| `bfd` | Best Fit Decreasing: bin sequences into rows of `seq_length`, truncating sequences that are too long | Keeps every conversation whole, loses overflow tokens |
| `bfd_split` | Same, but splits long sequences into fragments | Keeps all tokens, may cut a conversation |
| `wrapped` | Flattens all tokens and cuts every `seq_length` | Fastest, ignores boundaries |

```mermaid
flowchart LR
    D["tokenized dataset"] --> Q{"packing strategy?"}
    Q -->|"none"| C["collator pads each batch"]
    Q -->|"bfd"| B["best fit decreasing: bin whole sequences, truncate the overflow"]
    Q -->|"bfd_split"| BS["best fit decreasing, but split long sequences into fragments"]
    Q -->|"wrapped"| W["flatten all tokens and cut every seq_length"]
    B --> A["pyarrow table plus a seq_lengths column"]
    BS --> A
    W --> A
    A --> T["trainer collator"]
    C --> T
```

The BFD algorithm (`_pack_bfd`):
1. Drop empty sequences, truncate or split long ones.
2. Sort sequences by length, descending.
3. Keep a segment tree (`_SegmentTree`) of the free spaces of open bins. `search(length)` returns the smallest free space that fits.
4. For each sequence: put it in the bin with exactly that space, or open a new bin. Update the tree.

The segment tree is the neat part: `add`, `remove` and `search` are O(log n), so packing does not go quadratic in the number of examples. The output gains a `seq_lengths` column (one list per row) so the collator can build `position_ids` that restart at each packed sequence.

`_pack_wrapped` is much simpler: flatten each column, then rebuild list arrays with offsets every `seq_length`.

### 6. Chat-template safety (`chat_template_utils.py`)

A chat template is a Jinja program shipped with the tokenizer. TRL cannot trust every template: some do not mark which tokens are the assistant's, some render the prompt differently when a tool message follows, some drop the assistant's end-of-turn token from the loss.

The checks:

| Function | Question it answers |
| - | - |
| `has_generation_markers(template)` | Does it contain `{% generation %}` (also `{%- generation -%}`)? These markers let the tokenizer return an assistant mask. |
| `supports_tool_calling(processing_class)` | Does rendering a user → assistant(tool_calls) → tool conversation keep the tool name, argument key, argument value and tool content? Templates that swallow any of them fail. |
| `is_chat_template_prefix_preserving(processing_class)` | Does appending a tool message leave the earlier tokens unchanged? Tool formatting is extracted by diffing tokenizations, which needs this. |
| `is_chat_template_stop_token_trained(...)` | Is the assistant's end-of-turn token inside the loss mask? |
| `get_chat_template_end_of_turn_token_id(...)` | Which token ends a turn for this template? |
| `get_training_chat_template(processing_class, require_prefix_preservation=True)` | Which template should training use? |

`get_training_chat_template()`:
1. If the template (dict → its `default` variant) matches a stored template (ignoring a trailing newline), replace it with the stored one.
2. If a stored `_training` variant exists for it, return that variant, even if the original has markers. The training variant fixes tool rendering and adds `{% generation %}`.
3. Otherwise, if the template already has generation markers (and is prefix-preserving when required), return `None`: no patch needed.
4. Otherwise return the matching training template, or `None` if the template is unknown.

`add_response_schema(processing_class)` gives the tokenizer a response parser. On Transformers ≥ 5.13 it sets a new-style `response_template`; older versions get the legacy `response_schema`. For VLM processors it is set on the inner tokenizer.

`parse_response(tokenizer, ids, prefix, tools=None)` turns generated token ids into a dict (`role`, `content`, `tool_calls`):
- it uses `prefix=` only when the tokenizer has a `response_template` and Transformers ≥ 5.13;
- it passes `tools=` only on Transformers ≥ 5.15 (arguments are typed with the tool's JSON schema);
- it strips a wrongly appended EOS token, normalizes `content`, validates `tool_calls` (`_validate_tool_calls` normalizes missing `arguments` to `{}`);
- on `ValueError`/`TypeError` it falls back to plain decoded text.

`clone_chat_template(model, tokenizer, source_tokenizer_path, resize_to_multiple_of=64)` copies a template from another model:
1. copy `chat_template`;
2. add the source's added tokens;
3. set EOS on the tokenizer, model config and generation config;
4. `resize_token_embeddings(new_num_tokens=len(tokenizer.vocab), pad_to_multiple_of=...)`;
5. add `<extra_id_N>` dummy tokens until the tokenizer size matches the embedding size;
6. raise if they still differ.

## Key data structures

| Structure | File | Notes |
| - | - | - |
| `DatasetType`, `IterableDatasetType` | `data_utils.py` | Type variables for Dataset/DatasetDict and streaming variants. |
| `_SegmentTree` | `data_utils.py` | `maxval`, `tree_size` (next power of 2), `tree`; `add(val)`, `remove(val)`, `search(val)` |
| Packed Arrow table | `pack_dataset()` | Same columns as the input, plus `seq_lengths` for `bfd`/`bfd_split` |
| Chat template | `chat_templates/*.jinja` | A Jinja string; the `_training` variants add `{% generation %}` markers |
| `ProcessingClassT` | `chat_template_utils.py` | Tokenizer or processor type variable |
| Parsed response dict | `parse_response()` | `{"role": "assistant", "content": str, "tool_calls": list?}` |

## Pseudocode

Packing with best fit decreasing, simplified from `_pack_bfd`:

```python
lengths = list_value_length(column0)                  # pyarrow
order = argsort(lengths, descending=True)
tree = SegmentTree(seq_length); tree.add(seq_length)  # free spaces of the open bins
bins = []
for length, idx in zip(lengths[order], order):
    space = tree.search(length)                      # smallest free space >= length
    if space < seq_length:
        b = bins_with_space[space].popleft()          # best fit
    else:
        b = {"ids": [], "length": 0}; bins.append(b)  # new bin
    b["ids"].append(idx); b["length"] += length
    if space < seq_length and not bins_with_space[space]:
        tree.remove(space)
    space -= length
    bins_with_space[space].append(b)
    if space:
        tree.add(space)
```

Template choice, simplified from `get_training_chat_template`:

```python
template = tokenizer.chat_template                  # dict -> ["default"]
template = STORED.get(template.removesuffix("\n"), template)   # normalize
if template in TRAINING_TEMPLATES:
    return TRAINING_TEMPLATES[template]             # always prefer the training variant
if has_generation_markers(template) and (not require_prefix or prefix_preserving(tokenizer)):
    return None                                    # already safe
return TRAINING_TEMPLATES.get(template)             # None if unknown
```

## Knobs

| Knob | Where | Meaning |
| - | - | - |
| `packing` / `max_length` | SFT and distillation configs | Whether to pack, and the packed length. |
| `packing_strategy` | configs | `bfd`, `bfd_split` or `wrapped`. |
| `chat_template_path` | most configs | Use a custom Jinja template instead of the tokenizer's. |
| `tools` | `apply_chat_template` | Tool schemas passed to the template. |
| `chat_template_kwargs` | dataset column | Per-example extra template arguments (e.g. `enable_thinking`). |
| `assistant_only_loss` | SFT config | Keep only assistant tokens in the loss, using `{% generation %}` masks. |
| `padding_side`, `pad_to_multiple_of` | `pad()` and collators | Where and how far to pad. |
| `resize_to_multiple_of` | `clone_chat_template` | Embedding size rounding. |

## How it connects

- **From the scripts (§01):** `ScriptArguments` names the dataset and the split; `DatasetMixtureConfig` builds the mixture.
- **To the trainers:** every trainer calls `maybe_apply_chat_template` / `maybe_extract_prompt` / `maybe_unpair_preference_dataset` before tokenizing, and `pack_dataset` when packing is on. SFT uses the training template plus assistant masks; DPO and KTO use the preference helpers; GRPO uses prompt-only rendering.
- **To generation (§10):** `parse_response` and the response schemas turn generated ids back into messages (tool calls included) for multi-turn environments.
- **To the kernels (§15):** packing produces `seq_lengths`, which the varlen attention paths consume.

## Not confirmed

- (not confirmed) The exact number of stored templates: the folder changes often. At this commit it holds about 180 `.jinja` files (base plus `_training` variants).
- (not confirmed) The full behavior of `get_training_chat_template` for every stored template family. Only the control flow and a few families were read.
- `common_prefix_length` and the string-level prefix cut solve the same problem at two levels. (not confirmed) Whether every trainer uses the token-level version.
