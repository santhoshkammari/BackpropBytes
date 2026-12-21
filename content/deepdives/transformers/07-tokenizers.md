# 07. Tokenizers: slow, fast and everything around them

> Scope: `src/transformers/tokenization_utils_base.py`, `src/transformers/tokenization_python.py`, `src/transformers/tokenization_utils_tokenizers.py`, `src/transformers/tokenization_utils_sentencepiece.py`, `src/transformers/tokenization_mistral_common.py`, `src/transformers/convert_slow_tokenizer.py`, `src/transformers/convert_slow_tokenizers_checkpoints_to_fast.py`, `src/transformers/models/llama/tokenization_llama.py`, `src/transformers/models/bert/tokenization_bert.py`, `src/transformers/models/bert/tokenization_bert_legacy.py`, and the tokenizer selection code in `src/transformers/models/auto/tokenization_auto.py`. Source: Transformers commit 810061e.

## In one picture

```mermaid
flowchart TD
  A["Text, chat messages, or saved files"] --> B["AutoTokenizer.from_pretrained"]
  B --> C{"Which backend?"}
  C --> D["TokenizersBackend (Rust tokenizers)"]
  C --> E["PythonBackend (pure Python)"]
  C --> F["SentencePieceBackend"]
  C --> G["MistralCommonBackend"]
  D --> H["PreTrainedTokenizerBase.__call__"]
  E --> H
  F --> H
  G --> H
  H --> I["_encode_plus"]
  I --> J["BatchEncoding"]
  J --> K["input_ids, attention_mask, token_type_ids"]
  K --> L["Model forward pass"]
```

A tokenizer turns text into numbers, and numbers back into text. This section follows that path in the code. You will see the class stack, the four backends, one full call, padding and truncation, special and added tokens, save and load, chat templates, and the slow-to-fast conversion scripts. One fact to start with: "fast" no longer means a separate class family. At this commit, "fast" means the `TokenizersBackend` class, which wraps the Rust `tokenizers` library.

## What this part does

A model sees integer ids, not words. The tokenizer is the bridge. It splits text into tokens, maps each token to an id, adds the special tokens the model expects, and builds the side tensors the model needs, such as an attention mask.

The subsystem has five jobs:

1. **Define the interface.** `PreTrainedTokenizerBase` in `tokenization_utils_base.py` owns the public API: `__call__`, `pad`, `decode`, `save_pretrained`, `from_pretrained`, `apply_chat_template`, and the special token attributes.
2. **Provide a backend.** Each backend implements `_encode_plus` and the vocabulary methods. The backends are `TokenizersBackend`, `PythonBackend`, `SentencePieceBackend`, and `MistralCommonBackend`.
3. **Package the output.** `BatchEncoding` holds `input_ids`, `attention_mask`, `token_type_ids`, and optional fields. It can convert lists to PyTorch or NumPy tensors.
4. **Persist the state.** `save_pretrained` writes `tokenizer_config.json`, the vocabulary files, and, when a chat template exists, `chat_template.jinja`. `from_pretrained` reads them back.
5. **Convert old tokenizers.** `convert_slow_tokenizer.py` rebuilds a Rust tokenizer from an old vocabulary file.

What goes in: a string, a list of strings, a pair of strings, a batch, or a chat conversation. What comes out: a `BatchEncoding` with ids and masks, ready for the model.

The real entry points are `AutoTokenizer.from_pretrained` in `models/auto/tokenization_auto.py`, `PreTrainedTokenizerBase.__call__` in `tokenization_utils_base.py`, and `PreTrainedTokenizerBase.apply_chat_template`.

## File map

| path | what it does |
| --- | --- |
| `src/transformers/tokenization_utils_base.py` | The root class `PreTrainedTokenizerBase`, `BatchEncoding`, the `AddedToken` import (with a local fallback), `TruncationStrategy`, padding/truncation logic, save/load, chat templates. |
| `src/transformers/tokenization_python.py` | `PythonBackend` (the "slow" backend), `Trie` and `ExtensionsTrie`, `prepare_for_model`, `truncate_sequences`. Alias `PreTrainedTokenizer = PythonBackend`. |
| `src/transformers/tokenization_utils_tokenizers.py` | `TokenizersBackend` (the "fast" backend), wrapping the Rust `tokenizers` library. Alias `PreTrainedTokenizerFast = TokenizersBackend`. |
| `src/transformers/tokenization_utils_sentencepiece.py` | `SentencePieceBackend`, a `PythonBackend` that loads a `tokenizer.model` with the `sentencepiece` library. |
| `src/transformers/tokenization_mistral_common.py` | `MistralCommonBackend`, a wrapper around `mistral_common`, and the `MistralTokenizerType` enum. |
| `src/transformers/convert_slow_tokenizer.py` | Converter classes that rebuild a Rust tokenizer from a slow one: `Converter`, `SpmConverter`, `LlamaConverter`, `TikTokenConverter`, and `SLOW_TO_FAST_CONVERTERS`. |
| `src/transformers/convert_slow_tokenizers_checkpoints_to_fast.py` | A command line script that converts saved checkpoints and keeps only `tokenizer.json`. |
| `src/transformers/models/llama/tokenization_llama.py` | `LlamaTokenizer`, a `TokenizersBackend` built on a byte-level BPE model. |
| `src/transformers/models/bert/tokenization_bert.py` | `BertTokenizer`, a `TokenizersBackend` built on a WordPiece model. |
| `src/transformers/models/bert/tokenization_bert_legacy.py` | `BertTokenizerLegacy(PreTrainedTokenizer)`, where `PreTrainedTokenizer` is the `PythonBackend` alias, with `BasicTokenizer` and `WordpieceTokenizer`. |
| `src/transformers/models/auto/tokenization_auto.py` | `AutoTokenizer` and the rules that choose a backend. |
| `docs/source/en/fast_tokenizers.md` | The documentation map of the subsystem. |

## How it works, step by step

### The class stack

At this commit the stack has one root and four backend classes. The root is `PreTrainedTokenizerBase(PushToHubMixin)` in `tokenization_utils_base.py:977`. Its docstring says "Base class for all tokenizer backends." It owns the shared API and the shared state:

- `SPECIAL_TOKENS_ATTRIBUTES = ["bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"]`
- `model_input_names`, `padding_side`, `truncation_side`
- the special token map, `init_kwargs`, `model_max_length`, `chat_template`, and `backend`

One may look for a `SpecialTokensMixin` class below the base. That class does not exist at this commit. The code comments say so directly: line 993 reads "Special tokens support (moved from SpecialTokensMixin)", and line 1123 reads "Special tokens API (moved from SpecialTokensMixin)". So the special token logic now lives inside `PreTrainedTokenizerBase` itself.

The four backend classes are:

- `TokenizersBackend(PreTrainedTokenizerBase)` in `tokenization_utils_tokenizers.py:87`. It is the "fast" path. `PreTrainedTokenizerFast = TokenizersBackend` at line 1620.
- `PythonBackend(PreTrainedTokenizerBase)` in `tokenization_python.py:405`. It is the "slow" path. `PreTrainedTokenizer = PythonBackend` at line 1431.
- `SentencePieceBackend(PreTrainedTokenizer)` in `tokenization_utils_sentencepiece.py:45`. Since `PreTrainedTokenizer` is `PythonBackend`, this is a Python backend with a SentencePiece model inside.
- `MistralCommonBackend(PreTrainedTokenizerBase)` in `tokenization_mistral_common.py:194`. It wraps the external `mistral_common` library.

The base class also sets the contract: `_encode_plus` at line 2588 raises `NotImplementedError`. Every backend must override it.

### The four backends

**`TokenizersBackend`** holds a Rust `tokenizers.Tokenizer` in `self._tokenizer`. Its `__init__` (line 384) accepts a ready tokenizer object, a `tokenizer.json` file, a GGUF file, or a raw vocabulary plus merges. It sets `backend = "tokenizers"` (line 469) and `is_fast` returns `True` (line 548). Many model tokenizer classes subclass it. `LlamaTokenizer` and `BertTokenizer` are examples in scope.

**`PythonBackend`** is pure Python. It keeps `tokens_trie`, `_added_tokens_decoder`, and `_added_tokens_encoder`. It sets `backend = "custom"` (line 445) and `is_fast` returns `False` (line 459). It implements the old style pipeline: `tokenize`, `convert_tokens_to_ids`, `prepare_for_model`, `truncate_sequences`, `build_inputs_with_special_tokens`, and `pad`.

**`SentencePieceBackend`** loads a `tokenizer.model` with `spm.SentencePieceProcessor` (line 75) and sets `backend = "sentencepiece"` (line 71). It then calls `PythonBackend.__init__`, so it inherits the Python encode path. It also calls `_update_trie` (line 97).

**`MistralCommonBackend`** wraps `mistral_common` and sets `backend = "mistral_common"` (line 305). It subclasses the base directly, not a Python backend. Its docstring lists the differences: no sequence pairs, no `is_split_into_words`, and no new tokens. Its `_encode_plus` (line 722) and `apply_chat_template` (line 1038) are its own.

### How a model tokenizer is chosen

`AutoTokenizer.from_pretrained` is at `models/auto/tokenization_auto.py:686`. The first rule is blunt: it pops `use_fast` and ignores it. The comment at line 759 says "V5: Always use fast tokenizers, ignore use_fast parameter".

After that, the code tries rules in order:

1. `mistral_format=True` forces `MistralCommonBackend` (line 767).
2. An explicit `tokenizer_type` selects a class from `TOKENIZER_MAPPING_NAMES` (line 783).
3. A GGUF file builds the config from GGUF metadata (line 799).
4. Otherwise the config comes from `AutoConfig.from_pretrained` (line 814).
5. A repo id in `MODEL_IDS_TO_TOKENIZERS_BACKEND` forces `TokenizersBackend` (line 845). This list includes patterns like `"deepseek-ai/deepseek-r1-distill-llama-*"`.
6. A hub that declares `LlamaTokenizer` but ships a ByteLevel `tokenizer.json` gets `TokenizersBackend` (line 856). `MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS` excludes model types where the hub declaration is known to be wrong.
7. If `tokenizer_config.json` names a class, that class wins (line 984). One exception: if it resolves to `PythonBackend`, the code swaps in `TokenizersBackend` (line 989).
8. Next it uses `config.tokenizer_class` (line 996).
9. Finally it uses `TOKENIZER_MAPPING.get(type(config), TokenizersBackend)` (line 1017).

For Mistral model types, the code uses `MistralCommonBackend` only when `_use_mistral_format` returns true (line 1019). That helper (line 483) checks that `mistral-common` is installed and that a `tekken.json` file exists.

So the answer to "which one is fast now" is: `TokenizersBackend` is the fast one, and `AutoTokenizer` prefers it almost everywhere.

### One call from text to ids: `__call__`

`PreTrainedTokenizerBase.__call__` is at `tokenization_utils_base.py:2463`. It is the main public method. The steps are:

1. Collect all arguments into `all_kwargs`. Merge `tokenizer_kwargs` first, then the extra `kwargs`, so explicit parameters win (lines 2514-2539).
2. Raise `ValueError` if both `text` and `text_target` are missing (line 2540).
3. Call `_get_padding_truncation_strategies` and get back `padding_strategy`, `truncation_strategy`, `max_length`, and the remaining kwargs (line 2543).
4. If `text` is given, switch to input mode when the subclass has `_switch_to_input_mode`, then call `self._encode_plus(...)` (line 2557).
5. If `text_target` is given, switch to target mode, call `_encode_plus` again, and switch back (lines 2565-2578).
6. If both were given, store the target ids under `encodings["labels"]` and return the input encoding (line 2585).

There is no `_call_one`, `encode_plus`, or `batch_encode_plus` method at this commit. The base `__call__` calls `_encode_plus` directly, and each backend handles batching inside it. `BatchEncoding`'s docstring still mentions the old names, but the methods are gone.

### Padding and truncation strategies

`_get_padding_truncation_strategies` is at `tokenization_utils_base.py:2381`. It converts friendly flags into the two enums.

- If only `max_length` is set, truncation turns on (`longest_first`). This is backward compatibility (line 2390).
- `padding=True` becomes `PaddingStrategy.LONGEST` (line 2404).
- A padding string becomes `PaddingStrategy(padding)` (line 2406).
- `truncation=True` becomes `TruncationStrategy.LONGEST_FIRST` (line 2416).
- If `max_length` is `None` and `model_max_length` is a real number, that value is used (lines 2426-2437). If `model_max_length` is larger than `LARGE_INTEGER`, the strategy is turned off.
- Padding without a pad token raises `ValueError` (line 2440).
- Truncation plus padding plus `pad_to_multiple_of` raises if `max_length` is not a multiple (line 2448).

`PaddingStrategy` and `TensorType` live in `src/transformers/utils/generic.py` (classes at lines 721 and 732). `TruncationStrategy` lives in `tokenization_utils_base.py:169` and has `ONLY_FIRST`, `ONLY_SECOND`, `LONGEST_FIRST`, and `DO_NOT_TRUNCATE`.

The actual padding happens in `PreTrainedTokenizerBase.pad` (line 2613) and `_pad` (line 2803). `pad` normalizes a list of dicts into a dict of lists, sends every field through `_pad`, and returns a new `BatchEncoding`. It also keeps a 4D attention mask aside and stacks it at the end (line 2700). `_pad` pads one field. On the right it appends `pad_token_id` and mask `0`. On the left it prepends them. It also pads `token_type_ids` with `pad_token_type_id` and `special_tokens_mask` with `1`.

### The Rust path: `TokenizersBackend._encode_plus`

`TokenizersBackend._encode_plus` is at `tokenization_utils_tokenizers.py:1012`. It does the work of the old `_call_one` and `_batch_encode_plus` in one function.

```mermaid
flowchart TD
  A["__call__"] --> B["_get_padding_truncation_strategies"]
  B --> C["TokenizersBackend._encode_plus"]
  C --> D["Validate text and detect batch"]
  D --> E["set_truncation_and_padding"]
  E --> F["self._tokenizer.encode_batch"]
  F --> G["List of Encoding objects"]
  G --> H["_convert_encoding"]
  H --> I["Stack list of dicts into dict of lists"]
  I --> J["BatchEncoding with tensor_type"]
```

1. **Validate.** The local function `_is_valid_text_input` accepts a string, a list of strings, or a list of lists of strings. Bad input raises `ValueError` (line 1056).
2. **Detect a batch.** With `is_split_into_words`, a batch is a list of lists. Without it, a batch is any list or tuple (line 1069).
3. **Check batch pairs.** A string `text_pair` for a batch raises `TypeError`. A length mismatch raises `ValueError` (lines 1076-1085).
4. **Set the backend state.** `set_truncation_and_padding` (line 937) reads the current Rust settings, then calls `no_truncation`/`enable_truncation` and `no_padding`/`enable_padding` only when the settings differ.
5. **Handle special modes.** `split_special_tokens` sets `self._tokenizer.encode_special_tokens` (line 1110). If `sanitize_control_tokens` is set, the code uses `encode_marked_chat` and returns `self.pad(...)` early (line 1113).
6. **Encode.** `self._tokenizer.encode_batch(batch_text_or_text_pairs, add_special_tokens=..., is_pretokenized=...)` returns a list of Rust `Encoding` objects (line 1131).
7. **Convert.** `_convert_encoding` (line 816) turns each encoding into a dict of lists: `input_ids`, `token_type_ids`, `attention_mask`, `special_tokens_mask`, `offset_mapping`, and `length`, depending on the flags. It expands overflowing tokens into extra rows.
8. **Stack.** The list of dicts becomes a dict of lists (line 1153). If overflowing tokens were requested, `overflow_to_sample_mapping` is added.
9. **Wrap.** `BatchEncoding(sanitized_tokens, sanitized_encodings, tensor_type=return_tensors)` is returned (line 1169). For a single input with no tensors and no overflow, the batch dimension is removed (line 1172).

The Rust path never calls `build_inputs_with_special_tokens`. The post-processor inside `tokenizer.json` adds the special tokens.

### The Python path: `PythonBackend._encode_plus`

`PythonBackend._encode_plus` is at `tokenization_python.py:707`.

```mermaid
flowchart TD
  A["PythonBackend._encode_plus"] --> B["get_input_ids"]
  B --> C["tokenize then convert_tokens_to_ids"]
  C --> D["prepare_for_model"]
  D --> E["_get_padding_truncation_strategies"]
  E --> F{"Sequence too long?"}
  F --> G["truncate_sequences"]
  F --> H["Keep ids"]
  G --> I["build_inputs_with_special_tokens"]
  H --> I
  I --> J["create_token_type_ids_from_sequences"]
  J --> K["pad or _pad"]
  K --> L["BatchEncoding"]
```

For a batch, it loops over each item and calls itself with `PaddingStrategy.DO_NOT_PAD` (line 766). It collects the results into `batch_outputs`, pads the whole batch once with `self.pad` (line 795), and returns `BatchEncoding(batch_outputs, tensor_type=return_tensors)`.

For one item, the local function `get_input_ids` (line 807) does the core work:

- A string goes through `self.tokenize(text)` and then `self.convert_tokens_to_ids(...)`.
- A list of ints is already ids.
- A list of strings is either pretokenized text or, with `is_split_into_words`, a list of words.

Then `prepare_for_model` (line 1128) takes over:

1. Call `_get_padding_truncation_strategies` again (line 1157).
2. Compute `total_len = len(ids) + len(pair_ids) + num_special_tokens_to_add(pair)` (line 1187).
3. If the sequence is too long, call `truncate_sequences` (line 1191).
4. Call `build_inputs_with_special_tokens(ids, pair_ids)` (line 1201) and `create_token_type_ids_from_sequences(ids, pair_ids)` (line 1202).
5. Build the output dict with `input_ids`, optional `token_type_ids`, optional `special_tokens_mask`, and optional overflow fields (lines 1208-1217).
6. Warn if the sequence is longer than `max_length` (line 1220).
7. Pad with `self.pad` when needed (line 1224).
8. Return `BatchEncoding(encoded_inputs, tensor_type=return_tensors, prepend_batch_axis=prepend_batch_axis)` (line 1236).

`truncate_sequences` (line 1238) handles the three strategies. For `ONLY_FIRST`, or `LONGEST_FIRST` with no pair, it removes tokens from one side and keeps a `stride` window as overflowing tokens. For `LONGEST_FIRST` with a pair, it removes from the longer sequence first and logs a warning that overflow is not returned. For `ONLY_SECOND`, it removes from the pair only.

### Special tokens

Special tokens are named attributes: `bos_token`, `eos_token`, `unk_token`, `sep_token`, `pad_token`, `cls_token`, and `mask_token`. They live in `self._special_tokens_map` (line 1023). Extra model-specific tokens live in `self._extra_special_tokens`.

`__getattr__` (line 1319) and `__setattr__` (line 1295) make `tokenizer.bos_token` work. The `_id` values are not stored. When you read `bos_token_id`, `__getattr__` converts the token to an id (line 1332). The classes are:

- `add_special_tokens` (line 1124) adds a dict of tokens.
- `add_tokens` (line 1229) adds normal tokens.
- `_add_tokens` (line 1288) is the hook each backend overrides.
- `special_tokens_map` (line 1382) returns name to token.
- `all_special_tokens` (line 1404) and `all_special_ids` (line 1433) flatten the map.
- `get_special_tokens_mask` (line 1349) returns `1` for special positions.
- `build_inputs_with_special_tokens` is the model-specific hook. The default is in `tokenization_python.py:872`.

In `TokenizersBackend`, special tokens are also inserted into the Rust tokenizer. Its `__init__` iterates `self._special_tokens_map` and adds any token that is missing (line 498). It also updates the post-processor with `update_post_processor` (line 668).

### Added tokens and the vocabulary

An added token is a token that is not in the base vocabulary. `AddedToken` stores `content`, `lstrip`, `rstrip`, `single_word`, `normalized`, and `special`.

- `PythonBackend` keeps `_added_tokens_decoder` (id to token) and `_added_tokens_encoder` (token to id). After any change, `_update_trie` (line 599) rebuilds `tokens_trie`. `tokenize` (line 630) uses the trie to split the text so added tokens stay whole (line 649).
- `TokenizersBackend` forwards to the Rust tokenizer: `_add_tokens` calls `add_special_tokens` or `add_tokens` (line 872).

The vocabulary API is shared: `vocab_size` (base line 1476), `get_vocab` (line 1482), `convert_tokens_to_ids` (line 1494), `convert_ids_to_tokens` (line 1510), and `__len__` (line 1472). `PythonBackend` overrides `__len__` (line 504) and `_update_total_vocab_size` (line 513). `TokenizersBackend` overrides `vocab_size`, `get_vocab`, `convert_ids_to_tokens`, and `_convert_token_to_id_with_added_voc`.

A `Trie` (line 46) is a prefix tree. `ExtensionsTrie` (line 281) adds `extensions(prefix)` to find all tokens that start with a prefix. Generation also uses `ExtensionsTrie` for token healing (`generation/utils.py:3091`).

### Save and load

The file names are constants in `tokenization_utils_base.py:160-165`:

- `SPECIAL_TOKENS_MAP_FILE = "special_tokens_map.json"`
- `ADDED_TOKENS_FILE = "added_tokens.json"`
- `TOKENIZER_CONFIG_FILE = "tokenizer_config.json"`
- `FULL_TOKENIZER_FILE = "tokenizer.json"`

Chat templates are separate. `utils/hub.py:68-69` defines `CHAT_TEMPLATE_FILE = "chat_template.jinja"` and `CHAT_TEMPLATE_DIR = "additional_chat_templates"`.

`save_pretrained` (line 2017) does this:

1. Copy `init_kwargs` into `tokenizer_config`.
2. Add the special tokens map, `model_max_length`, and extra special tokens.
3. Call `save_chat_templates` (line 2099). `save_jinja_files` defaults to `True` (line 2098), so templates are written as raw `.jinja` files.
4. Serialize `added_tokens_decoder`. For `TokenizersBackend`, this key is removed again (line 2127).
5. Set `tokenizer_class`. A trailing "Fast" is removed when the tokenizer can save a slow version (line 2132).
6. Write `tokenizer_config.json`.
7. Call `_save_pretrained` (line 2182). The base version writes `added_tokens.json` and the vocabulary files. `TokenizersBackend._save_pretrained` (line 1233) also writes `tokenizer.json`.

`from_pretrained` (line 1527) resolves the revision once, collects the files, and calls `_from_pretrained` (line 1793). The loader then:

- Reads `tokenizer_config.json`.
- Reads `chat_template.jinja` and every `additional_chat_templates/*.jinja`. These files take priority over the config (line 1824).
- Reads `special_tokens_map.json` only when `added_tokens_decoder` is absent (line 1902). That is the legacy path.
- Reads `added_tokens.json` as legacy, and `tokenizer.json` added tokens for fast-to-slow conversion (lines 1928-1954).
- Calls `convert_to_native_format` (line 1970), a class hook that extracts vocab and merges for the backend.
- Calls `cls(*init_inputs, **init_kwargs)` (line 1973).

### Chat templates

A chat template is a Jinja template that turns a list of messages with `role` and `content` keys into text. `apply_chat_template` (line 3044) is the entry point. Its arguments include `conversation`, `tools`, `documents`, `chat_template`, `add_generation_prompt`, `continue_final_message`, `tokenize`, `padding`, `truncation`, `max_length`, `return_tensors`, and `return_dict`.

`get_chat_template` (line 3348) picks the template: the explicit argument, a named entry in a dict, or the default. `save_chat_templates` (line 3402) writes the `.jinja` files. `parse_response` (line 3460) and `get_response_parser` (line 3555) read a model reply back into a structured form.

`MistralCommonBackend` overrides `apply_chat_template` (line 1038). Multimodal details, such as images inside chat messages, belong to §08.

### Converting a slow tokenizer to a fast one

Old checkpoints often ship only a vocabulary file: `vocab.txt`, `merges.txt`, or `tokenizer.model`. The Rust tokenizer needs a full pipeline: normalizer, pre-tokenizer, model, post-processor, decoder. `convert_slow_tokenizer.py` builds that pipeline.

- `Converter` (line 187) is the base class.
- `SpmConverter` (line 601) reads a SentencePiece protobuf and extracts the vocabulary and merges. `build_tokenizer_from_spm_proto` (line 607) builds a tokenizer when no model class exists.
- `LlamaConverter(SpmConverter)` (line 1637) adds byte fallback and a Metaspace decoder.
- `TikTokenConverter` (line 1954) converts tiktoken vocabulary files.
- `SLOW_TO_FAST_CONVERTERS` (line 2035) maps class names to converters. For example, `"BertTokenizer": BertConverter`, `"LlamaTokenizer": LlamaConverter`, and `"Qwen2Tokenizer": Qwen2Converter`.
- `convert_slow_tokenizer(transformer_tokenizer, from_tiktoken=False)` (line 2095) looks up the class name and calls `converter_class(transformer_tokenizer).converted()`.

`convert_slow_tokenizers_checkpoints_to_fast.py` is the batch tool around this. It builds `TOKENIZER_CLASSES` from the converter map (line 31), loads each checkpoint with `from_pretrained`, saves it with `legacy_format=False` (line 110), and deletes every file except `tokenizer.json` (line 116). Its CLI flags are `--dump_path`, `--tokenizer_name`, `--checkpoint_name`, and `--force_download` (lines 121-147).

### Training a tokenizer

`TokenizersBackend.train_new_from_iterator` (line 1250) trains a new vocabulary on a corpus, keeping the current pipeline.

1. Serialize the current tokenizer with `self._tokenizer.to_str()` (line 1284).
2. Remove `added_tokens` and `post_processor`, because they refer to old ids.
3. Clear the model vocabulary. The code supports BPE, Unigram, WordLevel, and WordPiece (lines 1292-1309).
4. Rebuild a tokenizer from the cleaned JSON (line 1318).
5. Collect the special tokens from the old added tokens (line 1321).
6. Pick the trainer with `MODEL_TO_TRAINER_MAPPING` (line 1361).
7. Call `tokenizer.train_from_iterator(text_iterator, length=length, trainer=trainer)` (line 1363).
8. Fix the post-processor ids if a post-processor existed (line 1365).

## Key data structures

### `BatchEncoding` (`tokenization_utils_base.py:210`)

| field | type | meaning |
| --- | --- | --- |
| `data` | `dict[str, Any]` | The encoded fields: `input_ids`, `attention_mask`, and so on. |
| `_encodings` | `list[EncodingFast] or None` | The Rust encodings, when the backend is fast. |
| `_n_sequences` | `int or None` | 1 for one sequence, 2 for a pair, `None` if unknown. |

Constructor arguments: `data`, `encoding`, `tensor_type`, `prepend_batch_axis`, and `n_sequences`.

Main methods: `convert_to_tensors` (line 680), `to` (line 774), `tokens`, `word_ids`, `sequence_ids`, `token_to_word`, `word_to_tokens`, `char_to_token`, `word_to_chars`, and `char_to_word`. The mapping methods need `_encodings`, so they raise for Python tokenizers.

### `AddedToken`

`AddedToken` comes from the Rust `tokenizers` library. `tokenization_utils_base.py` imports it at line 113. When `tokenizers` is not installed, the file defines a fallback dataclass at line 117 with the same fields.

| field | type | meaning |
| --- | --- | --- |
| `content` | `str` | The token text. |
| `lstrip` | `bool` | Strip spaces on the left. |
| `rstrip` | `bool` | Strip spaces on the right. |
| `single_word` | `bool` | Match only as a whole word. |
| `normalized` | `bool` | Apply the normalizer to this token. Defaults to `not special`. |
| `special` | `bool` | Treat it as a special token. |

### `Trie` (`tokenization_python.py:46`)

| field | type | meaning |
| --- | --- | --- |
| `data` | `dict` | Nested dicts, one per character of each token. |
| `_tokens` | `set[str]` | All tokens stored in the tree. |

Methods: `add(word)`, `split(text)`, and `cut_text(text, offsets)`.

### The strategy enums

| enum | location | values |
| --- | --- | --- |
| `PaddingStrategy` | `utils/generic.py:721` | `LONGEST`, `MAX_LENGTH`, `DO_NOT_PAD` |
| `TensorType` | `utils/generic.py:732` | `PYTORCH` ("pt"), `NUMPY` ("np"), `MLX` ("mlx") |
| `TruncationStrategy` | `tokenization_utils_base.py:169` | `ONLY_FIRST`, `ONLY_SECOND`, `LONGEST_FIRST`, `DO_NOT_TRUNCATE` |

## Pseudocode

The first block is a simplified version of the fast path, from `TokenizersBackend._encode_plus`.

```python
# Simplified. Real code: tokenization_utils_tokenizers.py:1012
def _encode_plus(self, text, text_pair=None, padding_strategy=DO_NOT_PAD,
                 truncation_strategy=DO_NOT_TRUNCATE, max_length=None,
                 return_tensors=None, **flags):
    check_text_is_str_or_list_of_str(text)
    is_batched = isinstance(text, (list, tuple)) and not is_split_into_words

    if is_batched:
        batch = list(zip(text, text_pair)) if text_pair else text
    else:
        batch = [(text, text_pair)] if text_pair else [text]

    # Push the requested settings into the Rust tokenizer, only if changed.
    set_truncation_and_padding(padding_strategy, truncation_strategy,
                               max_length, stride, pad_to_multiple_of, padding_side)

    # One Rust call for the whole batch.
    encodings = self._tokenizer.encode_batch(batch,
                                            add_special_tokens=add_special_tokens)

    rows = [self._convert_encoding(e, return_attention_mask=...,
                                  return_token_type_ids=...) for e in encodings]

    # list[dict] -> dict[list]
    stacked = {key: [row[key] for row in rows] for key in rows[0]}

    out = BatchEncoding(stacked, encodings, tensor_type=return_tensors)
    if not is_batched and return_tensors is None:
        out = remove_batch_dimension(out)
    return out
```

The second block is a simplified version of `PythonBackend.prepare_for_model`.

```python
# Simplified. Real code: tokenization_python.py:1128
def prepare_for_model(self, ids, pair_ids=None, add_special_tokens=True,
                      padding=False, truncation=False, max_length=None,
                      stride=0, return_tensors=None, **flags):
    padding_strategy, truncation_strategy, max_length, _ = \
        self._get_padding_truncation_strategies(padding, truncation, max_length)

    pair = pair_ids is not None
    num_special = self.num_special_tokens_to_add(pair) if add_special_tokens else 0
    total_len = len(ids) + len(pair_ids or []) + num_special

    overflow = []
    if truncation_strategy != DO_NOT_TRUNCATE and max_length and total_len > max_length:
        ids, pair_ids, overflow = self.truncate_sequences(
            ids, pair_ids, num_tokens_to_remove=total_len - max_length,
            truncation_strategy=truncation_strategy, stride=stride)

    if add_special_tokens:
        sequence = self.build_inputs_with_special_tokens(ids, pair_ids)
        token_type_ids = self.create_token_type_ids_from_sequences(ids, pair_ids)
    else:
        sequence = ids + (pair_ids or [])
        token_type_ids = [0] * len(sequence)

    encoded = {"input_ids": sequence, "token_type_ids": token_type_ids}
    if overflow:
        encoded["overflowing_tokens"] = overflow

    if padding_strategy != DO_NOT_PAD:
        encoded = self.pad(encoded, max_length=max_length,
                          padding=padding_strategy.value)

    return BatchEncoding(encoded, tensor_type=return_tensors,
                         prepend_batch_axis=True)
```

## Knobs

| knob | where it is read | effect |
| --- | --- | --- |
| `padding` | `_get_padding_truncation_strategies` (base:2381) | `True` pads to the longest sequence, `"max_length"` pads to `max_length`, `False` does nothing. |
| `truncation` | same | `True` truncates the longest sequence first. Strings select `only_first`, `only_second`, or `longest_first`. |
| `max_length` | same | The target length. Falls back to `model_max_length`. |
| `stride` | `truncate_sequences` (python:1238) | Number of overlapping tokens kept in the overflow window. |
| `pad_to_multiple_of` | `_pad` (base:2803) | Round the padded length up to a multiple. Useful for Tensor Cores. |
| `padding_side` | `_pad` (base:2858) | `"right"` or `"left"`. The default is the class attribute. |
| `truncation_side` | `truncate_sequences` (python:1260) | Which end to cut. |
| `model_max_length` | `__init__` (base:1065) | The default maximum length. |
| `return_tensors` | `BatchEncoding.convert_to_tensors` (base:680) | `"pt"`, `"np"`, or `"mlx"`. |
| `add_special_tokens` | `__call__` and `prepare_for_model` | Add `bos`, `eos`, `cls`, `sep`, and so on. |
| `split_special_tokens` | `__init__` (base:1089) | If true, special tokens are tokenized as normal text. |
| `return_token_type_ids`, `return_attention_mask`, `return_offsets_mapping`, `return_overflowing_tokens`, `return_special_tokens_mask`, `return_length` | `__call__` (base:2463) | Extra output fields. |
| `clean_up_tokenization_spaces` | `__init__` (base:1083) | Tidy spaces during decoding. Default is `False`. |
| `legacy_format` | `save_pretrained` (base:2017) | Keep or drop the slow-format files. |
| `save_jinja_files` | `save_pretrained` (base:2098) | Write `chat_template.jinja` instead of embedding the template in the config. Default is `True`. |
| `use_fast` | `AutoTokenizer.from_pretrained` (auto:760) | Ignored at this commit. |
| `mistral_format` | `_use_mistral_format` (auto:483) | Force or skip `MistralCommonBackend`. |
| `backend` | each backend `__init__` | A plain string: `"tokenizers"`, `"custom"`, `"sentencepiece"`, or `"mistral_common"`. |

Environment variables that matter here are the hub ones: `HF_HOME`, `HF_HUB_OFFLINE`, and the cache variables read by `huggingface_hub`. The optional backends do not use environment flags. They are enabled by installed packages, checked with `is_tokenizers_available`, `is_sentencepiece_available`, and `is_mistral_common_available` in `utils/import_utils.py`.

## How it connects

- **§01 Entrypoints and configuration:** `AutoTokenizer` is a lazy import. The optional dependencies `tokenizers`, `sentencepiece`, and `mistral-common` decide which backends can load.
- **§03 Loading a checkpoint:** tokenizers load next to the model weights. `from_pretrained` uses the same hub helpers: `cached_file`, `resolve_revision`, and the local/offline rules.
- **§04 Auto classes:** `AutoTokenizer` is one of the auto classes. Its mapping table is the same registry pattern.
- **§06 Qwen3:** the Qwen3 tokenizer is a `TokenizersBackend`. Its chat template is what `apply_chat_template` uses.
- **§08 Processors and multimodal inputs:** processors wrap a tokenizer and an image or video processor. They pass text through `__call__` and add pixel values. Chat messages with images are handled there.
- **§09 Generation:** generation calls `tokenizer.decode` and uses `ExtensionsTrie` for token healing.
- **§12 Training:** the data collator calls `tokenizer.pad` on a batch. `train_new_from_iterator` trains a new vocabulary.
- **§14 Pipelines:** a pipeline gets the tokenizer from `AutoTokenizer` and passes the `BatchEncoding` to the model.

What this subsystem gives the others: `input_ids`, `attention_mask`, `token_type_ids`, and the chat text format. What it takes: hub file loading, the config system, optional dependency checks, and `BatchEncoding`'s tensor conversion.

## Not confirmed

- `SpecialTokensMixin` as a class could not be found anywhere in the clone. The code comments say its API moved into `PreTrainedTokenizerBase`, but I could not inspect the old class here. The commonly assumed stack (`SpecialTokensMixin` -> `PreTrainedTokenizerBase`) is therefore outdated at this commit.
- `_call_one`, `encode_plus`, and `batch_encode_plus` do not exist in `src/transformers` at this commit. I could not confirm them. The real path is `__call__` -> `_encode_plus`. Some docstrings still mention the old names.
- `TokenizersBackend._post_init` (line 712) says `from_pretrained` calls it, but I found no call site. (not confirmed)
- `set_truncation_and_padding` says in its docstring that it restores the tokenizer settings afterwards. The code (line 970 onward) reads the old settings but never restores them. (not confirmed)
- `MistralCommonBackend` defines no `is_fast` attribute, while `PythonBackend` and `TokenizersBackend` do. I could not confirm whether callers rely on it. (not confirmed)
- I did not run `convert_slow_tokenizers_checkpoints_to_fast.py`. Its line 64 reads `tokenizer_class.max_model_input_sizes`, which I could not confirm exists on every tokenizer class at this commit.
- `backend` is sometimes described as a property. In the code it is a plain instance attribute set in `__init__` (`self.backend = kwargs.pop("backend", None)` at base line 1116). (not confirmed as a property)
