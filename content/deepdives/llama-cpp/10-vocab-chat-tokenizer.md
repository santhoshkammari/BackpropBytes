# 10. Vocabulary, Tokenizer and Chat Templates

> Scope: `src/llama-vocab.{cpp,h}`, `src/llama-vocab-regex.*`, `src/unicode.{cpp,h}`, `src/unicode-data.*`, `src/llama-chat.{cpp,h}`, `common/chat.{cpp,h}`, `common/jinja/`, `common/chat-peg-parser.*`, `common/chat-auto-parser*`, `common/parsers/`, `common/reasoning-budget.*`. Source: llama.cpp commit 6a72ead.

## In one picture

This part does two jobs.

The first job is text to tokens and tokens to text. The `llama_vocab` object holds the token table. It loads that table from GGUF metadata. Then one tokenizer implementation per family does the splitting. The families are SPM (SentencePiece style), BPE (GPT-2 style), WPM (WordPiece, used by BERT), UGM (unigram, used by T5) and a few others.

The second job is messages to prompt and generated text back to messages. `src/llama-chat.cpp` has a set of hard-coded templates written in C++. `common/chat.cpp` runs the real Jinja template that ships inside the model. It also builds a PEG parser (a parser from a grammar) that reads the model output into reasoning, content and tool calls.

```mermaid
flowchart TD
    A["GGUF metadata"] --> B["llama_vocab::impl::load()"]
    B --> C["id_to_token and token_to_id"]
    B --> D["bpe_ranks from merges"]
    B --> E["special ids and EOG set"]
    B --> F["init_tokenizer(type)"]
    F --> G["llm_tokenizer_spm"]
    F --> H["llm_tokenizer_bpe"]
    F --> I["llm_tokenizer_wpm"]
    F --> J["llm_tokenizer_ugm"]
    K["raw text"] --> L["tokenizer_st_partition()"]
    L --> M["type specific session"]
    G --> M
    H --> M
    I --> M
    J --> M
    M --> N["llama_token list"]
    N --> O["token_to_piece()"]
    O --> P["detokenize() with clean_spaces"]
```

## What this part does

- It reads the vocabulary from GGUF: token strings, scores, token types, merges, special token ids, and tokenizer flags.
- It stores two indexes, `id_to_token` (id to token data) and `token_to_id` (text to id), plus a merge rank table for BPE.
- It finds the special tokens (BOS, EOS, EOT, FIM, and the end-of-generation set) and the newline token.
- It pre-tokenizes text with a small regex engine, a set of hand-written splitters, or a SentencePiece-style normalizer, depending on the family.
- It runs the merge or scoring algorithm, and falls back to byte tokens when a piece has no token.
- It turns token ids back into text, including byte tokens and the `clean_spaces` post-pass.
- It renders chat messages into a prompt, either with the C++ templates in `src/llama-chat.cpp` or with the Jinja template in `common/chat.cpp`.
- It reports template capabilities, such as tool support or typed content support.
- It builds a parser for the model output, either by differential analysis of the template or by a dedicated handler for a known model family.
- It limits reasoning length with the reasoning-budget sampler.

## File map

| File | Lines | Role |
| --- | ---: | --- |
| `src/llama-vocab.h` | 236 | Public `llama_vocab` class, the 70 pre-tokenizer types, normalizer options. |
| `src/llama-vocab.cpp` | 5193 | All tokenizer families, GGUF loading, special tokens, tokenize and detokenize. |
| `src/llama-vocab-regex.h` | 135 | Regex DSL (`cset`, `expr`), the regex object, split helpers. |
| `src/llama-vocab-regex.cpp` | 857 | Set algebra, Thompson compiler, Pike VM matcher, split driver. |
| `src/unicode.h` | 134 | Codepoint flags, UTF-8 helpers, normalization, fast splitters. |
| `src/unicode.cpp` | 2018 | Those helpers, NFD/NFC, byte maps, the fast split functions. |
| `src/unicode-data.h` | 25 | Declarations of the generated Unicode tables. |
| `src/unicode-data.cpp` | 12228 | Generated tables: ranges, decomposition, composition, case maps. |
| `src/llama-chat.h` | 75 | `llm_chat_template` enum and the apply function. |
| `src/llama-chat.cpp` | 957 | The built-in C++ templates and the heuristic detector. |
| `common/chat.h` | 554 | Chat message, template, params, session types. |
| `common/chat.cpp` | 2245 | Template init and apply, Jinja rendering, autoparser wiring, parsing. |
| `common/jinja/` | 7242 across 14 files | Lexer, parser, runtime, values, strings, caps. |
| `common/chat-peg-parser.h` | 249 | PEG builder tags and AST-to-message mappers. |
| `common/chat-peg-parser.cpp` | 1249 | The builder helpers and the mappers. |
| `common/chat-auto-parser.h` | 457 | Autoparser types: analysis enums, analyzers, generator. |
| `common/chat-diff-analyzer.cpp` | 1652 | Implementation of the analyzers and `analyze_template`. |
| `common/chat-auto-parser-generator.cpp` | 493 | `analyze_*::build_parser` and `peg_generator::generate_parser`. |
| `common/chat-auto-parser-helpers.cpp` | 363 | Diff helpers such as `compare_variants`. |
| `common/chat-auto-parser-helpers.h` | 74 | Declarations for those helpers. |
| `common/parsers/` | 23 model parser sources + `parsers.{h,cpp}` | Dedicated handlers for known model families. |
| `common/reasoning-budget.h` | 52 | Reasoning budget sampler API and states. |
| `common/reasoning-budget.cpp` | 315 | The state machine and the Aho-Corasick token matcher. |

## How it works, step by step

### 1. `llama_vocab` and how GGUF fills it

`llama_vocab` is a thin public class in `src/llama-vocab.h`. It owns one pointer, `pimpl`, to `llama_vocab::impl`. The impl struct is defined in `src/llama-vocab.cpp` and holds all the state.

`llama_model_base::load_vocab` calls `vocab.load(ml, kv)` (`src/llama-model.cpp`). `llama_vocab::load` forwards to `llama_vocab::impl::load`. That function reads the metadata with `llama_model_loader::get_key` and the `LLM_KV` key mapper.

The first key is `tokenizer.ggml.model`. It selects the tokenizer family:

| GGUF value | `llama_vocab_type` | Default special ids | Notes |
| --- | --- | --- | --- |
| `no_vocab` or `none` | `LLAMA_VOCAB_TYPE_NONE` | all null | Dummy tokens only, size from `llama.vocab_size`. |
| `llama` | `LLAMA_VOCAB_TYPE_SPM` | BOS 1, EOS 2, UNK 0 | Space prefix on, BOS added. |
| `bert` | `LLAMA_VOCAB_TYPE_WPM` | BOS 101, SEP 102, UNK 100, PAD 0, MASK 103 | SEP added, spaces cleaned. |
| `gpt2`, `hybriddna`, `whitespace`, `gemma4` | `LLAMA_VOCAB_TYPE_BPE` | BOS 11, EOS 11 | Merges are required, except for Kimi-K2. |
| `t5` | `LLAMA_VOCAB_TYPE_UGM` | EOS 1, UNK 2, PAD 0 | EOS added, precompiled charsmap read. |
| `rwkv` | `LLAMA_VOCAB_TYPE_RWKV` | all null | Greedy trie tokenizer. |
| `plamo2`, `plamo3` | `LLAMA_VOCAB_TYPE_PLAMO2`, `PLAMO3` | BOS 1, EOS 2, UNK 0, PAD 3 | Aho-Corasick plus dynamic programming. |
| `test` | `LLAMA_VOCAB_TYPE_TEST` | all null | Hash based dummy for tests. |

The enum lives in `include/llama.h` with the values `LLAMA_VOCAB_TYPE_*`. The four most common families are SPM, BPE, WPM and UGM. They are all represented in the same `llama_vocab::impl`, and only the selected `llm_tokenizer` subclass differs.

After the family is known, the loader reads `tokenizer.ggml.pre` and sets a pre-tokenizer type. It sets flags too: `add_space_prefix`, `clean_spaces`, `remove_extra_whitespaces`, `add_bos`, `add_eos`, `add_sep`, `ignore_merges`, `escape_whitespaces`, `treat_whitespace_as_suffix`, `metaspace_prepend_scheme`. Later GGUF keys can override the defaults for each family.

Then `load` reads the token array `tokenizer.ggml.tokens`. It also reads the optional scores array (float or int), the optional token types array (mapped to `LLAMA_TOKEN_ATTR_*`), and stores each entry in `id_to_token` while filling `token_to_id`. It tracks `max_token_len`, the longest token text. That value makes the WordPiece longest-match loop cheaper.

Special token ids come next. A table maps GGUF keys such as `tokenizer.ggml.bos_token_id` to members such as `special_bos_id`. The loader also reads `add_bos_token`, `add_eos_token`, `add_sep_token`, the normalizer options and `suppress_tokens`.

Two fallbacks matter:

- **Auto-detection by text.** Many models forget to write the EOT, EOM or FIM ids. The loader scans `token_to_id` for known strings such as `<|im_end|>`, `<|eot_id|>`, `<|fim_prefix|>` or `[EOT]`. It sets the id and forces the CONTROL attribute when needed.
- **EOG set.** The end-of-generation set `special_eog_ids` is filled from known end tokens (`</s>`, `<|endoftext|>`, `<|eot_id|>`, `<|im_end|>`, and many more). EOS, EOT and EOM are added with a warning if missing. Small fix-ups remove `<|end|>` for harmony-style vocabs and `</s>` for models where it is a normal token.

Finally `load` builds two caches. `cache_special_tokens` is the list of control, user-defined and unknown tokens, sorted by text length descending so the longest special token matches first. `cache_token_to_piece` is the piece text of every token, computed once with `special = true`.

### 2. The tokenizer types and their pre-tokenizers

`init_tokenizer(type)` creates one object:

```cpp
case LLAMA_VOCAB_TYPE_SPM:    tokenizer = std::make_unique<llm_tokenizer_spm>(vocab); break;
case LLAMA_VOCAB_TYPE_BPE:    tokenizer = std::make_unique<llm_tokenizer_bpe>(vocab); break;
case LLAMA_VOCAB_TYPE_WPM:    tokenizer = std::make_unique<llm_tokenizer_wpm>(vocab); break;
case LLAMA_VOCAB_TYPE_UGM:    tokenizer = std::make_unique<llm_tokenizer_ugm>(vocab, precompiled_charsmap); break;
```

The tokenizer object holds setup data. A new session object does the work for each call, for example `llm_tokenizer_spm_session` or `llm_tokenizer_bpe_session`.

**SPM** (`llm_tokenizer_spm_session::tokenize`). There is no regex pre-tokenizer. The text is split into UTF-8 characters, each one becoming an `llm_symbol` in a linked list. Spaces were already replaced by `▁` (U+2581) in `llama_vocab::impl::tokenize`. If `add_space_prefix` is set, one `▁` is inserted at the start. Then the merge loop runs with a priority queue ordered by token score, highest first.

**BPE** (`llm_tokenizer_bpe`). The pre-tokenizer is a list of `llama_vocab_regex` objects, built by `llama_vocab_get_bpe_pre(pre_type)`. The list depends on the pre type. For example `LLAMA_VOCAB_PRE_TYPE_LLAMA3` uses the llama3 pattern, and `LLAMA_VOCAB_PRE_TYPE_QWEN2` uses the qwen2 pattern. Patterns are written with a small DSL:

```cpp
const llama_vocab_regex gpt2(
    contractions | (opt(' ') + plus(L)) | (opt(' ') + plus(N)) | punct | (plus(space) + not_ahead(not_space)),
    unicode_split_gpt2);   // hand-written fast path
```

`llama_vocab_regex_split` converts the text to codepoints. It applies each regex in order, and each one splits the pieces of the previous one. Then, unless `byte_encode` is false, it maps every byte to the GPT-2 byte-to-Unicode character with `unicode_byte_to_utf8`. That mapping keeps all bytes printable. Some tokenizers (such as Gemma 4) skip it and use `<0xXX>` byte tokens instead.

Inside `llm_tokenizer_bpe_session::tokenize`, a word that already exists as one token is accepted whole when `ignore_merges` is set. Otherwise the word is split into UTF-8 characters and merged. Two derived sessions exist: `llm_tokenizer_hybriddna_session` tags DNA runs before tokenizing, and `llm_tokenizer_whitespace_session` splits on whitespace first.

The regex engine itself is in `src/llama-vocab-regex.cpp`. It compiles the expression with a Thompson construction into bytecode ops `SET`, `MATCH`, `JMP`, `SPLIT`, `EOL`, `WORD_B` and `LOOK`. A Pike VM executes the bytecode. It works on codepoints and uses no backtracking and no recursion on the text, so long inputs are safe. Matching is leftmost-first, the same as PCRE and Oniguruma. For the hottest patterns there are hand-written splitters in `src/unicode.cpp`, such as `unicode_split_gpt2`, `unicode_split_llama3` and `unicode_split_qwen2`.

**WPM** (`llm_tokenizer_wpm_session`). `preprocess` normalizes with NFD when `strip_accents` is set, drops whitespace, lowercases, and splits punctuation and Chinese characters into one-character words. Then each word is matched greedily from left to right, taking the longest token text that exists in the vocab, with a `▁` prefix. A word with no complete match becomes the unknown token.

**UGM** (`llm_tokenizer_ugm_session`). The normalizer applies the SentencePiece `precompiled_charsmap` when present. That blob is an XOR-compressed compact double array (XCDA) plus replacement strings. It also handles the space prefix and the `remove_extra_whitespaces` option. Then a Viterbi search over UTF-8 codepoint boundaries finds the highest scoring token sequence. The token texts are stored in a `naive_trie`. Spans with no token get the unknown token with a score of `min_score - 10`. The result is backtracked and reversed.

### 3. The BPE merge rank table

Merges come from `tokenizer.ggml.merges`, an array of strings like `"Ġ t"`. `llama_vocab::impl::load_bpe_ranks` splits each string at the first space after position 0. It stores the two halves as `std::string_view` values in a `std::deque<std::string>` named `bpe_rank_strs`. The deque gives stable storage, so the views stay valid. The map is:

```cpp
using bpe_rank_key = std::pair<std::string_view, std::string_view>;
std::unordered_map<bpe_rank_key, int, pair_hash> bpe_ranks;
```

The rank is the index in the merges array. A lower rank means the merge happened earlier during training, so it has higher priority.

`llama_vocab::find_bpe_rank(left, right)` looks up the pair and returns the rank or -1. It asserts that neither side contains a space. That is why the split is done on the encoded text.

During tokenization, each adjacent pair of symbols is pushed into a priority queue with `add_new_bigram`. The comparator of `llm_bigram_bpe` orders by rank ascending, then by left index:

```cpp
return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
```

Merging pops the best pair. It skips the entry if either symbol was already merged (size 0, or size mismatch). Otherwise it joins the right symbol into the left one, unlinks the right one, and pushes the two new neighbor pairs. This is the same greedy algorithm as the original BPE.

### 4. Tokenizing: special tokens first

`llama_vocab::impl::tokenize` is the single entry point behind `llama_tokenize`.

```mermaid
sequenceDiagram
    participant App
    participant V as llama_vocab
    participant S as tokenizer session
    App->>V: llama_tokenize(text, add_special, parse_special)
    V->>V: tokenizer_st_partition()
    V->>S: tokenize(raw fragment)
    S-->>V: token ids
    V-->>App: token list
    App->>V: llama_token_to_piece(token)
    V-->>App: piece text
```

The steps are:

1. If the text is not empty, put it in a `std::forward_list<fragment_buffer_variant>` as one raw fragment.
2. `tokenizer_st_partition` walks the special token cache, longest text first. It searches each raw fragment for the special text. It splits the fragment into left text, the special token id, and right text. If the token has the LSTRIP or RSTRIP attribute, whitespace next to it is dropped. Control and unknown tokens are skipped when `parse_special` is false, but user-defined tokens are still matched.
3. The per-family branch runs over the fragments. Raw text goes to the session tokenizer. A token fragment is appended directly to the output.
4. BOS, EOS or SEP are added according to the flags. A double BOS or EOS warning is logged.

The SPM branch also handles the leading space. `prepend_space` starts as `add_space_prefix` and becomes false after the first raw fragment. A special token resets it, so the text after a special token gets its own space prefix.

Byte fallback is part of the merge result handling, not a separate pass:

- SPM `resegment` tries the merged text as a token. If it is not found, it looks in `rev_merge` and pushes the two halves back on a stack. If there is no split, it emits one byte token per byte with `byte_to_token`.
- BPE does the same for each final symbol. If the text is not a token, each byte is looked up, either as the byte-encoded string or as `<0xXX>`.

`byte_to_token` depends on the family. SPM and UGM build `<0xXX>`. BPE and WPM use `unicode_byte_to_utf8`. PLaMo uses `<0xXX>`.

### 5. Detokenizing: token to piece

`llama_token_to_piece` calls `llama_vocab::impl::token_to_piece`. It works like this:

- Unknown and control tokens produce nothing unless `special` is true.
- The `cache_token_to_piece` cache is used when it is filled.
- For SPM, UGM and WPM, a NORMAL token has `▁` turned back into a space. A BYTE token becomes its single byte.
- For BPE, a NORMAL token goes through `llama_decode_text` (the inverse of the GPT-2 byte mapping), or only through the `▁` unescape when `escape_whitespaces` is set. A BYTE token becomes one byte.
- RWKV tokens are unescaped from their hex form. TEST tokens print as hex.

`lstrip` removes leading spaces. It is used to strip the space that `add_space_prefix` added at the start of the prompt.

`llama_vocab::impl::detokenize` loops over the tokens. It optionally drops a leading BOS and a trailing EOS. It sets `lstrip` for the first token only. It accumulates the total length in 64 bits, and returns a negative total when the buffer is too small. Then it runs `clean_spaces` when the flag is set. That post-pass removes a space before `?`, `!`, `.` and `,`, fixes ` ' ` and some apostrophe contractions.

The public `llama_tokenize` has the same two-call convention. It returns a negative count when `n_tokens_max` is too small, so the caller can allocate and retry.

### 6. Built-in chat templates

`src/llama-chat.h` declares `enum llm_chat_template` with about 55 entries, from `LLM_CHAT_TEMPLATE_CHATML` to `LLM_CHAT_TEMPLATE_UNKNOWN`. `src/llama-chat.cpp` maps names to them in `LLM_CHAT_TEMPLATES`, a `std::map<std::string, llm_chat_template>`.

`llama_chat_apply_template` in `src/llama.cpp` is the public entry point. It takes a template string, a chat array, `add_ass` and a buffer. Its steps are:

1. A null template means `"chatml"`.
2. `llm_chat_detect_template` first tries the exact name. If that fails, it checks substrings in a fixed order. For example `<|im_start|>` means ChatML, `[INST]` means a Mistral or Llama 2 variant, and `[SYSTEM_PROMPT]` plus `[TOOL_CALLS]` means Mistral v7.
3. `llm_chat_apply_template` renders with a `std::stringstream` and a long if/else chain. Each branch handles one family. For ChatML it writes `<|im_start|>role\ncontent<|im_end|>\n` per message. For Llama 2 it handles `<s>[INST]`, `<<SYS>>` and the variant flags.
4. If the template is unknown, it returns -1.
5. The result is copied to the caller buffer with `strncpy(buf, ..., length)`.

This path is a heuristic C++ reimplementation. It does not parse Jinja. `llama_chat_builtin_templates` lists the names, in map order, which is alphabetical.

### 7. Jinja templates in `common/chat.cpp`

```mermaid
flowchart TD
    A["GGUF chat_template"] --> B["common_chat_templates_init()"]
    B --> C["common_chat_template: lex and parse"]
    C --> D["jinja::caps_get()"]
    C --> E["detect specialized handler"]
    E --> F["common_chat_params_init_*"]
    E --> G["autoparser::analyze_template()"]
    G --> H["PEG parser and grammar"]
    I["messages, tools, kwargs"] --> J["common_chat_templates_apply()"]
    J --> K["render with jinja::runtime"]
    K --> L["common_chat_prompt parts"]
    F --> M["common_chat_params"]
    H --> M
    L --> M
    M --> N["common_chat_session::feed and finish"]
    N --> O["common_chat_msg"]
```

The real template engine is in `common/jinja/`. `common_chat_template` (in `common/chat.h`) stores a parsed program:

| Field | Meaning |
| --- | --- |
| `jinja::program prog` | Parsed AST of the template. |
| `bos_tok`, `eos_tok` | Token texts passed to the template as `bos_token` and `eos_token`. |
| `src` | Normalized template source. |
| `chat_template_caps caps` | Capabilities detected by running the template with probe inputs. |
| `params_init` | Dedicated handler, or null. |
| `analysis` | Autoparser result, or null. |
| `analysis_error` | Why the analysis failed. |

The constructor lexes with `jinja::lexer::tokenize`, parses with `jinja::parse_from_tokens`, computes `caps = jinja::caps_get(prog)`, selects a dedicated handler with `common_chat_template_detect_params_init(src)`, and otherwise runs the differential analysis once. Templates are immutable after this, so the AST can be shared between threads.

`common_chat_templates_init` gets the template source from the model with `llama_model_chat_template(model, nullptr)` and the optional `tool_use` variant. If there is nothing, or the source is the literal `"chatml"`, it uses `CHATML_TEMPLATE_SRC`, a small Jinja ChatML template defined in `common/chat.cpp`. It also reads the model BOS and EOS pieces, and the model `add_bos` and `add_eos` flags.

Rendering is done by `common_chat_template_direct_apply_impl`:

1. Build a JSON object with `messages`, `bos_token`, `eos_token`, `enable_thinking`, and optionally `tools`, extra template kwargs, `json_schema`, `parallel_tool_calls` and `add_generation_prompt`.
2. `jinja::global_from_json(ctx, inp, mark_input)` fills the Jinja context. Strings from user input get the mark bit 0 set. Template text keeps mark 0. Downstream code can then avoid parsing special tokens that the user typed.
3. `jinja::runtime(ctx).execute(tmpl.prog)` runs the statements. `gather_string_parts` collects the output and merges adjacent parts with the same mark.
4. The parts become `common_chat_prompt`, a list of text plus mark.

The generation prompt is computed by rendering twice, once with `add_generation_prompt` false and once true, and returning the part after the longest common prefix (`common_chat_template_generation_prompt_impl`).

`common_chat_templates_apply` chooses the path. With `use_jinja == false` it calls `common_chat_templates_apply_legacy`, which forwards to `llama_chat_apply_template`. With Jinja enabled it calls `common_chat_templates_apply_jinja`.

### 8. Capabilities and template selection

`jinja::caps` (`common/jinja/caps.h`) is a small struct: tool support, tool call support, system role support, parallel tool call support, preserve reasoning, reasoning effort levels, string or typed content, object arguments.

`caps_get` does not read the source text. It runs the template with probe inputs and looks at runtime statistics:

- It renders one user message. If the template indexes `content` as an array (`selectattr`, `array_access`), typed content is supported. If rendering fails with a string, string content is not supported.
- It renders a system message plus a user message. If the system message is never used, `supports_system_role` is false.
- It renders a tool call with object arguments, and one with string arguments, to see which form works.
- It renders with and without tools, and with and without tool calls, to detect the remaining flags.

`common_chat_templates_apply_jinja` then does this:

1. Render the messages to OpenAI-style JSON.
2. Pick `template_tool_use` when tools are present and that variant exists.
3. Apply workarounds based on the caps. Map `developer` to `system` when the template has no channel markers. Move the system message into the first user message when the system role is unsupported. Fill null content with an empty string. Convert object arguments to strings when the template wants strings.
4. Resolve `continue_final_message` by rendering all messages except the last and keeping it as the continuation.
5. If `force_pure_content` is set, render the prompt and wrap everything in a content parser.
6. If a dedicated handler exists (`common_chat_try_specialized_template`), call it.
7. Otherwise use the precomputed autoparser. If the analysis failed, throw with the stored reason.

### 9. The differential autoparser and the PEG parser

`autoparser::analyze_template` runs once per template (`common/chat-diff-analyzer.cpp`). The idea is simple: render the same template twice with one input changed, diff the two outputs, and read the markers from the diff.

- `analyze_reasoning` compares renders with and without reasoning content, and with thinking enabled and disabled. It sets `reasoning_mode` (`NONE`, `TAG_BASED`, `TOOLS_ONLY`) and the start and end tags.
- `analyze_content` compares renders with and without content. It sets `content_mode` (`PLAIN`, `ALWAYS_WRAPPED`, `WRAPPED_WITH_REASONING`) and the content markers.
- `analyze_tools` renders tool calls that contain unique needles such as `FFF_FIRST_FUN_F` and `AA_ARG_FST_AA`. It finds the text around those needles. That gives the tool section start and end, per-call markers, function name prefix and suffix, argument tags, and call id position. It classifies the format as `NONE`, `JSON_NATIVE`, `TAG_WITH_JSON` or `TAG_WITH_TAGGED`.
- `detect_user_start_marker` and `detect_assistant_start_marker` add or remove a message and read the new prefix.
- `collect_preserved_tokens` gathers every marker so the tokenizer can keep them as single tokens.
- A list of `workarounds` patches known broken templates, for example old Qwen templates that split on `</think>` but never show reasoning.

`peg_generator::generate_parser` turns the analysis into a `common_chat_params`: the rendered prompt, the generation prompt, the format `COMMON_CHAT_FORMAT_PEG_NATIVE`, preserved tokens, additional stop strings, and a PEG parser built by `autoparser::build_parser`. If tools or a JSON schema are present, it also builds a grammar from the parser, with lazy triggers on the tool section start (or on a JSON pattern for bare calls).

The PEG builder (`common/chat-peg-parser.h`) tags the parts of the output: `reasoning`, `content`, `tool`, `tool-name`, `tool-args`, `tool-arg-name`, `tool-arg-value` and so on. After generation, `common_chat_peg_parse` runs the parser over the text and a `common_chat_peg_mapper` walks the AST to fill a `common_chat_msg`.

### 10. Dedicated parsers, session streaming and reasoning budget

Some model families have quirks that the generic analysis cannot express. `common_chat_template_detect_params_init` checks them in a fixed order and returns a handler from `common/parsers/`. Examples are GPT-OSS (`<|channel|>`), Kimi K2, Qwen3-Coder, Gemma4, DeepSeek V3.2 and MiniMax-M3. Order matters, and the comments in the function say why: for example Harmony XML must be checked before GPT-OSS JSON calls.

`common_chat_session` wraps a `common_chat_params` for streaming. `feed(chunk)` appends text and tokens and parses with `is_partial = true`. `finish()` parses with `is_partial = false`. A partial parse that fails can still return the AST nodes captured so far, so the UI can stream.

`common/reasoning-budget.cpp` adds a sampler that limits thinking. Its states are `IDLE`, `COUNTING`, `WAITING_UTF8`, `FORCING` and `DONE`. Two `token_matcher` objects detect start and end sequences with an Aho-Corasick automaton over token ids. When the budget is used up, the sampler forces a fixed token sequence (for example the budget message and the end-of-thinking tag) by setting all other logits to minus infinity.

## Key data structures

| Structure | File | Important fields |
| --- | --- | --- |
| `llama_vocab::token_data` | `src/llama-vocab.h` | `text`, `score`, `attr`. |
| `llama_vocab::impl` | `src/llama-vocab.cpp` | `type`, `pre_type`, `token_to_id`, `id_to_token`, `bpe_ranks`, `special_*_id`, `special_eog_ids`, `add_*` flags, `normalizer_opts`, `tokenizer`, `precompiled_charsmap`, `cache_special_tokens`, `cache_token_to_piece`, `max_token_len`, `linefeed_id`, `suppress_tokens`. |
| `llama_vocab_bpe_pre` | `src/llama-vocab.h` | `regexes` (applied in order), `byte_encode`. |
| `llm_symbol` | `src/llama-vocab.cpp` | Text pointer, length, prev and next index: the linked list of pieces. |
| `llm_bigram_spm` | `src/llama-vocab.cpp` | `left`, `right`, `score`, `size`, ordered by score. |
| `llm_bigram_bpe` | `src/llama-vocab.cpp` | `left`, `right`, `rank`, `size`, ordered by rank. |
| `llama_vocab_regex::program` | `src/llama-vocab-regex.cpp` | `sets`, `code` (instructions), `looks` (lookahead bodies). |
| `unicode_cpt_flags` | `src/unicode.h` | Bitfield: number, letter, separator, accent mark, punctuation, symbol, control, whitespace, lowercase, uppercase, NFD, titlecase. |
| `common_chat_msg` | `common/chat.h` | `role`, `content`, `content_parts`, `tool_calls`, `reasoning_content`, `tool_name`, `tool_call_id`, `extra_json`. |
| `common_chat_template` | `common/chat.h` | `prog`, `bos_tok`, `eos_tok`, `src`, `caps`, `params_init`, `analysis`, `analysis_error`. |
| `common_chat_params` | `common/chat.h` | `format`, `prompt`, `grammar`, `grammar_lazy`, `generation_prompt`, `supports_thinking`, thinking tags, `grammar_triggers`, `preserved_tokens`, `additional_stops`, `parser`, `message_delimiters`. |
| `common_chat_templates` | `common/chat.cpp` | `add_bos`, `add_eos`, `has_explicit_template`, `specials`, `template_default`, `template_tool_use`, `template_tts`, `tts_dicts`. |
| `autoparser` | `common/chat-auto-parser.h` | `jinja_caps`, `user_start`, `assistant_start`, `reasoning`, `content`, `tools`, `preserved_tokens`, `additional_stops`. |

## Pseudocode

The BPE merge loop (`llm_tokenizer_bpe_session::tokenize` and `add_new_bigram`), simplified:

```cpp
// simplified
for (const std::string & word : pre_tokenized_words) {
    symbols = split_utf8(word);                 // linked list of char symbols
    for (i = 1; i < symbols.size(); ++i) {
        add_new_bigram(i - 1, i);               // push pair if it has a rank
    }

    while (!queue.empty()) {
        bigram = queue.pop_best();              // lowest rank first
        left  = symbols[bigram.left];
        right = symbols[bigram.right];
        if (left.n == 0 || right.n == 0 || left.n + right.n != bigram.size) {
            continue;                          // one side was already merged
        }
        left.n += right.n;                     // merge right into left
        right.n = 0;
        left.next = right.next;
        if (right.next >= 0) symbols[right.next].prev = bigram.left;
        add_new_bigram(left.prev, bigram.left);
        add_new_bigram(bigram.left, left.next);
    }

    for (sym : symbols) {
        if (sym.n == 0) continue;
        token = vocab.text_to_token(sym.text, sym.n);
        if (token != LLAMA_TOKEN_NULL) output.push_back(token);
        else for (byte : sym) output.push_back(vocab.byte_to_token(byte)); // fallback
    }
}
```

The SPM resegment with reverse merges and byte fallback:

```cpp
// simplified, llm_tokenizer_spm_session::resegment
todo = { &symbol };
while (!todo.empty()) {
    cur = todo.pop();
    text = string(cur.text, cur.n);

    token = vocab.text_to_token(text);
    if (token != LLAMA_TOKEN_NULL) {
        output.push_back(token);
        continue;
    }

    split = rev_merge.find(text);          // recorded when the merge was queued
    if (split != rev_merge.end()) {
        todo.push(&symbols[split->second]);
        todo.push(&symbols[split->first]);
        continue;
    }

    for (j = 0; j < cur.n; ++j) {           // no merge: emit raw bytes
        output.push_back(vocab.byte_to_token(cur.text[j]));
    }
}
```

Special token partition (`tokenizer_st_partition`), simplified:

```cpp
// simplified
for (special_id : cache_special_tokens) {   // longest text first
    text = get_token_data(special_id).text;
    if (!parse_special && is_control_or_unknown(special_id)) continue;

    for (fragment : buffer) {
        if (fragment is not raw text) continue;
        while ((match = fragment.find(text)) != npos) {
            if (match > base_offset) {
                emit_raw(left part, maybe lstripped);
            }
            emit_token(special_id);
            if (match + text.size() < base_offset + base_length) {
                emit_raw(right part, maybe rstripped);
                base_offset = right offset;
                base_length = right length;
            } else {
                break;
            }
        }
    }
}
```

Template choice in `common_chat_templates_apply_jinja`, simplified:

```cpp
// simplified
if (!use_jinja) return legacy_apply(tmpls, inputs);   // llama_chat_apply_template

tmpl = tools.is_array() && tmpls->template_tool_use ? *tmpls->template_tool_use
                                                   : *tmpls->template_default;
params.messages = render(messages, caps);
apply_workarounds(params.messages, caps);             // system role, null content, ...
params.add_generation_prompt = inputs.add_generation_prompt;

if (force_pure_content) {
    prompt = direct_apply(tmpl, params);
    return content_only_parser(prompt);
}
if (auto res = try_specialized(tmpl.params_init, params)) {
    return *res;                                     // a handler in common/parsers/
}
if (!tmpl.analysis) throw "analysis failed: " + tmpl.analysis_error;

return peg_generator::generate_parser(tmpl, params, *tmpl.analysis);
```

Differential analysis of one marker, simplified:

```cpp
// simplified, compare_variants + detect_assistant_start_marker
render_A = apply(tmpl, messages);                 // base messages
render_B = apply(tmpl, messages + [assistant]);   // one message added

prefix = common_prefix(render_A, render_B);
suffix = common_suffix(render_A, render_B);
left   = render_A between prefix and suffix;
right  = render_B between prefix and suffix;      // the new message block

marker = text before ASSISTANT_MSG in right;      // e.g. "<|im_start|>assistant\n"
if (reasoning.start found in marker) marker = cut at reasoning.start;
```

## Knobs

| Knob | Where | Effect |
| --- | --- | --- |
| `tokenizer.ggml.model` | GGUF | Selects SPM, BPE, WPM, UGM, RWKV, PLaMo or test. |
| `tokenizer.ggml.pre` | GGUF | Selects the BPE pre-tokenizer (70 types). Missing means a warning and degraded quality. |
| `tokenizer.ggml.merges` | GGUF | BPE merge list, the source of `bpe_ranks`. |
| `tokenizer.ggml.tokens`, `.scores`, `.token_type`, `.token_type_count` | GGUF | The vocabulary and its attributes. |
| `tokenizer.ggml.bos_token_id`, `.eos_token_id`, `.eot_token_id`, `.eom_token_id`, `.unknown_token_id`, `.seperator_token_id`, `.padding_token_id`, `.mask_token_id` | GGUF | Special ids. Defaults depend on the family. |
| `tokenizer.ggml.add_bos_token`, `.add_eos_token`, `.add_sep_token` | GGUF | Whether the tokenizer adds those tokens. |
| `tokenizer.ggml.add_space_prefix`, `.remove_extra_whitespaces`, `.clean_spaces` | GGUF | Whitespace handling flags. |
| `tokenizer.ggml.metaspace.prepend_scheme` | GGUF | `never`, `first` or `always`. |
| `tokenizer.ggml.normalizer.nfc`, `.lowercase`, `.strip_accents` | GGUF | Normalizer options for WPM and UGM. |
| `tokenizer.ggml.precompiled_charsmap` | GGUF | SentencePiece normalizer blob for UGM. |
| `tokenizer.ggml.suppress_tokens` | GGUF | Token ids masked during sampling (`common/sampling.cpp`). |
| `tokenizer.chat_template` | GGUF | The Jinja template, read by `llama_model_chat_template`. |
| `--jinja` / `--no-jinja` | CLI | Use the Jinja engine or the legacy C++ templates. |
| `--chat-template`, `--chat-template-file` | CLI | Override the template text. |
| `--reasoning-format` | CLI | `none`, `deepseek`, `deepseek-legacy` or `auto`: where reasoning goes. |
| `--reasoning`, `--reasoning-effort`, `--reasoning-preserve` | CLI | Thinking on or off, effort level, keep the reasoning trace in history. |
| `--reasoning-budget`, `--reasoning-budget-message` | CLI | Max thinking tokens, and the message forced before the end tag. |
| `--skip-chat-parsing` | CLI | Force a pure content parser. |
| `tool_choice`, `parallel_tool_calls` | API (`common_chat_templates_inputs`) | Restrict tools or allow parallel calls. |

## How it connects

- **Model loading.** `llama_model_base::load_vocab` calls `vocab.load(ml, kv)` (`src/llama-model.cpp`), and `llama_model_get_vocab` exposes the result.
- **Sampling.** `common/sampling.cpp` reads the suppress token list with `llama_vocab_get_suppress_tokens` and checks end of generation with `llama_vocab_is_eog`.
- **Chat and server.** `common/chat.cpp` sits on top of the vocab for BOS and EOS pieces, for tokenizing the generation prompt, for preserved tokens, and for parsing output into messages. The server and the CLI call `common_chat_templates_init` and `common_chat_templates_apply`.
- **Grammar.** The PEG parser produced here can emit a GBNF grammar, which feeds the grammar sampler. That keeps tool calls syntactically valid while they are generated.
- **Reasoning budget.** The sampler from `common/reasoning-budget.cpp` is added to the sampler chain when a budget is set.

## Not confirmed

- The exact number of pre-tokenizer entries is counted from the enum in `src/llama-vocab.h` (70 values, 0 to 69). I did not check that every value has a distinct regex list in `llama_vocab_get_bpe_pre`.
- I did not read every one of the 23 model parser files in `common/parsers/`. I read `parsers.h`, `parsers.cpp` and `qwen3-coder.cpp`, and I confirmed the full list from the directory.
- I did not read the whole Jinja runtime (`common/jinja/runtime.cpp`, `value.cpp`). I read the public shapes in `runtime.h`, `string.h`, `parser.h` and the capability probes in `caps.cpp`.
- I did not verify how `common_peg_arena` is consumed by the grammar sampler in detail. That is another section's scope.
- The `n_token_types` field is read from GGUF for BERT-style token type ids. I did not trace where it is used after loading.
