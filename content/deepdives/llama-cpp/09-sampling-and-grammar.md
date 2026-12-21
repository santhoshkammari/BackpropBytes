# 09. Sampling, Logits Filters and Grammars

> Scope: how llama.cpp turns the last row of model logits into one token: the sampler interface and chain, the individual logit filters, seeded RNG state, GBNF grammar parsing and masking, the CLI/server wrapper, and the JSON-schema, PEG and llguidance grammar sources. Source: llama.cpp commit 6a72ead.

## In one picture

After the model graph finishes, it leaves one float per vocabulary entry for the last token. That vector is the only input to this part. A sampler is a small object that reads the vector and either removes candidates, changes their scores, or picks one. A chain is an ordered list of samplers. The grammar is a separate pushdown machine that removes tokens which cannot continue a valid string. The common layer builds all of this from command-line or server parameters.

```mermaid
flowchart LR
    A["last-token logits"] --> B["reasoning budget sampler"]
    B --> C["grammar sampler, optional"]
    C --> D["llama_sampler_chain"]
    D --> E["penalties"]
    E --> F["DRY"]
    F --> G["top-n-sigma"]
    G --> H["top-k"]
    H --> I["typical"]
    I --> J["top-p"]
    J --> K["min-p"]
    K --> L["XTC"]
    L --> M["temperature"]
    M --> N["dist or greedy"]
    N --> O["selected token"]
    O --> P["accept updates sampler state"]
```

The order in the picture is the default order from `common_params_sampling::samplers` in `common/common.h`, not a fixed law. The chain runs whatever order the user configures.

## What this part does

The core job is token selection. `llama_sampler_apply()` takes a `llama_token_data_array` and mutates it in place. The array holds `llama_token_data` records, each with a token id, a logit and a probability. It also has `size`, `selected` and `sorted` fields. `selected` is an index into the array, not a token id (`include/llama.h`).

Filters do one of three things. Some rewrite logits: penalties, DRY, temperature, logit bias. Some drop entries: top-k, top-p, min-p, typical, XTC, top-n-sigma. Some pick the final token and set `selected`: dist, greedy, mirostat, mirostat-v2, adaptive-p. The chain simply calls each child in order, so a filter's position changes its effect (`src/llama-sampler.cpp`, `llama_sampler_chain_apply`).

Grammars are a second, independent constraint. `llama_grammar` holds a set of pushdown stacks over a compiled GBNF rule set. `llama_grammar_apply_impl()` sets `-INFINITY` on tokens that cannot extend the current stacks. `llama_grammar_accept_impl()` advances the stacks after a token is chosen. A grammar can be eager or lazy. A lazy grammar buffers output until a trigger word or token appears.

The common layer (`common/sampling.cpp`) wraps the core. It builds the chain from CLI or server parameters, adds grammar and reasoning-budget samplers, keeps the last tokens, and implements the "check the sampled token against the grammar, resample only on failure" optimization described in `common/sampling.h`.

There is also an experimental backend path. A chain can be initialized against a backend buffer and turned into ggml graph nodes, so some or all sampling runs on the GPU as part of the graph (`llama_sampler_chain_backend_init`, `llm_graph_context::build_sampling` in `src/llama-graph.cpp`). Grammar and reasoning budget disable this path (`common_sampler_init`).

Finally, this part contains several ways to produce a grammar: hand-written GBNF, JSON Schema converted to GBNF, a PEG parser that can emit GBNF, and llguidance, an external Rust library. They all end in the same masking step.

## File map

| File | Size | Role |
| --- | --- | --- |
| `include/llama.h` | sampling API around lines 1388-1692 | Public `llama_sampler` interface, chain API, all `llama_sampler_init_*` constructors |
| `src/llama-sampler.h` | 46 lines | Internal `llama_sampler_chain` layout and backend helpers |
| `src/llama-sampler.cpp` | 4381 lines | Every sampler implementation, the chain, RNG seeding, copy/clone, performance counters |
| `src/llama-grammar.h` | 213 lines | Grammar element types, grammar and parser structures |
| `src/llama-grammar.cpp` | 1864 lines | GBNF parser, stack engine, candidate rejection, UTF-8 handling, lazy triggers |
| `common/sampling.h` | 134 lines | `common_sampler` API for examples, CLI and server |
| `common/sampling.cpp` | 1099 lines | Chain construction from params, grammar and reasoning-budget wiring, sampling loop, speculative helpers |
| `common/reasoning-budget.h` | 52 lines | Reasoning budget state enum and API |
| `common/reasoning-budget.cpp` | 315 lines | Token matcher and state machine that forces the end of a reasoning block |
| `common/json-schema-to-grammar.h` | 24 lines | Schema-to-grammar entry points and grammar builder interface |
| `common/json-schema-to-grammar.cpp` | 1100 lines | JSON Schema to GBNF conversion |
| `common/peg-parser.h` | 626 lines | PEG parser arena, parser variants, parse context |
| `common/peg-parser.cpp` | 2262 lines | PEG executor and GBNF generation from PEG |
| `common/llguidance.cpp` | 260 lines | llguidance sampler wrapper, compiled only with `LLAMA_USE_LLGUIDANCE` |
| `grammars/` | directory | Example GBNF grammars and `README.md`, the GBNF syntax guide |
| `docs/llguidance.md` | 53 lines | How to build and use llguidance |
| `docs/function-calling.md` | 428 lines | How tool-call grammars fit into chat templates |

Sizes are line counts from the clone at commit 6a72ead.

## How it works, step by step

### The sampler interface: one object per filter

`llama_sampler` is a two-field object: an `iface` pointer and an opaque `ctx` (`include/llama.h`). The interface `llama_sampler_i` lists `name`, `accept`, `apply`, `reset`, `clone` and `free`. Only `apply` is required. `accept` is where stateful samplers learn the chosen token, `reset` clears state, and `clone` must deep-copy state if the sampler has any.

The same interface carries an experimental backend block: `backend_init`, `backend_accept`, `backend_apply`, `backend_set_input`, `backend_reset` and `copy_state`. A sampler that implements these can run inside the ggml graph. `llama_sampler_data` is the graph-side counterpart of `llama_token_data_array`; it holds tensor pointers named `logits`, `probs`, `sampled` and `candidates`.

`llama_sampler_apply()` asserts that `apply` is non-null and calls it. `llama_sampler_accept()` and `llama_sampler_reset()` are no-ops when the optional pointer is null. `llama_sampler_free()` calls the optional `free` and then deletes the shell. This makes a minimal sampler a single function.

Each filter owns its own `llama_sampler_*` struct with `const` configuration fields and mutable state. For example, `llama_sampler_dist` stores the seed, current seed, `std::mt19937 rng`, and backend bookkeeping. `llama_sampler_penalties` stores a ring of previous tokens and a token-count map. Constructors return an "empty" sampler when a filter is disabled: top-k with `k <= 0` returns `llama_sampler_init_empty("?top-k")`, top-p with `p >= 1` returns early in `apply`, and typical with `p >= 1` is created as empty.

### The chain: order is the algorithm

`llama_sampler_chain` (`src/llama-sampler.h`) holds `params`, an `is_init` flag, `n_nodes`, a vector of `info { is_backend, ptr }`, a pre-allocated `cur` buffer, and timing counters `t_sample_us` and `n_sample`.

The chain is itself a `llama_sampler`. `llama_sampler_chain_apply()` walks the children in order and calls `llama_sampler_apply()` on each one that has an `apply`. `llama_sampler_chain_accept()` forwards the accepted token to every child, so penalties, DRY, grammar and the distribution RNG all see the same history. `llama_sampler_chain_reset()` resets every child. `llama_sampler_chain_add()` takes ownership of the child, and `llama_sampler_chain_get()`, `llama_sampler_chain_n()` and `llama_sampler_chain_remove()` inspect or detach it.

The chain mutates one shared `cur_p` array as it goes. Filters may shrink `size`, rewrite `logit` or `p`, reorder the data, and set `sorted`. The final sampler sets `selected`. This design means the chain has no copies and no per-step allocation beyond what individual samplers keep.

Backend sampling works on a prefix. `llama_sampler_chain_backend_init()` walks from the front while each child's `backend_init` succeeds and marks those children `is_backend`. Once one fails, all later children stay on the CPU. `llama_sampler_chain_apply()` skips the backend prefix when the chain has been initialized, because those nodes already ran in the graph. The chain also computes `n_nodes` by probing a graph (`llama_sampler_backend_probe_graph`).

### What each sampler does to the logits

All names below are the actual `llama_sampler_init_*` constructors in `include/llama.h` and the apply functions in `src/llama-sampler.cpp`.

| Sampler | Effect on the candidate array |
| --- | --- |
| `logit_bias` | Adds a per-token bias; `-INFINITY` bans a token. `llama_sampler_logit_bias_apply` |
| `penalties` | For tokens in the last `penalty_last_n`, multiplies or divides the logit by `penalty_repeat`, then subtracts `count * penalty_freq + penalty_present`. Sets `sorted = false`. `llama_sampler_penalties_apply` |
| `dry` | Finds repeated sequences and penalizes tokens that would extend them, using `multiplier * base^(extension length - allowed length)`. Restart sequences limit the scan. `llama_sampler_dry_apply` |
| `top_n_sigma` | Computes mean and standard deviation of finite logits and sets `-INFINITY` below `max - n * std`. `llama_sampler_top_n_sigma_apply` |
| `top_k` | Keeps the `k` best logits, partially sorts and truncates. `k <= 0` is a no-op. `llama_sampler_top_k_impl` |
| `typical` | Softmaxes, computes entropy, ranks tokens by how close their surprise is to the entropy, and keeps the smallest set whose probability passes `p` (respecting `min_keep`). `llama_sampler_typical_apply` |
| `top_p` | Softmaxes, sorts, and keeps the shortest prefix whose cumulative probability reaches `p`, with at least `min_keep` tokens. Uses a partial sort heuristic for large vocabularies. `llama_sampler_top_p_apply` |
| `min_p` | Keeps tokens with `logit >= max_logit + log(p)`, i.e. probability at least `p` times the maximum, with `min_keep`. `llama_sampler_min_p_apply` |
| `xtc` | With probability `p`, drops the leading run of tokens whose probability is above `threshold`, keeping the last one above the threshold and at least `min_keep` tokens. `threshold > 0.5` disables it. `llama_sample_xtc_apply` |
| `temp` | Divides all logits by `t`. `llama_sampler_temp_impl` |
| `temp_ext` | Dynamic temperature: computes normalized entropy, maps it into `[t - delta, t + delta]` with the exponent, then divides by that value. `llama_sampler_temp_ext_apply` |
| `dist` | Softmaxes the remaining logits and draws one uniform sample from `std::mt19937`; sets `selected`. `llama_sampler_dist_apply` |
| `greedy` | Picks the maximum logit; sets `selected`. `llama_sampler_greedy_apply` |
| `mirostat` | Estimates the distribution's truncation parameter, keeps `k` tokens, samples, then updates `mu` from observed surprise versus `tau` with learning rate `eta`. `llama_sampler_mirostat_apply` |
| `mirostat_v2` | Softmaxes, truncates tokens whose surprise exceeds `mu`, samples, then updates `mu` by `eta * (observed - tau)`. `llama_sampler_mirostat_v2_apply` |
| `adaptive_p` | Transforms logits toward a target probability using an EMA of recent selections, softmaxes and samples. Negative target makes it plain distribution sampling. `llama_sampler_adaptive_p_apply` |
| `infill` | Masks tokens that are invalid in fill-in-the-middle mode. `llama_sampler_infill_apply` |
| `grammar` | Masks every token that the grammar's stacks cannot accept. `llama_sampler_grammar_apply` |

The brief's sampler list also names a gamma sampler. At commit 6a72ead there is no `llama_sampler_init_gamma` in `include/llama.h` and no gamma apply function in `src/llama-sampler.cpp`, so there is nothing to describe.

Two practical consequences. First, temperature must come before `dist`, because `dist` reads the logits. Second, top-k before top-p changes the set that top-p sees. The default order in `common_params_sampling` is penalties, DRY, top-n-sigma, top-k, typical, top-p, min-p, XTC, temperature, and then `dist` or `greedy` is appended by `common_sampler_init`.

### Seeded RNG and how its state is carried

`get_rng_seed(seed)` (`src/llama-sampler.cpp`) resolves a seed. If `seed == LLAMA_DEFAULT_SEED`, it asks `std::random_device`. When `random_device().entropy()` is zero, it falls back to the system clock. Otherwise it returns the seed unchanged.

Every stochastic sampler owns a `std::mt19937` built from that seed: `llama_sampler_dist`, `llama_sampler_xtc`, `llama_sampler_mirostat`, `llama_sampler_mirostat_v2` and `llama_sampler_adaptive_p`. The `dist` sampler stores both `seed` and `seed_cur`. Its `reset` re-derives `seed_cur` and reseeds the engine. Its `clone` constructs a new sampler and copies the engine state, so a cloned chain continues the same random stream.

`llama_sampler_get_seed()` walks a chain from the back and returns the first non-default `seed_cur` it finds, or `LLAMA_DEFAULT_SEED` if none. `common_sampler_init()` uses that value to seed its own `std::mt19937`, mixed with `0x9e3779b9u`, for speculative-decoding and helper draws. The comment in the code says the chain and the draft are seeded from this one too.

The backend `dist` path adds a transactional layer. `llama_sampler_dist` keeps `rng_backend` as a copy, plus `n_backend_draws_generated` and `n_backend_draws_committed`. When a sequence can produce multiple outputs, draws are made from the copy and only committed counts advance the main engine (`llama_sampler_dist_backend_apply`, `llama_sampler_dist_backend_init` sets `backend_transactional = n_outputs_max_per_seq > 1`). This keeps CPU and GPU sampling aligned when some drawn tokens are rejected.

Reproducibility therefore depends on the seed, the chain contents and order, and the exact tokens accepted. Changing the chain changes how many draws happen and in what order, so the same seed gives different text.

### Grammar parsing, state stacks and logit masking

A GBNF grammar is a set of named rules. `llama_grammar_parser` (`src/llama-grammar.h`) holds the `symbol_ids` map and a `rules` vector. `parse()` calls `parse_rule()` for each line. `parse_rule()` reads the name, expects `::=`, and calls `parse_alternates()`, which calls `parse_sequence()` for each alternative. Sequences become `llama_grammar_rule` objects: vectors of `llama_grammar_element { type, value }`.

The element type `llama_gretype` covers `RULE_REF`, `CHAR`, `CHAR_NOT`, `CHAR_ANY`, `CHAR_RNG_UPPER`, `CHAR_ALT`, `TOKEN`, `TOKEN_NOT`, `TOKEN_RNG_UPPER`, `TOKEN_ALT`, `ALT` and `END` (`src/llama-grammar.h`). Character elements hold code points. Token elements hold vocabulary ids and come from the `<[id]>` syntax. `parse()` then validates that every rule reference points at a defined rule and fails if not.

Initialization (`llama_grammar_init_impl`) does more than parse. It validates references again, runs `llama_grammar_left_factor()` to pull common prefixes out of large alternations (the comment names `tool-choice ::= tc0 | tc1 | ... | tc119` as the motivation), and checks for left recursion with `llama_grammar_detect_left_recursion()`. Left-recursive grammars are rejected because the stack machine would not terminate.

Then it builds the initial stacks. A stack is a `std::vector<const llama_grammar_element *>` pointing into the shared, immutable rule storage. `llama_grammar_advance_stack()` takes one stack and expands it until every result ends at a terminal (a character class or a token rule). When the top is a `RULE_REF`, it replaces it with each alternative of the referenced rule, pushing the continuation element as well. Duplicate stacks are dropped. The grammar starts with one stack per alternate of the start rule.

The grammar keeps a `std::vector` of such stacks, not a single stack. Alternatives and rule references branch, so the set represents every viable parse. `llama_grammar` also stores `partial_utf8` (`{ value, n_remain }`), because a token's piece may end in the middle of a multi-byte character.

Masking works in `llama_grammar_apply_impl()`. If the grammar is lazy and still `awaiting_trigger`, it returns without masking. End-of-generation is allowed only if some stack is empty, which means the start rule has been fully matched. For each candidate it reads the token piece from the vocabulary. EOG tokens get `-INFINITY` unless allowed. Empty pieces get `-INFINITY`. Other pieces are decoded to code points against `partial_utf8` and turned into `llama_grammar_candidate` records, with an `opaque` flag for tokens named by token rules. `llama_grammar_reject_candidates()` then walks the stacks and returns the indices to reject, and those logits become `-INFINITY`.

Opaque tokens matter. `llama_grammar_opaque_tokens()` collects every id named by a token rule into sorted ranges. `llama_grammar_is_opaque()` tests membership. A character rule never matches an opaque token, because the token's piece text is not what the grammar is matching; the token id is.

Acceptance works in `llama_grammar_accept_impl()` and `llama_grammar_accept_token()`. For a lazy grammar, the token is first appended to `trigger_buffer` together with its byte range. If the token is in `trigger_tokens`, or a trigger regex matches, the buffered tokens that overlap the match are replayed into the grammar. After that, EOG is checked, the piece is decoded to code points, and the stacks advance: a token rule consumes by token id, while character rules consume one code point at a time, popping matched elements and pushing continuations through `advance_stack()`. `partial_utf8` is updated so the next token can finish the character.

The result is a mask that is exact for the language of the grammar, at the cost of testing many candidate tokens per step. That cost is why `common/sampling.cpp` tries to apply the grammar only to the already-sampled token and resamples on failure.

### The common wrapper for CLI and server

`common_sampler` (declared in `common/sampling.h`, defined in `common/sampling.cpp`) owns four things: the parameter copy, the grammar sampler, the reasoning-budget sampler and the core chain, plus a ring buffer of previous tokens and a cached candidate array.

`common_sampler_init()` builds the chain. It validates penalty values, refuses to ban an EOG token with logit bias when a grammar is set, and merges user logit biases with the model's suppress tokens. It then walks `params.samplers` and creates each filter. Mirostat is special: if `params.mirostat` is 1 or 2, the chain becomes temperature plus mirostat or mirostat-v2 instead of the normal list. Adaptive-p is also special: it is appended last instead of `dist`, because it selects a token itself. Otherwise the chain ends in `greedy` or `dist`. The greedy shortcut fires when probabilities were not requested and the last filter is temperature with `temp == 0` and no dynamic range, or top-k with `k == 1`.

Grammar construction is routed by prefix. A grammar string starting with `%llguidance` goes to `llama_sampler_init_llg(vocab, "lark", ...)` when llguidance is compiled in, and throws otherwise. A normal grammar goes to `llama_sampler_init_grammar_lazy_patterns()` when `grammar_lazy` is set, passing trigger regexes and trigger tokens, or to `llama_sampler_init_grammar()` with root `"root"`.

The reasoning-budget sampler is created only when start and end markers exist and one of `grammar_lazy`, a finite budget or `reasoning_control` is true. It is fed the generation-prompt tokens, as is the grammar for output-format and tool-call grammars. This prefill lets both samplers start in the state the template already put the model in.

`common_sampler_sample()` is the main loop. It synchronizes the context, sets the logits for the requested row, and returns early if a backend sampler already produced a token. Otherwise it applies the reasoning budget, optionally the grammar first, then the chain. It reads the selected token. If `grammar_first` is false and a grammar is active, it tests just that token by applying the grammar to a one-element array. A token whose logit is not `-INFINITY` is valid and is returned. Otherwise it resets the logits, applies reasoning budget, grammar and chain again, and returns the new selection. This is the fast path and slow path described in the header comment.

`common_sampler_accept()` updates state after a token. It accepts into the reasoning budget, accepts into the grammar only when the token was generated and the grammar is allowed to apply, accepts into the chain, and appends to the history ring buffer. `grammar_should_apply()` suppresses a lazy grammar while the reasoning budget is counting, so the model can think freely. When the budget finishes, the end sequence is replayed into the grammar so trigger state is not lost.

Clone and copy preserve state. `common_sampler_clone()` clones each child and copies the ring buffer and RNG. `common_sampler_copy()` copies into an existing object and re-points `cur_p.data` at the destination's own buffer, which matters for server slots that reuse objects.

### JSON-schema-to-GBNF, PEG and llguidance

These are three grammar sources with different trade-offs.

**JSON Schema to GBNF** (`common/json-schema-to-grammar.cpp`) converts a schema into GBNF text. `json_schema_to_grammar(const common_json & schema, bool force_gbnf)` has a shortcut: when the build defines `LLAMA_USE_LLGUIDANCE` and `force_gbnf` is false, it returns `%llguidance {}` followed by `start: %json <schema dump>`. Otherwise it converts the schema to `common_chat_schema` and walks it.

The builder keeps a map of rules and emits named rules. `build_repetition()` turns min/max item counts into `?`, `*`, `+` or `{m,n}`, with separator support. `build_min_max_int()` generates digit ranges for bounded integers, including negative values. `PRIMITIVE_RULES` and `STRING_FORMAT_RULES` define base rules for booleans, numbers, strings, dates and similar formats. `_pattern_to_rule()` rewrites a regex-like `pattern` into GBNF syntax, escaping characters that GBNF treats specially. `_build_object_rule()` handles properties, required keys and additional properties. `_not_strings()` builds a rule that matches any string except a set of names, using a trie. `_resolve_ref()` follows `$ref`. `visit()` dispatches on schema type and records errors and warnings, and `format_grammar()` joins the rules. Conversion errors throw; incomplete conversions warn on stderr.

**PEG** (`common/peg-parser.h/.cpp`) is a separate parser engine. A `common_peg_arena` holds a vector of parser variants: literal, token, token-not, sequence, choice, repetition, `and` and `not` lookahead, any, space, chars, string, until, schema, rule, ref, atomic, tag and embedded GBNF. `common_peg_arena::parse()` runs a `parser_executor` over the input and returns a `common_peg_parse_result` with a type (fail, need more input, or success), a byte range, AST node ids and invalid-UTF-8 records.

PEG semantics differ from GBNF. PEG choice is ordered: the first alternative that matches wins. Repetition is greedy with backtracking. GBNF is a context-free grammar with unordered alternatives, evaluated as a set of stacks. The chat layer uses this engine (`common_chat_peg_parse` in `common/chat.cpp`), and `build_grammar()` can also emit a GBNF equivalent for constrained decoding. The emitted grammar includes lazy trigger rules when requested (`common_peg_arena::build_grammar`). Constructs with no GBNF equivalent, such as lookahead, cannot be expressed exactly; the generator emits an empty rule for them (not confirmed by a runtime test).

**llguidance** (`common/llguidance.cpp`, `docs/llguidance.md`) is an external Rust library for constrained decoding. It accepts JSON Schemas and Lark-syntax context-free grammars. `llama_sampler_llg` wraps an `LlgTokenizer` and an `LlgMatcher`. `llama_sampler_llg_new()` sets constraint defaults, optionally reads `LLGUIDANCE_LOG_LEVEL`, creates the matcher and reports errors. It is compiled only when `LLAMA_LLGUIDANCE` is enabled, which requires the Rust toolchain. The docs present it as fast with excellent JSON Schema coverage, at the cost of a heavier build.

In short: GBNF is the native format and always available. JSON Schema conversion produces GBNF or delegates to llguidance. PEG is an ordered-choice parser used for chat parsing that can also emit GBNF. llguidance is an optional high-performance external matcher.

## Key data structures

`llama_sampler_i` (`include/llama.h`):

| Field | Meaning |
| --- | --- |
| `name` | Optional human-readable name |
| `accept` | Optional; learns the accepted token |
| `apply` | Required; mutates the candidate array |
| `reset` | Optional; clears state |
| `clone` | Optional; deep copy |
| `free` | Optional; destroys `ctx` |
| `backend_init` | Experimental; returns true if the sampler can run on the backend |
| `backend_accept` | Experimental; graph-side accept |
| `backend_apply` | Experimental; adds ggml nodes for this filter |
| `backend_set_input` | Experimental; fills input tensors for the ubatch |
| `backend_reset` | Experimental; clears graph-specific state |
| `copy_state` | Copies mutable state while keeping the destination's graph references |

`llama_token_data_array` (`include/llama.h`):

| Field | Meaning |
| --- | --- |
| `data` | Pointer to `llama_token_data` records; samplers may modify the pointer |
| `size` | Number of live candidates |
| `selected` | Index of the chosen candidate, or -1 |
| `sorted` | Whether the data is currently sorted by score; never assume it |

`llama_sampler_chain` (`src/llama-sampler.h`):

| Field | Meaning |
| --- | --- |
| `params` | `llama_sampler_chain_params`, including `no_perf` |
| `is_init` | Whether backend initialization has run |
| `n_nodes` | Number of graph nodes the backend chain needs |
| `samplers` | Vector of `info { is_backend, ptr }` |
| `cur` | Pre-allocated token-data buffer |
| `t_sample_us`, `n_sample` | Timing counters |

`llama_grammar` (`src/llama-grammar.h`):

| Field | Meaning |
| --- | --- |
| `vocab` | Vocabulary used to turn tokens into pieces |
| `rules` | Shared immutable compiled rule set |
| `stacks` | Current set of pushdown stacks of element pointers |
| `partial_utf8` | Incomplete UTF-8 character carried across tokens |
| `lazy`, `awaiting_trigger` | Lazy-grammar state |
| `trigger_buffer`, `trigger_buffer_positions` | Buffered output and token byte ranges for replay |
| `trigger_tokens`, `trigger_patterns` | Things that activate a lazy grammar |
| `opaque_tokens` | Sorted ranges of token ids named by token rules |

`common_sampler` (`common/sampling.cpp`): `params`, `grmr`, `rbudget`, `chain`, `prev` (ring buffer), `cur` (candidate storage), `cur_p` (view), `rng`, and `t_total_us`.

`common_reasoning_budget_state` (`common/reasoning-budget.h`): `IDLE`, `COUNTING`, `WAITING_UTF8`, `FORCING`, `DONE`. The state machine is documented in the header: idle until a start sequence, count tokens, wait for UTF-8 completion, force the budget message and end sequence, then pass through forever.

## Pseudocode

Chain apply and accept, simplified from `llama_sampler_chain_apply` and `llama_sampler_chain_accept`:

```cpp
void chain_apply(chain, cur_p) {
    bool is_backend = chain->is_init;
    for (auto & entry : chain->samplers) {
        if (is_backend && entry.is_backend) {
            continue;              // already ran in the graph
        }
        is_backend = false;
        if (entry.ptr->iface->apply) {
            entry.ptr->iface->apply(entry.ptr, cur_p);
        }
    }
}

void chain_accept(chain, token) {
    for (auto & entry : chain->samplers) {
        llama_sampler_accept(entry.ptr, token);  // every child sees it
    }
    chain->n_sample++;
}
```

Distribution sampling, simplified from `llama_sampler_dist_apply`:

```cpp
void dist_apply(smpl, cur_p) {
    if (cur_p->size == 0) { cur_p->selected = -1; return; }
    cur_p->selected = 0;
    if (cur_p->size == 1) {
        draw_uniform(smpl->rng);   // keep RNG aligned with backend path
        cur_p->data[0].p = 1.0f;
        return;
    }
    float max_l = max_logit(cur_p);
    double sum = 0;
    for (i in cur_p) { cur_p->data[i].p = expf(logit[i] - max_l); sum += p[i]; }
    double rnd = uniform_double(smpl->rng) * sum;
    double run = 0;
    for (i in cur_p) {
        run += cur_p->data[i].p;
        if (run >= rnd) { cur_p->selected = i; break; }
    }
    for (i in cur_p) { cur_p->data[i].p /= sum; }
}
```

Grammar masking, simplified from `llama_grammar_apply_impl`:

```cpp
void grammar_apply(grammar, cur_p) {
    if (grammar.awaiting_trigger) return;       // lazy, not active yet

    bool allow_eog = any stack is empty;        // start rule fully matched

    candidates.clear();
    for (i in cur_p) {
        id = cur_p->data[i].id;
        piece = vocab.token_to_piece(id);
        if (is_eog(id)) {
            if (!allow_eog) cur_p->data[i].logit = -INFINITY;
        } else if (piece.empty()) {
            cur_p->data[i].logit = -INFINITY;
        } else {
            (cps, partial) = decode_utf8(piece, grammar.partial_utf8);
            candidates.push({i, cps, partial, id, is_opaque(id)});
        }
    }
    rejects = reject_candidates(grammar.rules, grammar.stacks, candidates);
    for (r in rejects) cur_p->data[r.index].logit = -INFINITY;
}
```

Grammar acceptance, simplified from `llama_grammar_accept_token`:

```cpp
void grammar_accept_token(grammar, token, piece) {
    (code_points, grammar.partial_utf8) = decode_utf8(piece, grammar.partial_utf8);
    if (grammar.partial_utf8.n_remain < 0) throw invalid_utf8;

    bool opaque = is_opaque(token);
    stacks_new = {};

    for (stack : grammar.stacks) {
        if (stack.empty()) continue;
        pos = stack.back();

        if (pos is TOKEN or TOKEN_NOT) {
            match = match_token(pos, token);
            if (match.first) {
                new_stack = pop(stack);
                if (!end_of_sequence(match.second)) push(new_stack, match.second);
                advance_stack(grammar.rules, new_stack, stacks_new);
            }
        } else if (!opaque) {
            current = {stack};
            for (cp : code_points, excluding the terminator) {
                next = {};
                for (s : current) accept_chr(grammar, s, cp, next);
                current = next;
                if (current.empty()) break;
            }
            append current to stacks_new, dropping duplicates;
        }
    }

    grammar.stacks = stacks_new;
    if (grammar.stacks.empty()) throw "empty stack after accepting piece";
}
```

Common wrapper sampling, simplified from `common_sampler_sample`:

```cpp
token common_sampler_sample(gsmpl, ctx, idx, grammar_first) {
    llama_synchronize(ctx);
    gsmpl->set_logits(ctx, idx);

    id = llama_get_sampled_token_ith(ctx, idx);
    if (id != LLAMA_TOKEN_NULL) return id;     // backend sampled it

    llama_sampler_apply(gsmpl->rbudget, &cur_p);
    if (grammar_first && grammar_should_apply(gsmpl))
        llama_sampler_apply(gsmpl->grmr, &cur_p);

    llama_sampler_apply(gsmpl->chain, &cur_p);
    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) return id;

    single = { {id, 1.0f, 0.0f}, 1, -1, false };
    llama_sampler_apply(gsmpl->grmr, &single);
    if (single.data[0].logit != -INFINITY) return id;   // token fits

    gsmpl->set_logits(ctx, idx);               // resample the slow way
    llama_sampler_apply(gsmpl->rbudget, &cur_p);
    if (grammar_should_apply(gsmpl))
        llama_sampler_apply(gsmpl->grmr, &cur_p);
    llama_sampler_apply(gsmpl->chain, &cur_p);
    return cur_p.data[cur_p.selected].id;
}
```

## Knobs

Defaults are from `common/common.h` and flags from `common/arg.cpp`.

| Knob | CLI flag | Default | Effect |
| --- | --- | --- | --- |
| Chain order | `--samplers` | penalties; DRY; top-n-sigma; top-k; typical; top-p; min-p; XTC; temperature | Selects and orders filters. Semicolon-separated names. |
| Seed | `-s`, `--seed` | `LLAMA_DEFAULT_SEED` | Fixes every sampler RNG. Random when default. |
| Temperature | `--temp` | 0.80 | Divides logits. 0 with the greedy shortcut means argmax. |
| Top-k | `--top-k` | 40 | Keeps `k` candidates. `<= 0` disables. |
| Top-p | `--top-p` | 0.95 | Nucleus cutoff. 1.0 disables. |
| Min-p | `--min-p` | 0.05 | Relative probability floor. 0 disables. |
| Top-n-sigma | `--top-nsigma` | -1.0 | Standard-deviation cutoff. `<= 0` disables. |
| Typical | `--typical` | 1.00 | Locally typical sampling. 1.0 disables. |
| XTC probability | `--xtc-probability` | 0.00 | Chance to remove top tokens. 0 disables. |
| XTC threshold | `--xtc-threshold` | 0.10 | Probability above which tokens may be removed. `> 0.5` disables. |
| Dynamic temperature | `--dynatemp-range`, `--dynatemp-exp` | 0.0, 1.0 | Range and entropy exponent for `temp_ext`. Range 0 disables. |
| Repeat penalty | `--repeat-penalty` | 1.00 | Multiplies/divides logits of recent tokens. 1.0 disables. |
| Repeat window | `--repeat-last-n` | 64 | How many recent tokens are penalized. 0 disables. |
| Presence/frequency | `--presence-penalty`, `--frequency-penalty` | 0.0, 0.0 | Additive penalties by occurrence. |
| DRY | `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n`, `--dry-sequence-breaker` | 0.0, 1.75, 2, 64, `\n : " *` | Repetition penalty for sequences. Multiplier 0 disables. |
| Adaptive-p | `--adaptive-target`, `--adaptive-decay` | -1.0, 0.90 | Target probability and EMA decay. Negative target disables. |
| Mirostat | `--mirostat`, `--mirostat-lr`, `--mirostat-ent` | 0, 0.10, 5.00 | Version, learning rate `eta`, target surprise `tau`. 0 disables. |
| Grammar | `--grammar`, `--grammar-file`, `--json-schema` | none | Constrains output. JSON schema is converted to a grammar. |
| Lazy grammar | set by the server or chat layer (`grammar_lazy`, grammar triggers) | false | Wait for a trigger before constraining. No direct CLI flag in `common/arg.cpp`. |
| Reasoning budget | `--reasoning-budget` and related options | -1 (disabled) | Limits tokens inside a reasoning block and can force its end. |
| Backend sampling | `-bs`, `--backend-sampling` | false | Tries to run the chain in the graph. Ignored with grammar or reasoning budget. |

The chain order is the most important knob. For example, putting `top-k` after `top-p` can only shrink an already-shrunk set, while putting it before changes the probabilities top-p sees. Temperature must precede `dist`. Grammar is applied outside the chain in the common wrapper, so no chain order can override it.

## How it connects

Sampling sits between the model graph and the next decode step. Section 08 covers how the context stores KV cache and produces logits. `common_sampler_sample()` reads the logits row, chooses a token, and `common_sampler_accept()` updates history. The next iteration appends that token to the batch. Section 10 covers the vocabulary that turns token ids into pieces, and the chat/template layer that decides when a grammar or reasoning budget is needed.

The grammar machinery is also used outside plain generation. `common/chat.cpp` calls `json_schema_to_grammar()` when a chat request carries a JSON schema, and the PEG parser parses tool-call content according to the chat template. `docs/function-calling.md` describes that flow. The reasoning budget is another sampler in the same family: it watches for a start sequence, counts tokens, and then forces the end sequence.

The two paths, CPU and backend, meet at the same chain. On the CPU path the chain runs after decode. On the backend path `llama_context` attaches the chain with `llama_set_sampler()`, and `llm_graph_context::build_sampling()` adds its nodes to the graph, so the sampled token tensor comes back with the graph output.

```mermaid
flowchart TD
    A["common_sampler_sample"] --> B["llama_synchronize and set_logits"]
    B --> C["llama_get_sampled_token_ith"]
    C --> D{"backend already sampled?"}
    D -- "yes" --> E["return that token"]
    D -- "no" --> F["apply reasoning budget"]
    F --> G["apply grammar if grammar_first"]
    G --> H["apply sampler chain"]
    H --> I{"grammar active and not grammar_first?"}
    I -- "no" --> J["return selected token"]
    I -- "yes" --> K["check token against grammar"]
    K --> L{"token valid?"}
    L -- "yes" --> J
    L -- "no" --> M["reset logits, apply grammar first"]
    M --> N["apply chain again"]
    N --> O["return resampled token"]
```

## Not confirmed

- The claim that PEG lookahead constructs have no GBNF equivalent and are emitted as empty rules comes from reading `common_peg_arena::build_grammar`; I did not generate and run a grammar to observe it.
- Descriptions of each sampler's effect are from reading the apply functions, not from running models. Edge cases such as exact tie-breaking, and the precise numerical behavior of typical, XTC, mirostat and adaptive-p, were not exercised.
- The exact mapping of every CLI flag to every `common_params_sampling` field was sampled from `common/arg.cpp`, not audited line by line.
- llguidance's internal matching behavior is not in this repository; I only describe the wrapper in `common/llguidance.cpp` and `docs/llguidance.md`.
- Backend sampling is marked experimental in `include/llama.h`; its interaction with graph reuse was read but not tested.
