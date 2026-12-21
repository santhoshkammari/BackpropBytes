# 01. Entrypoints, build system and the CLI

> Scope: `CMakeLists.txt`, `cmake/`, `Makefile`, `include/llama.h`, `include/llama-cpp.h`, `src/llama.cpp`, `src/llama-impl.{cpp,h}`, `common/arg.{cpp,h}`, `common/common.{cpp,h}`, `common/console.{cpp,h}`, `common/log.{cpp,h}`, `tools/cli/`, `app/`, `docs/build.md`. Source: llama.cpp commit 6a72ead.

## In one picture

This part is the front door of llama.cpp. A CMake build turns the source tree into one core library (`llama`), one shared utility library (`llama-common`), and a set of tool libraries and executables. The public C API lives in `include/llama.h`. The `llama-cli` tool is now a chat client: it either connects to a server or starts one inside its own process. The `llama` binary in `app/` is a dispatcher that links all tools together.

```mermaid
flowchart LR
    A["CMakeLists.txt"] --> B["ggml/ backend libraries"]
    A --> C["src/CMakeLists.txt"]
    A --> D["common/CMakeLists.txt"]
    A --> E["tools/CMakeLists.txt"]
    A --> F["app/CMakeLists.txt"]
    C --> G["llama library"]
    B --> G
    D --> H["llama-common"]
    H --> G
    E --> I["llama-cli-impl"]
    E --> J["llama-server-impl"]
    I --> J
    I --> K["llama-cli"]
    J --> L["llama-server"]
    F --> M["llama (app binary)"]
    M --> I
    M --> J
```

## What this part does

The build system answers one question: which source files become which library or executable, and with which compiler flags. The top-level `CMakeLists.txt` sets the version, declares the options, adds the subdirectories (`ggml`, `src`, `vendor`, `common`, `tools`, `app`, ...) and writes the install rules. The subdirectory `CMakeLists.txt` files each own one target.

The C API is the product boundary. `include/llama.h` declares opaque types such as `llama_model` and `llama_context`, plain data structs such as `llama_model_params`, and about 247 `LLAMA_API` declarations. Other projects link `libllama` and call only these functions. `src/llama.cpp` implements the global and model-loading part of the API. The rest is implemented in sibling files in `src/`.

The `common/` library is the glue for the tools. It holds `common_params` (every user setting in one struct), the argument parser (`common/arg.cpp`), model and context creation (`common/common.cpp`), terminal input and output (`common/console.cpp`), and the logging thread (`common/log.cpp`).

The tools sit on top. `tools/cli/` builds `llama-cli`. At this commit, `llama-cli` is a client of the OpenAI-compatible HTTP server: it starts `llama-server` in a background thread when no `--server-base` is given, then chats over HTTP. `app/` builds a single `llama` binary that contains every tool as a subcommand.

## File map

| File | Lines | Role |
| --- | ---: | --- |
| `CMakeLists.txt` | 322 | Top-level build: version 1.2.0, options, subdirectories, install rules |
| `Makefile` | 9 | Stub: stops the build and points to `docs/build.md` |
| `cmake/common.cmake` | 58 | `llama_add_compile_flags()`: warnings, `-Werror`, sanitizers |
| `cmake/build-info.cmake` | 48 | Reads git commit and commit count into `BUILD_COMMIT` / `BUILD_NUMBER` |
| `cmake/git-vars.cmake` | - | Git variables for standalone builds |
| `cmake/license.cmake`, `cmake/win-app.cmake`, `cmake/*-clang.cmake`, `cmake/*-windows-*.cmake` | - | License embedding, Windows app manifests, cross-compile toolchains |
| `include/llama.h` | 1787 | The public C API: opaque types, enums, params structs, function families |
| `include/llama-cpp.h` | 35 | C++ `unique_ptr` wrappers with deleters for the C handles |
| `src/llama.cpp` | 614 | C API implementation: version, backend init, model load entry points, chat template, split paths, system info |
| `src/llama-impl.h` | 109 | Internal logging macros (`LLAMA_LOG_*`), `time_meas`, `format()`, GGUF helpers |
| `src/llama-impl.cpp` | 203 | Implements those helpers and the global logger state |
| `common/arg.h` | 161 | `common_arg`, `common_params_context`, parse function declarations |
| `common/arg.cpp` | 4981 | The whole option table, env handling, config files, CLI parsing |
| `common/common.h` | 1442 | `common_params` and its sub-structs, `common_batch`, helper declarations |
| `common/common.cpp` | 2994 | `common_init()`, `common_init_result`, parameter conversion, tokenize helpers, threadpools |
| `common/console.h` | 46 | Terminal API: `console::init`, `readline`, `log`, `error`, spinner |
| `common/console.cpp` | 1165 | Raw terminal input, line editing, completion, colors, display modes |
| `common/log.h` | 148 | Log levels, `common_log` API and `LOG_*` macros |
| `common/log.cpp` | 566 | Log queue and worker thread, colors, prefixes, timestamps, JSONL |
| `tools/cli/main.cpp` | 5 | `main()` calls `llama_cli(argc, argv)` |
| `tools/cli/cli.cpp` | 68 | `llama_cli()`: parse, init backend, install signal handler, run context |
| `tools/cli/cli-context.h/.cpp` | 76 / 682 | Chat session state, server startup, message loop, SSE generation |
| `tools/cli/cli-client.h/.cpp` | 33 / 130 | Small HTTP client: GET, POST, POST with SSE, health wait |
| `tools/cli/cli-server.h` | 89 | Runs `llama_server` in a thread, free port, `/health` wait |
| `tools/cli/cli-ui.h` | 251 | Prompt editing, completion callback, display modes |
| `app/llama.cpp` | 159 | `main()` of the `llama` binary: command table and dispatch |
| `app/download.cpp` | 71 | `llama download`: resolve `-hf` / `-m` / `-mu` and print paths |
| `app/service.cpp` | 576 | `llama service start/stop/restart/status/run` and `llama serve` |
| `app/CMakeLists.txt` | 34 | Builds the `llama` executable and embeds licenses |
| `docs/build.md` | 917 | User build guide for every backend |

## How it works, step by step

### 1. Configure: the top-level `CMakeLists.txt`

The project needs CMake 3.14 or newer (`cmake_minimum_required(VERSION 3.14...3.28)`) and is declared as `project("llama.cpp" C CXX)`. The version is hard-coded: major 1, minor 2, patch 0. If `LLAMA_BUILD_IS_DEV` is ON (it is ON by default), the version string gets a `-dev` suffix.

Two global settings matter early. `CMAKE_RUNTIME_OUTPUT_DIRECTORY` and `CMAKE_LIBRARY_OUTPUT_DIRECTORY` are both set to `${CMAKE_BINARY_DIR}/bin`, so every executable and library lands in `build/bin`. If the source directory is the top-level project, `LLAMA_STANDALONE` is ON and `cmake/git-vars.cmake` is included. When llama.cpp is embedded in another project, `LLAMA_STANDALONE` is OFF and the tools are OFF by default.

`BUILD_SHARED_LIBS` defaults to ON, except for Emscripten and MinGW. The options split into four groups:

- Build switches: `LLAMA_BUILD_COMMON`, `LLAMA_BUILD_TESTS`, `LLAMA_BUILD_TOOLS`, `LLAMA_BUILD_EXAMPLES`, `LLAMA_BUILD_SERVER`, `LLAMA_BUILD_APP`, `LLAMA_BUILD_UI`, `LLAMA_CONNECT`, `LLAMA_TOOLS_INSTALL`.
- Code quality: `LLAMA_ALL_WARNINGS` (ON), `LLAMA_FATAL_WARNINGS` (OFF), and the three sanitizers `LLAMA_SANITIZE_THREAD`, `LLAMA_SANITIZE_ADDRESS`, `LLAMA_SANITIZE_UNDEFINED`.
- Third-party: `LLAMA_OPENSSL`, `LLAMA_SUBPROCESS`, `LLAMA_LLGUIDANCE`, `LLAMA_USE_SYSTEM_GGML`.
- WASM-only options: `LLAMA_WASM_MEM64`, `LLAMA_WASM_SINGLE_FILE`, `LLAMA_BUILD_HTML`.

Old `LLAMA_CUBLAS`, `LLAMA_METAL`, `LLAMA_SYCL` and similar options are mapped to the `GGML_*` names by `llama_option_depr()`. They print a deprecation message and, for `LLAMA_CUBLAS`, a fatal error.

After the options, the file adds `ggml` (unless a system ggml is used), then `src`, `vendor`, `common`, `tests`, `examples`, `pocs`, `tools` and `app`, each behind its option. It finishes with install rules: `GNUInstallDirs`, the package config `llama-config.cmake`, the version file, and `llama.pc`. The installed public headers are exactly `include/llama.h` and `include/llama-cpp.h`, set as `LLAMA_PUBLIC_HEADERS` on the `llama` target.

### 2. Targets: from source lists to binaries

`src/CMakeLists.txt` lists `LLAMA_CORE_SOURCES`: `llama.cpp`, `llama-impl.cpp`, `llama-context.cpp`, `llama-model.cpp`, `llama-vocab.cpp`, `llama-sampler.cpp`, `llama-batch.cpp`, the memory and KV cache files, and others. It also globs `models/*.cpp`. All of them go into `add_library(llama ...)`.

Two build details are worth knowing. First, the library uses a unity build (`UNITY_BUILD ON`, batch size 16) to compile faster, but every core source is marked `SKIP_UNITY_BUILD_INCLUSION`, so only the model files are merged. Second, `llama` links `ggml` as PUBLIC and `Threads::Threads` as PRIVATE. With `BUILD_SHARED_LIBS`, it defines `LLAMA_SHARED` for consumers and `LLAMA_BUILD` for itself; those macros drive the `LLAMA_API` import/export attribute in `llama.h`.

`common/CMakeLists.txt` creates two targets. `llama-common-base` is a static library with one generated file, `build-info.cpp`, built from `build-info.cpp.in`. The git index is added as a configure dependency, so the build number updates when git changes. `llama-common` compiles `arg.cpp`, `common.cpp`, `console.cpp`, `log.cpp`, the chat and JSON helpers, the Jinja runtime, and more. It links `vendor::nlohmann` and `vendor::sheredom` as PUBLIC, `cpp-httplib` as PRIVATE, and `llama` plus `Threads::Threads` as PUBLIC. When `LLAMA_SUBPROCESS` is ON, it defines `LLAMA_SUBPROCESS` for its consumers.

`tools/CMakeLists.txt` adds every tool. The CLI and server are added only if `LLAMA_BUILD_SERVER` is ON, and the web UI subdirectory `ui/apps/chat` is added first. `tools/cli/CMakeLists.txt` builds `llama-cli-impl` from `cli.cpp`, `cli-client.cpp` and `cli-context.cpp`, linking `llama-server-impl` and `llama-common`. Then it builds the `llama-cli` executable from the 5-line `main.cpp`. `tools/server/CMakeLists.txt` builds `server-context` (static, links `llama-common` and `mtmd`), `llama-server-impl` (links `server-context`, `llama-ui` and `cpp-httplib`), and the `llama-server` executable from `main.cpp`.

`app/CMakeLists.txt` builds `llama-app` with output name `llama` from `llama.cpp`, `download.cpp` and `service.cpp`. It links `llama-server-impl`, `llama-cli-impl`, `llama-completion-impl`, `llama-bench-impl`, `llama-batched-bench-impl`, `llama-fit-params-impl`, `llama-quantize-impl` and `llama-perplexity-impl`. So the `llama` binary contains every tool in one process.

### 3. Libraries and backends that reach `llama-cli` and `llama-server`

The link chain is the key to how backends appear:

- `llama-cli` → `llama-cli-impl` → `llama-server-impl` + `llama-common`.
- `llama-server-impl` → `server-context` + `llama-ui` + `cpp-httplib`.
- `server-context` → `llama-common` + `mtmd`.
- `llama-common` → `llama` + `llama-common-base` + vendor libraries.
- `llama` → `ggml` (PUBLIC).

`ggml` is where the compute backends attach. In `ggml/src/CMakeLists.txt`, `ggml_add_backend()` includes each enabled backend directory (CPU, CUDA, Metal, Vulkan, SYCL, HIP, CANN, RPC, ...). With `GGML_BACKEND_DL=ON`, each backend is a MODULE library loaded at runtime, and `ggml` only gets a build dependency. Without it, `target_link_libraries(ggml PUBLIC ${backend})` links the backend into `ggml`, and therefore into `llama` and every tool that links `llama`. At runtime, `llama_backend_init()` in `src/llama.cpp` calls `ggml_backend_load_all()` when no backend is registered.

This is why a build with `-DGGML_CUDA=ON` gives a `llama-cli` that can offload to CUDA without any CLI code change. The CLI only passes the device list and `n_gpu_layers` into `llama_model_params`.

### 4. The public C API in `include/llama.h`

`include/llama.h` includes `ggml.h`, `ggml-cpu.h`, `ggml-backend.h`, `ggml-opt.h` and `gguf.h`, then opens `extern "C"`. Its types fall into three groups.

Opaque handles:

| Type | Meaning |
| --- | --- |
| `llama_vocab` | Tokenizer and token metadata |
| `llama_model` | Loaded weights and hyperparameters |
| `llama_context` | Runtime state: KV memory, compute buffers, samplers |
| `llama_sampler` | One sampling step or a chain of steps |
| `llama_memory_t` | Pointer to the internal `llama_memory_i` interface |

Value types: `llama_pos`, `llama_token` and `llama_seq_id` are all `int32_t`. `llama_token_data` and `llama_token_data_array` carry sampling candidates. `llama_batch` is the old batch layout and is marked DEPRECATED in favor of `llama_batch_ext`. `llama_model_params` and `llama_context_params` are the two big configuration structs. `llama_model_kv_override` and `llama_model_tensor_buft_override` adjust loading.

Enums describe the rest: `llama_vocab_type`, `llama_rope_type`, `llama_token_attr`, `llama_ftype`, `llama_rope_scaling_type`, `llama_pooling_type`, `llama_attention_type`, `llama_flash_attn_type`, `llama_split_mode`, `llama_load_mode`, `llama_lazy_mode`, `llama_context_type` and `llama_dflash_variant`.

The function families, in header order, are:

1. Build and backend: `llama_flash_attn_type_name`, `llama_load_mode_name`, `llama_max_devices`, `llama_supports_mmap`, `llama_supports_gpu_offload`, `llama_backend_init`, `llama_backend_free`, `llama_numa_init`.
2. Model: `llama_model_default_params`, `llama_model_load_from_file`, `llama_model_load_from_splits`, `llama_model_load_from_file_ptr`, `llama_model_init_from_user`, `llama_model_free`, metadata getters, size, params count, chat template.
3. Adapters: `llama_adapter_lora_init`, `llama_adapter_lora_free`, `llama_set_adapter_lora`, `llama_set_adapter_cvec`.
4. Context: `llama_context_default_params`, `llama_init_from_model`, `llama_free`, `llama_n_ctx`, `llama_n_batch`, `llama_n_ubatch`, `llama_pooling_type`.
5. Memory: `llama_get_memory`, `llama_memory_clear`, `llama_memory_seq_rm`, `llama_memory_seq_cp`, `llama_memory_seq_keep`, `llama_memory_seq_add`, `llama_memory_seq_div`, `llama_memory_seq_pos_min`, `llama_memory_seq_pos_max`, `llama_memory_can_shift`.
6. State and sessions: `llama_state_get_size`, `llama_state_get_data`, `llama_state_set_data`, `llama_state_load_file`, `llama_state_save_file`, `llama_state_seq_get_size`, `llama_state_seq_get_data`, `llama_state_seq_set_data`, and the seq file variants.
7. Decoding: `llama_batch_get_one`, `llama_batch_init`, `llama_batch_free`, `llama_encode`, `llama_decode`, plus the extended batch API (`llama_batch_ext_init`, `llama_batch_ext_add_token`, `llama_batch_ext_set_pos`, `llama_batch_ext_set_output_logits`, ...).
8. Output: `llama_get_logits`, `llama_get_logits_ith`, `llama_get_embeddings`, `llama_get_embeddings_ith`, `llama_get_embeddings_seq`.
9. Samplers: `llama_sampler_chain_init`, `llama_sampler_chain_add`, `llama_sampler_init_top_k`, `llama_sampler_init_top_p`, `llama_sampler_init_min_p`, `llama_sampler_init_temp`, `llama_sampler_init_dist`, `llama_sampler_sample`, `llama_sampler_accept`, `llama_sampler_free`.
10. Vocabulary and text: `llama_model_get_vocab`, `llama_vocab_n_tokens`, `llama_tokenize`, `llama_token_to_piece`, `llama_detokenize`, `llama_vocab_is_eog`.
11. Chat templates: `llama_chat_apply_template`, `llama_chat_builtin_templates`.
12. Utilities: `llama_split_path`, `llama_split_prefix`, `llama_print_system_info`, `llama_log_set`, and the performance timers.

`src/llama.cpp` implements only part of this. It holds the global functions (`llama_backend_init`, `llama_numa_init`, `llama_backend_free`), the capability queries, model loading entry points (`llama_model_load_from_file`, `llama_model_load_from_splits`, `llama_model_load_from_file_ptr`, `llama_model_init_from_user`), `llama_model_save_to_file`, `llama_chat_apply_template`, the split path helpers and `llama_print_system_info`. The rest is defined in other translation units: `llama_model_default_params` and `llama_model_free` in `src/llama-model.cpp`, `llama_context_default_params` and `llama_init_from_model` in `src/llama-context.cpp`, tokenization in `src/llama-vocab.cpp`, samplers in `src/llama-sampler.cpp`, batches in `src/llama-batch.cpp`, and memory functions in the `src/llama-memory*.cpp` and `src/llama-kv-cache*.cpp` files. The C API is one surface spread over many files, not one file.

`include/llama-cpp.h` is a small C++ convenience header. It defines deleters that call `llama_model_free`, `llama_free`, `llama_sampler_free`, `llama_adapter_lora_free` and `llama_batch_ext_free`, then typedefs `llama_model_ptr`, `llama_context_ptr`, `llama_sampler_ptr`, `llama_adapter_lora_ptr` and `llama_batch_ext_ptr` as `std::unique_ptr`. `common/common.cpp` uses these types.

### 5. CLI options: `common_arg` and `common_params_parser_init`

`common/arg.h` defines `common_arg`, one command-line option. Its fields are:

| Field | Purpose |
| --- | --- |
| `args`, `args_neg` | Positive names (`--color`) and negative names (`--no-color`) |
| `value_hint`, `value_hint_2` | Help text for one or two values |
| `env` | Environment variable name (`LLAMA_ARG_*`) |
| `help` | Help text |
| `examples`, `excludes` | Which `llama_example` tools see this option |
| `is_sampling`, `is_spec`, `is_preset_only` | Grouping flags for help and preset handling |
| `handler_void`, `handler_string`, `handler_str_str`, `handler_int`, `handler_bool` | One function pointer per value shape |

The constructor overloads pick a handler type from the function signature. For example, a `void(common_params &, int)` lambda becomes `handler_int`.

Registration happens in `common_params_parser_init()` in `common/arg.cpp`. It creates a `common_params_context`, which holds the `common_params` reference and a `std::vector<common_arg> options`. A local lambda, `add_opt`, filters each option by example:

```cpp
auto add_opt = [&](common_arg arg) {
    const bool inherit_common = ex != LLAMA_EXAMPLE_DOWNLOAD;
    if ((arg.in_example(ex) || (inherit_common && arg.in_example(LLAMA_EXAMPLE_COMMON))) && !arg.is_exclude(ex)) {
        ctx_arg.options.push_back(std::move(arg));
    }
};
```

Then the file registers options one by one, for example:

```cpp
add_opt(common_arg(
    {"-m", "--model"}, "FNAME",
    string_format("model path to load (default: %s)", params.model.path.c_str()),
    [](common_params & params, const std::string & value) {
        params.model.path = value;
    }
).set_env("LLAMA_ARG_MODEL"));
```

`set_examples({...})` narrows an option to specific tools. `set_env()` both records the env name and appends "(env: ...)" to the help text. `-c/--ctx-size`, `-ngl/--gpu-layers`, `-b/--batch-size`, `-ub/--ubatch-size`, `-t/--threads`, `-np/--parallel`, `-hf/--hf-repo` and hundreds more follow the same pattern. `--server-base` is registered only for `LLAMA_EXAMPLE_CLI`.

### 6. Parse order: config file, environment, command line

`common_params_parse()` calls `common_params_parser_init()`, keeps a copy of the original params, and calls `common_params_parse_ex()`. The order of application is:

1. Config files. `common_params_apply_system_config()` reads `/etc/llama.cpp/config.ini` and the user config (`${XDG_CONFIG_HOME:-~/.config}/llama.cpp/config.ini`, or `%APPDATA%` on Windows), in that order, using the preset loader. Unknown keys are ignored.
2. Environment variables. For each option with an `env`, `get_value_from_env()` reads it. A negated option also checks `LLAMA_ARG_NO_*`.
3. Command line arguments. The parser builds an `arg_to_options` map from every positive and negative name, then walks `argv`. Only `--` arguments get `_` normalized to `-`. Unknown arguments throw `invalid_argument`. Repeated arguments log a deprecation warning.
4. Post-processing. CPU params are normalized, the mmproj device is defaulted, and the model is resolved: `common_models_handler_init()` plus `common_models_handler_apply()` download `-hf`, `-mu` or `-dr` models and set `params.model.path`. Unless the tool is the server, the download tool or graph export, a missing model after this step is an error, unless `--usage`, `--completion-bash` or `--server-base` is set.
5. Escapes, KV override termination, CORS defaults, tensor buffer override padding and chat template validation.

`common_params_parse()` then handles the two early exits. If `params.usage` is set (`-h`), it prints the grouped usage and calls `exit(0)`. If `params.completion` is set (`--completion-bash`), it prints the bash completion script and exits. An `invalid_argument` restores the original params and returns false. Any other exception exits with code 1.

### 7. From `common_params` to model, context and batch

`common_init()` in `common/common.cpp` prepares the process: on Windows it sets the console to UTF-8, it turns on log prefixes and timestamps, and it routes llama's log callback to `common_log_default_callback`. `llama_log_set` in `src/llama-impl.cpp` stores that callback in the global `g_logger_state`.

`common_init_from_params()` creates a `common_init_result`. Its constructor does the real work:

```cpp
common_init_result::common_init_result(common_params & params, bool model_only) {
    common_moe_cache_fit(params);
    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);
    common_fit_apply(params, mparams, cparams);

    llama_model * model = common_model_load(params.model.get_paths(), mparams);
    // ... lora, sampler setup ...
    llama_context * lctx = llama_init_from_model(model, cparams);
    pimpl->threadpools.init(lctx, params);
}
```

`common_model_params_to_llama()` starts from `llama_model_default_params()` and copies `devices`, `n_gpu_layers`, `main_gpu`, `split_mode`, `load_mode`, `lazy_mode`, `tensor_split`, `check_tensors`, buffer overrides, KV overrides and the progress callback. `common_context_params_to_llama()` starts from `llama_context_default_params()` and copies `n_ctx`, `n_seq_max` (from `-np`), `n_batch`, `n_ubatch`, threads, RoPE/YaRN values, pooling, flash attention, KV cache types, MoE cache settings and more. `common_model_load()` calls `llama_model_load_from_file()` for one path, or `llama_model_load_from_splits()` for several shards.

Batches are wrapped by `common_batch` in `common/common.h`. It holds a `std::vector<token> tokens` that mirrors the entries, plus a `llama_batch_ext_ptr batch`. Methods such as `add()`, `add_seq()`, `set_output()`, `set_embd()` and `set_embd_state()` fill one entry and keep the mirror in sync. `get_sub_batch(off, n)` renders a slice into the underlying `llama_batch_ext` for `llama_decode()`. `common_batch_get_one()` builds a single-sequence batch from a token list.

### 8. The life of one `llama-cli` run

`tools/cli/main.cpp` is only:

```cpp
int llama_cli(int argc, char ** argv);
int main(int argc, char ** argv) { return llama_cli(argc, argv); }
```

`llama_cli()` in `tools/cli/cli.cpp` does six things:

1. Creates `common_params` and sets `params.verbosity = LOG_LEVEL_ERROR` (quiet by default).
2. Calls `common_init()` and `common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CLI)`.
3. Calls `llama_backend_init()` and `llama_numa_init(params.numa)`.
4. Installs a SIGINT/SIGTERM handler. The first signal sets `cli_context::interrupted()`. The second signal exits with code 130.
5. Creates `cli_context ctx_cli(params)` and calls `init()`.
6. Returns `ctx_cli.run()`.

`cli_context::init()` in `tools/cli/cli-context.cpp` decides where generation will happen:

- With `--server-base`, it strips trailing slashes and uses that URL. It then lists models from `/v1/models`, asks the user to choose if there is more than one, and fetches `/props` for the model name, quantization, build info and supported modalities.
- Without `--server-base`, it requires a model source (`-m`, `-hf`, `-mu` or `-dr`), then creates a `cli_server` and calls `start(params)`. `cli_server::start()` gets a free port with `common_http_get_free_port()`, copies the params, overrides the port, and launches a `std::thread` that calls `llama_server(server_params, 0, nullptr)`. `wait_ready()` polls `http://127.0.0.1:<port>/health` every 200 ms until it returns 200.

In both cases `cli_client::wait_health()` confirms the server is ready. Then the output file is opened if `--output` is set.

`cli_context::run()` is the chat loop. It adds the system prompt, prints an ASCII banner with build, model, ftype and modalities, and then repeats:

1. Read a line with `ui::user_turn` (`console::readline`), unless `-p` gave a prompt, which is echoed once and cleared.
2. Handle a command: `/exit`, `/regen`, `/clear`, `/read <file>`, `/glob <pattern>`, `/image`, `/audio`, `/video`. Media files are base64-encoded and staged as JSON content parts.
3. Push the text as a user message into the JSON history.
4. `generate_completion()` sends `POST /v1/chat/completions` with `{"messages": ..., "stream": true, "timings_per_token": true}`. `cli_client::post_sse()` reads the response line by line, keeps only `data: ` lines, and passes each payload to a callback. The callback parses the chunk and extracts `delta.reasoning_content`, `delta.content` and `timings`, and feeds them to `ui::assistant_turn` for display.
5. Append the assistant message to the history, write it to the output file, and print tokens per second when `--show-timings` is on.
6. Break on `--single-turn`, otherwise loop.

On exit, the `cli_context` destructor calls `shutdown()`, which calls `llama_server_terminate()` if a local server exists, joins its thread, and closes the output file. The important fact is that `llama-cli` never calls `llama_decode()` itself. At this commit it is an HTTP chat client around the same server code.

```mermaid
flowchart TD
    A["main.cpp: main()"] --> B["cli.cpp: llama_cli()"]
    B --> C["common_params_parse()"]
    C --> D["llama_backend_init()"]
    D --> E["cli_context::init()"]
    E -->|"--server-base given"| F["cli_client connects to remote server"]
    E -->|"no server-base"| G["cli_server::start() spawns llama_server thread"]
    G --> H["wait_ready() polls /health"]
    F --> I["wait_health()"]
    H --> I
    I --> J["fetch_server_props() reads /props"]
    J --> K["cli_context::run()"]
    K --> L["read input via ui::user_turn"]
    L --> M["push_user_message()"]
    M --> N["generate_completion() POST /v1/chat/completions"]
    N --> O["post_sse() parses data: lines"]
    O --> P["ui::assistant_turn prints delta"]
    P --> Q{"single_turn?"}
    Q -->|"no"| L
    Q -->|"yes"| R["shutdown() stops local server"]
```

### 9. `app/`: the unified `llama` binary

`app/llama.cpp` builds the multi-command front end. It declares the visible functions `llama_serve` and `llama_cli`, the hidden ones (`llama_server`, `llama_completion`, `llama_bench`, ...), and a static `command cmds[]` table. Each row has a name, a description, aliases, a hidden flag, a function pointer and an optional `flags` flag that allows `--name` syntax.

`main()` takes `argv[1]` (or `"help"`), matches it against the table, sets the `LLAMA_APP_CMD` environment variable to the canonical name, and calls `cmd.func(argc - 1, argv + 1)`. The comment in the code explains why: the router's child processes re-invoke the binary and need to know which command they are. Aliases include `server` for `serve`, `client` for `cli`, `get` for `download`, `complete` for `completion` and `credits` for `licenses`. `version`, `licenses` and `help` also accept the `--` form.

`app/download.cpp` is `llama download`. It parses with `LLAMA_EXAMPLE_DOWNLOAD`, resolves the model source with the same `common_models_handler` used by the CLI, and prints the resulting path of the model, the mmproj file and the draft model.

`app/service.cpp` is `llama service` and `llama serve`. `llama service` supports `start`, `stop`, `restart`, `status` and `run`. The service is a background router: `service_run()` re-invokes the same binary as `service run --detached`, redirects stdout/stderr to a log file, and calls `llama_server()`. A lock file and a Unix socket let other commands talk to it (`/service/status`, `/service/stop`, `/service/spawn`). `llama serve` is the friendly front: if the arguments contain no model, or only print options, or name a preset repo, it runs a router directly; otherwise it asks the running service to spawn the model, streams the model log, and prints download progress until the model is ready.

The difference from `tools/cli` is packaging, not logic. `tools/cli` produces the standalone `llama-cli` executable and the `llama-cli-impl` library. `app/` produces the `llama` executable that links `llama-cli-impl` plus every other tool library, so `llama cli` runs the same code as `llama-cli`.

### 10. `Makefile` and `docs/build.md`

The old Makefile build is gone. `Makefile` is 9 lines and expands `$(error ...)`: "The Makefile build has been replaced by CMake." `docs/build.md` is the user guide that replaces it. It starts with the plain CPU build:

```bash
cmake -B build
cmake --build build --config Release
```

Then it documents BLAS, Metal, SYCL, CUDA, MUSA, HIP, HRX, Vulkan, CANN, ZenDNN, KleidiAI, OpenCL, Android, OpenVINO and Hexagon backends. It also covers static builds (`-DBUILD_SHARED_LIBS=OFF`), OpenSSL, and Windows toolchains. The built programs are shown as `./build/bin/llama-cli` and `./build/bin/llama-server`, which matches the `CMAKE_RUNTIME_OUTPUT_DIRECTORY` setting in the top-level CMake file.

## Key data structures

### `common_arg` (one CLI option)

| Field | Type | Meaning |
| --- | --- | --- |
| `args` | `std::vector<const char *>` | All positive names, first is the short form |
| `args_neg` | `std::vector<const char *>` | Negative names like `--no-color` |
| `value_hint`, `value_hint_2` | `const char *` | Placeholder text for 1 or 2 values |
| `env` | `const char *` | Environment variable, usually `LLAMA_ARG_*` |
| `help` | `std::string` | Help text shown by `-h` |
| `examples`, `excludes` | `std::set<llama_example>` | Tool filter |
| `is_sampling`, `is_spec`, `is_preset_only` | `bool` | Help grouping and preset behavior |
| `handler_*` | function pointers | One of void, string, string+string, int, bool |

### `common_params` (selected groups)

| Group | Fields (examples) | Used by |
| --- | --- | --- |
| Generation | `n_predict`, `n_ctx`, `n_batch`, `n_ubatch`, `n_keep`, `n_parallel`, `n_sequences` | Context params |
| Sampling | `common_params_sampling sampling` (`temp`, `top_k`, `top_p`, `min_p`, `samplers`, `grammar`, `seed`) | Sampler setup |
| Model | `common_params_model model` (`path`, `url`, `hf_repo`, `hf_file`, `docker_repo`, `shards`) | Model loading |
| Offload | `devices`, `n_gpu_layers`, `main_gpu`, `tensor_split[128]`, `split_mode`, `load_mode`, `lazy_mode`, `fit_params` | `llama_model_params` |
| CPU | `cpuparams`, `cpuparams_batch` (threads, mask, priority, poll) | Threadpools |
| Memory | `cache_type_k`, `cache_type_v`, `kv_unified`, `swa_full`, `moe_cache_size` | `llama_context_params` |
| Speculative | `speculative` (types, draft model params, ngram settings) | Draft context |
| Multimodal | `mmproj`, `image`, `video_fps`, `image_min_tokens` | mtmd |
| Server | `port`, `hostnames`, `timeout_read`, `cache_ram_mib`, `api_keys`, `ssl_file_key` | HTTP server |
| CLI | `server_base`, `prompt`, `system_prompt`, `interactive`, `single_turn`, `multiline_input`, `show_timings`, `out_file` | CLI loop |
| Misc | `verbosity`, `use_color`, `offline`, `escape`, `lora_adapters`, `kv_overrides` | Everything |

### `llama_model_params` and `llama_context_params`

`llama_model_params` holds `devices`, `tensor_buft_overrides`, `n_gpu_layers`, `split_mode`, `load_mode`, `lazy_mode`, `main_gpu`, `tensor_split`, `progress_callback`, `kv_overrides`, and booleans `vocab_only`, `check_tensors`, `use_extra_bufts`, `no_host`, `no_alloc`, `load_mtp`.

`llama_context_params` holds `n_ctx`, `n_batch`, `n_ubatch`, `n_seq_max`, `n_rs_seq`, `n_outputs_max`, `n_threads`, `n_threads_batch`, the RoPE/YaRN fields, pooling/attention/flash-attention enums, `embeddings`, `offload_kqv`, `no_perf`, `op_offload`, `swa_full`, `kv_unified`, `type_k`, `type_v`, the MoE cache fields, the abort callback, and the optional backend sampler configuration.

### `cli_context`

| Field | Meaning |
| --- | --- |
| `params` | Copy of the parsed `common_params` |
| `client` | `cli_client` for the server URL |
| `server` | `std::optional<cli_server>`, set only when no `--server-base` |
| `model_name`, `model_ftype`, `build_info` | Read from `/props` |
| `has_vision`, `has_audio`, `has_video` | Modalities from `/props` |
| `output_file` | Optional `std::ofstream` for `-o` |
| `impl` | `unique_ptr<cli_context_impl>` with the JSON message history and pending media |

### `app` command row

| Field | Meaning |
| --- | --- |
| `name` | Canonical subcommand name |
| `desc` | One-line description in `llama help` |
| `aliases` | Alternative names |
| `hidden` | Shown only with `llama help all` |
| `func` | `int (*)(int, char **)` entry point |
| `flags` | Allows `--name` as well as `name` |

## Pseudocode

The following snippets are simplified from the real code.

**1. Parameter parsing (`common/arg.cpp`, `common_params_parse_ex`)**

```cpp
bool common_params_parse_ex(int argc, char ** argv, common_params_context & ctx) {
    common_log_set_verbosity_thold(ctx.params.verbosity);
    apply_config_file(ctx.params, ctx.ex);      // /etc and ~/.config ini

    map<string, pair<common_arg *, bool>> by_name;
    for (auto & opt : ctx.options) {
        for (auto a : opt.args)     by_name[a] = { &opt, true  };
        for (auto a : opt.args_neg) by_name[a] = { &opt, false };
    }

    for (auto & opt : ctx.options) {            // environment first
        string value;
        if (opt.get_value_from_env(value)) {
            opt.dispatch(ctx.params, value);    // void / int / bool / string
        }
    }

    for (int i = 1; i < argc; i++) {            // then the command line
        string arg = argv[i];
        if (arg.starts_with("--")) replace(arg, '_', '-');
        auto [opt, positive] = by_name.at(arg); // throws if unknown
        opt->dispatch(ctx.params, positive, argv, i);
    }

    resolve_model(ctx.params);                 // download -hf / -mu, set path
    return true;
}
```

**2. Model and context creation (`common/common.cpp`)**

```cpp
common_init_result::common_init_result(common_params & p) {
    common_moe_cache_fit(p);                        // pick MoE cache size
    llama_model_params   mp = common_model_params_to_llama(p);
    llama_context_params cp = common_context_params_to_llama(p);
    common_fit_apply(p, mp, cp);                    // shrink to fit the devices

    llama_model * model = common_model_load(p.model.get_paths(), mp);
    if (!model) return;

    for (auto & la : p.lora_adapters) load_lora(model, la);
    init_sampler_from_model(model, p.sampling);

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return;

    threadpools.init(ctx, p);                       // CPU thread pools
}
```

**3. The chat loop (`tools/cli/cli-context.cpp`)**

```cpp
int cli_context::run() {
    add_system_prompt();
    show_banner();

    while (true) {
        string line = read_input();                // ui::user_turn
        if (line.empty()) break;                    // EOF
        if (handle_command(line)) continue;         // /clear, /read, ...

        push_user_message(line);
        generated_content out;
        cli_timings t;
        generate_completion(out, t);               // POST /v1/chat/completions, SSE

        messages.push_back({ {"role", "assistant"},
                             {"content", out.content} });
        if (params.single_turn) break;
    }
    return 0;
}
```

## Knobs

### Build options (CMake)

| Option | Default | Effect |
| --- | --- | --- |
| `BUILD_SHARED_LIBS` | ON (OFF for Emscripten/MinGW) | Shared or static libraries |
| `LLAMA_BUILD_COMMON` | standalone | Build `llama-common` |
| `LLAMA_BUILD_TOOLS` | standalone | Build `tools/` |
| `LLAMA_BUILD_SERVER` | standalone | Build the server and the CLI |
| `LLAMA_BUILD_APP` | standalone | Build the unified `llama` binary |
| `LLAMA_BUILD_TESTS`, `LLAMA_BUILD_EXAMPLES` | standalone | Tests and examples |
| `LLAMA_BUILD_UI` | OFF | Build the embedded web chat UI |
| `LLAMA_SUBPROCESS` | ON except mobile/WASM | Subprocess support in common |
| `LLAMA_OPENSSL` | ON | HTTPS support |
| `LLAMA_LLGUIDANCE` | OFF | Build LLGuidance structured output |
| `LLAMA_FATAL_WARNINGS` | OFF | Add `-Werror` |
| `LLAMA_SANITIZE_ADDRESS`, `LLAMA_SANITIZE_THREAD`, `LLAMA_SANITIZE_UNDEFINED` | OFF | Sanitizers |
| `LLAMA_USE_SYSTEM_GGML` | OFF | Link an external ggml |
| `GGML_CUDA`, `GGML_METAL`, `GGML_VULKAN`, `GGML_SYCL`, `GGML_HIP`, ... | backend specific | Enable a compute backend |
| `GGML_BACKEND_DL` | OFF | Load backends as dynamic modules |
| `GGML_NATIVE` | ON | Tune for the build machine's CPU |

### Environment variables

| Variable | Read by | Effect |
| --- | --- | --- |
| `LLAMA_ARG_<NAME>` | `common_arg::get_value_from_env` | Default for the matching CLI option (`LLAMA_ARG_MODEL`, `LLAMA_ARG_CTX_SIZE`, `LLAMA_ARG_THREADS`, ...) |
| `LLAMA_ARG_NO_<NAME>` | Same | Sets a boolean option to false |
| `HF_TOKEN` | `-hft` / model download | Hugging Face token |
| `LLAMA_APP_CMD` | `app/llama.cpp`, `app/service.cpp` | Tells re-invoked child processes which command they are |
| `XDG_CONFIG_HOME` | Config file lookup | Location of the user `config.ini` |
| `HOME` | `/glob` and path expansion | Home directory |
| `CUDA_VISIBLE_DEVICES` and vendor equivalents | ggml backend | Restricts visible GPUs (documented in `docs/build.md`) |

### CLI flags (the ones in scope)

| Flag | Option | Effect |
| --- | --- | --- |
| `-m, --model` | `LLAMA_ARG_MODEL` | Model path |
| `-hf, --hf-repo` | `LLAMA_ARG_HF_REPO` | Download a Hugging Face model |
| `-c, --ctx-size` | `LLAMA_ARG_CTX_SIZE` | Context size |
| `-ngl, --gpu-layers` | `LLAMA_ARG_N_GPU_LAYERS` | Layers on GPU |
| `-b, --batch-size`, `-ub, --ubatch-size` | `LLAMA_ARG_BATCH`, `LLAMA_ARG_UBATCH` | Batch sizes |
| `-t, --threads` | `LLAMA_ARG_THREADS` | CPU threads |
| `-np, --parallel` | `LLAMA_ARG_N_PARALLEL` | Parallel sequences |
| `-p, --prompt`, `-n, --predict` | - | Prompt and token limit |
| `--server-base URL` | - | Use an existing server (CLI only) |
| `-st, --single-turn` | - | One turn, then exit |
| `-o, --output FILE` | - | Save the transcript |
| `--jinja` / `--no-jinja` | `LLAMA_ARG_JINJA` | Chat template engine |
| `-lv, --verbosity` | `LLAMA_ARG_LOG_VERBOSITY` | Log threshold (0-5) |

## How it connects

The C API in `include/llama.h` is the contract between `src/` and everything else. `common/` includes it, wraps model and context creation in `common_init_result`, and exposes the result to every tool. `tools/cli` links `llama-server-impl`, so the CLI and the server share the same chat and HTTP code. `app/` links all the tool implementation libraries, so the `llama` binary can dispatch to any of them. The compute backends arrive through `ggml`, which `llama` links PUBLIC; the tools never touch a backend directly.

The data flow for one chat turn is: CLI text → JSON messages → HTTP `POST /v1/chat/completions` → server (in-process thread or remote) → chat template → tokenize → `llama_decode()` in `src/llama-context.cpp` → sampler → detokenize → SSE chunks → CLI display. The next sections of this guide cover the server, the model, the context and the sampler that sit in the middle of that chain.

## Not confirmed

- `common/console.cpp` and `common/log.cpp` were read at the header level and in their first sections only. The exact line-editing key bindings and the log queue's full internals are not described here.
- `tools/cli/cli-ui.h` is 251 lines. I read its first 120 lines; the full display-mode implementation is not covered.
- The `llama-ui` target (web UI from `ui/apps/chat`) is outside this scope and was not read.
- `cmake/git-vars.cmake` and several platform toolchain files were listed but not read in full.
- The count "247 `LLAMA_API` declarations" comes from a grep of `include/llama.h`. Some of those occur on multi-line declarations, so the number is a count of occurrences, not a verified count of distinct functions.
- `docs/build.md` documents backends and options. I confirmed its main build commands and output paths against the CMake files, but not every backend section.
