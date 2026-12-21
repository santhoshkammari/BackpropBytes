# 14. Observability and configuration

> Scope: `python/sglang/srt/observability/` (`metrics_collector.py`, `req_time_stats.py`, `prometheus_exposition.py`, `trace.py`, `trace_async.py`, `request_logger.py`, `request_dump.py`, `profile_utils.py`, `forward_pass_metrics.py`, `scheduler_stage_metrics.py`, `startup_time.py`), `server_args.py`, `arg_groups/` (`fields/`, `pipeline.py`, `arg_utils.py`, `overrides.py`, `resolution_hooks.py`), `runtime_context.py`, `environ.py`. Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart TD
  A["CLI, Engine kwargs or --config file"] --> B["ServerArgs: msgspec record of 12 field namespaces"]
  B --> C["resolve_once: one-shot, sealed"]
  C --> D["run_resolution_pipeline: ordered hooks"]
  D --> E["Declarations: resolved values plus reasons"]
  E --> F["RuntimeContext: published bags per namespace"]
  F --> G["get_schedule, get_memory, get_parallel, get_serving..."]
  G --> H["Scheduler, model runner, tokenizer, cache"]

  H --> I["SchedulerStats and per-request stage stamps"]
  I --> J["SchedulerMetricsCollector, TokenizerMetricsCollector"]
  J --> K["prometheus_client multiprocess files"]
  K --> L["PrometheusExpositionProcess renders /metrics"]
  I --> M["TraceReqContext: OTel spans to OTLP"]
  I --> N["RequestLogger and crash dumps"]
  O["EnvField: about 1000 SGLANG_* variables"] --> D
  O --> H
```

Two halves that meet in the middle. Configuration flows forward: a raw argument record is resolved once by an ordered pipeline, then published as immutable bags that every subsystem reads through accessor functions. Observability flows backward: each subsystem stamps timestamps and counters onto its requests and its scheduler stats, and collectors turn them into Prometheus text, OTel spans and log lines. The same `RuntimeContext` is what both halves read, which is why observability settings (`--enable-metrics`, `--enable-trace`) are just another namespace.

## What this part does

- **In:** command-line flags, `Engine(...)` keyword arguments, a `--config` JSON file, and `SGLANG_*` environment variables on the way in; per-request timestamps, queue depths, memory-pool counters and forward timings on the way out.
- **Out:** a resolved, validated `ServerArgs` record; a published `RuntimeContext` with typed namespace bags and a `ParallelContext`; and observability artifacts: `/metrics` Prometheus text, OTLP spans, request log lines, JSON dumps and profiler traces.
- **Why it exists:** the server has hundreds of interacting settings, many of which derive from others (a model family changes a default, a backend choice changes another). Resolution in one ordered place keeps those derivations consistent and testable, and a single context keeps every process reading the same resolved values instead of re-reading raw flags. Observability is the return path: without per-stage stamps you cannot tell which of the six processes a slow request waited in.

## File map

### Observability

| Path | One line |
| - | - |
| `observability/metrics_collector.py` | `SchedulerStats`, `QueueCount`, `DPBalanceStats`; `SchedulerMetricsCollector`, `TokenizerMetricsCollector`, `StorageMetricsCollector`, `RadixCacheMetricsCollector`, `EncoderMetricsCollector`, `ExpertDispatchCollector`; `_StatLoggerDIMixin`. About 3,000 lines. |
| `observability/req_time_stats.py` | `RequestStageConfig`, `RequestStage`, `ReqTimeStatsBase`, `APIServerReqTimeStats`, `DPControllerReqTimeStats`, `SchedulerReqTimeStats`, `EncoderReqTimeStats`; clock calibration and TTFT breakdown. |
| `observability/prometheus_exposition.py` | `PrometheusExpositionProcess`: renders the multiprocess registry in a helper process; `make_offloaded_metrics_app`. |
| `observability/trace.py` | OpenTelemetry setup (`process_tracing_init`), `TraceReqContext`, `TraceEvent`, `SpanAttributes`, trace levels, W3C header extraction. |
| `observability/trace_async.py` | Asynchronous span exporter used when `SGLANG_TRACE_ASYNC=1`. |
| `observability/request_logger.py` | `RequestLogger`: received/finished request lines, levels, formats, targets, secret redaction. |
| `observability/request_dump.py` | `build_request_dump`, `write_crash_dump`, `CrashDumpGrace` (a SIGQUIT handler that dumps before dying). |
| `observability/profile_utils.py` | `ProfileManager`, `_ProfilerTorch`, `_ProfilerMemory`, `_ProfilerCudart`, `_ProfilerRocprof`, `_ProfilerRPD`, stage triggers. |
| `observability/forward_pass_metrics.py` | `ForwardPassMetrics`, `WelfordAccumulator`, `FpmTiming`, `_FpmPublisherThread`: per-forward metrics over an IPC channel. |
| `observability/scheduler_stage_metrics.py` | `SchedulerStageMetricsRecorder` and the `@scheduler_stage_method` decorator: time spent per scheduler stage. |
| `observability/startup_time.py` | `build_scheduler_startup_time`, `aggregate_scheduler_startup_times`, `build_engine_startup_time`. |
| `observability/http_request_metrics.py`, `cpu_monitor.py`, `func_timer.py`, `mooncake_trace.py`, `roctx_profiler.py`, `utils.py` | HTTP-level metrics, CPU sampling, timing helpers, Mooncake traces, ROCm ranges. |

### Configuration

| Path | One line |
| - | - |
| `server_args.py` | `ServerArgs`: a msgspec record whose fields come from the namespace modules; `resolve_once`, `prepare_server_args`, `PortArgs`. |
| `arg_groups/fields/*.py` | One module per namespace: `serving`, `parallel`, `memory`, `schedule`, `spec`, `disagg`, `lora`, `mm`, `model`, `observability`, `exec_`, `device`. About 600 fields in all. |
| `arg_groups/arg_utils.py` | `A` (an `Annotated` alias), `Arg` (CLI metadata), `Derived` (computed at publish), `NS`, `namespace_of`, `record_fields`, `add_cli_args_from_dataclass`. |
| `arg_groups/pipeline.py` | `run_resolution_pipeline`: the ordered list of resolution and validation steps. |
| `arg_groups/resolution_hooks.py` | `run_hook`: call a step, allowing a plugin to replace it without changing its order. |
| `arg_groups/overrides.py` | `declare_resolution`, `resolution_result`, `run_post_process_pass`: how a resolved value and its reason are recorded. |
| `arg_groups/*_hook.py` | The individual steps: `model_hook`, `memory_hook`, `kv_cache_hook`, `parallel_hook`, `pd_disaggregation_hook`, `speculative_hook`, `lora_hook`, `mamba_hook`, `hicache_hook`, `serving_hook`, `validation_hook`, `platform_hook`, `cuda_graph_hook`, and model-specific hooks (`deepseek_v4_hook`, `kimi_k3_hook`, `glm5_next_hook`, ...). |
| `runtime_context.py` | `RuntimeContext`, `ParallelContext`, `Flags`, `Resources`, `ForwardFlags`, `PlatformContext`; `publish`, `get_*` accessors, overrides, snapshot/restore, role namespace auditing. |
| `environ.py` | `EnvField`, the `Envs` declaration of about 1000 `SGLANG_*` variables, `validate_env_values`, `freeze_env_reads`. |

## How it works, step by step

### 1. ServerArgs is assembled from namespaces, not written as one class

`ServerArgs` (`server_args.py`, line 279) is a record, not a hand-written dataclass with a thousand attributes. Each namespace lives in `arg_groups/fields/` as a msgspec `Struct` with `_NS_PATH` set (for example `Schedule._NS_PATH = "schedule"`), and the field modules are assembled into `ServerArgs`. A field is declared with an annotation:

```python
mem_fraction_static: A[Optional[float], "The fraction of memory used for static allocation"] = None
max_total_tokens: A[Optional[int], Arg(help="...", type_parser=human_readable_int)] = None
_max_running_requests_explicitly_set: A[Optional[bool], Arg(no_cli=True)] = None
launches_before_result = Derived(fn="...launches_before_result_of", doc="...")
```

`A` is `typing.Annotated`. `Arg(...)` carries CLI metadata (help, choices, aliases, `no_cli`, a type parser). `Derived(...)` marks a value that is not a leaf: it is computed at publish time from other leaves by the named function. `namespace_of(ServerArgs)` returns field → `"schedule.mem_fraction_static"`-style paths, and `add_cli_args_from_dataclass` generates the argparse flags from the same annotations, so the CLI cannot drift from the record.

### 2. resolve_once: one shot, sealed

`ServerArgs.__post_init__` does nothing on purpose: construction leaves the record unresolved, and launchers call `resolve_once()` (line 292) explicitly. That method:

1. returns immediately if `_resolution_finished` is set;
2. raises if `_resolution_failed` is set, because the hooks are not idempotent over their own output and a second pass would read a partial result as fresh input;
3. sets `_input_frozen`, runs the platform check, then `run_resolution_pipeline(self)`;
4. runs checkpoint-dependent validation (for example MPS + LoRA + attention backend combinations) through `resolving_view(self)`;
5. marks `_resolution_finished` in a `finally`.

The docstring is precise about the contract: a failed resolution cannot be retried on the same record; you build a new one.

### 3. The resolution pipeline

`run_resolution_pipeline` (`arg_groups/pipeline.py`) is an ordered script:

1. `validate_env_values()` checks `SGLANG_*` values before anything reads them.
2. A runtime optimization hook may rewrite the environment (spawned processes inherit it).
3. `server_args._raw_input` snapshots every field as the caller gave it, and `_resolved_overrides` keeps declarations made before the engine started.
4. Early validations run on the raw input (`validate_removed_options`, `validate_rust_server_unsupported_args`) before handlers derive other fields.
5. Serving handlers run (`handle_admin_api_key_env`, `handle_media_url_security`, `handle_watermark_config`, `handle_hicache`, `handle_offload_compatibility`, ...).
6. Model, parallel, memory, KV-cache, speculative, disaggregation, LoRA and platform hooks follow, each deriving defaults and validating.
7. Post-processing finalizes values that depend on the model config (prefill token budget, page size, sampling backend, pipeline-parallel overlap).

Every step is called through `run_hook(step, server_args)` rather than directly, so a plugin can replace one step without changing its position in the order. Derivations are recorded with `declare_resolution(server_args, reason, field=value)`, which appends to `_resolved_overrides`; `resolution_result` is then the pair (raw input, declarations), and `resolving_view(server_args)` exposes the effective values. This is what makes `--help`, logging and debugging able to say not just what a value is but why.

### 4. RuntimeContext: the published view

After resolution, `publish(...)` builds a `RuntimeContext` (`runtime_context.py`, line 1031). It holds:

- **Config bags**, one per namespace (`serving`, `parallel`, `memory`, `exec`, `schedule`, `spec`, `disagg`, `lora`, `mm`, `model`, `device`, `observability`), each a `_ConfigBag` of resolved leaves plus derived values. Accessors are `get_serving()`, `get_schedule()`, `get_memory()`, `get_parallel()`, and so on.
- **`ParallelContext`**, which exposes TP/PP/DP/EP/CP ranks, attention-TP widths, process groups, and helpers such as `attn_tp_size`.
- **`Flags`** (mutable runtime state: `CaptureFlags`, `MoeFlags`, `DpFlags`, `SpFlags`), **`Resources`** (process handles, the cached trace level), **`ForwardFlags`** (per-forward state), and **`PlatformContext`**.
- **Overrides**: `RuntimeContext.override` changes a bag for a scope or permanently; `snapshot_context` / `restore_context` / `reset_context` save and restore leaves, which tests use.

A useful audit mechanism: `SGLANG_ROLE_NAMESPACES` / `_record_namespace_read` can record which namespace fields each process role reads, and `_dump_recorded_namespace_reads` writes it out. That answers "which config does the tokenizer actually touch" from evidence, not from reading call sites.

### 5. Environ: the other configuration surface

`environ.py` declares about 1000 variables as `EnvField` descriptors in one `Envs` object: `envs.SGLANG_TRACE_LEVEL.get()`, `.set(...)`, `.override(...)` and `.clear()` (a context manager restores the old value). A field can be typed (int, bool, list, JSON), secret (`secret=True`, so it is redacted in dumps), and can have a callable default that reads other fields lazily (`_default_cache_subdir`, `_default_on_in_ci`). `validate_env_values()` parses every value once so a bad value fails at startup, not at first use. `freeze_env_reads()` memoizes reads for a hot process after startup; writes through `set`/`override`/`clear` drop the memo, while a raw `os.environ` write after freezing is not seen.

Environment variables are the escape hatch for behaviour that does not deserve a flag; the flag namespaces are the supported surface. `ServerArgs` resolution reads environment in specific hooks (`handle_environment_variables`), so the two surfaces meet in the pipeline rather than scattered across the code.

### 6. PortArgs and the process handshake

`PortArgs` (`server_args.py`, line 890) is the small record each subprocess needs to find the others: ZMQ IPC names for tokenizer→scheduler, scheduler→detokenizer, metrics; the NCCL port; the tokenizer worker IPC; the decoupled-spec IPC; the load-snapshot address and a shared `instance_id`. `PortArgs.init_new` allocates them from the resolved config, keeping ephemeral ports out of the way (it asks for a free port below the ephemeral range when the metrics port is bound early). This is the concrete link between configuration and the multi-process launch described in §01.

### 7. Metrics: from scheduler stats to Prometheus text

Each scheduler iteration produces a `SchedulerStats` (`metrics_collector.py`, line 77): running and queued request counts (`QueueCount`, with an optional per-priority breakdown), generation throughput, cache hit rate, memory-pool usage ratios (`token_usage` is the bottleneck across full-attention, sliding-window and Mamba pools; `full_token_usage`, `window_token_usage`, `swa_token_usage`, `mamba_usage`), absolute KV token counts (available, evictable, used), speculative-decoding acceptance, retracted and paused requests, PD disaggregation queue depths and KV transfer speed, utilization, CUDA-graph flag, LoRA pool usage, HiCache host tokens, streaming-session tokens and routing-key counts.

`SchedulerMetricsCollector.log_stats(stats)` (line 1600) maps each field to a Prometheus gauge or histogram. Startup constants (`emit_constants`, line 1741) are emitted once: max total tokens, weight/KV/graph memory in GB, page size, page count, context length, available GPU memory. The other collectors cover the rest of the system: `TokenizerMetricsCollector` (TTFT, inter-token latency, finished and aborted requests), `StorageMetricsCollector` (HiCache prefetch/backup), `RadixCacheMetricsCollector` (evictions, load-back, backup bytes, linker operations), `EncoderMetricsCollector` (multimodal cache state, queue wait, preprocess, forward, transfer), `ExpertDispatchCollector` (expert-load balance).

`_StatLoggerDIMixin` lets a deployment swap the `prometheus_client` classes for another backend (the Ray wrappers do this), and `resolve_collector_class(role, default)` lets the published `observability` bag register a replacement collector per role.

### 8. Prometheus exposition

The collectors write into `prometheus_client`'s multiprocess registry, stored under `PROMETHEUS_MULTIPROC_DIR` (an environment variable that must be set before the client is imported, which is why the collector imports it late). Rendering that registry can be slow and can block the event loop, so `PrometheusExpositionProcess` (`prometheus_exposition.py`, line 116) does it in a helper process: the first `/metrics` request starts it, requests are serialized over a pipe with a lock timeout, an exchange has an overall timeout, and a failed exchange kills the helper so the next request starts a clean one. `make_offloaded_metrics_app` builds the ASGI app around it. The result is that a Prometheus scrape costs the serving process almost nothing.

### 9. Per-request timing

Every request carries a time-stats object matching the process it is in: `APIServerReqTimeStats` (created, tokenized, dispatched, first token, last token, response sent), `DPControllerReqTimeStats` (dispatch to a DP rank), `SchedulerReqTimeStats` (wait-queue entry, forward entry, prefill finish, last decode, completion, retraction, and PD stages like bootstrap, transfer queue, KV transfer finish), `EncoderReqTimeStats` (multimodal encode start/end).

`RequestStage` (`req_time_stats.py`, line 156) is the catalogue of stages, each a `RequestStageConfig` with a name, a trace hierarchy level (1 = leaf, 2 = dispatch, 3 = composite, 4 = CPU batch) and a flag for whether it is observed as a metric. Timestamps use `time.perf_counter()`, which is not comparable across processes, so `calibrate_time_diff` measures each process's offset against a shared clock and `convert_time_to_realtime` maps local stamps onto a common timeline. That is what makes a TTFT breakdown (`compute_ttft_breakdown`) add up: tokenize, queue, prefill, decode, and the transfer stages between them.

### 10. Tracing

`trace.py` wraps OpenTelemetry. `process_tracing_init(otlp_endpoint, server_name, trace_modules)` is idempotent, builds a `TracerProvider` with a `BatchSpanProcessor` and an OTLP exporter (an async exporter instead when `SGLANG_TRACE_ASYNC=1`), and uses `TraceCustomIdGenerator` so span ids are nonzero and predictable for testing. FastAPI's own telemetry is disabled (`fastapi_telemetry_disabled_kwargs`) so only SGLang's spans are emitted.

Trace levels control cost. `SGLANG_TRACE_LEVEL` (default 3) sets the global level; `get_request_trace_level` lets a caller lower or raise it per request through `tracestate: sglang-trace-level=<n>`, but only on servers started with `SGLANG_ENABLE_REQUEST_TRACE_LEVEL=1` and never when the global level is 0. The level travels in the W3C trace context, so in PD disaggregation the prefill and decode servers trace the same request at the same depth.

`TraceReqContext` (line 374) is the per-request object: it creates a thread context per thread (`__create_thread_context`), can be pickled and sent to another process (`__getstate__` / `__setstate__`, `copy_for_thread`), and exposes `trace_slice` (a context manager for a timed span), `trace_event`, `abort` and `flush`. `TraceNullContext` is the no-op stand-in when tracing is off, so call sites never branch on it.

### 11. Logging, dumps and profiling

`RequestLogger` logs requests at receive and finish. `--log-requests-level` controls how much of the payload is printed, `--log-requests-format` chooses the format, and `--log-requests-target` sends lines to named loggers. Secrets are redacted (`_redact_field`, `_maybe_redact_watermark_secrets`), and multimodal payloads are summarized by count and byte length rather than dumped (`_summarize_multimodal`).

`request_dump.py` writes a JSON snapshot of a request (with a redacted config) on demand or on a crash. `CrashDumpGrace` installs a SIGQUIT handler that sets a dumping marker (`dumping_marker`, `dumping`), waits for the dump to finish, then re-raises the signal, so a crashed server leaves evidence instead of disappearing.

`ProfileManager` (`profile_utils.py`, line 78) starts and stops profilers on requests (the `/start_profile` and `/stop_profile` admin endpoints) or on a stage trigger (`_StageBasedTrigger`): torch CPU/CUDA, memory, cudart, ROCm rocprof, or RPD. Captured CUDA-graph traces can be exported to a directory (`export_cuda_graph_capture_trace`).

### 12. Forward-pass and stage metrics

`ForwardPassMetrics` (`forward_pass_metrics.py`) aggregates per-forward numbers with a `WelfordAccumulator` (running count, mean and variance without storing samples): scheduled and queued request metrics, batch sizes, timings per `TimingSegment` (an interval of the forward with a name). `encode` / `decode` serialize it for an IPC channel, and `_FpmPublisherThread` sends it without blocking the forward. It is off by default (`--enable-forward-pass-metrics`).

`SchedulerStageMetricsRecorder` (`scheduler_stage_metrics.py`) is the CPU-side equivalent: `enter(stage)` / `exit(previous)` bracket scheduler methods (applied with the `@scheduler_stage_method` decorator), and `drain(wall_ns)` returns the nanoseconds spent per stage since the last drain. That is how you learn whether a slow step is scheduling, KV allocation, or model launch.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `ServerArgs` | `server_args.py` | All namespace fields, `_raw_input`, `_resolved_overrides`, `_input_frozen`, `_resolution_finished`, `_resolution_failed`. |
| `Arg` / `Derived` / `A` | `arg_groups/arg_utils.py` | CLI metadata (help, choices, aliases, parser); a derived field's function and doc; `A` is `Annotated`. |
| `_ConfigBag` | `runtime_context.py` | Resolved leaves of one namespace, plus derived values. |
| `ParallelContext` | `runtime_context.py` | TP/PP/DP/EP/CP sizes and ranks, attention-TP width, process groups, spawn ranks. |
| `Flags` / `Resources` / `ForwardFlags` | `runtime_context.py` | Mutable runtime state; process handles and cached trace level; per-forward state. |
| `PortArgs` | `server_args.py` | IPC names, NCCL port, metrics IPC, instance id. |
| `SchedulerStats` | `metrics_collector.py` | Queue counts, pool usage, token counts, spec acceptance, PD queues, utilization, LoRA and HiCache usage. |
| `QueueCount` | `metrics_collector.py` | `total` and optional `by_priority`. |
| `RequestStageConfig` / `RequestStage` | `req_time_stats.py` | Stage name, trace level, metric flag; the catalogue of all stages. |
| `ReqTimeStatsBase` and subclasses | `req_time_stats.py` | Per-process timestamps and the latency getters computed from them. |
| `TraceReqContext` | `trace.py` | Request span, thread contexts, trace level, flush and pickling. |
| `EnvField` / `Envs` | `environ.py` | Name, type, default (possibly callable), secret flag; `get`/`set`/`override`/`clear`. |
| `ForwardPassMetrics` / `WelfordAccumulator` | `forward_pass_metrics.py` | Counters and timing segments; streaming mean and variance. |

## Pseudocode

Configuration resolution, simplified:

```python
args = ServerArgs(**cli_and_engine_kwargs)
args.resolve_once()                     # sealed; runs once
#   pipeline:
#     validate_env_values()
#     _raw_input = snapshot(args)
#     server_args = resolving_view(args)
#     for hook in ORDERED_HOOKS: run_hook(hook, args)      # derive + validate
#     declare_resolution(args, "reason", field=value)      # record why
context = publish(args)                 # RuntimeContext
schedule = context.schedule            # or get_schedule()
kv_tokens = schedule.max_total_tokens
```

Metrics, simplified:

```python
stats = SchedulerStats(num_running_reqs=QueueCount.from_reqs(running),
                       num_queue_reqs=QueueCount.from_reqs(waiting),
                       token_usage=pool.bottleneck_usage(), ...)
collector.log_stats(stats)             # gauges and histograms into the multiprocess registry
# /metrics -> PrometheusExpositionProcess.render() -> helper process -> text
```

Per-request timing, simplified:

```python
ts = SchedulerReqTimeStats(req_id)
ts.set_wait_queue_entry_time()
ts.set_forward_entry_time(attrs={"forward_mode": mode})
ts.set_last_decode_finish_time()
ts.set_completion_time()
latency = ts.convert_to_duration()      # realtime-corrected across processes
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--enable-metrics` | `observability` namespace | Start the metrics server and collectors. |
| `--metrics-server-port` | `PortArgs.init_new` | Bind a fixed metrics port. |
| `--enable-metrics-for-all-schedulers` | `SchedulerMetricsCollector` | Emit from every scheduler, not only the stats rank. |
| `--extra-metric-labels` | collector labels | Add labels to every metric. |
| `--bucket-time-to-first-token`, `--bucket-inter-token-latency`, `--prompt-tokens-buckets`, `--generation-tokens-buckets` | histogram construction | Custom histogram bounds. |
| `--decode-log-interval` | scheduler logging | How often stats are logged. |
| `--enable-request-time-stats-logging` | `RequestLogger` / stage stats | Log per-request stage durations. |
| `--log-requests`, `--log-requests-level`, `--log-requests-format`, `--log-requests-target` | `RequestLogger` | What requests are logged and where. |
| `--crash-dump-folder` | `request_dump.py` | Where crash dumps go (env-gated). |
| `--enable-trace`, `--trace-modules`, `--otlp-traces-endpoint`, `--otlp-service-name` | `process_tracing_init` | Turn on OTel tracing and choose what is traced. |
| `SGLANG_TRACE_LEVEL` | `get_global_trace_level` | Global trace depth (default 3). |
| `SGLANG_ENABLE_REQUEST_TRACE_LEVEL` | `get_request_trace_level` | Allow a request to choose its own level. |
| `SGLANG_TRACE_ASYNC` | `process_tracing_init` | Use the async exporter. |
| `--enable-forward-pass-metrics` | `ForwardPassMetrics` | Publish per-forward metrics over IPC. |
| `--export-metrics-to-file`, `--export-metrics-to-file-dir` | metrics collector | Write metrics to files as well. |
| `--stat-loggers` | `resolve_collector_class` | Replace the collector per role. |
| `--config` | `prepare_server_args` | Load all arguments from a JSON file. |
| `SGLANG_*` environment variables | `environ.py` | About 1000 low-level switches, validated at startup. |

## How it connects

- **← From §01:** `Engine` builds `ServerArgs`, calls `resolve_once`, publishes the context, and creates `PortArgs` before launching the HTTP server and subprocesses.
- **← From §02:** the tokenizer manager's collector emits TTFT and inter-token latency; the request logger logs the payloads it sees.
- **← From §03:** the scheduler produces `SchedulerStats`, stage timings and per-request stage stamps; it reads `get_schedule()` and `get_memory()`.
- **← From §04:** the radix cache reports evictions, load-backs and HiCache storage traffic to their collectors.
- **← From §05:** CUDA-graph capture time and graph memory are startup constants; the profiler can export graph capture traces.
- **← From §10:** PD disaggregation adds its own stages (bootstrap, transfer, prealloc) to the per-request timeline and its queues to `SchedulerStats`.
- **← From §11:** `ParallelContext` is the published view of the parallel sizes and ranks.
- **→ To §15:** the file tree shows where each of these modules sits.

## Not confirmed

- The exact number of config fields (about 600) and environment variables (about 1000) are counts of declarations at this commit; some are internal or platform-specific.
- Metric names and label sets change often; I describe the collectors and the shape of `SchedulerStats`, not every metric name.
- The profiler backends depend on hardware and installed packages; I summarized their roles.
- Trace-level semantics beyond 0/1/2/3 come from the code's own comments; I did not measure span volume at each level.
- Some hooks in the resolution pipeline are model-specific and were only skimmed.
