# 10. PD disaggregation

> Scope: `python/sglang/srt/disaggregation/` (`prefill.py`, `decode.py`, `base/conn.py`, `common/`, `mooncake/`, `nixl/`, `mori/`, `ascend/`, `fake/`, `mode.py`, `role_switch.py`, `encoder/`) plus the disagg pieces of `connector/` and `scheduler_components`. Source: SGLang commit 326c444.

## In one picture

```mermaid
flowchart LR
  C["Client"] --> R["Router or load balancer"]
  R --> P["Prefill scheduler: run the prompt"]
  R --> D["Decode scheduler: run generation"]
  P -->|"bootstrap handshake: host, port, room"| D
  P -->|"KV pages, state, metadata"| T["Transfer backend: Mooncake, NIXL, MORI, Ascend"]
  T -->|"KV into decode pool"| D
  D -->|"first token, then stream"| C
  P --> B["Bootstrap server: room registry"]
  D --> B
```

Prefill and decode are split into two engines. The prefill engine computes the prompt's KV once and ships it; the decode engine reserves space, receives it, and runs generation. This is PD (prefill/decode) disaggregation.

## What this part does

- **In:** requests routed to the right role, a target KV pool, and a transfer backend with its bootstrap addresses.
- **Out:** KV (and recurrent state, window state, scales, draft rings) moved from prefill to decode, with both sides agreeing on layout, completion and failure.
- **Why it exists:** prefill is compute-bound and decode is memory-bound. Separating them lets each role scale independently, use different parallelism, and keep decode latency stable while long prompts are being processed elsewhere.

## File map

| Path | One line |
| - | - |
| `disaggregation/mode.py` | `DisaggregationMode` (`null`, `prefill`, `decode`) and the current mode. |
| `disaggregation/base/conn.py` | `KVPoll`, `StateType`, `KVArgs`, `KVTransferMetric`, `BaseKVManager`, `BaseKVSender`, `BaseKVReceiver`, `BaseKVBootstrapServer`. |
| `disaggregation/common/` | `CommonKVManager`, bootstrap rendezvous (`bootstrap.py`), wire headers and messages, versioning, staging buffer, DCP helpers. |
| `disaggregation/prefill.py` | `PrefillBootstrapQueue`, `SchedulerDisaggregationPrefillMixin`: sender creation, KV send, transfer queue, prefill-only event loops (2,700+ lines). |
| `disaggregation/decode.py` | `DecodeReqToTokenPool`, `DecodePreallocQueue`, `DecodeTransferQueue`, `SchedulerDisaggregationDecodeMixin`: reserve, receive, `PREBUILT` batches (4,700+ lines). |
| `disaggregation/mooncake/` | Mooncake transfer backend (buffers, peer info, transport, wire, TP gather, draft head packing). |
| `disaggregation/nixl/` | NIXL backend. |
| `disaggregation/mori/` | MORI backend. |
| `disaggregation/ascend/` | Ascend NPU backend. |
| `disaggregation/fake/` | A no-op backend for tests and single-node experiments. |
| `disaggregation/role_switch.py` | Runtime switch of a server's PD role. |
| `disaggregation/encoder/` | Encoder-side disaggregation (gRPC/HTTP server, preprocessor, wire). |
| `disaggregation/decode_hicache_mixin.py`, `decode_kvcache_offload_manager.py` | HiCache and KV offload on the decode side. |
| `disaggregation/kv_events.py`, `checksum.py`, `pp_consensus_store.py` | Events, KV checksums, PP coordination. |

## How it works, step by step

### 1. Roles and modes

`DisaggregationMode` (`mode.py`, line 10) is `NULL` (unified server), `PREFILL`, or `DECODE`. The mode is decided at launch from `--disaggregation-mode` and can be overridden at runtime by a role switch (`role_switch.py`). `current_disaggregation_mode()` reads it from the disagg runtime namespace.

The scheduler has three sets of event loops:

- normal / overlap (§03) for unified mode;
- `event_loop_normal_disagg_prefill` and `event_loop_overlap_disagg_prefill` (`prefill.py`, lines 1391, 1504);
- `event_loop_normal_disagg_decode` and `event_loop_overlap_disagg_decode` (`decode.py`, lines 4221, 4278).

### 2. The handshake: bootstrap

A decode request must meet a prefill request for the same `rid`. The meeting point is the **bootstrap server** (`BaseKVBootstrapServer`), reachable at `bootstrap_host:bootstrap_port`.

1. The decode side allocates space in its KV pool and registers a **room** (`bootstrap_room`, a numeric id) with its endpoint.
2. The prefill side, when it is ready to send, looks up the room and connects.
3. Both sides exchange metadata: KVArgs describing data pointers, lengths, item lengths, layer ids, dtype, layout, and the state components.

`DeferredBootstrap` (`common/bootstrap.py`) keeps the room table with timeouts and a `fan_in` count for the several ranks that may join one request. The transfer backend owns the actual destination-pointer handshake.

`KVArgs` (`base/conn.py`, line 66) is the layout contract: `kv_data_ptrs`, `kv_data_lens`, `kv_item_lens`, `kv_layer_ids`, `kv_cache_dtype_str`, `kv_layout`, `dsa_kv_format`, `watermark_policy`, plus host pointers. Both roles must agree on it, which is why a TP-width mismatch is detected here.

### 3. Not just KV: `StateType`

A modern model's transferable state is more than a KV tensor. `StateType` (`base/conn.py`, line 17) enumerates what can move:

| Value | What it is |
| - | - |
| `MAMBA` | Recurrent SSM state |
| `SWA`, `SWA_RING` | Sliding-window KV, and a ring variant |
| `DSA`, `DSA_TAIL` | DeepSeek sparse attention pages and the tail ring |
| `QSA_PENDING`, `QSA_COMPRESSED` | QSA sparse state |
| `MINIMAX_INDEX_K`, `MINIMAX_DENSE_KV` | MiniMax sparse state |
| `BLOCK_SCALE`, `BLOCK_SCALE_SWA` | Per-block quantization scales |
| `DRAFT_RING`, `CORRECTOR_RING` | Speculative draft and corrector windows |
| `REQUEST_ROW` | One row per request, such as a valid-from floor |
| `DSV4_REQUEST_STATE`, `DSV4_C128` | DeepSeek-V4 request state and compressed pages |

So a PD transfer is a set of typed payloads, not one blob. `_send_state_indices` in `prefill.py` (line 323) builds each payload (mamba, SWA, full KV pages, block scale, DSA, DSA tail, QSA pending, SWA ring, request state, draft ring, corrector ring, request row).

### 4. The prefill side

`PrefillBootstrapQueue` (`prefill.py`, line 625):

- `add(req)`: a request that will be prefilled joins the queue and waits for a bootstrap peer.
- `_init_kv_manager`: builds the `CommonKVManager` for this backend (Mooncake, NIXL, MORI, Ascend, fake).
- `create_sender` / `init_sender`: once paired, create the `BaseKVSender` for this request, with the number of KV indices and the auxiliary index.
- `move_bootstrapped`: requests whose peer is ready move to the waiting queue for prefill.
- `can_prefill_before_bootstrap`: some requests can start compute before the peer exists, so prompt processing overlaps with the handshake.

The scheduler then runs a normal prefill, and when the last chunk finishes, `send_kv` (`_send_kv`, line 2577) pushes the KV pages through the sender. `process_disagg_prefill_transfer_queue` (line 2013) polls senders, records metrics (`KVTransferMetric`), releases the request's device memory, and handles failures. `process_batch_result_disagg_prefill` (line 1684) is the prefill-only result path: for a prefill server, one forward is enough, so there is no decode.

Because a prefill server never decodes, its output to the client is minimal. Under PD the decode server owns the response stream; the prefill side usually returns one token or just a transfer-complete signal, depending on the deployment.

### 5. The decode side

`DecodePreallocQueue` (`decode.py`, line 566) is the reservation half:

- `add(req)`: a request arriving from the router with `bootstrap_host/port/room`.
- `_prealloc_required` / `_admission_budget`: how many KV tokens this request needs, including the prefix it will receive and the decode reserve. This is where PD decode borrows the same capacity machinery as §04: separate pools, window reservations, host staging.
- `_pre_alloc` (line 3110) allocates the destination rows in the decode KV pool.
- `_match_prefix_and_lock`: a decode prefix match, so a request whose prefix is already cached needs fewer transferred tokens.
- `_init_receiver` (line 1621) creates the `BaseKVReceiver` and registers the room.
- `move_preallocated` (line 1853) moves ready requests on.

`DecodeTransferQueue` (`decode.py`, line 3454) is the receiving half: it polls receivers (`_poll_with_metadata_gate`, `_poll_with_staging`), commits transferred KV into the request (`_commit_transfer_to_req`), and moves finished requests to the running queue. `move_transferred_with_outcomes` (line 3801) handles success, failure, abort and deferred release.

Once KV is in place, the request runs as a `ForwardMode.PREBUILT` batch: `get_new_prebuilt_batch` (line 4427) builds a batch that needs no prefill, only decode. `_verify_kv_checksums` (line 4486) can compare a checksum from the sender with the local KV before trusting it.

### 6. The poll state machine

`KVPoll` (`base/conn.py`, line 172) is the status every sender and receiver reports:

| Value | Meaning |
| - | - |
| `Failed` | Transfer failed; the request is aborted or retried |
| `Bootstrapping` | Waiting for the peer and metadata |
| `WaitingForInput` | Paired, waiting for the sender's data |
| `Transferring` | Data in flight |
| `Success` | Done |

Both event loops poll these states and act on transitions.

### 7. Transfer backends

| Backend | Transport |
| - | - |
| Mooncake | A dedicated KV transfer engine with shared buffers and a control plane. |
| NIXL | NVIDIA's inference transfer library. |
| MORI | Another RDMA-capable transfer engine. |
| Ascend | NPU-side transfer. |
| Fake | Copies locally; for tests and single-node demos. |

Each backend implements `BaseKVManager`, `BaseKVSender` and `BaseKVReceiver`, plus a bootstrap registration. The `KVArgs` layout and `StateType` payloads are backend-independent, so a backend only moves bytes.

### 8. Failure, retraction and rebootstrap

If a transfer fails, the decode side can retry: `_next_rebootstrap_room` picks a new room, `hold_rebootstrap` parks the request, and `enqueue_held_rebootstrap` re-enters it. Under decode memory pressure, retraction (§03) can back the KV up to a host pool instead of discarding it, and `disaggregation_decode_retraction_backup` decides that. `handle_inflight_transfer_failure` and `handle_bootstrap_failure` are the error paths.

### 9. Speculative and HiCache interaction

With speculative decoding (§09), draft KV must follow the request: `DRAFT_RING`, `CORRECTOR_RING`, and the draft head packing in the Mooncake backend. With HiCache (§04), `DecodeHiCachePreallocMixin` and `DecodeHiCacheTransferMixin` extend the queues so host and storage tiers are part of the reservation and receive path.

### 10. Load balancing across ranks

A request may be pinned to a DP rank (`routed_dp_rank`) or the router may choose one. `_resolve_prefill_dp_rank` (`decode.py`, line 1411) and `prefetch_prefill_dp_rank_queries` (line 1744) discover where the prefill will run so the decode can pair with it. The router itself (Rust, in `srt/rust_server/` or a separate deployment) is outside this module.

## Key data structures

| Structure | Where | Main fields |
| - | - | - |
| `KVArgs` | `base/conn.py` | Data pointers, lengths, item lengths, layer ids, dtype, layout, DSA format, host pointers, watermark policy. |
| `KVPoll` | `base/conn.py` | The five states above. |
| `StateType` | `base/conn.py` | The payload kinds listed above. |
| `KVTransferMetric` | `base/conn.py` | `transfer_latency_s`, `alloc_latency_s`, `transfer_total_bytes`. |
| `CommonKVManager` | `common/conn.py` | Wire versions, send records, room table, staging context, shard rank, deferred bootstrap. |
| `BootstrapRoom` / `DeferredBootstrap` | `common/bootstrap.py` | Room owner, endpoints, `fan_in`, readiness, expiry. |
| `DecodeRequest` | `decode.py` | A request plus its receiver, reservation and transfer state. |
| `DecodeReqToTokenPool` | `decode.py` | Request row allocation on the decode side, with lifecycle hooks. |
| `PrefillBootstrapQueue` | `prefill.py` | Waiting-for-peer requests, KV manager, sender creation. |
| `DecodePreallocQueue` / `DecodeTransferQueue` | `decode.py` | Reservation and receive pipelines. |

## Pseudocode

Prefill → decode transfer, simplified:

```python
# prefill scheduler
req = waiting_queue.pop()
if req.bootstrap_host is None:
    bootstrap_queue.add(req)                 # wait for decode to register
    return
sender = bootstrap_queue.create_sender(req)
prefill_forward(req)                          # normal extend, last chunk
sender.send(kv_indices(req), state_indices=state_payloads(req))
while sender.poll() != KVPoll.Success:
    poll_transfer_queue()
release_device_kv(req)

# decode scheduler
def prealloc(req):
    demand = prealloc_required(req)           # prefix to receive + decode reserve
    rows = kv_pool.alloc(demand)
    receiver = init_receiver(req, room=req.bootstrap_room)
    return DecodeRequest(req, rows, receiver)

def transfer_loop():
    for dr in receiving:
        if dr.receiver.poll() == KVPoll.Success:
            commit_transfer_to_req(dr)         # KV rows into req
            running_queue.append(dr.req)      # will run as PREBUILT
        elif dr.receiver.poll() == KVPoll.Failed:
            handle_transfer_failure(dr)        # abort or rebootstrap
```

## Knobs

| Knob | Where it is read | Effect |
| - | - | - |
| `--disaggregation-mode` (`null`, `prefill`, `decode`) | `DisaggregationMode` | Role of this server. |
| `--disaggregation-transfer-backend` (`mooncake`, `nixl`, `mori`, `ascend`, `fake`) | `CommonKVManager` | Which transport. |
| `--disaggregation-bootstrap-port` | bootstrap server | Rendezvous port. |
| `--disaggregation-ib-device` | backend | RDMA device. |
| `--disaggregation-decode-tp` / parallel sizes | `KVArgs` | Layout agreement between roles. |
| Host staging flags | `DecodePreallocQueue`, `KVTransferDestination` | Transfer into host or device memory. |
| `--disaggregation-decode-enable-offload-kvcache` | `decode_kvcache_offload_manager.py` | Offload on the decode side. |
| Checksum flags | `checksum.py`, `_verify_kv_checksums` | Verify transferred KV integrity. |
| Retraction backup mode | `retract_victim` | Host backup under decode pressure. |
| `--enable-hicache` and storage flags | `DecodeHiCache*` mixins | Multi-tier decode cache across PD. |

## How it connects

- **← From §01:** the CLI launches a server in one of the three modes; the router in front is external or the Rust server.
- **← From §03:** the disagg event loops replace the normal loop, and retraction interacts with transfer.
- **← From §04:** the decode pool, allocator and radix cache are the destination; HiCache tiers participate.
- **← From §05:** `PREBUILT` is a `ForwardMode` the runner handles.
- **← From §09:** draft KV rings are part of the transfer payload.
- **← From §11:** TP/DP layouts on both sides must agree in `KVArgs`.
- **→ To §14:** transfer latency, bytes and failures are metrics.

## Not confirmed

- The exact split of responsibility between the bootstrap server and each transfer backend's own control plane: I read the interfaces and the room table, not every backend's wire protocol.
- Default values for staging, checksum and offload flags.
- How the external router chooses between prefill and decode instances; that code is outside this directory.
- The encoder disaggregation path (`encoder/`) is only outlined.
