# 14. Persistence backends: SQLite, Postgres, stores and conformance

> Scope: `libs/checkpoint-sqlite`, `libs/checkpoint-postgres`, `libs/checkpoint/langgraph/store`, `libs/checkpoint-conformance`. Source: LangGraph commit 88bcebd.

## In one picture

```mermaid
flowchart TD
    subgraph API["BaseCheckpointSaver[V]"]
        CP["checkpoints<br/>(thread_id, checkpoint_ns, checkpoint_id)"]
        WR["writes<br/>(..., task_id, idx, channel)"]
        BL["blobs<br/>(channel, version) -> serialized value"]
    end
    MEM["InMemorySaver<br/>dicts"] --> API
    SQL["SqliteSaver / AsyncSqliteSaver<br/>sqlite3 / aiosqlite"] --> API
    PG["PostgresSaver / AsyncPostgresSaver<br/>psycopg + pool"] --> API
    API --> CONF["checkpoint-conformance<br/>spec tests per capability"]
    subgraph STORE["BaseStore (long-term memory)"]
        SM["InMemoryStore"]
        SS["SqliteStore"]
        SP["PostgresStore + pgvector"]
    end
```

## What this part does

The savers are the durable implementations of the interface from §08. They share a contract but differ in storage: dicts, SQLite, Postgres. The stores are a different, simpler interface for long-term memory (namespaced key-value items with optional vector search). The conformance package is the shared test suite that says which saver supports what.

## File map

| Path | Lines | What it does |
|---|---|---|
| `checkpoint-sqlite/langgraph/checkpoint/sqlite/__init__.py` | 661 | `SqliteSaver`: two tables, a connection lock, migrations. |
| `checkpoint-sqlite/langgraph/checkpoint/sqlite/aio.py` | 762 | `AsyncSqliteSaver` on `aiosqlite`. |
| `checkpoint-sqlite/langgraph/checkpoint/sqlite/_delta.py` | 192 | DeltaChannel history queries for SQLite. |
| `checkpoint-sqlite/langgraph/checkpoint/sqlite/utils.py` | 137 | Connection helpers, pragmas. |
| `checkpoint-postgres/langgraph/checkpoint/postgres/base.py` | 879 | `BasePostgresSaver`: SQL, migrations, pruning, delta history. |
| `checkpoint-postgres/langgraph/checkpoint/postgres/__init__.py` | 679 | `PostgresSaver` (sync). |
| `checkpoint-postgres/langgraph/checkpoint/postgres/aio.py` | 800 | `AsyncPostgresSaver`. |
| `checkpoint-postgres/langgraph/checkpoint/postgres/shallow.py` | ~300 | `ShallowPostgresSaver`: only channel values, no write log. |
| `checkpoint-postgres/langgraph/store/postgres/base.py` | 1483 | `BasePostgresStore`: item table + optional pgvector index. |
| `checkpoint-postgres/langgraph/store/postgres/aio.py` | 598 | `AsyncPostgresStore`. |
| `checkpoint/langgraph/store/base/__init__.py` | 1404 | `BaseStore`, `Item`, `Op` types (`GetOp`, `PutOp`, `SearchOp`, `ListNamespacesOp`), TTL config. |
| `checkpoint/langgraph/store/base/embed.py` | 436 | Embedding helpers: `ensure_embeddings`, text-at-path extraction, tokenization. |
| `checkpoint/langgraph/store/memory/__init__.py` | 601 | `InMemoryStore`. |
| `checkpoint-conformance/langgraph/checkpoint/conformance/*` | 3705 | Capability detection, spec tests, fixtures, report. |

## How it works, step by step

### SQLite

Schema (created by `setup()`):

```sql
CREATE TABLE checkpoints (
  thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
  checkpoint_id TEXT NOT NULL, parent_checkpoint_id TEXT,
  type TEXT, checkpoint BLOB, metadata BLOB,
  PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id));

CREATE TABLE writes (
  thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
  checkpoint_id TEXT NOT NULL, task_id TEXT NOT NULL,
  task_path TEXT NOT NULL DEFAULT '', idx INTEGER NOT NULL,
  channel TEXT NOT NULL, type TEXT, value BLOB,
  PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx));
```

`checkpoint` and `metadata` are serialized with the saver's `serde`. `task_path` is migrated in with an `ALTER TABLE` wrapped in `try/except` because SQLite has no `ADD COLUMN IF NOT EXISTS`. One connection is guarded by a lock, which is why `check_same_thread=False` is safe. `get_tuple` is one query plus one query for the writes, ordered by `task_path, task_id, idx`.

### Postgres

`BasePostgresSaver` splits the checkpoint into three tables:

```sql
checkpoints        (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                    type, checkpoint JSONB, metadata JSONB)
checkpoint_blobs   (thread_id, checkpoint_ns, channel, version, type, blob BYTEA)
checkpoint_writes  (thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                    channel, type, blob BYTEA, task_path)
```

Channel values are stored once per `(channel, version)` in `checkpoint_blobs`, so consecutive checkpoints that do not change a channel share its blob instead of copying it. Writes are batched through a `Pipeline`. `checkpoint_migrations` tracks which DDL statements have run. Pruning strategies (`keep_latest`, `delete`, `keep_latest_and_ttl`) are SQL-level housekeeping.

### Stores (long-term memory)

`BaseStore` is a separate abstraction from checkpointing:

```text
put(namespace, key, value, index=None, ttl=None)
get(namespace, key)
search(namespace_prefix, *, query=None, filter=None, limit=10, offset=0)
list_namespaces(*, prefix=None, suffix=None, max_depth=None, limit=None)
delete(namespace, key)
batch(ops)     # GetOp | PutOp | SearchOp | ListNamespacesOp
```

- `InMemoryStore` keeps items in nested dicts, with an optional embedding index.
- `PostgresStore` stores items in a `store` table and, when an index is configured, embeddings in `store_vectors` using **pgvector** (`vector` or `halfvec`, HNSW / IVFFlat / flat indexes, l2 / inner product / cosine distance). `setup()` runs both normal and vector migrations; the vector extension must be available.
- `SqliteStore` is the SQLite equivalent.

TTL is supported per item (`ttl` config, refreshed on access in some backends), and `filter` uses a small query language over item values.

### Serialization

All backends store `type` plus bytes. `JsonPlusSerializer` (§08) produces both: a type tag and a JSON or msgpack payload, with extensions for LangChain and LangGraph types. `EncryptedSerializer` wraps it to encrypt at rest.

### Conformance

`libs/checkpoint-conformance` detects what a saver implements:

```text
BASE_CAPABILITIES     : put, put_writes, get_tuple, list, delete_thread
EXTENDED_CAPABILITIES : delete_for_runs, copy_thread, prune,
                        delta_channel_history, transcript
```

A saver's overrides of the async methods decide what is detected. The spec tests (`spec/test_put.py`, `test_list.py`, `test_put_writes.py`, `test_get_tuple.py`, `test_delta_channel_history.py`, `test_transcript.py`, `test_prune.py`, ...) run only for the capabilities a saver has, which is how one suite covers memory, SQLite and Postgres.

## Key data structures

```text
CheckpointTuple   config, checkpoint, metadata, parent_config, pending_writes

Item              namespace: tuple[str, ...], key: str, value: dict, created_at, updated_at
SearchItem        Item + score: float | None

IndexConfig       embed, dims, fields, ann_index_config, distance_type

DetectedCapabilities
  detected : frozenset[Capability]
  missing  : frozenset[Capability]
```

## Pseudocode

```python
# SqliteSaver.get_tuple, simplified
def get_tuple(self, config):
    thread_id = config["configurable"]["thread_id"]
    checkpoint_id = get_checkpoint_id(config)
    ns = config["configurable"].get("checkpoint_ns", "")
    row = select latest or addressed checkpoint for (thread_id, ns)
    if row is None:
        return None
    checkpoint = self.serde.loads_typed((row["type"], row["checkpoint"]))
    writes = select (task_id, channel, value) from writes
             where thread_id=? and ns=? and checkpoint_id=?
             order by task_path, task_id, idx
    return CheckpointTuple(
        {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns,
                          "checkpoint_id": checkpoint["id"]}},
        checkpoint, metadata, parent_config,
        [(t, c, self.serde.loads_typed((typ, v))) for t, c, typ, v in writes],
    )
```

## Knobs

| Knob | Where | Meaning |
|---|---|---|
| `serde` | saver / store constructor | Serializer (JSON+msgpack, encrypted). |
| `connection` / `conn_string` / pool | SQLite / Postgres constructors | Where the data lives. |
| `pipeline` | `PostgresSaver` | Batch writes in one round trip. |
| `index` | `PostgresStore(...)` | Embedding config enabling vector search. |
| `ttl` | store `put` / config | Item expiry. |
| `prune(strategy, ...)` | savers | Delete old checkpoints. |
| `setup()` | SQLite / Postgres | Create tables and run migrations (must be called once). |

## How it connects

- §08: these classes implement `BaseCheckpointSaver`; the loop only sees that interface.
- §03: `DeltaChannel` history is served by `get_delta_channel_history` on these backends.
- §05: every `put` / `put_writes` in the loop lands here.
- §13: `langgraph dev` (the CLI) starts the server; the SDK talks to it, and the server chooses the saver.

## Not confirmed

- Exact migration lists and index tuning for Postgres were read selectively, not exhaustively.
- `ShallowPostgresSaver` and the TTL refresh rules are documented from their code comments, not exercised against a database.

