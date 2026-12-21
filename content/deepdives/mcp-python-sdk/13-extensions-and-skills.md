# 13. Extensions and Skills: packaging new behaviour on both sides

> Scope: `src/mcp/extensions/skills/` (`types.py`, `catalog.py`, `_frontmatter.py`, `server.py`, `client.py`, `_verification.py`), plus the client extension contract in `src/mcp/client/extension.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart LR
    subgraph SERVER["Server process"]
        CAT["SkillCatalog: skills, files, resources, directories"]
        SK["Skills(ResourceProvider)"]
        MB["MethodBinding: skills/list, skills/get, resources/directory/read"]
        RB["ResourceBinding: every file as a resource"]
        LOW["low-level Server"]
        SK --> MB
        SK --> RB
        CAT --> SK
        MB --> LOW
        RB --> LOW
    end
    subgraph WIRE["MCP wire"]
        M1["skills/list"]
        M2["skills/get"]
        M3["resources/read"]
        M4["resources/directory/read"]
    end
    subgraph CLIENT["Client process"]
        CE["SkillsClientExtension"]
        SC["SkillsClient"]
        VER["resolve_file + verify_file"]
        CE --> SC
        SC --> VER
    end
    LOW --> M1
    LOW --> M2
    LOW --> M3
    LOW --> M4
    M1 --> SC
    M2 --> SC
    M3 --> SC
    M4 --> SC
```

An extension is a bundle that both sides can opt into by identifier. The framework part (how an `Extension` is registered, version-gated and middleware-layered) is in §11. This section follows one shipped extension end to end, because Skills exercises every part of the model: server methods, resources, a client extension, a capability setting, and content verification.

## What this part does

**What goes in:** a directory of skill folders, each with a `SKILL.md` (YAML frontmatter plus Markdown body) and supporting files; or `SkillDefinition` objects written in Python; or your own handlers.

**What comes out:**

- `skills/list` and `skills/get` results whose entries carry the frontmatter, and for every file a `uri`, `sha256` digest and size.
- Every skill file served as an ordinary MCP resource (`skill://<skill>/<path>`), plus `resources/directory/read` for directory listings.
- A client-side `SkillsClient` that validates all of it, follows pagination, and refuses a downloaded file that does not match its entry.

**Why it exists:** a skill is instructions an agent reads only when it needs them. SEP-2640 carries them over the Resources primitive instead of inventing a new transport, so any MCP host can consume skills with the primitives it already has. The SDK's job is to make serving and consuming them safe: URI containment, digest verification, bounded pagination, and a frontmatter parser that both sides read the same way.

## File map

| Path | One line |
|---|---|
| `extensions/skills/types.py` | Wire types `Skill`, `SkillResource`, `ListSkillsResult`, `GetSkillResult`, `ReadResourceDirectoryResult`, the three `Method` declarations, and SEP-2640 conformance validators. |
| `extensions/skills/catalog.py` | `SkillCatalog`, `SkillDefinition`, `SkillSource`: read skills from disk or memory into an in-memory catalog. |
| `extensions/skills/_frontmatter.py` | Safe YAML frontmatter parse/render that agrees with YAML 1.2 typing. |
| `extensions/skills/server.py` | `Skills`: methods, resource bindings and `ResourceProvider` for a catalog or custom handlers. |
| `extensions/skills/client.py` | `SkillsClientExtension`, `SkillsClient`, `SkillFile`: paginated listing, validated fetching, verified file reads. |
| `extensions/skills/_verification.py` | `resolve_file`, `verify_file`, `SkillVerificationError`. |
| `client/extension.py` | `ClientExtension` base class (`identifier`, `bind(client)`). |

## How it works, step by step

### The extension contract on both sides

On the server, an `Extension` (see §11) declares what it adds and the server consumes it. On the client, a `ClientExtension` has an `identifier` and a `bind(client)` method that returns whatever object is useful for that connection. `Client(extensions=[...])` advertises the identifiers in the client capabilities, and `client.extension(SkillsClientExtension)` returns the bound object. The server checks the client's advertised extension, the client checks the server's: both sides negotiate by identifier, and neither assumes the other supports it.

The `Skills` server extension declares `identifier = "io.modelcontextprotocol/skills"` and advertises one setting, `{"directoryRead": True}`, only when a directory-read handler exists. The client refuses `read_directory` unless the server advertised that setting.

### Reading skills into a catalog

`SkillCatalog(*sources)` accepts directories, `SkillDefinition`s, mappings of path to content, and other catalogs:

1. Every source is flattened into `{PurePosixPath: bytes}`. Paths must be relative, with no `.`, `..` or empty segments, and no path may come from two sources.
2. Walking a directory: hidden files and `__pycache__` are skipped; symlinks raise unless `follow_symlinks=True` (a link could publish any file on the machine); a directory with no `SKILL.md` anywhere below raises; a single-skill directory is prefixed with its own directory name, so `SKILL.md` becomes `<name>/SKILL.md`.
3. Every directory containing a `SKILL.md` becomes a skill. A nested skill's files belong to every enclosing skill too. An invalid `SKILL.md` inside another skill is served as a plain file with a warning, but a top-level invalid one is a hard error at startup.
4. The catalog then holds four maps: `skills` by `SKILL.md` URI, `files` by path, `resources` (MCP `Resource` metadata) by URI, and `directories` (direct children) by directory URI.

The URI scheme is `skill://`. A file at `refunds/references/policy.md` becomes `skill://refunds/references/policy.md`, with percent-escaping only where a URI requires it.

### Frontmatter: two parsers must agree

A skill only loads if the server and the host read its frontmatter identically. PyYAML implements YAML 1.1, where `yes` is a boolean and `2026-01-01` is a date; the Agent Skills format is YAML 1.2. So `_frontmatter.py` uses PyYAML only as a syntax event source and types every unquoted scalar itself with the YAML 1.2 core schema. It also enforces a size limit (64 KiB) and depth limit (32), rejects aliases and tags, rejects characters that different parsers disagree about, and requires unique string keys. The result is a `dict[str, JsonValue]` that the host and the server can compare as JSON.

PyYAML is optional (`mcp[skills]`); the import error says so. `SkillDefinition` renders its `SKILL.md` through the same module, so a skill written in Python and one read from disk are indistinguishable on the wire.

### Serving: Skills as a ResourceProvider

`Skills(...)` takes exactly one of three configurations: sources (catalog), `get_catalog=`, or handler functions (`list_skills` and `get_skill` required, `read_directory` optional).

- With sources, every catalog file becomes a `ResourceBinding` (`TextResource` for UTF-8 text, `BinaryResource` otherwise), and `list_resources` / `read_resource` serve the same catalog.
- `methods()` returns `LIST_SKILLS.server_binding(...)`, `GET_SKILL.server_binding(...)` and optionally `READ_RESOURCE_DIRECTORY.server_binding(...)`. `Method.server_binding` validates results with the method's declared result type.
- `_handle_get` re-checks that the returned skill's URI is the requested one; `_handle_read_directory` re-validates that every entry is a unique direct child of the requested directory. A handler result that does not conform becomes `INTERNAL_ERROR`, never a malformed wire response.
- `get_catalog(ctx)` runs per request, so a multi-tenant server can return a different catalog per caller.

### The wire types enforce the spec

`Skill` is not a passive record: constructing it validates that the frontmatter `name` is 1-64 lowercase letters/digits/hyphens and matches the name encoded in the URI, that `description` is 1-1024 characters, that every listed resource URI is inside the skill's directory (no traversal, no empty segments, no query or fragment), that there are no duplicate entries, and that the list includes the skill's own `SKILL.md`. `ListSkillsResult` rejects duplicate skill URIs. A `"dynamic"` resource list skips the file checks (the files have no stable digests) but not the name checks.

`SkillResource.digest` must be `sha256:` plus 64 lowercase hex characters; `size` must be non-negative. These are the invariants the client relies on later.

### Consuming: the client verifies, not trusts

```mermaid
sequenceDiagram
    participant App as Agent
    participant SC as SkillsClient
    participant SRV as Skills server
    App->>SC: list_skills()
    SC->>SRV: skills/list (every page)
    SRV-->>SC: Skill entries (uri, files, sha256, size)
    App->>SC: read_file(skill, "references/policy.md")
    SC->>SC: resolve_file: containment checks
    SC->>SRV: resources/read (cache bypass)
    SRV-->>SC: text or blob
    SC->>SC: verify size and digest (and frontmatter for SKILL.md)
    alt mismatch
        SC-->>App: SkillVerificationError
    else matches
        SC-->>App: SkillFile
    end
```

`SkillsClient` is deliberately more than a wrapper:

- `list_skills()` checks the server advertised the extension, fetches every page (max 100, repeated cursor detected), drops invalid skills with a warning, keeps the first occurrence of each URI, and merges `ttl_ms` (shortest) and `cache_scope` (`private` if any page is) into one result.
- `get_skill(uri)` works even for a skill absent from the listing, as the spec requires, and rejects a response naming a different skill.
- `read_file(skill, path)` resolves the path (a relative path, a link from `SKILL.md`, or a full URI) to a URI listed in the entry, fetches it with `cache_mode="bypass"` (a cached copy could be older than the entry and then fail verification), and verifies size, digest and, for `SKILL.md`, the frontmatter equality. A mismatch is `SkillVerificationError`, and the content must not be used.
- `read_directory(uri)` requires the advertised `directoryRead` setting, paginates, and validates each page's children.

Path resolution is the security-critical part: `resolve_file` decodes percent-escapes, normalizes, and rejects absolute paths, backslashes, `..` segments and embedded schemes before matching against the entry.

## Key data structures

| Type | Module | Main fields | Role |
|---|---|---|---|
| `Skill` | `skills/types.py` | `uri`, `frontmatter`, `resources` (list or `"dynamic"`), `_meta` | One skill entry; validates itself. |
| `SkillResource` | `skills/types.py` | `uri`, `digest`, `size` | One file's manifest entry. |
| `SkillCatalog` | `skills/catalog.py` | `skills`, `files`, `resources`, `directories` | In-memory view of all skills. |
| `SkillDefinition` | `skills/catalog.py` | name, description, instructions, files, frontmatter | A skill authored in Python. |
| `Skills` | `skills/server.py` | `_get_catalog`, `_resources`, handlers | The server extension. |
| `SkillsClientExtension` | `skills/client.py` | `identifier`, `bind` | Advertises and binds the client side. |
| `SkillsClient` | `skills/client.py` | the `Client` | Listing, fetching, verification. |
| `SkillFile` | `skills/client.py` | `uri`, `content`, `mime_type` | A verified downloaded file. |
| `SkillVerificationError` | `skills/_verification.py` | message | A file that must not be used. |

## Pseudocode

Reading one file safely on the client:

```python
def resolve_file(skill, path, allow_dynamic=False):
    if skill.resources == "dynamic" and not allow_dynamic: raise SkillVerificationError(...)
    root = skill.uri.removesuffix("SKILL.md")
    listed = {unquote(r.uri.removeprefix(root)): r.uri for r in resources(skill)}
    if len(listed) != len(resources(skill)): raise SkillVerificationError("duplicate file")
    decoded = unquote(path.removeprefix(root).partition("#")[0])
    relative = posixpath.normpath(decoded)
    if "://" in decoded or "\\" in decoded or is_absolute_path(relative) or relative.split("/")[0] in (".", ".."):
        raise SkillVerificationError("not a file inside the skill")
    return root + quote(relative) if dynamic else listed[relative]

async def read_file(skill, path):
    uri = resolve_file(skill, path)
    result = await client.read_resource(uri, cache_mode="bypass")
    file = decode_exactly_one(result, uri)
    verify_file(skill, path, file.content)   # size, digest, and SKILL.md frontmatter equality
    return file
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `sources` | `Skills(...)`, `SkillCatalog(...)` | Directories, definitions, mappings or catalogs to serve. |
| `get_catalog` | `Skills(...)` | Per-request catalog selection. |
| `list_skills`, `get_skill`, `read_directory` | `Skills(...)` | Custom handlers instead of a catalog. |
| `follow_symlinks` | `SkillCatalog(...)` | Follow links, including out of the source tree. Default false. |
| `allow_dynamic` | `SkillsClient.read_file(...)` | Accept a skill whose files have no digests. |
| `meta` | client methods | Request `_meta` (for example auth or tracing fields). |
| `mcp[skills]` extra | installation | PyYAML, needed to parse or write `SKILL.md`. |

## How it connects

- **To §11:** `Skills` is an `Extension` and `ResourceProvider`; its methods arrive through `MethodBinding`, its files through `ResourceBinding`, and its setting through `settings()`.
- **To §09:** `MCPServer(extensions=[Skills(...)])` consumes tool bindings and resource providers; `Context.read_resource` runs no middleware, which is why `ResourceProvider` says to check access in the provider.
- **To §04:** URI templates, path security and text/bytes helpers in `mcp.shared` are reused (`is_absolute_path`, `DEFAULT_MAX_URI_LENGTH`).
- **To §05:** `SkillsClient` is a consumer of the high-level `Client`: `request(Method, params)`, `read_resource`, `extension(...)`.

## Not confirmed

- I did not run the Skills test suite (`tests/extensions/skills/` exists); behaviour is from the code.
- The exact server capability payload for extensions is asserted in §11 from `_extensions.py`; here I only state what the client checks.
- Pagination edge cases (changing catalogs between pages) are documented in the docstrings and handled defensively, but I did not simulate them.
