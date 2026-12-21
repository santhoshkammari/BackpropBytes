# 07. OAuth on the client: discovery, registration, tokens and stores

> Scope: `src/mcp/client/oauth/` (the current OAuth package, ~30 files), `src/mcp/client/auth/` (the deprecated `OAuthClientProvider` and its extensions), `src/mcp/shared/auth.py`, `src/mcp/shared/auth_utils.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
flowchart TD
    subgraph USER["Application"]
        APP["OAuthApp"]
        BA["BrowserAuth"]
        CCA["ClientCredentialsAuth"]
        BEA["BearerAuth"]
    end
    subgraph FLOW["Per request"]
        UA["UserAuth (httpx2.Auth)"]
        AUTHZ["RequestAuthorizer"]
        TM["TokenManager"]
    end
    subgraph STEPS["OAuthSteps (overridable)"]
        DISC["discover"]
        SCOPES["select_scopes"]
        CLIENT["get_client"]
        START["start_authorization"]
        FINISH["finish_authorization"]
        REFRESH["refresh / request_tokens"]
    end
    subgraph STORE["OAuthStore"]
        MEM["InMemoryOAuthStore"]
        FILE["FileOAuthStore (SQLite + codec)"]
    end
    subgraph EXTERNAL["Network"]
        PRM["MCP server: Protected Resource Metadata"]
        ASM["Authorization server metadata"]
        REG["Registration (DCR or CIMD)"]
        TOK["Token endpoint"]
        BROWSER["Browser + redirect URI"]
    end
    APP --> UA
    BA --> APP
    CCA --> APP
    BEA --> BEA
    UA --> AUTHZ
    AUTHZ --> TM
    TM --> STEPS
    TM --> STORE
    DISC --> PRM
    DISC --> ASM
    CLIENT --> REG
    START --> BROWSER
    FINISH --> TOK
    REFRESH --> TOK
```

Three layers: an `httpx2.Auth` that sits on the HTTP client (adds tokens, reacts to 401/403), a token manager that owns one user's tokens for one server (load, renew, delete), and a set of stateless steps that do the OAuth protocol itself. The store is the only shared mutable state, and it is designed to be shared across processes.

## What this part does

**What goes in:** an `https://` MCP server URL, a user identity, and a place to store secrets. Possibly a `WWW-Authenticate: Bearer` challenge from a 401 or a 403 `insufficient_scope`.

**What comes out:**
- A `Bearer` token on every request to that server, refreshed ahead of expiry when possible.
- A saved authorization (tokens, the client registration, the authorization server metadata) in an `OAuthStore`, so later processes reuse it.
- An `AuthorizationRequiredError` carrying the `Challenge` when a person must sign in, or a `OAuthUnavailableError` when a server or the store is down.

**Why it is this big:** MCP authorization is OAuth 2.1 with several MCP-specific additions: the MCP server publishes Protected Resource Metadata (RFC 9728), tokens are bound to a `resource` (RFC 8707), clients may be registered dynamically (RFC 7591) or identified by a URL (Client ID Metadata Document), and the flow has to survive a 403 scope step-up. Each of those is a small piece of protocol, and the package keeps one module per piece.

## File map

| Path | One line |
|---|---|
| `client/oauth/_app.py` | `OAuthApp`: the multi-user entry point; `auth(...)` returns `UserAuth`, `finish_authorization` completes a callback. |
| `client/oauth/_single_user.py` | `BrowserAuth` and `ClientCredentialsAuth`: one-user convenience wrappers around `OAuthApp`. |
| `client/oauth/_user_auth.py` | `UserAuth`: the `httpx2.Auth` for one user and one server. |
| `client/oauth/_bearer.py` | `BearerAuth`: bring your own token (or token function). |
| `client/oauth/_token_manager.py` | `TokenManager`, `UserTokenManager`, `GrantTokenManager`: renew/delete/import tokens under cross-process locks. |
| `client/oauth/_steps.py` | `OAuthSteps`: one overridable method per protocol step, with no storage. |
| `client/oauth/_step_runner.py` | `StepRunner`: binds a `StepContext` to the steps and adds defaults/retries. |
| `client/oauth/_discovery.py` | Protected Resource Metadata then authorization server metadata, with legacy fallbacks. |
| `client/oauth/_registration.py` | Dynamic Client Registration (RFC 7591) and pre-registration errors. |
| `client/oauth/_registration_cache.py` | Reuses one user's dynamic registration for 10 minutes, because a session may be bound to its client ID. |
| `client/oauth/_authorization_endpoint.py` | Builds the authorization URL (PKCE S256, state, resource), validates the callback. |
| `client/oauth/_token_endpoint.py` | Client authentication and token/revocation requests. |
| `client/oauth/_code_flow.py` | Starts and finishes the authorization-code flow; the pending flow lives in the store. |
| `client/oauth/_challenge.py` | Parses `WWW-Authenticate: Bearer`; scopes, `insufficient_scope`, `resource_metadata`. |
| `client/oauth/_stores.py` | `OAuthStore` protocol, `StoreKey`, `InMemoryOAuthStore`, `FileOAuthStore`. |
| `client/oauth/_records.py` | `Record`, `StoredValue`, `StoredLock`: JSON values with CAS updates, locks and TTLs over a store. |
| `client/oauth/_concurrency.py` | `Retry`, `run_to_completion`, `TaskLock`, `TaskLocks`. |
| `client/oauth/_settings.py` | `ServerSettings`, `StepContext`, `Grant`, `client_credentials`, `jwt_bearer`, `issuer_hash`. |
| `client/oauth/_models.py` | Immutable values: `Tokens`, `Discovery`, `RegisteredClient`, `PendingAuthorization`, `RefreshFailure`, `AuthStatus`. |
| `client/oauth/_httpx_auth.py` | `AsyncAuth` base and helpers (`with_token`, `read_challenge`, `server_url_of`). |
| `client/oauth/_browser.py` | Opens the authorization URL in the browser and waits on a loopback callback. |
| `client/auth/oauth2.py` | Deprecated `OAuthClientProvider`: the earlier all-in-one `httpx2.Auth`. |
| `client/auth/extensions/` | Client-credentials and identity-assertion providers. |

## How it works, step by step

### Two generations of the same idea

The old API is `client/auth/oauth2.py`: `OAuthClientProvider(server_url, client_metadata, storage, redirect_handler, callback_handler, ...)`. It is one `httpx2.Auth` whose `_auth_flow` generator performs the whole flow inline: on 401 it discovers metadata, registers, builds the authorization URL, calls the handlers, exchanges the code, stores tokens, retries. The `TokenStorage` protocol has four methods (`get_tokens`, `set_tokens`, `get_client_info`, `set_client_info`).

The new API splits that into pieces that can be reused and extended: `OAuthApp` (multi-user policy), `UserAuth` (per-request auth), `TokenManager` (token lifecycle), `OAuthSteps` (protocol), `OAuthStore` (persistence). The old provider is kept and marked deprecated; both live in the same wheel at this commit.

### The entry points

`OAuthApp(client_name, store=..., redirect_uri=..., authorization_handler=..., client_metadata_url=..., server_settings=..., steps=..., http_client_factory=...)` is designed to be created once for all users and servers. `auth(server_url, user_id=..., account=...)` returns a `UserAuth`; tokens are stored under that exact triple, so calling it again per request is cheap and correct.

`BrowserAuth` is the one-person shortcut: it builds an `OAuthApp` with `user_id="local"`, an in-memory store by default, and `authorize_in_browser` as the handler. It reads the server URL from the transport's request extension, so one instance works for every server in a process, and it sends no token on requests that did not come from an MCP transport.

`ClientCredentialsAuth(server_url, issuer=..., client_id=..., client_secret=... or assertion_provider=..., scopes=...)` is the machine-to-machine shortcut: it fills `ServerSettings(client=..., issuer=..., grant=client_credentials, scopes=...)` and returns the `UserAuth`'s flow. `BearerAuth(token_or_function, on_unauthorized=...)` sends a token you manage; after a 401 it calls `on_unauthorized` with the rejected token, asks for the token again, and retries once if it changed.

### One request through `UserAuth`

`UserAuth.async_auth_flow` is the spine:

1. Read the request body (`await request.aread()`), because the request may be retried inside the flow.
2. Check the destination: the request's origin must be the MCP server's origin (http→https upgrade allowed), and the server URL recorded in the request extension must be the one this auth object was made for. Otherwise `OAuthError(reason="wrong_server")`.
3. Build the `TokenManager`, then a `RequestAuthorizer`, and call `before_request()`: load stored tokens, renew if they are missing or expire soon.
4. `yield` the request with the token (or without one if none is stored). `with_token` removes any inherited `Authorization` header first, and raises `reason="interrupted"` if the request was already abandoned while it waited.
5. Read the response's challenge (`Challenge.from_response`: a 401, or a 403 with `error="insufficient_scope"`). If there is none, check for a 404 that means the session is gone, then return.
6. On a challenge, `after_rejection(state, challenge)` either renews (refresh or grant), steps up scopes, or asks the authorization handler to run the flow. Then loop and resend.

The handler is only offered when a person can reasonably act: not for the session's GET/DELETE requests, a cancellation, a background notification, or the answer to a ping (`_prompt_for`).

```mermaid
sequenceDiagram
    participant H as httpx2 client
    participant A as UserAuth
    participant M as TokenManager
    participant S as OAuthStore
    participant RS as MCP server
    participant AS as Authorization server
    H->>A: request
    A->>M: before_request()
    M->>S: load TokenState
    alt tokens missing or expiring
        M->>AS: refresh or grant
        AS-->>M: Tokens
        M->>S: compare_and_set
    end
    A-->>H: yield request with Bearer
    H->>RS: request
    RS-->>H: 401 or 403 insufficient_scope + challenge
    H->>A: response
    A->>M: after_rejection(state, challenge)
    alt renewable
        M->>AS: refresh or scope step-up
        AS-->>M: Tokens
    else a person must act
        A->>A: authorization_handler (browser flow)
    end
    A-->>H: retry request
```

### Discovery

`OAuthSteps.discover` runs `_discovery.discover(ctx)`:

- Refuse a non-HTTPS server URL (unless loopback or `allow_insecure_http`).
- The `resource` is `ServerSettings.resource` or the canonical server URL.
- If a challenge is already known and carries `resource_metadata`, use it; otherwise send an unauthenticated `server/discover` to ask for a challenge (a 429/502/503/504 is an outage, not an answer).
- Fetch Protected Resource Metadata from the challenge URL first, then `/.well-known/oauth-protected-resource<path>` and its root, tolerating 404.
- Validate that the metadata's resource matches the server URL (`resource_matches`), pick an authorization server the settings allow, then fetch its metadata from `/.well-known/oauth-authorization-server<path>`, `/.well-known/openid-configuration<path>`, and `<path>/.well-known/openid-configuration`.
- If the server publishes no protected-resource metadata and no issuer is configured, the legacy fallback treats the MCP server's origin as the authorization server, with `/authorize`, `/token`, `/register` and S256 PKCE (the 2025-03-26 behavior).
- The published issuer must match the expected one (`issuer_mismatch`), unless `skip_issuer_metadata_validation`.

Every discovered endpoint is checked to be HTTPS (or loopback) and not an ambiguous URL before the SDK will send credentials to it.

### Picking a client: DCR, CIMD or pre-registered

`get_client` tries, in order: `ServerSettings.client` (pre-registered), the Client ID Metadata Document if the server advertises `client_id_metadata_document_supported`, the user's reusable registration (`ctx.reusable_client`), or dynamic registration.

`_registration.register` POSTs the RFC 7591 request (`client_name`, `redirect_uris`, `application_type` web vs native, `grant_types`, `response_types`, a preferred `token_endpoint_auth_method`) and parses the response into a `RegisteredClient(kind="dynamic", issuer=..., client_id=..., client_secret=..., ...)`. If the server does not offer registration, the error is `PreRegistrationRequiredError` with instructions to pass `ServerSettings(client=...)`.

The registration cache exists for a subtle reason: an MCP server may bind a session to the client ID that authorized it, so a re-authorization should reuse the user's client. It keeps a registration for 10 minutes, and only if the authorization didn't finish.

### Starting and finishing the flow

`start_authorization` builds a `PendingAuthorization`:

- `state = secrets.token_urlsafe(32)`, `code_verifier = secrets.token_urlsafe(64)`, `code_challenge = S256(verifier)`.
- `redirect_uri` comes from settings; its path must contain `{issuer_hash}` (the first 32 hex chars of sha256 of the issuer), so two authorization servers never share a redirect URI. A Client ID Metadata Document uses the literal `cimd` instead, because its redirect list is the same for every issuer.
- Parameters: `response_type=code`, `client_id`, `redirect_uri`, `scope`, PKCE, `state` (last in the URL), `resource` (RFC 8707), plus settings/params. `offline_access` adds `prompt=consent` unless the endpoint already has a prompt.
- Refuse a server that lists no PKCE methods unless `assume_pkce_support`, and refuse to override reserved parameters.

`_code_flow.start` stores the pending flow in the store under `digest(state)`, together with a digest of `(state, session_id)`, a digest of the settings, and any `data` the application wants back. It returns only the URL and state to the browser.

`finish` (called by the redirect handler, or by `OAuthApp.finish_authorization` in a web app) checks that the callback's user, browser session and server/account match the stored flow, then exchanges the code exactly once: it takes a store lock, and a second callback waits and returns `repeated=True` with the first result. A settings change during the flow fails it with `reason="settings_changed"`.

### Tokens

The token endpoint request carries `grant_type`, the code or refresh token, `client_id`, `redirect_uri`, `code_verifier`, `resource`, and client authentication: `client_secret_basic` (HTTP Basic with URL-encoded parts), `client_secret_post`, `private_key_jwt` (a signed assertion), or none. A response is parsed into `Tokens(access_token, refresh_token, token_type, issued_at, expires_at, scopes, requested_scopes, authorization_server, resource, client, extra)`.

`Tokens.expires_soon` refreshes early: 30 seconds before expiry, or half the lifetime for short-lived tokens. `TokenManager.renew` is the concurrency core:

```python
async def renew(old, challenge=None, *, force=False):
    async with renewal_lock:                     # in-process lock; store lock across processes
        while True:
            state = await load()
            if state.can_replace(old, challenge):  # someone else already did it
                return state
            if state.failure and not force:
                raise_if_too_early(state.failure)  # backoff
            if not state.locked:                  # cross-process lock in the store
                request = await prepare_renewal(state, challenge)  # cancellable part
                if renewed := await run_to_completion(try_renew(request, state)):
                    return renewed                 # cancellation waits until tokens are stored
            await waiter.wait()
```

`run_to_completion` is what makes cancellation safe: if the caller is cancelled during the token request, the cancellation is delayed until the new tokens are written, so a refresh token is never lost half-rotated.

`UserTokenManager` renews with the refresh token, unless the challenge is a scope step-up (a refresh cannot widen scope). After 5 minutes of failures it rediscovers the token endpoint and may decide that authorizing again is the only way (`reason="refresh_keeps_failing"`). It refuses to use stored tokens whose issuer, resource or `token_params` no longer match the settings, without deleting them.

`GrantTokenManager` handles `ServerSettings.grant` (client credentials, JWT bearer): there is no user, so the store is only a cache with a 24-hour TTL, and the SDK can always request new tokens.

### Stores and records

`OAuthStore` is deliberately tiny:

```python
async def get(key) -> str | None
async def compare_and_set(key, expected, value, ttl) -> bool
```

With only read and compare-and-set, any backend (SQLite, Redis, Postgres) can implement it, and all higher-level state (locks, flows, tokens) is a JSON `StoredValue` updated through `Record.update`, which retries on conflicts. `StoreKey` is `kind/name`, where the name is a digest of the id and the `AuthContext`, so keys are short, lowercase, and contain no user data.

`InMemoryOAuthStore` is a dict with a lock. `FileOAuthStore` is SQLite: one `entries(key, value, expires_at)` table, `BEGIN IMMEDIATE` for compare-and-set, `PRAGMA secure_delete=ON`, a file created 0600 in a 0700 directory, and an optional `EncryptedCodec` (a key of 32+ bytes) so tokens are not stored in plaintext. Values written with another key are ignored with one warning, which sends those users through authorization again.

### Backoff and failure state

`RefreshFailure(kind, message, reason, error_code, count, first_failed_at, retry_at)` is stored with the tokens. `kind` says what calls raise until `retry_at`: `"unavailable"` → `OAuthUnavailableError`, `"authorization_required"` → `AuthorizationRequiredError`, `"error"` → `OAuthError`. The backoff starts at 50 ms and grows 1.5× per attempt, capped at 1 s, with jitter. `retry_at=None` means it retries only when you call `UserAuth.refresh` yourself.

### The challenge

`Challenge.from_response(response, server_url)` returns a challenge for any 401, and for a 403 only when the `WWW-Authenticate` header says `error="insufficient_scope"`. `_bearer_params` is a small RFC 9110 parser: it tracks the current scheme, keeps parameters only under `Bearer` (plus `resource_metadata`, which RFC 9728 allows on any scheme), and unquotes values. The challenge's `scopes`, `insufficient_scope` and `resource_metadata_url` drive step-up and discovery.

The type comment is a security rule, not decoration: "A challenge determines which authorization server the SDK uses, so never accept one from a browser." A web app must keep the challenge on the server and only send the authorization URL to the browser.

### The deprecated provider

`OAuthClientProvider` is worth reading for the older flow's shape: `requires_response_body = True`, one `anyio.Lock` for the whole flow, token refresh before the request, then metadata discovery (PRM with fallback URLs, then ASM), scope selection, registration, authorization with PKCE and state comparison, token exchange, and a retry of the original request. It already validates the callback's `state` with `secrets.compare_digest`, validates the `iss` parameter (RFC 9207), binds stored credentials to the issuer that registered them (SEP-2352), and refuses to replay a refresh token to a different issuer. The new package keeps all those decisions and moves each into its own module.

## Key data structures

| Type | Module | Main fields | Role |
|---|---|---|---|
| `AuthContext` | `_models.py` | `server_url`, `user_id`, `account` | Identity of one token set. |
| `Tokens` | `_models.py` | `access_token`, `refresh_token`, `expires_at`, `scopes`, `authorization_server`, `resource`, `client` | What the store keeps and the auth flow sends. |
| `Discovery` | `_models.py` | `authorization_server`, `resource`, `scopes` | Result of discovery. |
| `RegisteredClient` | `_models.py` | `issuer`, `client_id`, `client_secret`, `kind`, `token_endpoint_auth_method` | A client registration; credentials only go to `issuer`. |
| `PendingAuthorization` | `_models.py` | `url`, `state`, `code_verifier`, `discovery`, `client`, `redirect_uri`, `scopes`, `expires_at` | The half-finished flow, stored server-side. |
| `ServerSettings` | `_settings.py` | `client`, `issuer`, `resource`, `grant`, `scopes`, `redirect_uri`, `token_params`, timeouts, trust flags | Per-server policy. |
| `StepContext` | `_settings.py` | `AuthContext` fields + `settings`, `client_name`, `challenge`, `tokens`, `failure`, `reusable_client` | The argument of every `OAuthSteps` method. |
| `StoreKey` | `_stores.py` | `kind`, `context`, `id` | Unique, opaque key in the store. |
| `Record` | `_records.py` | store, key, value type, TTL | CAS-updated JSON value with locking. |
| `TokenState` | `_token_state.py` | `tokens`, `failure`, `lock`, `authorization_id`, `registration_inputs` | Everything stored for one user and server. |
| `Challenge` | `_challenge.py` | `server_url`, `params` | Parsed `WWW-Authenticate: Bearer`. |
| `RefreshFailure` | `_models.py` | `kind`, `message`, `reason`, `error_code`, `count`, `retry_at` | Backoff and error classification. |

## Pseudocode

`UserAuth.async_auth_flow`, simplified:

```python
async def async_auth_flow(self, request):
    await request.aread()                       # the request may be sent twice
    check_destination(request)
    manager = await self._manager()
    authorizer = RequestAuthorizer(manager, prompt_for(request))
    state = await authorizer.before_request()   # load + renew if needed
    while True:
        if state.tokens:
            check_https(manager.settings, str(request.url))
        response = yield with_token(request, state.tokens.access_token if state.tokens else None)
        challenge = await read_challenge(response, self.server_url)
        if challenge is None:
            check_session(request, response)
            return
        state = await authorizer.after_rejection(state, challenge)
```

The `_code_flow` record layout:

```python
key  = StoreKey(kind="pending_authorization", id=digest(state))
flow = _Flow(session_digest=digest(state, session_id),
             settings_digest=settings_digest(settings),
             data=data, pending=pending, registration_inputs=...)
await record(key).update(lambda _: flow)        # TTL = 2 * authorization lifetime
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `store` | `OAuthApp`, `BrowserAuth` | Where tokens and pending flows live; in-memory by default in `BrowserAuth`. |
| `redirect_uri` | `OAuthApp`, `ServerSettings` | Callback URI; must contain `{issuer_hash}` in its path unless `allow_fixed_redirect_uri`. |
| `authorization_handler` | `OAuthApp` | Runs the flow when a request needs it; without it the request raises `AuthorizationRequiredError`. |
| `client_metadata_url` | `OAuthApp` | Client ID Metadata Document; used as the client ID when supported. |
| `assertion_provider` | `OAuthApp`, `RegisteredClient` | Signs `private_key_jwt` assertions. |
| `server_settings` | `OAuthApp` | Per-server `ServerSettings`, as a mapping or an async lookup called on every request. |
| `steps` | `OAuthApp` | Your `OAuthSteps` subclass; one instance serves all users. |
| `client` | `ServerSettings` | A pre-registered `RegisteredClient`. |
| `client_registration` | `ServerSettings` | `"auto"`, `"metadata_document"` or `"dynamic"`. |
| `issuer`, `resource`, `scopes` | `ServerSettings` | Override discovery, the RFC 8707 resource, and the requested scopes. |
| `grant` | `ServerSettings` | Use a non-interactive grant (`client_credentials`, `jwt_bearer(...)`) instead of the code flow. |
| `authorization_params`, `token_params` | `ServerSettings` | Extra parameters; `None` removes one. |
| `token_timeout` | `ServerSettings` | Seconds to wait for the token endpoint (default 30). |
| `assume_pkce_support` | `ServerSettings` | Authorize with S256 even if the metadata lists no PKCE methods. |
| `skip_issuer_metadata_validation` | `ServerSettings` | Warn instead of failing on an issuer mismatch. |
| `allow_insecure_http` | `ServerSettings`, `ClientCredentialsAuth`, `BearerAuth` | Allow plain HTTP off loopback. |
| `encryption_key` | `FileOAuthStore` | Encrypt stored values; `None` stores plaintext. |
| `account` | `UserAuth` via `OAuthApp.auth` | Separate token sets for one user on one server. |

## How it connects

- **To §06:** the transports put `SERVER_URL_EXTENSION` and `MESSAGE_KIND_EXTENSION` on every request; `UserAuth` depends on both (destination check, prompt decision). `RedirectAwareAuth` in the shared HTTP utilities makes auth-flow requests follow the same redirect policy as transport requests.
- **To §05:** `Client(auth=...)` accepts exactly these `httpx2.Auth` objects for URL transports; `auth=` requires a URL, since a transport owns its own HTTP client.
- **To §03:** a rejected request's JSON-RPC error and the HTTP challenge travel together; the auth layer decides whether to retry before the dispatcher ever sees the failure.
- **To §02:** `LATEST_MODERN_VERSION` is used when discovery sends an unauthenticated `server/discover` to provoke a challenge.

## Not confirmed

- I read the new package's main modules but not every line of all ~30 files; the descriptions of `_browser.py`, `_encryption.py` and `_records.py` are from their interfaces and docstrings rather than a full line-by-line read.
- I did not run an OAuth flow end to end. The control flow is read from the code.
- The deprecated `OAuthClientProvider` is described from `oauth2.py`; its two extensions were not read in full.
