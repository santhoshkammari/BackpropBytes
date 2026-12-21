# 12. Server auth: OAuth provider, routes and bearer middleware

> Scope: `src/mcp/server/auth/` (`provider.py`, `routes.py`, `settings.py`, `handlers/`, `middleware/`), plus `src/mcp/shared/auth.py` and `shared/auth_utils.py`. Source: modelcontextprotocol/python-sdk, commit 159edd3.

## In one picture

```mermaid
sequenceDiagram
    participant C as MCP client
    participant R as Resource server (MCP app)
    participant A as Authorization server routes
    participant P as OAuthAuthorizationServerProvider (you)
    C->>R: POST /mcp without token
    R-->>C: 401 + WWW-Authenticate (resource_metadata)
    C->>R: GET /.well-known/oauth-protected-resource
    R-->>C: authorization_servers, scopes
    C->>A: GET /.well-known/oauth-authorization-server
    A-->>C: endpoints, grant types, PKCE S256
    C->>A: POST /register (optional DCR)
    P-->>C: client_id, client_secret
    C->>A: GET /authorize (code + PKCE + resource)
    A->>P: authorize(client, params)
    P-->>C: redirect to your consent/IdP, then back
    C->>A: POST /token (code, verifier, client auth)
    A->>P: exchange_authorization_code
    P-->>C: access + refresh token
    C->>R: POST /mcp with Bearer token
    R->>P: verify_token / load_access_token
    R-->>C: served, with session bound to the token's principal
```

The SDK gives you the whole OAuth machinery as a set of Starlette routes and middleware, with one seam: `OAuthAuthorizationServerProvider`, which you implement over your own storage and consent UI. The MCP server can be the authorization server, the resource server, or both.

## What this part does

**What goes in:** an `AuthSettings` (issuer URL, resource URL, scopes), a provider implementation, and an optional `TokenVerifier`.

**What comes out:** standards-compliant metadata documents, `/authorize`, `/token`, `/register` and `/revoke` endpoints, bearer-token authentication on the MCP routes, and a `WWW-Authenticate` challenge that points a client at the metadata it needs.

**The design idea:** the SDK implements the protocol surface (RFC 6749 authorization code + PKCE, RFC 7591 registration, RFC 7009 revocation, RFC 8414 and RFC 9728 metadata, RFC 8707 resource indicators), while every piece of policy or storage is a provider method. The routes are plain Starlette endpoints, so they mount next to the MCP app in the same application.

## File map

| Path | One line |
|---|---|
| `server/auth/provider.py` | `OAuthAuthorizationServerProvider`, `TokenVerifier`, `AccessToken`, `AuthorizationCode`, `RefreshToken`, `AuthorizationParams`, `IdentityAssertionParams`, error types, `principal_components`. |
| `server/auth/routes.py` | `create_auth_routes`, `create_protected_resource_routes`, metadata builders, URL validation. |
| `server/auth/settings.py` | `AuthSettings`, `ClientRegistrationOptions`, `RevocationOptions`. |
| `server/auth/handlers/authorize.py` | `/authorize`: validate the request, then hand off to `provider.authorize`. |
| `server/auth/handlers/token.py` | `/token`: client auth, grant dispatch, PKCE check, provider exchange. |
| `server/auth/handlers/register.py` | `/register`: dynamic client registration. |
| `server/auth/handlers/revoke.py` | `/revoke`: RFC 7009. |
| `server/auth/handlers/metadata.py` | Serves the two metadata documents. |
| `server/auth/middleware/bearer_auth.py` | `BearerAuthBackend`, `RequireAuthMiddleware`, `AuthenticatedUser`, `AuthorizationContext`. |
| `server/auth/middleware/client_auth.py` | `ClientAuthenticator`: validates client credentials at `/token` and `/revoke`. |
| `server/auth/middleware/auth_context.py` | `AuthContextMiddleware`, `get_access_token()` contextvar. |
| `shared/auth.py` | OAuth models shared with the client: `OAuthClientMetadata`, `OAuthClientInformationFull`, `OAuthToken`, `OAuthMetadata`, `ProtectedResourceMetadata`. |

## How it works, step by step

### The provider seam

`OAuthAuthorizationServerProvider` is a `Protocol` with generic token types. The methods split into four groups:

- **Clients:** `get_client`, `register_client`.
- **Authorization:** `authorize(client, params) -> redirect URL`, `load_authorization_code`, `exchange_authorization_code`.
- **Tokens:** `load_refresh_token`, `exchange_refresh_token`, `load_access_token`, `revoke_token`.
- **Identity assertion (SEP-990):** `exchange_identity_assertion`, which by default rejects with `unsupported_grant_type`.

`TokenVerifier` is the smaller resource-server seam: `verify_token(token) -> AccessToken | None`. `AccessToken` carries `client_id`, `scopes`, `expires_at`, `resource` (RFC 8707 indicator), `subject` and free `claims`. `ProviderTokenVerifier` adapts a full authorization-server provider to the verifier protocol via `load_access_token`, for backwards compatibility.

`principal_components(token)` is the single definition of "who this token is for": `(client_id, issuer from claims, subject)`. Session ownership and `requestState` binding both use it, so a token from the same client but a different user is a different principal.

The provider raises typed errors the handlers translate: `AuthorizeError`, `TokenError`, `RegistrationError`, each carrying the RFC error code and description.

### Routes and metadata

`create_auth_routes(provider, issuer_url, ...)` validates the issuer (HTTPS, or loopback HTTP; no fragment or query), builds the metadata, and returns Starlette routes:

| Route | Methods | Wrapped with |
|---|---|---|
| `/.well-known/oauth-authorization-server` | GET, OPTIONS | CORS |
| `/authorize` | GET, POST | body limit only (clients redirect here, so no CORS) |
| `/token` | POST, OPTIONS | CORS + body limit |
| `/register` | POST, OPTIONS | CORS + body limit (when DCR is enabled) |
| `/revoke` | POST, OPTIONS | CORS + body limit (when revocation is enabled) |

The metadata advertises `response_types_supported=["code"]`, `code_challenge_methods_supported=["S256"]`, `client_secret_post`, `client_secret_basic` and `none` (in that order: some clients use the first method even when they hold a secret), and the ID-JAG grant *profile* rather than the raw jwt-bearer grant type.

`create_protected_resource_routes(resource_url, authorization_servers, ...)` serves RFC 9728 protected-resource metadata at `/.well-known/oauth-protected-resource<resource path>`, which is what the 401 challenge points clients to. `build_resource_metadata_url` is the exact URL construction.

CORS is the outermost wrapper so even a `413` from the body limit carries CORS headers, which a browser inspector needs to read the error.

### /authorize

`AuthorizationHandler` parses GET query params or a POST form into `AuthorizationRequest` (`client_id`, `response_type=code`, `code_challenge`, optional `redirect_uri`, `state`, `scope`, `resource`), then:

1. Loads the client. An unknown client id is a direct JSON `400` (never a redirect).
2. Validates `redirect_uri` against the registered URIs (`OAuthClientInformationFull.validate_redirect_uri`: an explicit URI must be registered; otherwise the client must have exactly one). A bad redirect is also a direct error.
3. Validates the requested scopes against the client's registered `scope` (a scope error may redirect).
4. Calls `provider.authorize(client, AuthorizationParams)`, which returns the URL to redirect the user agent to (your consent page, or a third-party IdP), and redirects there with `Cache-Control: no-store`.

Error responses are deliberately two-shaped, per RFC 6749 §4.1.2.1: if a valid client and redirect URI are known, the error goes back as query parameters on the redirect; otherwise it is shown directly as JSON. The handler makes a last-ditch attempt to recover client, redirect URI and state for exactly this purpose, so a client still learns about an error when possible.

### /token

`TokenHandler` first authenticates the client with `ClientAuthenticator`, which reads the client id from the form or the Basic header, loads the client, and checks the secret according to the *registered* `token_endpoint_auth_method`: Basic header, POST body, or none. Secrets are compared with `hmac.compare_digest` on bytes; a client registered for a secret method but without a stored secret is rejected rather than silently passing.

Then `TokenRequest` is a discriminated union on `grant_type` (`authorization_code`, `refresh_token`, `urn:ietf:params:oauth:grant-type:jwt-bearer`) and each arm has its own checks:

- **authorization_code:** the code must exist and belong to this client (otherwise it is presented as nonexistent), must not be expired, the `redirect_uri` must match the one used at `/authorize` if it was provided there, and the PKCE verifier must hash (S256, base64url without padding) to the stored challenge.
- **refresh_token:** must exist, belong to the client and not be expired; requested scopes must be a subset of the refresh token's scopes.
- **jwt-bearer:** only for confidential clients (a public `none` client never reaches the provider hook), then `exchange_identity_assertion`.

Every error response is `Cache-Control: no-store` and `Pragma: no-cache`. The ID-JAG grant is refused at registration, so a self-registered client cannot reach it.

### /register and /revoke

Registration implements RFC 7591: validate the metadata, default `token_endpoint_auth_method` to `client_secret_post`, refuse `private_key_jwt` (the server holds no client key to verify it), mint a 32-byte hex secret unless the method is `none`, normalize and validate scopes, require `authorization_code` in `grant_types` and `code` in `response_types`, and echo the full client record with `201`.

Revocation implements RFC 7009: authenticate the client, find the token (access first, or refresh first with `token_type_hint`), revoke it only if it belongs to that client, and always answer `200` when the token is unknown.

### Bearer middleware on the MCP routes

`BearerAuthBackend` (a Starlette `AuthenticationBackend`) extracts `Authorization: Bearer ...`, calls `verify_token`, rejects expired tokens, and optionally rejects a token whose `resource` is not the configured `resource_server_url` (URL-normalized comparison, so case, default ports and a trailing slash do not matter). It returns `AuthCredentials(scopes)` and an `AuthenticatedUser` wrapping the `AccessToken`.

`RequireAuthMiddleware` then enforces presence and scopes:

- No token at all: `401` with a challenge that has no `error` parameter (RFC 6750 §3.1: there is nothing to report error on).
- Bad token: `401` with `error="invalid_token"`.
- Missing scope: `403` with `error="insufficient_scope"`.
- The challenge includes `resource_metadata="..."` so a client can find the authorization server, and `scope=` only when configured (on a 401, only `scopes_supported`; on a 403, `required_scopes` fall back in). The comment in the code explains why: clients prefer the challenge's scopes over the metadata's, so listing only the required ones on a 401 would make them request fewer scopes than the server advertises.

```mermaid
flowchart TD
    REQ["HTTP request"] --> BB["BearerAuthBackend (AuthenticationMiddleware)"]
    BB -->|"token valid"| RA["RequireAuthMiddleware"]
    BB -->|"no token or bad token"| C1["401 challenge with resource_metadata"]
    RA -->|"required scope missing"| C2["403 insufficient_scope"]
    RA --> AC["AuthContextMiddleware (contextvar)"]
    AC --> APP["MCP ASGI app (Streamable HTTP or SSE)"]
    APP --> SESS["session ownership from AuthorizationContext"]
```

`AuthContextMiddleware` puts the authenticated user into a contextvar, which is how deep code (`get_access_token()` in `request_state.py`, in transports) reaches the token without threading it through every call.

### Settings

`AuthSettings` (passed as `auth=` to the HTTP apps) declares `issuer_url`, `resource_server_url`, `required_scopes`, `scopes_supported`, registration and revocation options, and `validate_token_resource`. That last one is a deprecation in progress: when `resource_server_url` is set but the flag is unset, the model warns, and 3.0 will default it to `True`. The validator also refuses `validate_token_resource=True` without a `resource_server_url`.

## Key data structures

| Type | Module | Main fields | Role |
|---|---|---|---|
| `OAuthAuthorizationServerProvider` | `auth/provider.py` | the 10+ provider methods | Your storage and policy seam. |
| `TokenVerifier` | `auth/provider.py` | `verify_token` | Resource-server token check. |
| `AccessToken` | `auth/provider.py` | `token`, `client_id`, `scopes`, `expires_at`, `resource`, `subject`, `claims` | A verified token. |
| `AuthorizationCode` | `auth/provider.py` | `code`, `scopes`, `expires_at`, `client_id`, `code_challenge`, `redirect_uri`, `resource`, `subject` | Stored code record. |
| `RefreshToken` | `auth/provider.py` | `token`, `client_id`, `scopes`, `expires_at`, `resource`, `subject` | Stored refresh record. |
| `AuthorizationParams` | `auth/provider.py` | `state`, `scopes`, `code_challenge`, `redirect_uri`, `resource` | What `/authorize` hands the provider. |
| `AuthSettings` | `auth/settings.py` | issuer, resource URL, scopes, DCR/revocation options | Server auth configuration. |
| `AuthenticatedUser` | `auth/middleware/bearer_auth.py` | `access_token`, `scopes` | Starlette user for a request. |
| `AuthorizationContext` | `auth/middleware/bearer_auth.py` | `client_id`, `issuer`, `subject` | Principal used for session ownership. |
| `OAuthToken` / `OAuthMetadata` / `ProtectedResourceMetadata` | `shared/auth.py` | wire fields | Shared OAuth models. |

## Pseudocode

The token endpoint, simplified:

```python
client = await client_authenticator.authenticate_request(request)   # or 401 invalid_client
form = await request.form()
match token_request_adapter.validate_python({**form, "client_id": client.client_id}):
    case AuthorizationCodeRequest(code, redirect_uri, code_verifier):
        auth_code = await provider.load_authorization_code(client, code)
        if auth_code is None or auth_code.client_id != client.client_id: return invalid_grant
        if auth_code.expires_at < now(): return invalid_grant
        if str(redirect_uri) != str(auth_code.redirect_uri if provided else None): return invalid_request
        if b64u(sha256(code_verifier)) != auth_code.code_challenge: return invalid_grant
        tokens = await provider.exchange_authorization_code(client, auth_code)
    case RefreshTokenRequest(refresh_token, scope):
        record = await provider.load_refresh_token(client, refresh_token)
        if record is None or record.client_id != client.client_id: return invalid_grant
        scopes = requested or record.scopes
        if not set(scopes) <= set(record.scopes): return invalid_scope
        tokens = await provider.exchange_refresh_token(client, record, scopes)
    case JwtBearerRequest(assertion, resource):
        if not client.client_secret: return unauthorized_client
        tokens = await provider.exchange_identity_assertion(client, IdentityAssertionParams(assertion, scopes, resource))
return 200 no-store(tokens)
```

The bearer gate, simplified:

```python
token = bearer_token(headers)
auth_info = await verifier.verify_token(token) if token else None
if not auth_info or expired(auth_info) or not issued_for_this_resource(auth_info.resource):
    return challenge(401, error=None if token is None else "invalid_token")
if missing := next((s for s in required_scopes if s not in auth_info.scopes), None):
    return challenge(403, error="insufficient_scope", scope=missing)
scope["user"], scope["auth"] = AuthenticatedUser(auth_info), AuthCredentials(auth_info.scopes)
await app(scope, receive, send)
```

## Knobs

| Knob | Where | Effect |
|---|---|---|
| `provider` | `create_auth_routes(...)`, `MCPServer(auth_server_provider=...)` | Your OAuth implementation. |
| `token_verifier` | HTTP apps, `MCPServer(...)` | Resource-server token check. |
| `issuer_url` | `AuthSettings` | Advertised AS identity; must be HTTPS (or loopback). |
| `resource_server_url` | `AuthSettings` | RFC 8707 resource identifier and metadata route base. |
| `required_scopes` | `AuthSettings` | Scopes every token must have. |
| `scopes_supported` | `AuthSettings` | Scopes advertised and challenged. |
| `validate_token_resource` | `AuthSettings` | Enforce that the token was issued for this resource. |
| `client_registration_options` | `AuthSettings` | Enable `/register`, valid/default scopes, secret expiry. |
| `revocation_options` | `AuthSettings` | Enable `/revoke`. |
| `identity_assertion_enabled` | `AuthSettings`, routes | Advertise and accept the ID-JAG grant. |
| `service_documentation_url` | `AuthSettings` | Metadata `service_documentation`. |

## How it connects

- **To §10:** the HTTP transports mount these routes and use `BearerAuthBackend` + `RequireAuthMiddleware` + `AuthContextMiddleware`; session ownership (`_session_owners`) is built from `AuthorizationContext`.
- **To §11:** `RequestStateBoundary` binds sealed state to `principal_components` of the access token.
- **To §05/§07:** the client side of this flow (`OAuthClientProvider`, PKCE, token refresh) is in `mcp/client/auth/`.
- **To §09:** `MCPServer(auth=..., token_verifier=..., auth_server_provider=...)` passes these down to the apps.

## Not confirmed

- I did not run an OAuth flow end to end; the descriptions come from the handlers and their docstrings.
- `shared/auth.py`'s many client-metadata fields are summarized, not enumerated; I read the validation methods and the metadata models but not every field.
- The exact challenge parameters emitted by subclasses outside the SDK (`_send_auth_error` is documented as overridable) are not traced.
