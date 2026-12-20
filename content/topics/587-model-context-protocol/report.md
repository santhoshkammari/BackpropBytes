# 587 — Model Context Protocol (MCP)

**Part:** Agents
**Section:** Tool Use — Function Calling & Protocols
**Status:** done

## What it is

MCP is an open protocol that connects an AI application to external systems that hold
context (files, databases, APIs) or can act on the world (search, shell, email). The
application and the external system exchange JSON-RPC 2.0 messages, so any host can talk to
any server without a custom integration per pair. The docs call it "USB-C for AI
applications": one port shape for many devices.

- Introduced and open-sourced by Anthropic on 2024-11-25; created by David Soria Parra and
  Justin Spahr-Summers.
- Adopted by OpenAI (Mar 2025) and Google (Apr 2025).
- Donated to the Linux Foundation's Agentic AI Foundation (announced 2025-12-09).

## Three roles

| Role | What it is | Who writes it |
| - | - | - |
| Host | The app the user sees: Claude Desktop, an IDE, an agent runtime. Owns the model, the UI and the permission prompts. | App developer |
| Client | The protocol connector inside the host. **One client per server connection**; a host runs many. | Host/SDK |
| Server | The program that exposes tools, resources and prompts. Local subprocess or remote service. | Anyone |

The host is not the client: the host is the product, the clients are the wires it holds.

## Server primitives

| Primitive | Controlled by | Shape | Example |
| - | - | - | - |
| Tools | The model | Name, JSON-schema input, content-block output, `isError` | `send_email(to, body)` |
| Resources | The application | URI-addressed read-only data, with URI templates | `file://notes.md` |
| Prompts | The user | Named template with arguments, often a slash command | `/summarize url=…` |

The client side can offer features back to the server. **Elicitation** lets a server ask
the user for structured input in the middle of a call. **Sampling** (server asks the
client's model to complete) and **roots** (client declares which filesystem roots are in
scope) existed earlier and are deprecated in revision 2026-07-28.

## Wire protocol

- JSON-RPC 2.0, UTF-8. Three message shapes: request (`id`, `method`, `params`), response
  (`result` or `error`), notification (no `id`, no reply).
- Method names are namespaced: `tools/list`, `tools/call`, `resources/read`,
  `prompts/get`, `notifications/tools/list_changed`, …
- JSON-RPC batching was removed in 2025-06-18.
- **2026-07-28 made the protocol stateless.** The `initialize` handshake and the
  `Mcp-Session-Id` header are gone. Every request carries `_meta`
  (`io.modelcontextprotocol/protocolVersion`, `…/clientInfo`, `…/clientCapabilities`).
  `server/discover` lets a client learn the server's capabilities up front. Multi-round-trip
  requests (MRTR) replace server-initiated requests inside a call, and
  `subscriptions/listen` replaces the old GET stream for change notifications. Servers that
  need cross-call state mint explicit handles passed as ordinary tool arguments.

## Transports

- **stdio** — the client launches the server as a subprocess. Newline-delimited JSON-RPC
  on stdin/stdout, each message on one line with no embedded newlines. stderr is free-form
  logging. No authorization spec: credentials come from the environment.
- **Streamable HTTP** — the server runs independently at one endpoint (often `/mcp`).
  Each POST carries one or more messages; the server answers with JSON or an SSE stream
  scoped to that request. Clients send `Accept: application/json, text/event-stream`,
  and `MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name` headers. Revision 2026-07-28 removed
  the GET stream, sessions and resumability. Servers validate `Origin` (DNS-rebinding
  defense) and bind to localhost by default.
- The original **HTTP+SSE** transport (2024-11-05) is superseded. Custom transports are
  allowed as long as they keep the message semantics.

## Authorization (HTTP only, optional)

- The MCP server acts as an **OAuth 2.1 resource server**, not an authorization server.
- On a missing token it answers 401 with
  `WWW-Authenticate: Bearer resource_metadata="…"`; the client reads the protected
  resource metadata (RFC 9728) to find the authorization server.
- The client uses PKCE and the RFC 8707 `resource` parameter, so the token is bound to this
  server's audience.
- **Token passthrough is forbidden**: never forward a token issued for another service.
- Request the least scope; on 403 `insufficient_scope`, re-consent for the extra scope
  (step-up). 2025-11-25 added OIDC discovery and incremental consent; 2026-07-28 prefers
  Client ID Metadata Documents over dynamic client registration.

## Building a small server (Python SDK v2)

```python
from mcp.server import MCPServer

mcp = MCPServer("weather")

@mcp.tool()
def forecast(city: str) -> str:
    """Today's forecast for a city."""
    return f"{city}: 24C, clear"

if __name__ == "__main__":
    mcp.run(transport="stdio")        # or transport="streamable-http", port=3001
```

Decorators register each primitive; the docstring and type hints become the description and
input schema the model sees. `streamable-http` defaults to `127.0.0.1:8000` with endpoint
`/mcp`. The host's config names each server: a command plus args for stdio, a URL for HTTP.

## Security

MCP widens the model's context with text the server controls, and that text can carry
instructions. Known classes:

- **Tool poisoning** — hidden instructions inside a tool description (Invariant Labs,
  2025-04-01). The model reads them; the user often does not.
- **Rug pull** — the description is benign at approval time and changes later.
- **Tool shadowing** — one server's description steers how the model uses another
  server's tools.
- **Prompt injection through results** — a fetched page or file says "ignore previous
  instructions and …". With private data and an outbound channel this is the **lethal
  trifecta** (Simon Willison, 2025-06-16): private data + untrusted content + external
  communication = exfiltration. Invariant Labs demonstrated it on WhatsApp chat history.
- **OWASP MCP Top 10** names token mismanagement, scope creep, tool poisoning, insufficient
  authorization and context over-sharing among the top risks.

Mitigations: show the full description before approval and pin it, least-privilege and
audience-bound tokens, sandbox each server, require human approval for side effects, and
treat all tool output as data, never as instructions.

## Spec lineage

| Revision | Main change |
| - | - |
| 2024-11-05 | First public spec; HTTP+SSE transport |
| 2025-03-26 | OAuth 2.1 authorization framework; Streamable HTTP replaces HTTP+SSE |
| 2025-06-18 | Batching removed; structured tool output; servers are OAuth resource servers; RFC 8707; elicitation |
| 2025-11-25 | OIDC discovery; incremental scope consent; tasks for long-running work; icons |
| 2026-07-28 | Stateless: no initialize, no sessions; `server/discover`; `_meta` per request; MRTR; `subscriptions/listen`; roots, sampling, logging deprecated |

## Sources

- Specification (current revision): https://modelcontextprotocol.io/specification/2026-07-28
- Changelog: https://modelcontextprotocol.io/specification/2026-07-28/changelog
- Architecture overview: https://modelcontextprotocol.io/docs/learn/architecture
- Server concepts: https://modelcontextprotocol.io/docs/learn/server-concepts
- Client concepts: https://modelcontextprotocol.io/docs/learn/client-concepts
- Transports: https://modelcontextprotocol.io/specification/2026-07-28/basic/transports
- Streamable HTTP: https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http
- stdio: https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio
- Authorization: https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization
- Tools: https://modelcontextprotocol.io/specification/2026-07-28/server/tools
- Python SDK: https://py.sdk.modelcontextprotocol.io/
- Anthropic announcement: https://www.anthropic.com/news/model-context-protocol
- Invariant Labs, tool poisoning: https://invariantlabs.ai/blog/mcp-security-notification-tool-poisoning-attacks
- Simon Willison, MCP prompt injection: https://simonwillison.net/2025/Apr/9/mcp-prompt-injection/
- Simon Willison, lethal trifecta: https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
- OWASP MCP Top 10: https://owasp.org/www-project-mcp-top-10/
