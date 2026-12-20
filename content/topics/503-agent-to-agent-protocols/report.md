# Agent-to-agent protocols (A2A and others)

**Part:** 10 Agents
**Status:** done
**Started:** 2026-12-20
**Method:** official specifications first, then cross-checks against vendor docs and papers

## The gap a tool protocol leaves

MCP answers "how does my agent reach a tool, a file, a database?". It does not answer "how does my agent ask another agent to do something?". The other agent may run in a different company, on a different framework, in another language, behind its own auth. You cannot hand it your tool list, your memory, or your internal prompt. You need a wire contract that covers discovery, task semantics, updates and artifacts, and that assumes the other side stays opaque.

That is the job of the agent-to-agent family. A2A (Agent2Agent) is the one with a full specification and a standards body behind it; several narrower protocols cover the other boundaries.

## Who talks to whom

Each protocol owns a boundary. Mixing them up is the usual source of confusion.

<figure class="dg">
<svg viewBox="0 0 480 460" role="img" aria-label="Who talks to whom. A user talks to a frontend, the frontend talks to your agent with AG-UI, your agent talks to a remote agent with A2A across a trust boundary, and the remote agent talks to tools and data with MCP. ACP covers editor to coding agent.">
<defs><marker id="r503a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r503a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="170" y="20" width="140" height="36" rx="6"/>
<text x="240" y="43" text-anchor="middle">User</text>
<path class="ln" d="M240,56 V86" marker-end="url(#r503a1)"/>
<text class="s m" x="250" y="76">UI</text>
<rect class="bx" x="170" y="86" width="140" height="36" rx="6"/>
<text x="240" y="109" text-anchor="middle">Frontend</text>
<path class="ln" d="M240,122 V160" marker-end="url(#r503a1)"/>
<text class="s m" x="250" y="145">AG-UI</text>
<rect class="bxa" x="150" y="160" width="180" height="44" rx="6"/>
<text x="240" y="180" text-anchor="middle">Your agent</text>
<text class="s m" x="240" y="196" text-anchor="middle">(client)</text>
<path class="la dash" d="M240,204 V260" marker-end="url(#r503a2)"/>
<text class="s ac" x="250" y="228">A2A</text>
<text class="s wa" x="250" y="244">trust boundary</text>
<rect class="bxo" x="150" y="260" width="180" height="44" rx="6"/>
<text x="240" y="280" text-anchor="middle">Remote agent</text>
<text class="s m" x="240" y="296" text-anchor="middle">(opaque server)</text>
<path class="ln" d="M240,304 V356" marker-end="url(#r503a1)"/>
<text class="s m" x="250" y="334">MCP</text>
<rect class="bx" x="150" y="356" width="180" height="44" rx="6"/>
<text x="240" y="376" text-anchor="middle">Tools, data, prompts</text>
<text class="s m" x="240" y="392" text-anchor="middle">(servers)</text>
<text class="s m" x="20" y="432">ACP: editor ↔ coding agent</text>
<text class="s m" x="20" y="450">ANP / AGNTCY: open-network identity, discovery, transport</text>
</svg>
<figcaption>Each protocol owns one boundary: AG-UI the frontend, A2A the agent-to-agent hop, MCP the tools.</figcaption>
</figure>

## MCP: the vertical protocol

The Model Context Protocol came from Anthropic in November 2024. It is JSON-RPC 2.0 over stdio (a local subprocess) or Streamable HTTP (remote). A *host* application runs one or more *clients*, each holding a stateful session with a *server*. Servers expose tools, resources and prompts; clients can offer sampling (the server asks the host's model for a completion), elicitation (the server asks the user for structured input) and roots.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="MCP architecture: one host application runs three clients, each with its own session to a server. Servers expose tools, resources and prompts. Transports are stdio for local servers and Streamable HTTP for remote ones.">
<defs><marker id="r503b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="440" height="110" rx="8"/>
<text class="h" x="240" y="44" text-anchor="middle">Host app (one agent)</text>
<rect class="bxa" x="45" y="66" width="110" height="36" rx="4"/>
<text class="s mono" x="100" y="88" text-anchor="middle">client 1</text>
<rect class="bxa" x="185" y="66" width="110" height="36" rx="4"/>
<text class="s mono" x="240" y="88" text-anchor="middle">client 2</text>
<rect class="bxa" x="325" y="66" width="110" height="36" rx="4"/>
<text class="s mono" x="380" y="88" text-anchor="middle">client 3</text>
<rect class="bx" x="40" y="190" width="120" height="44" rx="4"/>
<text x="100" y="210" text-anchor="middle">Tools server</text>
<text class="s m" x="100" y="226" text-anchor="middle">tools</text>
<rect class="bx" x="180" y="190" width="120" height="44" rx="4"/>
<text x="240" y="210" text-anchor="middle">Data server</text>
<text class="s m" x="240" y="226" text-anchor="middle">resources</text>
<rect class="bx" x="320" y="190" width="120" height="44" rx="4"/>
<text x="380" y="210" text-anchor="middle">Prompt server</text>
<text class="s m" x="380" y="226" text-anchor="middle">prompts</text>
<path class="ln" d="M100,102 V190" marker-end="url(#r503b1)"/>
<path class="ln" d="M240,102 V190" marker-end="url(#r503b1)"/>
<path class="ln" d="M380,102 V190" marker-end="url(#r503b1)"/>
<text class="s m" x="250" y="150">JSON-RPC 2.0</text>
<text class="s m" x="20" y="262">stdio: local subprocess · Streamable HTTP: remote</text>
<text class="s m" x="20" y="284">client features: sampling, elicitation, roots</text>
</svg>
<figcaption>One host runs many clients, each with a stateful JSON-RPC session to a server that exposes tools, resources or prompts.</figcaption>
</figure>

MCP is *vertical*: it deepens one agent with more context and more hands. The official docs call it "a USB-C port for AI applications". It grew fast: by December 2025 the project reported over 97 million monthly SDK downloads and 10,000 active servers, and Anthropic donated it to the Agentic AI Foundation (AAIF) under the Linux Foundation.

## A2A: the horizontal protocol

A2A was announced by Google on 9 April 2025, donated to the Linux Foundation on 23 June 2025, and reached v1.0 on 12 March 2026. In August 2026 it joined the AAIF. Its guiding principles are simple (reuse HTTP, JSON-RPC, SSE), enterprise ready, async first, modality agnostic, and *opaque execution*: agents collaborate on declared capabilities without sharing internal thoughts, plans or tool implementations.

The data model is small:

- **Agent Card**: a JSON manifest at `/.well-known/agent-card.json` with name, description, `supportedInterfaces` (URL, binding, protocol version, tenant), capabilities, skills, input/output modes, security schemes and optional JWS signatures.
- **Task**: the unit of work, with `id`, `contextId`, `status` (state, message, timestamp), artifacts and history.
- **Message**: one turn, with `messageId`, `role` (`ROLE_USER` or `ROLE_AGENT`), `parts`, optional `taskId` and `contextId`.
- **Part**: exactly one of `text`, `raw` (base64 file bytes), `url` or `data` (structured JSON), plus media type and filename.
- **Artifact**: an output, with `artifactId`, name and parts.

<figure class="dg">
<svg viewBox="0 0 480 390" role="img" aria-label="Task states in A2A. A task is submitted, moves to working, and ends completed with an artifact. From working it can be interrupted for input or auth, which resume when the client acts, or end failed, canceled or rejected. Completed, failed, canceled and rejected are terminal.">
<defs><marker id="r503c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r503c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="r503c3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="165" y="20" width="150" height="38" rx="4"/>
<text class="mono" x="240" y="43" text-anchor="middle">SUBMITTED</text>
<path class="ln" d="M240,58 V108" marker-end="url(#r503c1)"/>
<rect class="bxa" x="165" y="108" width="150" height="38" rx="4"/>
<text class="mono" x="240" y="131" text-anchor="middle">WORKING</text>
<path class="ln" d="M240,146 V286" marker-end="url(#r503c1)"/>
<text class="s m" x="250" y="220">final result</text>
<rect class="bxo" x="165" y="286" width="150" height="38" rx="4"/>
<text class="mono" x="240" y="309" text-anchor="middle">COMPLETED</text>
<rect class="bx" x="20" y="180" width="170" height="92" rx="6"/>
<text class="s m" x="105" y="200" text-anchor="middle">interrupted</text>
<rect class="bxw" x="30" y="208" width="150" height="28" rx="3"/>
<text class="s mono" x="105" y="226" text-anchor="middle">INPUT_REQUIRED</text>
<rect class="bxw" x="30" y="240" width="150" height="28" rx="3"/>
<text class="s mono" x="105" y="258" text-anchor="middle">AUTH_REQUIRED</text>
<path class="la dash" d="M165,127 H105 V180" marker-end="url(#r503c3)"/>
<text class="s ac" x="160" y="120" text-anchor="end">needs the client</text>
<rect class="bx" x="290" y="180" width="170" height="120" rx="6"/>
<text class="s m" x="375" y="200" text-anchor="middle">terminal</text>
<rect class="bxw" x="300" y="208" width="150" height="26" rx="3"/>
<text class="s mono" x="375" y="225" text-anchor="middle">FAILED</text>
<rect class="bxw" x="300" y="240" width="150" height="26" rx="3"/>
<text class="s mono" x="375" y="257" text-anchor="middle">CANCELED</text>
<rect class="bxw" x="300" y="272" width="150" height="26" rx="3"/>
<text class="s mono" x="375" y="289" text-anchor="middle">REJECTED</text>
<path class="lw dash" d="M315,127 H375 V180" marker-end="url(#r503c2)"/>
<text class="s wa" x="322" y="120">error, cancel</text>
<text class="s m" x="20" y="360">interrupted states resume when the client sends a message;</text>
<text class="s m" x="20" y="378">completed, failed, canceled and rejected are terminal.</text>
</svg>
<figcaption>A task is a state machine: the client can be pulled in for input or auth, and four states end it.</figcaption>
</figure>

Operations are binding-independent: SendMessage, SendStreamingMessage, GetTask, ListTasks, CancelTask, SubscribeToTask, push-notification config CRUD and GetExtendedAgentCard. Three bindings ship: JSON-RPC 2.0 (PascalCase methods such as `SendMessage`), gRPC, and HTTP+JSON/REST (`POST /message:send`, `GET /tasks/{id}`). Long jobs have three update paths: polling, SSE streaming while connected, and push notifications to a webhook when the client is gone. Media type is `application/a2a+json`, and an `A2A-Version` header pins the version.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="A2A exchange over time. The client fetches the Agent Card, sends a message, receives a Task, then polls or subscribes while the remote agent works. Status updates and the final artifact come back.">
<defs><marker id="r503d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r503d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r503d3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="40" y="20" width="130" height="38" rx="4"/>
<text x="105" y="44" text-anchor="middle">Client agent</text>
<rect class="bxo" x="310" y="20" width="130" height="38" rx="4"/>
<text x="375" y="44" text-anchor="middle">Remote agent</text>
<path class="gr dash" d="M105,58 V360"/>
<path class="gr dash" d="M375,58 V360"/>
<path class="ln" d="M105,84 H375" marker-end="url(#r503d1)"/>
<text class="s m" x="240" y="78" text-anchor="middle">GET /.well-known/agent-card.json</text>
<path class="lo" d="M375,116 H105" marker-end="url(#r503d3)"/>
<text class="s m" x="240" y="110" text-anchor="middle">card: skills, interfaces, auth</text>
<path class="la" d="M105,160 H375" marker-end="url(#r503d2)"/>
<text class="s m" x="240" y="154" text-anchor="middle">SendMessage {messageId, parts}</text>
<path class="lo" d="M375,196 H105" marker-end="url(#r503d3)"/>
<text class="s m" x="240" y="190" text-anchor="middle">Task {id, contextId, state}</text>
<rect class="bx" x="300" y="216" width="150" height="34" rx="3"/>
<text class="s m" x="375" y="237" text-anchor="middle">works (opaque)</text>
<path class="ln dash" d="M105,276 H375" marker-end="url(#r503d1)"/>
<text class="s m" x="240" y="270" text-anchor="middle">GetTask / SubscribeToTask</text>
<path class="lo dash" d="M375,308 H105" marker-end="url(#r503d3)"/>
<text class="s m" x="240" y="302" text-anchor="middle">status events (SSE) or push webhook</text>
<path class="lo" d="M375,344 H105" marker-end="url(#r503d3)"/>
<text class="s m" x="240" y="338" text-anchor="middle">Artifact {artifactId, parts}</text>
</svg>
<figcaption>Discovery first, then a task: the remote agent stays opaque while the client follows state and collects artifacts.</figcaption>
</figure>

Security is web-standard rather than invented: OAuth 2.0, OpenID Connect, mTLS or API keys declared in the card, plus optional signed cards (JWS over RFC 8785 canonical JSON) so a client can trust what it read. Multi-tenancy is a first-class field. IBM's Agent Communication Protocol (ACP) was merged into A2A in August 2025, which is why the two names still appear together.

## MCP and A2A are complementary, not rivals

| Question | MCP | A2A |
|---|---|---|
| Peers | agent ↔ tool, data, prompt | agent ↔ agent |
| Shape | vertical: one agent, more context | horizontal: many agents, delegation |
| Discovery | server capabilities after initialize | Agent Card at a well-known URL |
| Unit of work | tool call, resource read, prompt | Task with a lifecycle |
| Result | tool result in the same loop | Artifact plus task status |
| State | session | task and context id |
| Typical boundary | inside one app | across teams, vendors, organizations |
| Governance | AAIF (Linux Foundation) | Linux Foundation, then AAIF |

The A2A docs put it plainly: use MCP for tools, A2A for agents. A common production shape is an A2A server that is itself an MCP host: it receives a task from a peer, then uses its own tools to do the work.

## The rest of the family

The name "ACP" already collides. IBM's ACP is the one that merged into A2A. The other ACP is Zed's Agent Client Protocol, for editor ↔ coding agent: JSON-RPC, `session/prompt`, `session/update` notifications, permission requests, terminal methods, and MCP-derived content types.

- **AG-UI**: agent backend ↔ user-facing frontend. An event stream (lifecycle, text deltas, tool-call events, state sync) so a UI can render an agent run without ad-hoc wiring.
- **ANP (Agent Network Protocol)**: the open-internet bet. `did:wba` identity, JSON-LD agent description and discovery, a meta-protocol for negotiation, end-to-end encrypted messaging, payments.
- **AGNTCY**: Linux Foundation infrastructure for an "Internet of Agents": a federated Directory registry, the SLIM messaging transport (MLS encryption, low latency), and the OASF schema.
- **AP2 (Agent Payments Protocol)**: a payments extension for A2A built on verifiable digital credentials (checkout and payment mandates), so an agent can prove a human authorized a purchase.
- **UTCP (Universal Tool Calling Protocol)**: an alternative to MCP that calls tools directly over their native protocol (OpenAPI, gRPC, CLI) instead of wrapping every tool in a server.

The practical sorting rule is the boundary: frontend, editor, peer agent, tool, network identity, payment. Pick the protocol that names your boundary, and expect A2A plus MCP to cover the middle.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Timeline. MCP in November 2024. A2A announced April 2025. A2A donated to the Linux Foundation June 2025. IBM's ACP merged into A2A August 2025. MCP donated to the Agentic AI Foundation December 2025. A2A v1.0 March 2026. A2A joins the Agentic AI Foundation August 2026.">
<path class="gr" d="M70,30 V310"/>
<circle class="fa" cx="70" cy="50" r="5"/>
<text class="s m" x="58" y="54" text-anchor="end">Nov 2024</text>
<text class="s" x="86" y="54">MCP released by Anthropic</text>
<circle class="fa" cx="70" cy="90" r="5"/>
<text class="s m" x="58" y="94" text-anchor="end">Apr 2025</text>
<text class="s" x="86" y="94">A2A announced by Google</text>
<circle class="fa" cx="70" cy="130" r="5"/>
<text class="s m" x="58" y="134" text-anchor="end">Jun 2025</text>
<text class="s" x="86" y="134">A2A donated to Linux Foundation</text>
<circle class="fa" cx="70" cy="170" r="5"/>
<text class="s m" x="58" y="174" text-anchor="end">Aug 2025</text>
<text class="s" x="86" y="174">IBM ACP merged into A2A</text>
<circle class="fa" cx="70" cy="210" r="5"/>
<text class="s m" x="58" y="214" text-anchor="end">Dec 2025</text>
<text class="s" x="86" y="214">MCP donated to the AAIF</text>
<circle class="fa" cx="70" cy="250" r="5"/>
<text class="s m" x="58" y="254" text-anchor="end">Mar 2026</text>
<text class="s" x="86" y="254">A2A v1.0 released</text>
<circle class="fa" cx="70" cy="290" r="5"/>
<text class="s m" x="58" y="294" text-anchor="end">Aug 2026</text>
<text class="s" x="86" y="294">A2A joins the AAIF</text>
</svg>
<figcaption>Two years from MCP's launch to A2A v1.0, with both protocols landing under the same foundation.</figcaption>
</figure>

## Does the protocol make multi-agent worth it?

No. A protocol makes the boundary cheap; it does not make a bad decomposition good. The evidence cuts both ways.

Anthropic's multi-agent research system reported about 15× the token use of a chat interaction (single agents use about 4×), and a 90.2% improvement over a single-agent baseline on an internal research eval. The gain came from breadth-first, read-heavy, parallel search. The same post says multi-agent is a poor fit when subtasks share context or depend on each other's decisions.

Cognition's "Don't Build Multi-Agents" makes the opposing case: actions carry implicit decisions, so a worker that sees only part of the context can make a locally sensible choice that is globally wrong. Its advice is to share full context and prefer a single agent when the work is tightly coupled.

The MAST study (arXiv 2503.13657) analyzed 1,600+ traces across 7 frameworks and found 14 failure modes in 3 categories: specification and system design, inter-agent misalignment, and task verification and termination. Most failures were coordination and verification failures, not model failures.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two decomposition shapes. On the left, a lead agent fans out to three independent workers in parallel, a good fit for breadth-first read-heavy work. On the right, three agents run in a chain where each step depends on the last, which fragments shared context and is a poor fit.">
<defs><marker id="r503f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Split: independent breadth</text>
<text class="h" x="270" y="24">Stay: dependent chain</text>
<path class="gr" d="M255,40 V250"/>
<rect class="bxa" x="30" y="110" width="90" height="36" rx="4"/>
<text x="75" y="133" text-anchor="middle">lead</text>
<rect class="bxo" x="160" y="40" width="80" height="30" rx="4"/>
<text class="s" x="200" y="60" text-anchor="middle">worker</text>
<rect class="bxo" x="160" y="113" width="80" height="30" rx="4"/>
<text class="s" x="200" y="133" text-anchor="middle">worker</text>
<rect class="bxo" x="160" y="186" width="80" height="30" rx="4"/>
<text class="s" x="200" y="206" text-anchor="middle">worker</text>
<path class="la" d="M120,128 L160,55" marker-end="url(#r503f1)"/>
<path class="la" d="M120,128 H160" marker-end="url(#r503f1)"/>
<path class="la" d="M120,128 L160,201" marker-end="url(#r503f1)"/>
<rect class="bx" x="300" y="40" width="150" height="32" rx="4"/>
<text class="s" x="375" y="60" text-anchor="middle">step 1</text>
<rect class="bx" x="300" y="110" width="150" height="32" rx="4"/>
<text class="s" x="375" y="130" text-anchor="middle">step 2</text>
<rect class="bx" x="300" y="180" width="150" height="32" rx="4"/>
<text class="s" x="375" y="200" text-anchor="middle">step 3</text>
<path class="lw" d="M375,72 V110" marker-end="url(#r503f1)"/>
<path class="lw" d="M375,142 V180" marker-end="url(#r503f1)"/>
<text class="s wa" x="386" y="94">needs step 1</text>
<text class="s wa" x="386" y="164">needs step 2</text>
<text class="s m" x="20" y="274">Multi-agent pays when subtasks are independent and read-heavy.</text>
<text class="s m" x="20" y="292">It costs tokens and adds coordination failure modes.</text>
</svg>
<figcaption>Fan-out suits independent, read-heavy subtasks; a dependent chain fragments the context each step needs.</figcaption>
</figure>

## Using it without getting burned

- Treat the remote agent as opaque: send task-relevant context, not your whole transcript or your tool list.
- Make `messageId` idempotent and retry carefully; a task may already exist.
- Handle `INPUT_REQUIRED` and `AUTH_REQUIRED` as normal states, not errors.
- Prefer streaming for interactive work and push notifications for long or disconnected jobs.
- Authenticate both directions, and verify a signed card if you act on its claims.
- Pin the version (`A2A-Version`) and re-read the card when an agent upgrades.
- Design the artifact as the interface: return files or structured data, not just chat text.
- Measure before you split: compare quality and tokens against one agent on the same task.

## Sources

- A2A specification v1.0 and topics: a2a-protocol.org
- MCP specification and docs: modelcontextprotocol.io
- Agent Client Protocol: agentclientprotocol.com
- AG-UI: docs.ag-ui.com
- ANP: agent-network-protocol.com
- AGNTCY and SLIM: docs.agntcy.org, slim.agntcy.org
- AP2: ap2-protocol.org
- UTCP: utcp.io
- Anthropic, "How we built our multi-agent research system" (2025)
- Cognition, "Don't Build Multi-Agents" (2025)
- Cemri et al., "Why Do Multi-Agent LLM Systems Fail?", arXiv 2503.13657
- Ehtesham et al., "A survey of agent interoperability protocols", arXiv 2505.02279
