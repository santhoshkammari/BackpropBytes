# 372 — Protocol lineage: ad-hoc functions → shared standards

**Part:** 10 Agents > Tool Use — Function Calling & Protocols
**Status:** done
**Method:** Web research → primary sources → notes

## The two seams of tool use

Every tool-using system has two different connections to standardize:

1. **Model ↔ application.** The model has to say *which* tool it wants and *with what arguments*, in a shape the application can parse. This is the **function-calling** layer.
2. **Application ↔ tool.** The application has to discover a tool, connect to it, authenticate, and exchange data with it. This is the **connector** layer.

The lineage in this topic is the story of both seams moving from one-off code to shared protocols. The important conclusion up front: **function calling and MCP are not rivals.** Function calling standardized the first seam; MCP standardized the second. A host typically uses both at once.

## Stage 0: prompt-and-parse

The first tool-using agents had no API primitive for tools. The developer wrote the available actions into the prompt as text, the model replied with text such as `Action: search("...")`, and the application parsed that text with a regex. The ReAct paper (Oct 2022, https://arxiv.org/abs/2210.03629) made this loop explicit: thought, action, observation, repeat.

This worked, but every model needed its own prompt wording, every app had its own parser, and malformed output was a normal failure mode. Frameworks such as LangChain packaged the pattern into reusable tool and agent abstractions, but the wire format between model and app was still free text.

## Stage 1: one host, many plugins (March 2023)

OpenAI's ChatGPT plugins (announced 23 March 2023, https://openai.com/index/chatgpt-plugins/) were the first consumer-scale tool ecosystem. A plugin was a REST API described by two files:

- `/.well-known/ai-plugin.json` — the manifest: name, description for the model, auth type, logo, link to the API spec.
- `openapi.yaml` — the OpenAPI description of the endpoints the model may call.

ChatGPT read those descriptions into its context and chose an endpoint. This was a real standard *inside one host*: one manifest format, one schema language (OpenAPI), one install flow. It was not a standard across hosts. A plugin written for ChatGPT did not work in another assistant, and every integration still had to be written and hosted by its owner. The plugins program was later retired in favour of GPTs and Actions (OpenAI marks the plugins page as deprecated).

## Stage 2: function calling as an API primitive (June 2023)

On 13 June 2023 OpenAI shipped **function calling** in the Chat Completions API (https://openai.com/index/function-calling-and-other-api-updates/). Developers passed `functions` (name, description, parameters as **JSON Schema**) and the model could return a JSON object with the function name and arguments. The application ran the function and sent the result back as another message.

This was the key split: the model no longer *executes* anything, and it no longer has to be parsed from prose. It emits a structured **request**, and the application owns execution. The same pattern is what Simon Willison called "effectively an implementation of the ReAct pattern, with models that have been fine-tuned to execute it" (https://simonwillison.net/2023/Jun/13/function-calling).

At DevDay on 6 November 2023 OpenAI added **parallel function calling** and JSON mode (https://openai.com/index/new-models-and-developer-products-announced-at-devday/). The API also generalized `functions` into `tools`, with `tool_calls` in the response and a `tool` role for results (https://developers.openai.com/api/docs/guides/function-calling). The word changed from "function calling" to "tool calling"; the loop stayed the same.

## Stage 3: the same idea, three wire formats

Anthropic and Google built the same loop with different message shapes:

- **OpenAI:** assistant message with `tool_calls[]`; each call has an `id`, a `function.name`, and `function.arguments` as a **JSON string**. The result goes back as a `role: "tool"` message keyed by `tool_call_id` (https://developers.openai.com/api/docs/guides/function-calling).
- **Anthropic:** the model returns a `tool_use` content block with an `id`, `name` and `input` **object**; the application replies with a `tool_result` block carrying `tool_use_id` (https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview). Tool definitions use `input_schema`.
- **Gemini:** tools are `functionDeclarations`; the model returns a `functionCall` with `name` and `args`; the result goes back as a `functionResponse`. Parameters use a **subset of the OpenAPI schema** rather than full JSON Schema (https://ai.google.dev/gemini-api/docs/generate-content/function-calling?hl=en).

All three agree on the concept (declare tools, receive a structured call, return the result) and disagree on the encoding. That is why cross-provider libraries exist: they translate one loop into three formats. It is also the reason a standard at the *connector* layer was attractive: a tool server should not have to care which model API the host uses.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three provider formats for the same tool loop. OpenAI returns tool_calls with arguments as a JSON string and takes a tool role message back. Anthropic returns a tool_use block with an input object and takes a tool_result block back. Gemini returns a functionCall with args and takes a functionResponse back.">
<text class="h" x="20" y="22">Same loop, three encodings</text>
<rect class="bx" x="20" y="40" width="440" height="64" rx="6"/>
<text class="s m" x="32" y="60">OpenAI</text>
<text class="mono" x="32" y="80">tool_calls[]  →  arguments: string</text>
<text class="s m" x="32" y="96">result back as role "tool" + tool_call_id</text>
<rect class="bx" x="20" y="116" width="440" height="64" rx="6"/>
<text class="s m" x="32" y="136">Anthropic</text>
<text class="mono" x="32" y="156">tool_use block  →  input: object</text>
<text class="s m" x="32" y="172">result back as tool_result + tool_use_id</text>
<rect class="bx" x="20" y="192" width="440" height="64" rx="6"/>
<text class="s m" x="32" y="212">Gemini</text>
<text class="mono" x="32" y="232">functionCall  →  args: object</text>
<text class="s m" x="32" y="248">result back as functionResponse</text>
<text class="s ok" x="20" y="286">The connector layer below is the part that got standardized.</text>
</svg>
<figcaption>The model-facing call format stayed provider-specific: same three-step loop, different field names and JSON encodings.</figcaption>
</figure>

## The connector problem: M×N

Function calling solved "how does the model ask?". It did not solve "how does the application reach the tool?". If there are M AI applications and N data sources or tools, the naive answer is M×N bespoke connectors, each with its own auth, transport and data model.

The MCP creators describe exactly this motivation: David Soria Parra was copying context between Claude Desktop and IDEs, recognized the M×N problem, and had been working on a Language Server Protocol (LSP) project at the same time (https://claude.com/resources/articles/what-is-model-context-protocol; https://lspace.beehiiv.com/p/mcp). LSP had already solved the same combinatorics for editors and language servers: one protocol, so an editor implements it once and a language server implements it once.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Before a protocol, three applications each connect to three tools, giving nine adapters. After MCP, each application connects to one bus and each tool connects to the same bus, giving six endpoints.">
<text class="h" x="20" y="22">Before: M×N adapters</text>
<text class="s m" x="96" y="44" text-anchor="middle">apps</text>
<text class="s m" x="356" y="44" text-anchor="middle">tools</text>
<rect class="bx" x="30" y="54" width="66" height="22" rx="3"/>
<text class="s" x="63" y="69" text-anchor="middle">chat</text>
<rect class="bx" x="30" y="86" width="66" height="22" rx="3"/>
<text class="s" x="63" y="101" text-anchor="middle">IDE</text>
<rect class="bx" x="30" y="118" width="66" height="22" rx="3"/>
<text class="s" x="63" y="133" text-anchor="middle">agent</text>
<rect class="bx" x="320" y="54" width="66" height="22" rx="3"/>
<text class="s" x="353" y="69" text-anchor="middle">GitHub</text>
<rect class="bx" x="320" y="86" width="66" height="22" rx="3"/>
<text class="s" x="353" y="101" text-anchor="middle">Slack</text>
<rect class="bx" x="320" y="118" width="66" height="22" rx="3"/>
<text class="s" x="353" y="133" text-anchor="middle">database</text>
<path class="ln" d="M96,65 H320"/>
<path class="ln" d="M96,65 L320,97"/>
<path class="ln" d="M96,65 L320,129"/>
<path class="ln" d="M96,97 L320,65"/>
<path class="ln" d="M96,97 H320"/>
<path class="ln" d="M96,97 L320,129"/>
<path class="ln" d="M96,129 L320,65"/>
<path class="ln" d="M96,129 L320,97"/>
<path class="ln" d="M96,129 H320"/>
<text class="s wa" x="208" y="160" text-anchor="middle">3 × 3 = 9 connectors</text>
<text class="h" x="20" y="192">After: M+N endpoints</text>
<rect class="bx" x="30" y="212" width="66" height="22" rx="3"/>
<text class="s" x="63" y="227" text-anchor="middle">chat</text>
<rect class="bx" x="30" y="244" width="66" height="22" rx="3"/>
<text class="s" x="63" y="259" text-anchor="middle">IDE</text>
<rect class="bx" x="30" y="276" width="66" height="22" rx="3"/>
<text class="s" x="63" y="291" text-anchor="middle">agent</text>
<rect class="bxw" x="196" y="212" width="20" height="86"/>
<text class="s m" x="206" y="310" text-anchor="middle">MCP</text>
<rect class="bx" x="320" y="212" width="66" height="22" rx="3"/>
<text class="s" x="353" y="227" text-anchor="middle">GitHub</text>
<rect class="bx" x="320" y="244" width="66" height="22" rx="3"/>
<text class="s" x="353" y="259" text-anchor="middle">Slack</text>
<rect class="bx" x="320" y="276" width="66" height="22" rx="3"/>
<text class="s" x="353" y="291" text-anchor="middle">database</text>
<path class="ln" d="M96,223 H196"/>
<path class="ln" d="M96,255 H196"/>
<path class="ln" d="M96,287 H196"/>
<path class="ln" d="M216,223 H320"/>
<path class="ln" d="M216,255 H320"/>
<path class="ln" d="M216,287 H320"/>
<text class="s ok" x="208" y="206" text-anchor="middle">3 + 3 = 6 endpoints</text>
</svg>
<figcaption>The protocol turns a product of integrations into a sum: each side implements MCP once.</figcaption>
</figure>

## Stage 4: MCP (25 November 2024)

Anthropic open-sourced the **Model Context Protocol** on 25 November 2024 (https://anthropic.com/news/model-context-protocol). The origin story from the creators (David Soria Parra and Justin Spahr-Summers) is worth knowing because it explains the design:

- It began as "Claude Connect", then "Context Server Protocol" (CSP), before the name MCP came out of a Slack discussion (https://www.youtube.com/watch?v=PLyCki2K0Lg).
- It was explicitly modelled on LSP, including JSON-RPC as the wire format and the idea of offering different primitives because they should *appear* differently in the host, not because they are semantically different (https://lspace.beehiiv.com/p/mcp).
- The first public implementation was in the Zed editor about six weeks before the announcement (https://www.zenml.io/llmops-database/model-context-protocol-mcp-a-universal-standard-for-ai-application-extensions).

The architecture is the important part:

- **Host** — the AI application (Claude Desktop, an IDE, an agent runtime). It owns the model and the user experience.
- **Client** — one connector inside the host, with a 1:1 connection to one server.
- **Server** — a program that exposes context and capabilities.

Servers expose three primitives: **tools** (executable functions), **resources** (read-only context addressed by URI) and **prompts** (templates the user invokes). Clients can expose **sampling** (asking the host's model to complete something), and later **roots** and **elicitation**. The data layer is JSON-RPC 2.0; the first transports were stdio and HTTP+SSE (https://modelcontextprotocol.io/specification/2024-11-05).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="An MCP host containing an LLM and three MCP clients. Each client has a dedicated JSON-RPC connection to one MCP server: GitHub, files and Sentry. Servers expose tools, resources and prompts.">
<text class="h" x="20" y="22">MCP: host, clients, servers</text>
<rect class="bx" x="20" y="40" width="240" height="200" rx="6"/>
<text class="s m" x="32" y="60">Host (AI application)</text>
<rect class="bxa" x="36" y="72" width="110" height="34" rx="3"/>
<text class="s" x="91" y="94" text-anchor="middle">LLM</text>
<rect class="bx" x="36" y="122" width="110" height="30" rx="3"/>
<text class="s" x="91" y="142" text-anchor="middle">client 1</text>
<rect class="bx" x="36" y="162" width="110" height="30" rx="3"/>
<text class="s" x="91" y="182" text-anchor="middle">client 2</text>
<rect class="bx" x="36" y="202" width="110" height="30" rx="3"/>
<text class="s" x="91" y="222" text-anchor="middle">client 3</text>
<rect class="bx" x="360" y="122" width="100" height="30" rx="3"/>
<text class="s" x="410" y="142" text-anchor="middle">GitHub</text>
<rect class="bx" x="360" y="162" width="100" height="30" rx="3"/>
<text class="s" x="410" y="182" text-anchor="middle">files</text>
<rect class="bx" x="360" y="202" width="100" height="30" rx="3"/>
<text class="s" x="410" y="222" text-anchor="middle">Sentry</text>
<path class="ln" d="M146,137 H360" marker-end="url(#t372a)"/>
<path class="ln" d="M146,177 H360" marker-end="url(#t372a)"/>
<path class="ln" d="M146,217 H360" marker-end="url(#t372a)"/>
<text class="s m" x="253" y="130" text-anchor="middle">JSON-RPC 2.0</text>
<text class="s" x="20" y="266">Servers expose tools, resources and prompts.</text>
<text class="s" x="20" y="288">The host translates them into the model's tool format.</text>
<defs><marker id="t372a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>One client per server, all inside the host: the model never speaks MCP itself, the host does.</figcaption>
</figure>

MCP's own documentation is careful about the split: it "focuses solely on the protocol for context exchange" and "does not dictate how AI applications use LLMs or manage the provided context" (https://modelcontextprotocol.io/docs/learn/architecture). That is why it composes with function calling instead of replacing it.

## Revision lineage

The spec version is a date: the last date of backwards-incompatible change, not the release date (https://modelcontextprotocol.io/specification/versioning). Revisions:

| Version | Main changes |
| --- | --- |
| 2024-11-05 | First spec: JSON-RPC 2.0, stdio and HTTP+SSE, tools/resources/prompts, sampling; stateful connections with capability negotiation. |
| 2025-03-26 | OAuth 2.1 authorization framework; Streamable HTTP replaces HTTP+SSE; tool annotations; JSON-RPC batching added (https://modelcontextprotocol.io/specification/2025-03-26/changelog). |
| 2025-06-18 | Structured tool output; elicitation; resource links in tool results; servers classified as OAuth Resource Servers; batching removed (https://modelcontextprotocol.io/specification/2025-06-18/changelog). |
| 2025-11-25 | Experimental tasks; tool calling in sampling; URL-mode elicitation; JSON Schema 2020-12 as the default schema dialect; governance formalized into SEPs and working groups (https://modelcontextprotocol.io/specification/2025-11-25/changelog). |
| 2026-07-28 | Stateless protocol: every request carries version and capabilities; `server/discover`; roots, sampling and protocol logging deprecated (https://modelcontextprotocol.io/specification/versioning). |

The first revision is dated 2024-11-05 even though the public launch was 25 November 2024. The versioning rule explains the gap.

## Adoption lineage

- **OpenAI, 26 March 2025.** MCP support in the Agents SDK first; the Responses API and ChatGPT desktop followed (https://techcrunch.com/2025/03/26/openai-adopts-rival-anthropics-standard-for-connecting-ai-models-to-data; https://x.com/sama/status/1904957253456941061). This was the moment MCP stopped being one vendor's protocol.
- **Google, 9 April 2025.** Demis Hassabis announced support for Gemini models and SDK (https://x.com/demishassabis/status/1910107859041271977); native SDK support landed on 20 May 2025 (https://blog.google/innovation-and-ai/models-and-research/google-deepmind/google-gemini-updates-io-2025/).
- **Microsoft, 19 May 2025.** MCP on Windows (registry plus Windows MCP servers) announced at Build, alongside MCP support across GitHub, Copilot Studio, Azure and Semantic Kernel (https://blogs.windows.com/windowsdeveloper/2025/05/19/advancing-windows-for-ai-development-new-platform-capabilities-and-tools-introduced-at-build-2025; https://siliconangle.com/2025/05/19/microsoft-unleashing-ai-agents-windows-model-context-protocol/).
- **OpenAI Apps SDK, 6 October 2025.** ChatGPT apps are built on MCP servers (https://developers.openai.com/apps-sdk; https://the-decoder.com/developers-can-now-build-and-deploy-both-apps-and-agents-directly-on-the-chatgpt-platform). The adopter now builds its product surface on the standard.
- **Scale by December 2025.** Anthropic reported more than 10,000 active public MCP servers (https://anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation).

## Governance lineage

A protocol becomes infrastructure when a competitor can depend on it. Two moves show that:

- **A2A.** Google announced the Agent2Agent protocol on 9 April 2025 and donated it to the Linux Foundation on 23 June 2025 (https://linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents). A2A is the *agent-to-agent* sibling: MCP connects an agent to tools, A2A connects agents to each other (https://a2a-protocol.org/latest/).
- **MCP → AAIF.** On 9 December 2025 Anthropic donated MCP to the **Agentic AI Foundation (AAIF)**, a directed fund under the Linux Foundation, with MCP, Block's goose and OpenAI's AGENTS.md as founding projects. The founding companies include Anthropic, Block and OpenAI; Google, Microsoft, AWS, Cloudflare and Bloomberg support it (https://anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation; https://blog.modelcontextprotocol.io/posts/2025-12-09-mcp-joins-agentic-ai-foundation).

The governance detail matters: MCP's maintainers and SEP process keep technical direction. The foundation supplies neutral ownership and infrastructure, not a roadmap (https://blog.modelcontextprotocol.io/posts/2025-12-09-mcp-joins-agentic-ai-foundation).

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="Timeline: ChatGPT plugins in March 2023, OpenAI function calling in June 2023, parallel calls in November 2023, provider formats diverge through 2024, MCP in November 2024, OpenAI adopts MCP in March 2025, Google and Microsoft follow in April and May 2025, and MCP is donated to the Agentic AI Foundation in December 2025.">
<text class="h" x="20" y="22">From ad-hoc functions to a shared standard</text>
<path class="ln" d="M112,50 V392"/>
<text class="s mono m" x="100" y="74" text-anchor="end">Mar 2023</text>
<circle class="fa" cx="112" cy="70" r="4"/>
<text class="s" x="128" y="74">ChatGPT plugins: manifest + OpenAPI</text>
<text class="s mono m" x="100" y="116" text-anchor="end">Jun 2023</text>
<circle class="fa" cx="112" cy="112" r="4"/>
<text class="s" x="128" y="116">Function calling: JSON Schema</text>
<text class="s mono m" x="100" y="158" text-anchor="end">Nov 2023</text>
<circle class="fa" cx="112" cy="154" r="4"/>
<text class="s" x="128" y="158">Parallel calls, tools / tool_calls</text>
<text class="s mono m" x="100" y="200" text-anchor="end">2023–24</text>
<circle class="fa" cx="112" cy="196" r="4"/>
<text class="s" x="128" y="200">OpenAI, Anthropic, Gemini formats split</text>
<text class="s mono m" x="100" y="242" text-anchor="end">Nov 2024</text>
<circle class="fo" cx="112" cy="238" r="4"/>
<text class="s" x="128" y="242">MCP: one client/server protocol</text>
<text class="s mono m" x="100" y="284" text-anchor="end">Mar 2025</text>
<circle class="fo" cx="112" cy="280" r="4"/>
<text class="s" x="128" y="284">OpenAI adopts MCP</text>
<text class="s mono m" x="100" y="326" text-anchor="end">Apr–May 2025</text>
<circle class="fo" cx="112" cy="322" r="4"/>
<text class="s" x="128" y="326">Google and Microsoft follow</text>
<text class="s mono m" x="100" y="368" text-anchor="end">Dec 2025</text>
<circle class="fo" cx="112" cy="364" r="4"/>
<text class="s" x="128" y="368">MCP donated to AAIF</text>
<text class="s m" x="128" y="386">Linux Foundation</text>
<text class="s m" x="20" y="412">Red: one vendor's API. Green: shared protocol and neutral governance.</text>
</svg>
<figcaption>The model-facing format fragmented while the connector layer converged on one protocol.</figcaption>
</figure>

## Why it converged

1. **Standardize at the seam with combinatorial pain.** Function calling standardized the model boundary because every app repeated the same parse-and-dispatch code. MCP standardized the tool boundary because every app repeated the same connector code.
2. **Reuse what exists.** MCP took JSON-RPC 2.0 (a format from 2010, updated 2013, https://jsonrpc.org/specification), LSP's architecture, and JSON Schema for tool inputs. It did not invent a new wire format.
3. **Separate the layers.** The model-facing format can stay provider-specific while the connector is shared. A host translates MCP tools into OpenAI, Anthropic or Gemini tool definitions.
4. **Prove it, then neutralize it.** MCP was a de facto standard before it was a foundation project. Donation changed ownership and governance, not the maintainers or the technical process.

## What is still not standard

- **The model-facing encoding.** OpenAI, Anthropic and Gemini still differ in field names and in whether arguments are a JSON string or an object.
- **Schema coverage.** Providers accept different subsets of JSON Schema (OpenAI is strict-mode constrained; Gemini historically used an OpenAPI subset).
- **Execution, auth and consent.** MCP specifies authorization (OAuth 2.1 in 2025-03-26), but the host still has to decide what to run, when to ask the user, and how to sandbox it.
- **Discovery quality.** Listing 10,000 servers is not the same as choosing the right tool. Tool selection, descriptions and evaluation remain open problems (the 2025-11-25 and 2026-07-28 revisions add progressive discovery and tool-search ideas).

## Common confusions

- **"MCP replaces function calling."** No. MCP is the app-to-tool protocol; function calling is the model-to-app format. The host usually uses both.
- **"MCP is a model protocol."** No. The model never speaks MCP. The host's client does (https://modelcontextprotocol.io/docs/learn/architecture).
- **"MCP is just a plugin marketplace."** No. It is a protocol; a server can run locally over stdio or remotely over HTTP, with no marketplace required.
- **"Function calling means the model runs code."** No. The model emits a structured request; the application executes it.
- **"MCP and A2A compete."** They are different edges of the same graph: MCP for tools, A2A for agents.

## Sources

- Anthropic, Introducing the Model Context Protocol (25 Nov 2024): https://anthropic.com/news/model-context-protocol
- MCP specification, versioning and changelogs: https://modelcontextprotocol.io/specification/versioning
- MCP architecture overview: https://modelcontextprotocol.io/docs/learn/architecture
- MCP joins the Agentic AI Foundation (9 Dec 2025): https://blog.modelcontextprotocol.io/posts/2025-12-09-mcp-joins-agentic-ai-foundation
- Anthropic, donating MCP and establishing AAIF: https://anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation
- Linux Foundation AAIF press release: https://linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation
- OpenAI, function calling (13 Jun 2023): https://openai.com/index/function-calling-and-other-api-updates/
- OpenAI, ChatGPT plugins (23 Mar 2023): https://openai.com/index/chatgpt-plugins/
- OpenAI, DevDay 2023: https://openai.com/index/new-models-and-developer-products-announced-at-devday/
- OpenAI function calling guide: https://developers.openai.com/api/docs/guides/function-calling
- Anthropic tool use docs: https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview
- Gemini function calling docs: https://ai.google.dev/gemini-api/docs/generate-content/function-calling?hl=en
- GPT-4 plugins manifest and OpenAPI: https://fileformats.org/data/web/aiplugin/
- JSON-RPC 2.0: https://jsonrpc.org/specification
- LSP history and June 2016 announcement: https://github.com/microsoft/language-server-protocol/wiki/Protocol-History; https://code.visualstudio.com/blogs/2016/06/27/common-language-protocol
- MCP origin story (creators): https://lspace.beehiiv.com/p/mcp; https://www.youtube.com/watch?v=PLyCki2K0Lg; https://claude.com/resources/articles/what-is-model-context-protocol
- OpenAI adopts MCP (26 Mar 2025): https://techcrunch.com/2025/03/26/openai-adopts-rival-anthropics-standard-for-connecting-ai-models-to-data
- Google MCP support (9 Apr 2025): https://techcrunch.com/2025/04/09/google-says-itll-embrace-anthropics-standard-for-connecting-ai-models-to-data/; https://blog.google/innovation-and-ai/models-and-research/google-deepmind/google-gemini-updates-io-2025/
- Microsoft MCP on Windows (19 May 2025): https://blogs.windows.com/windowsdeveloper/2025/05/19/advancing-windows-for-ai-development-new-platform-capabilities-and-tools-introduced-at-build-2025
- OpenAI Apps SDK on MCP (6 Oct 2025): https://developers.openai.com/apps-sdk
- A2A donation to the Linux Foundation (23 Jun 2025): https://linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents
