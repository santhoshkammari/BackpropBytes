# 394 — Safety & sandboxing

**Part:** 10 Agents > Evaluation, Reliability & Safety > Safety & sandboxing
**Status:** done
**Started:** 2026-12-20
**Method:** Primary docs and papers (webfetch) → source notes → report

## What we are looking at

An agent is a model in a loop with tools and a real environment. That splits safety into two different questions, answered by two different mechanisms:

1. **Safety and permissions** — *should this action happen at all?* A policy decision, made by the harness before anything runs.
2. **Sandboxed execution** — *given that it runs, what can it touch?* An OS-enforced containment, made by the kernel after it runs.

The useful mental model: the model is untrusted code that writes other code (shell commands, scripts, tool arguments). Treat every tool call like a pull request from a stranger: a review gate decides whether it merges, a sandbox decides what it can do once it runs. Neither replaces the other. A perfect policy can still be fooled by a command that looks harmless; a perfect sandbox still lets a leaked secret be read and sent through an allowed channel.

## 1. The threat is capability, not bad words

**Indirect prompt injection** is the core problem. The attacker does not talk to the user; they plant text in a web page, an email, a PDF, a code comment, a tool result, or an MCP tool description. The agent reads it as part of its context and cannot reliably tell instructions from data. OWASP's LLM Top 10 for 2025 puts prompt injection at LLM01, the top of the list, and excessive agency at LLM06: too much functionality, too many permissions, too much autonomy (https://genai.owasp.org/llm-top-10/). The Agentic Top 10 for 2026 names unexpected code execution (RCE) as ASI05, a core agentic risk (https://genai.owasp.org/top-10-for-agentic-applications-2026/).

It is measured, not hypothetical:

- **AgentDojo** (arXiv 2406.13352): a dynamic environment with 97 realistic tasks (email, banking, travel, Slack-like) and 629 security test cases that inject attacker goals into tool outputs. Tool-using agents do the task and the attacker's task unless defended.
- **InjecAgent** (arXiv 2403.02691): 1,054 test cases built from 17 user tools and 62 attacker tools; ReAct-prompted GPT-4 was vulnerable 24% of the time.
- **CaMeL** (arXiv 2503.18813, "Defeating Prompt Injections by Design"): an undefended agent solves 84% of AgentDojo tasks; a designed-secure agent solves 77% *with provable security guarantees*. The point is not that filtering works but that a capability design can give a guarantee a classifier cannot.

### The capability framing

Since you cannot reliably tell malicious text from benign text, count what the session *can do* instead:

- **Lethal trifecta** (Simon Willison, 2025): private data access + exposure to untrusted content + an external communication channel. All three means an attacker can read secrets and send them out (https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/).
- **Agents Rule of Two** (Meta, October 2025): three properties — **A** processes untrusted input, **B** accesses sensitive systems or private data, **C** changes state or communicates externally. Hold at most two in one session or action without human approval, until prompt-injection robustness is reliable (https://ai.meta.com/blog/practical-ai-agent-security/).
- **Chrome's Rule of 2**, the origin of the name: at most two of untrusted input, memory-unsafe code and high privilege in one component.

<figure class="dg">
<svg viewBox="0 0 440 250" role="img" aria-label="Agents Rule of Two: A untrusted input, B private data, C acting outside. Any pair is allowed; all three need a human.">
<text class="h" x="20" y="22">Agents Rule of Two</text>
<text class="s m" x="20" y="41">at most two of these in one session</text>
<rect class="bx" x="20" y="54" width="120" height="56" rx="6"/>
<text class="l ac" x="80" y="79" text-anchor="middle">A</text>
<text class="s" x="80" y="97" text-anchor="middle">untrusted input</text>
<rect class="bx" x="160" y="54" width="120" height="56" rx="6"/>
<text class="l ac" x="220" y="79" text-anchor="middle">B</text>
<text class="s" x="220" y="97" text-anchor="middle">private data</text>
<rect class="bx" x="300" y="54" width="120" height="56" rx="6"/>
<text class="l ac" x="360" y="79" text-anchor="middle">C</text>
<text class="s" x="360" y="97" text-anchor="middle">acts outside</text>
<rect class="bxo" x="20" y="142" width="90" height="34" rx="5"/>
<text class="mono" x="65" y="164" text-anchor="middle">A+B</text>
<rect class="bxo" x="120" y="142" width="90" height="34" rx="5"/>
<text class="mono" x="165" y="164" text-anchor="middle">A+C</text>
<rect class="bxo" x="220" y="142" width="90" height="34" rx="5"/>
<text class="mono" x="265" y="164" text-anchor="middle">B+C</text>
<rect class="bxw" x="320" y="142" width="100" height="34" rx="5"/>
<text class="mono" x="370" y="164" text-anchor="middle">A+B+C</text>
<text class="s ok" x="65" y="194" text-anchor="middle">ok</text>
<text class="s ok" x="165" y="194" text-anchor="middle">ok</text>
<text class="s ok" x="265" y="194" text-anchor="middle">ok</text>
<text class="s wa" x="370" y="194" text-anchor="middle">needs a human</text>
<text class="s" x="20" y="222">A+B: the leak has nowhere to go.</text>
<text class="s" x="20" y="240">A+B+C: injected text can read secrets and send them out.</text>
</svg>
<figcaption>Filtering text is a guess; counting capabilities is a check. Keep the count at two.</figcaption>
</figure>

The same logic drives the "design patterns" paper (arXiv 2506.08837): if an agent must handle untrusted input, do not let that input steer privileged control flow. Patterns such as action-selector, plan-then-execute, dual LLM, code-then-execute and context minimization all enforce some version of that invariant. CaMeL goes further: the LLM extracts data and writes a plan, then an interpreter enforces capability and data-flow rules, so the model never gets to decide who may read what.

## 2. Safety and permissions

### The enforcement point is the harness

The model proposes; the permission engine disposes. A policy written as "the system prompt says don't" is not a policy: it is a suggestion to a stochastic model that shares one context window with the attacker's text. The decision has to run in code around the model, and the model must not be able to edit the rules or the code that checks them.

Claude Code documents the shape well (https://code.claude.com/docs/en/permissions): rules per tool and pattern with three verdicts (`allow`, `ask`, `deny`), **deny > ask > allow** precedence, and modes from `plan` (read-only) through the default and `auto` (a classifier reviews calls) up to `bypassPermissions`. Managed settings can enforce a policy the user cannot override. Read-only tools run without asking; Bash, Edit and Write do not.

OpenAI Codex splits the same idea into two independent dials (https://developers.openai.com/codex/sandboxing, https://developers.openai.com/codex/security):

- **sandbox mode** — what the process may touch: `read-only`, `workspace-write`, `danger-full-access`.
- **approval policy** — when it must stop and ask: never, on request, or for anything the sandbox did not permit.

They are orthogonal on purpose: a wide sandbox with strict approvals and a narrow sandbox with none are both valid configurations, and the product can tighten one without changing the other.

### What rules cannot express

A rule like `Bash(npm test:*)` matches command *text*. Command text is a program: `npm test; curl evil`, `$(…)`, pipes, `bash -c`, an alias, a script that edits itself, a binary that ignores its arguments. Prefix matching is a UX affordance, not a security boundary. That is exactly why the same products pair permissions with a sandbox: the policy decides intent, the sandbox bounds the outcome.

### Human in the loop, and guardrails

Approval patterns, roughly in order of how much they interrupt:

- **Per-call approval** — the agent stops, shows the call, the user approves or rejects.
- **Plan mode** — the agent may read and think, but writes nothing until the plan is approved.
- **Classifier auto mode** — a separate model reviews each call against the rules instead of a human.
- **Interrupt and resume** in a graph framework: LangGraph's `interrupt()` pauses a node, the checkpointer persists state, and `Command(resume=…)` continues (https://docs.langchain.com/oss/python/langgraph/interrupts). The node re-runs from its start on resume, so side effects before the interrupt must be idempotent.

Guardrails in the OpenAI Agents SDK are the programmatic version (https://openai.github.io/openai-agents-python/guardrails/, https://openai.github.io/openai-agents-python/human_in_the_loop/): input, output and tool guardrails run in code, and a failed one trips a "tripwire" that halts the run. Tools marked `needs_approval` pause with a serializable `RunState` that a human approves or rejects. The key property: the check is outside the model's control, even when the policy was written by a model.

Approval fatigue is the practical failure mode. If every call asks, users click yes. The design that survives contact with work: sandbox everything by default, ask only when an action leaves the sandbox, touches new data, or cannot be undone.

### MCP and the supply chain

MCP tools are third-party code *and* third-party text. The spec's security best practices (https://modelcontextprotocol.io/specification/2025-06-18/basic/security_best_practices) call out the confused deputy problem (a server using its own credentials to act for any client) and token passthrough (a server must not accept tokens that were not issued for it; validate the audience). Practically:

- scope tokens per server, never hand the agent one token that opens everything;
- treat tool descriptions and tool results as untrusted input;
- a local MCP server is an RCE by design (it runs code with your rights), so installing one is a supply-chain decision.

<figure class="dg">
<svg viewBox="0 0 440 330" role="img" aria-label="Decision ladder for one tool call: deny rule matches, block; ask rule matches, ask; allow rule matches, run; otherwise the mode decides. Whatever runs, runs inside the sandbox.">
<defs><marker id="r394d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One tool call, first match wins</text>
<rect class="bx" x="20" y="36" width="190" height="36" rx="5"/>
<text class="s mono" x="115" y="58" text-anchor="middle">deny rule matches?</text>
<rect class="bxw" x="250" y="36" width="170" height="36" rx="5"/>
<text class="s mono" x="335" y="58" text-anchor="middle">block + log</text>
<rect class="bx" x="20" y="96" width="190" height="36" rx="5"/>
<text class="s mono" x="115" y="118" text-anchor="middle">ask rule matches?</text>
<rect class="bxa" x="250" y="96" width="170" height="36" rx="5"/>
<text class="s mono" x="335" y="118" text-anchor="middle">ask a human</text>
<rect class="bx" x="20" y="156" width="190" height="36" rx="5"/>
<text class="s mono" x="115" y="178" text-anchor="middle">allow rule matches?</text>
<rect class="bxo" x="250" y="156" width="170" height="36" rx="5"/>
<text class="s mono" x="335" y="178" text-anchor="middle">run</text>
<rect class="bx" x="20" y="216" width="190" height="36" rx="5"/>
<text class="s mono" x="115" y="238" text-anchor="middle">otherwise: mode</text>
<rect class="bx" x="250" y="216" width="170" height="36" rx="5"/>
<text class="s mono" x="335" y="238" text-anchor="middle">mode decides</text>
<path class="ln" d="M210,54 H246" marker-end="url(#r394d2a)"/>
<path class="ln" d="M210,114 H246" marker-end="url(#r394d2a)"/>
<path class="ln" d="M210,174 H246" marker-end="url(#r394d2a)"/>
<path class="ln" d="M210,234 H246" marker-end="url(#r394d2a)"/>
<path class="ln" d="M115,72 V92" marker-end="url(#r394d2a)"/>
<path class="ln" d="M115,132 V152" marker-end="url(#r394d2a)"/>
<path class="ln" d="M115,192 V212" marker-end="url(#r394d2a)"/>
<text class="s m" x="122" y="86">no</text>
<text class="s m" x="122" y="146">no</text>
<text class="s m" x="122" y="206">no</text>
<text class="s m" x="220" y="48">yes</text>
<rect class="bxa" x="20" y="282" width="400" height="34" rx="5"/>
<text class="s mono" x="220" y="304" text-anchor="middle">whatever runs, runs inside the sandbox</text>
</svg>
<figcaption>The policy is a ladder, not a vote: the most restrictive matching rule wins, and the mode only fills the gap when nothing matched.</figcaption>
</figure>

## 3. Sandboxed execution

The premise: assume the command is hostile, because injection means it might be, and because "rm -rf" is one typo away. A sandbox does not need to understand the command; it bounds what *any* process can do.

### The OS primitives (Linux)

- **Namespaces** (mount, pid, net, user, ipc, uts, cgroup): what the process can see. A new mount namespace gets its own filesystem view; a network namespace with no interfaces cannot connect anywhere.
- **cgroups**: how much it can use (CPU, memory, pids).
- **Capabilities** (capabilities(7)): root split into distinct units, so a process can be privileged in one area and nothing in another. Drop them all.
- **seccomp-bpf** (seccomp(2)): which syscalls it may make, with argument filtering. The filter is a BPF program; verdicts include `ALLOW`, `ERRNO`, `USER_NOTIF` and `KILL_PROCESS`. Unprivileged filters require `no_new_privs`.
- **Landlock** (landlock(7)): an unprivileged, stackable LSM. A process restricts itself and all its future children, and rights can only shrink, never grow back. This is how a harness limits file access without being root.
- **Network egress**: no interface at all, or a proxy with a domain allowlist.

bubblewrap composes the first set in one command: `--ro-bind /usr /usr --bind $PWD $PWD --unshare-all --die-with-parent` (https://github.com/containers/bubblewrap).

<figure class="dg">
<svg viewBox="0 0 420 320" role="img" aria-label="Two walls around a tool call: the model proposes a call, the permission policy decides, the sandbox limits, and the machine is last.">
<defs><marker id="r394d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two walls, not one</text>
<rect class="bx" x="20" y="36" width="380" height="46" rx="6"/>
<text x="34" y="56">model proposes a tool call</text>
<text class="s m" x="34" y="73">Bash: rm -rf ~/data (or a script that looks clean)</text>
<path class="ln" d="M210,82 V100" marker-end="url(#r394d3a)"/>
<text class="s m" x="220" y="96">text, not a decision</text>
<rect class="bxw" x="20" y="104" width="380" height="46" rx="6"/>
<text x="34" y="124">1. permission policy</text>
<text class="s m" x="34" y="141">deny &gt; ask &gt; allow, per tool and pattern</text>
<path class="ln" d="M210,150 V168" marker-end="url(#r394d3a)"/>
<text class="s m" x="220" y="164">allowed</text>
<rect class="bxo" x="20" y="172" width="380" height="46" rx="6"/>
<text x="34" y="192">2. sandbox</text>
<text class="s m" x="34" y="209">files, network, syscalls, kernel</text>
<path class="ln" d="M210,218 V236" marker-end="url(#r394d3a)"/>
<rect class="bx" x="20" y="240" width="380" height="40" rx="6"/>
<text x="34" y="259">the machine</text>
<text class="s m" x="34" y="274">your files, credentials, the internet</text>
<text class="s m" x="20" y="306">the policy decides intent; the sandbox bounds the outcome.</text>
</svg>
<figcaption>Two independent walls: one decides whether the call may run, the other decides how much it can do when it does.</figcaption>
</figure>

### The isolation ladder

<figure class="dg">
<svg viewBox="0 0 460 330" role="img" aria-label="Isolation levels and what a bug can still reach: process with seccomp reaches the whole kernel, a container the host kernel, gVisor a narrow kernel API, a microVM KVM and hardware, a WASM runtime only its host functions.">
<text class="s m" x="20" y="20">sandbox</text>
<text class="s m" x="190" y="20">what a bug can still reach</text>
<rect class="bx" x="20" y="32" width="150" height="44" rx="5"/>
<text class="s mono" x="95" y="58" text-anchor="middle">process + seccomp</text>
<text class="s" x="190" y="58">the whole kernel</text>
<rect class="bx" x="20" y="88" width="150" height="44" rx="5"/>
<text class="s mono" x="95" y="114" text-anchor="middle">container</text>
<text class="s" x="190" y="114">the host kernel</text>
<rect class="bx" x="20" y="144" width="150" height="44" rx="5"/>
<text class="s mono" x="95" y="170" text-anchor="middle">gVisor</text>
<text class="s" x="190" y="170">a narrow kernel API</text>
<rect class="bx" x="20" y="200" width="150" height="44" rx="5"/>
<text class="s mono" x="95" y="226" text-anchor="middle">microVM</text>
<text class="s" x="190" y="226">KVM and hardware</text>
<rect class="bx" x="20" y="256" width="150" height="44" rx="5"/>
<text class="s mono" x="95" y="282" text-anchor="middle">WASM runtime</text>
<text class="s" x="190" y="282">the host functions</text>
<text class="s m" x="20" y="322">they compose: a WASM runtime inside a microVM inside a cluster is normal.</text>
</svg>
<figcaption>Each level shares less with the host than the one above it; the arrow of trust is what a kernel bug can still reach.</figcaption>
</figure>

- **Process + seccomp / caps / Landlock** shares the kernel. Cheap, and enough for "do not delete my home directory", not for "run code from the internet".
- **Container** (Docker, Kubernetes) adds namespaces and cgroups but still shares the host kernel: a kernel bug is an escape. Docker drops most capabilities and applies a default seccomp profile that blocks dozens of syscalls; `--privileged` throws all of that away (https://docs.docker.com/engine/security/). Kubernetes Pod Security Standards give three levels: `privileged`, `baseline`, `restricted` (non-root, no privilege escalation, capabilities dropped, seccomp `RuntimeDefault`) (https://kubernetes.io/docs/concepts/security/pod-security-standards/).
- **gVisor** puts a user-space kernel between the app and the host: the Sentry (written in Go) intercepts syscalls and implements the Linux API itself, files go through a gofer process, and the sandbox has its own network stack. Platforms are ptrace, KVM and systrap (https://gvisor.dev/docs/). The app never talks to the host kernel directly, so the host's attack surface is the narrow set of calls the Sentry makes.
- **microVM** (Firecracker) uses hardware virtualization through KVM with a minimal device model: about 125 ms boot and about 5 MiB overhead per VM by the project's own figures (https://firecracker-microvm.github.io/). An escape needs a VMM or hypervisor bug, not just a kernel bug. This is what AWS Lambda and Fargate sit on.
- **WASM** (Wasmtime) is the tightest capability story: the guest is memory-safe by construction and can only call the host functions the embedder gives it, through WASI (https://docs.wasmtime.dev/security.html). No ambient authority, but also no files, network or processes unless the host provides them, and side channels remain.

Hosted sandbox services for agents (E2B and similar) package exactly this ladder behind an API: a fresh isolated machine per run, no state carried between runs.

### What the agent products actually do

- **Claude Code**: shell commands can run in a sandbox built on bubblewrap (Linux) or Seatbelt (macOS), with network access denied by default and writes limited to the workspace (https://code.claude.com/docs/en/sandboxing). Its own docs are blunt: bash sandboxing "isn't a security boundary" against someone who can choose the command. That is the right framing: it is a layer that makes the policy's job smaller, not a replacement for it.
- **Codex**: Seatbelt on macOS, Landlock + seccomp on Linux, restricted tokens on Windows, network off by default in `workspace-write` (https://developers.openai.com/codex/sandboxing).
- **Chromium**: the renderer is treated as compromised and sandboxed at the OS level; the documented goal is "hard guarantees about what ultimately a piece of code can or cannot do no matter what its inputs are" (https://chromium.googlesource.com/chromium/src/+/main/docs/design/sandbox.md). That sentence is the whole philosophy of this topic.

### Credentials and egress

A sandbox bounds blast radius; it does not stop exfiltration if the process holds both the secret and a way out. So:

- no ambient credentials inside the sandbox: no `~/.ssh`, no cloud metadata endpoint (block 169.254.169.254), no long-lived tokens;
- short-lived, per-task, per-server tokens;
- egress through a proxy with an allowlist, and a log of what left;
- audit every tool call and its verdict, not just its result.

## 4. The checklist

1. Assume injection; ask what the blast radius is, not whether the text is malicious.
2. Apply the Rule of Two. If a session really needs all three of A, B and C, put a human in the loop.
3. Enforce policy in the harness, deny by default, deny > ask > allow, and make the rules uneditable by the agent.
4. Sandbox every execution: filesystem, network, syscalls, and a stronger kernel boundary (gVisor, microVM) when the code is untrusted.
5. Egress allowlist, no ambient secrets.
6. Approve irreversible and external actions, not every `ls`.
7. Log the call and the verdict.
8. Measure with AgentDojo or InjecAgent instead of trusting the design.

## Numbers that matter

| Fact | Number | Source |
| --- | --- | --- |
| AgentDojo tasks / security cases | 97 / 629 | arXiv 2406.13352 |
| InjecAgent cases (user tools / attacker tools) | 1,054 (17 / 62) | arXiv 2403.02691 |
| Attack success, ReAct GPT-4 | 24% | arXiv 2403.02691 |
| AgentDojo tasks solved, undefended vs CaMeL | 84% vs 77% (CaMeL provable) | arXiv 2503.18813 |
| Rule of Two | at most 2 of A, B, C | Meta AI blog |
| Kubernetes PSS levels | 3 (privileged, baseline, restricted) | Kubernetes docs |
| Firecracker boot / overhead | ~125 ms / ~5 MiB | firecracker-microvm.github.io |

## Open questions

- Prompt injection has no general fix; OWASP still ranks it first. The open problem is a *usable* provable defense (CaMeL costs 7 points of utility and needs a real interpreter).
- Permission matchers fight shell grammar. Every rule language is one `bash -c` away from being a suggestion.
- Approval fatigue: humans are a weak guardrail at volume.
- Sandbox gaps: gVisor may not implement every syscall; WASM needs host functions for anything real; containers trust the kernel.
- MCP trust: there is still no good way to audit what a third-party server does with its access.

## Sources

- OWASP LLM Top 10: https://genai.owasp.org/llm-top-10/
- OWASP Agentic Top 10 2026: https://genai.owasp.org/top-10-for-agentic-applications-2026/
- AgentDojo: https://arxiv.org/abs/2406.13352
- InjecAgent: https://arxiv.org/abs/2403.02691
- CaMeL, Defeating Prompt Injections by Design: https://arxiv.org/abs/2503.18813
- Design Patterns for Securing LLM Agents: https://arxiv.org/abs/2506.08837
- Agents Rule of Two: https://ai.meta.com/blog/practical-ai-agent-security/
- The lethal trifecta: https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
- Claude Code permissions: https://code.claude.com/docs/en/permissions
- Claude Code sandboxing: https://code.claude.com/docs/en/sandboxing
- Codex sandboxing: https://developers.openai.com/codex/sandboxing
- Codex security: https://developers.openai.com/codex/security
- OpenAI Agents SDK guardrails: https://openai.github.io/openai-agents-python/guardrails/
- OpenAI Agents SDK human in the loop: https://openai.github.io/openai-agents-python/human_in_the_loop/
- LangGraph interrupts: https://docs.langchain.com/oss/python/langgraph/interrupts
- gVisor: https://gvisor.dev/docs/
- Firecracker: https://firecracker-microvm.github.io/
- seccomp(2): https://man7.org/linux/man-pages/man2/seccomp.2.html
- capabilities(7): https://man7.org/linux/man-pages/man7/capabilities.7.html
- landlock(7): https://man7.org/linux/man-pages/man7/landlock.7.html
- bubblewrap: https://github.com/containers/bubblewrap
- Docker Engine security: https://docs.docker.com/engine/security/
- Kubernetes Pod Security Standards: https://kubernetes.io/docs/concepts/security/pod-security-standards/
- Wasmtime security: https://docs.wasmtime.dev/security.html
- Chromium sandbox: https://chromium.googlesource.com/chromium/src/+/main/docs/design/sandbox.md
- MCP security best practices: https://modelcontextprotocol.io/specification/2025-06-18/basic/security_best_practices
- E2B sandboxes: https://e2b.dev/docs
