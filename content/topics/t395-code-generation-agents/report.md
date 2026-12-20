# 395 — Code generation agents (2024–2026) — from SWE-agent's ACI to the terminal agent harness

**Part:** Agents
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A code generation agent is a language model plus a harness that acts on a real repository: it reads files, searches, edits, runs commands and tests, and repeats until the failing issue is fixed. The model writes the patch, but the harness decides what the model can see, what it can do, and what comes back after each action. This report follows that harness from SWE-agent (2024), which made the interface itself a research object under the name ACI (agent-computer interface), to the terminal coding agents of 2025–26 (Claude Code, Codex CLI, Gemini CLI), where the same lab builds the model and the harness together.

Two ideas run through everything:

1. **The interface is part of the agent.** The same model solves more tasks with a good ACI than with a raw shell; SWE-agent measured this with ablations.
2. **Verification is the engine.** Code is one of the few domains where the agent can check its own work by running tests. That closed loop is why coding agents improved faster than agents in open-ended domains.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The code agent loop: the issue and repo go to the model, the model picks one action (bash, edit or search), the environment runs it, and the observation (output, diff, exit code) comes back to the model. When the model stops, the patch is scored by hidden tests.">
<defs><marker id="t395a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One turn of a code agent</text>
<rect class="bx" x="20" y="40" width="110" height="50" rx="5"/>
<text x="75" y="61" text-anchor="middle">Issue</text>
<text class="s m" x="75" y="79" text-anchor="middle">repo snapshot</text>
<rect class="bxa" x="160" y="40" width="160" height="50" rx="5"/>
<text x="240" y="61" text-anchor="middle">Model</text>
<text class="s m" x="240" y="79" text-anchor="middle">reads context, picks one action</text>
<rect class="bx" x="350" y="130" width="110" height="56" rx="5"/>
<text x="405" y="152" text-anchor="middle">Action</text>
<text class="s m" x="405" y="170" text-anchor="middle">bash · edit · search</text>
<rect class="bx" x="20" y="130" width="110" height="56" rx="5"/>
<text x="75" y="152" text-anchor="middle">Observation</text>
<text class="s m" x="75" y="170" text-anchor="middle">stdout · diff</text>
<text class="s m" x="75" y="186" text-anchor="middle">exit code</text>
<rect class="bx" x="120" y="230" width="180" height="56" rx="5"/>
<text x="210" y="252" text-anchor="middle">Environment</text>
<text class="s m" x="210" y="270" text-anchor="middle">repo · shell · tests</text>
<path class="ln" d="M130,58 H160" marker-end="url(#t395a)"/>
<path class="ln" d="M320,75 H405 V130" marker-end="url(#t395a)"/>
<path class="ln" d="M405,186 V258 H300" marker-end="url(#t395a)"/>
<path class="ln" d="M120,258 H75 V186" marker-end="url(#t395a)"/>
<path class="ln" d="M75,130 V105 H145 V78 H160" marker-end="url(#t395a)"/>
<path class="ln" d="M210,286 V306" marker-end="url(#t395a)"/>
<text class="s m" x="218" y="316">patch → hidden tests → resolved?</text>
</svg>
<figcaption>The model picks one action at a time; the environment's answer is the next input, and the final patch is judged by tests.</figcaption>
</figure>

## Deep reads

### Source 1: https://arxiv.org/abs/2405.15793 — SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (Yang et al., May 2024; NeurIPS 2024)

**URL:** https://arxiv.org/abs/2405.15793

- "Language model (LM) agents are increasingly being used to automate complicated tasks in digital environments. Just as humans benefit from powerful software applications, such as integrated development environments, for complex tasks like software engineering, we posit that LM agents represent a new category of end users with their own needs and abilities" (abstract).
- Results: 12.47% resolved on the full SWE-bench, 18% on SWE-bench Lite, 87.7% on HumanEvalFix.
- The ACI is the set of tools and their shapes: a file viewer that shows a fixed window of lines, an editor whose edits are linted, search and navigation commands, and guarded shell commands that return short, actionable errors instead of raw tracebacks.
- Ablations on SWE-bench Lite (resolve rate): full ACI 18.0; shell only 11.0; no linting on edit 15.0; no edit command 10.3; 30-line viewer 14.3; whole-file viewer 12.7; keep only the last 5 observations 15.0.
- Shell only → ACI is a 64% relative improvement (11 → 18).

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="The four parts of SWE-agent's interface: a file viewer with a 100-line window, a file editor whose edits are linted, search and navigation, and guarded shell commands with short errors.">
<text class="h" x="20" y="22">SWE-agent's agent-computer interface</text>
<rect class="bxa" x="20" y="40" width="210" height="86" rx="5"/>
<text x="125" y="64" text-anchor="middle">File viewer</text>
<text class="s m" x="125" y="84" text-anchor="middle">100-line window</text>
<text class="s m" x="125" y="102" text-anchor="middle">scroll, not whole file</text>
<rect class="bx" x="250" y="40" width="210" height="86" rx="5"/>
<text x="355" y="64" text-anchor="middle">File editor</text>
<text class="s m" x="355" y="84" text-anchor="middle">edit command</text>
<text class="s m" x="355" y="102" text-anchor="middle">linter runs on each edit</text>
<rect class="bx" x="20" y="146" width="210" height="86" rx="5"/>
<text x="125" y="170" text-anchor="middle">Search</text>
<text class="s m" x="125" y="190" text-anchor="middle">find files</text>
<text class="s m" x="125" y="208" text-anchor="middle">grep text</text>
<rect class="bx" x="250" y="146" width="210" height="86" rx="5"/>
<text x="355" y="170" text-anchor="middle">Guarded shell</text>
<text class="s m" x="355" y="190" text-anchor="middle">short errors</text>
<text class="s m" x="355" y="208" text-anchor="middle">no raw traceback</text>
<text class="s m" x="240" y="262" text-anchor="middle">The interface is part of the agent, not a detail around it.</text>
</svg>
<figcaption>Four tool families, each shaped for a model reader: bounded output, fast feedback, and errors it can act on.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Horizontal bars of resolve rate on SWE-bench Lite. Full ACI 18.0, shell only 11.0, no linting 15.0, no edit command 10.3, viewer 30 lines 14.3, viewer whole file 12.7, last 5 turns only 15.0.">
<text class="h" x="20" y="22">Resolve rate on SWE-bench Lite (%)</text>
<text class="s m" x="180" y="38" text-anchor="middle">0</text>
<text class="s m" x="235" y="38" text-anchor="middle">5</text>
<text class="s m" x="290" y="38" text-anchor="middle">10</text>
<text class="s m" x="345" y="38" text-anchor="middle">15</text>
<path class="gr" d="M180,44 V308"/>
<rect class="bxo" x="180" y="54" width="198" height="22"/>
<text class="s" x="172" y="69" text-anchor="end">full ACI</text>
<text class="s" x="384" y="69">18.0</text>
<rect class="bxw" x="180" y="92" width="121" height="22"/>
<text class="s" x="172" y="107" text-anchor="end">shell only</text>
<text class="s" x="307" y="107">11.0</text>
<rect class="bx" x="180" y="130" width="165" height="22"/>
<text class="s" x="172" y="145" text-anchor="end">no linting</text>
<text class="s" x="351" y="145">15.0</text>
<rect class="bxw" x="180" y="168" width="113" height="22"/>
<text class="s" x="172" y="183" text-anchor="end">no edit command</text>
<text class="s" x="299" y="183">10.3</text>
<rect class="bx" x="180" y="206" width="157" height="22"/>
<text class="s" x="172" y="221" text-anchor="end">viewer 30 lines</text>
<text class="s" x="343" y="221">14.3</text>
<rect class="bx" x="180" y="244" width="140" height="22"/>
<text class="s" x="172" y="259" text-anchor="end">viewer whole file</text>
<text class="s" x="326" y="259">12.7</text>
<rect class="bx" x="180" y="282" width="165" height="22"/>
<text class="s" x="172" y="297" text-anchor="end">last 5 turns only</text>
<text class="s" x="351" y="297">15.0</text>
<text class="s m" x="20" y="330">SWE-bench Lite; each row removes or changes one ACI choice.</text>
</svg>
<figcaption>Every ACI choice pays: a raw shell loses 7 points, and removing the editor, the linter or the history each costs 3 or more.</figcaption>
</figure>

### Source 2: https://arxiv.org/abs/2310.06770 and https://openai.com/index/introducing-swe-bench-verified/ — SWE-bench (Jimenez et al., Oct 2023) and SWE-bench Verified (OpenAI, Aug 2024)

**URLs:** https://arxiv.org/abs/2310.06770 · https://openai.com/index/introducing-swe-bench-verified/

- "Language models have outpaced our ability to evaluate them effectively, but for their future development it is essential to study the frontier of their capabilities. We find real-world software engineering to be a rich, sustainable, and challenging testbed" (abstract).
- SWE-bench is 2,294 task instances from 12 popular Python repositories. Each task is a real GitHub issue plus the pull request that closed it; the agent gets the repo at the base commit, and its patch is scored by the project's own tests (FAIL_TO_PASS and PASS_TO_PASS).
- The best model when the paper was written (Claude 2) resolved 1.96% of the tasks.
- SWE-bench Verified is a 500-sample human-validated subset released by OpenAI in Aug 2024, because some original tasks are ambiguous or can pass without a real fix. GPT-4o with the best scaffold reached 33.2% there.

### Source 3: https://github.com/SWE-agent/SWE-agent — SWE-agent README (2025) and mini-SWE-agent

**URL:** https://github.com/SWE-agent/SWE-agent

- "July 24: Mini-SWE-Agent achieves 65% on SWE-bench verified in 100 lines of python!" (README).
- "Feb 25: SWE-agent 1.0 + Claude 3.7 is SoTA on SWE-bench verified" (README).
- SWE-agent is MIT licensed; the README now says: "Our general recommendation is to use mini-SWE-agent instead of SWE-agent going forward."
- The arc is the point: an elaborate ACI was state of the art in 2024, and in 2025 a roughly 100-line bash loop matched it. Harness value moves as models get better at using plain tools.

### Source 4: https://code.claude.com/docs/en/overview (and sub-agents, hooks) + https://www.anthropic.com/news/claude-3-7-sonnet + https://www.anthropic.com/news/claude-4

**URLs:** https://code.claude.com/docs/en/overview · https://code.claude.com/docs/en/sub-agents · https://code.claude.com/docs/en/hooks

- "Claude Code is an agentic coding tool that reads your codebase, edits files, runs commands, and integrates with your development tools." (docs overview).
- It shipped as a research preview on Feb 24, 2025 with Claude 3.7 Sonnet, and became generally available on May 22, 2025 with Claude 4.
- Claude Opus 4: 72.5% on SWE-bench Verified and 43.2% on Terminal-bench (Claude 4 post).
- The harness surface: CLAUDE.md (project memory), tools (bash, edit, search), subagents, hooks, skills, MCP servers and permission rules.
- Subagents: "Each subagent runs in its own context window with a custom system prompt, specific tool access, and your permission rules." (sub-agents docs).
- Hooks: "Hooks are user-defined shell commands, HTTP endpoints, MCP tool calls, LLM prompts, or subagents that execute automatically at specific points in Claude Code's lifecycle." (hooks reference).
- The best-practices doc draws the line: rules that must always hold go in hooks or deny rules, because the harness enforces them deterministically; everything else is a prompt.

### Source 5: https://developers.openai.com/codex/ (sandboxing, subagents, open source) + https://openai.com/index/introducing-codex/

**URLs:** https://developers.openai.com/codex/sandboxing · https://developers.openai.com/codex/agent-configuration/subagents · https://openai.com/index/introducing-codex/

- Codex CLI is OpenAI's local terminal agent, launched in April 2025 and open source (Apache-2.0, Rust implementation in `codex-rs`).
- The cloud Codex (May 16, 2025) runs on codex-1, "a version of OpenAI o3 optimized for software engineering", trained with reinforcement learning on real coding tasks; codex-mini-latest, an o4-mini variant, was the CLI's default at launch.
- AGENTS.md is the context-file convention: one markdown file per repo describing how to build, test and navigate.
- Sandboxing is the core safety design: macOS Seatbelt, Linux bubblewrap (`bwrap`). The three modes are:
  - "read-only: The agent can inspect files, but it can't edit files or run commands without approval."
  - "workspace-write: The agent can read files, edit within the workspace, and run" commands.
  - "danger-full-access: The agent runs without sandbox restrictions."
- Approval is a separate dial: "never: The agent doesn't stop for approval prompts", or on-request. "Full access means using sandbox_mode = "danger-full-access" together with approval_policy = "never"." The lower-risk automation preset is workspace-write + on-request.
- Subagents: built-in `default`, `worker` and `explorer`; custom ones live in `~/.codex/agents/` or `.codex/agents/`.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Codex CLI has two dials. Sandbox modes: read-only, workspace-write and danger-full-access. Approval policies: on-request or never. Full access combines danger-full-access with never; the recommended automation preset is workspace-write with on-request.">
<text class="h" x="20" y="22">Codex CLI: sandbox and approval are two dials</text>
<rect class="bx" x="20" y="40" width="150" height="32"/>
<text x="95" y="61" text-anchor="middle">sandbox</text>
<rect class="bx" x="170" y="40" width="290" height="32"/>
<text x="315" y="61" text-anchor="middle">what the agent may do</text>
<rect class="bx" x="20" y="72" width="150" height="48"/>
<text x="95" y="101" text-anchor="middle">read-only</text>
<rect class="bx" x="170" y="72" width="290" height="48"/>
<text class="s" x="315" y="92" text-anchor="middle">inspect files; no edits, no commands</text>
<text class="s m" x="315" y="110" text-anchor="middle">without approval</text>
<rect class="bxa" x="20" y="120" width="150" height="48"/>
<text x="95" y="149" text-anchor="middle">workspace-write</text>
<rect class="bxa" x="170" y="120" width="290" height="48"/>
<text class="s" x="315" y="140" text-anchor="middle">read, edit inside the workspace,</text>
<text class="s" x="315" y="158" text-anchor="middle">run commands</text>
<rect class="bxw" x="20" y="168" width="150" height="48"/>
<text x="95" y="197" text-anchor="middle">danger-full-access</text>
<rect class="bxw" x="170" y="168" width="290" height="48"/>
<text class="s" x="315" y="188" text-anchor="middle">no sandbox restrictions</text>
<text class="s" x="315" y="206" text-anchor="middle">at all</text>
<rect class="bxo" x="20" y="236" width="440" height="44" rx="5"/>
<text class="s" x="240" y="254" text-anchor="middle">approval: on-request asks · never runs without prompts</text>
<text class="s m" x="240" y="272" text-anchor="middle">full access = danger-full-access + never</text>
<text class="s m" x="240" y="308" text-anchor="middle">macOS: Seatbelt · Linux: bubblewrap (bwrap)</text>
</svg>
<figcaption>Two independent dials: the sandbox limits what can happen without you, and the approval policy decides when it stops to ask.</figcaption>
</figure>

### Source 6: https://blog.google/technology/developers/introducing-gemini-cli-open-source-ai-agent/ + https://github.com/google-gemini/gemini-cli

**URLs:** https://blog.google/technology/developers/introducing-gemini-cli-open-source-ai-agent/ · https://github.com/google-gemini/gemini-cli

- "Free and open source, Gemini CLI brings Gemini directly into developers' terminals" (launch post, June 25, 2025).
- "Gemini 2.5 Pro and its massive 1 million token context window".
- "60 model requests per minute and 1,000 model requests per day at no charge" on the free personal-account tier.
- "fully open source (Apache 2.0)".
- At launch: MCP servers, GEMINI.md context files, extensions, and a non-interactive mode for scripts. The docs later add subagents, hooks, sandboxing, plan mode, skills and a policy engine for tool execution.
- 2026 note: the site now says "Unpaid tier and Google One users: Gemini CLI was replaced by Antigravity CLI on June 18th, 2026." The GitHub README is now aimed at Code Assist Standard/Enterprise licenses.

### Source 7: https://www.anthropic.com/news/model-context-protocol + https://modelcontextprotocol.io/specification/2025-06-18

**URLs:** https://www.anthropic.com/news/model-context-protocol · https://modelcontextprotocol.io/specification/2025-06-18

- "Today, we're open-sourcing the Model Context Protocol" (Nov 25, 2024).
- "The protocol uses JSON-RPC 2.0 messages" (spec 2025-06-18).
- Three roles: "Hosts: LLM applications that initiate connections", "Clients: Connectors within the host application", "Servers: Services that provide context and capabilities".
- Servers offer: "Resources: Context and data, for the user or the AI model to use", "Prompts: Templated messages and workflows for users", "Tools: Functions for the AI model to execute".
- Clients offer: "Sampling: Server-initiated agentic behaviors and recursive LLM interactions", "Roots: Server-initiated inquiries into uri or filesystem boundaries to operate in", "Elicitation: Server-initiated requests for additional information from users".
- The analogy is the Language Server Protocol: one integration per tool instead of N tools × M agents.

### Source 8: https://www.anthropic.com/research/building-effective-agents + https://www.anthropic.com/research/effective-harnesses-for-long-running-agents

**URLs:** https://www.anthropic.com/research/building-effective-agents · https://www.anthropic.com/research/effective-harnesses-for-long-running-agents

- Dec 19, 2024: "Building effective agents" separates workflows ("systems where LLMs and tools are orchestrated through predefined code paths") from agents ("systems where LLMs dynamically direct their own processes and tool usage"). Its advice: start with the simplest thing, and prefer an agent only when the task needs open-ended reasoning. Coding is a good fit because code is verifiable.
- Nov 26, 2025: "Effective harnesses for long-running agents" splits the job into an initializer agent (sets up the environment, writes a progress file and a feature list as JSON) and a coding agent that works in increments. Each new context window reads the progress file, picks the next feature, implements and verifies it, and writes back. The harness, not the model, carries continuity across context windows.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="The harness around the agent loop. Context files, subagents, hooks, MCP servers, permissions and tools each connect to the central loop of model and tool results.">
<defs><marker id="t395b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What the 2025–26 harness adds around the loop</text>
<rect class="bx" x="20" y="40" width="200" height="64" rx="5"/>
<text x="120" y="62" text-anchor="middle">Context files</text>
<text class="s m" x="120" y="82" text-anchor="middle">CLAUDE.md · AGENTS.md</text>
<text class="s m" x="120" y="98" text-anchor="middle">GEMINI.md</text>
<rect class="bx" x="260" y="40" width="200" height="64" rx="5"/>
<text x="360" y="62" text-anchor="middle">Subagents</text>
<text class="s m" x="360" y="82" text-anchor="middle">own context window</text>
<text class="s m" x="360" y="98" text-anchor="middle">own tool access</text>
<rect class="bxa" x="160" y="150" width="160" height="64" rx="5"/>
<text x="240" y="176" text-anchor="middle">Agent loop</text>
<text class="s m" x="240" y="194" text-anchor="middle">model + tool results</text>
<rect class="bx" x="20" y="150" width="120" height="64" rx="5"/>
<text x="80" y="172" text-anchor="middle">Hooks</text>
<text class="s m" x="80" y="190" text-anchor="middle">before / after</text>
<text class="s m" x="80" y="206" text-anchor="middle">each tool call</text>
<rect class="bx" x="340" y="150" width="120" height="64" rx="5"/>
<text x="400" y="172" text-anchor="middle">MCP</text>
<text class="s m" x="400" y="190" text-anchor="middle">external</text>
<text class="s m" x="400" y="206" text-anchor="middle">servers</text>
<rect class="bx" x="20" y="290" width="200" height="64" rx="5"/>
<text x="120" y="312" text-anchor="middle">Permissions</text>
<text class="s m" x="120" y="332" text-anchor="middle">sandbox + approval</text>
<text class="s m" x="120" y="348" text-anchor="middle">policy engine</text>
<rect class="bx" x="260" y="290" width="200" height="64" rx="5"/>
<text x="360" y="312" text-anchor="middle">Tools</text>
<text class="s m" x="360" y="332" text-anchor="middle">bash · edit · search</text>
<path class="ln" d="M120,104 L185,150" marker-end="url(#t395b)"/>
<path class="ln" d="M360,104 L295,150" marker-end="url(#t395b)"/>
<path class="ln" d="M140,182 H160" marker-end="url(#t395b)"/>
<path class="ln" d="M340,182 H320" marker-end="url(#t395b)"/>
<path class="ln" d="M120,290 L185,214" marker-end="url(#t395b)"/>
<path class="ln" d="M360,290 L295,214" marker-end="url(#t395b)"/>
</svg>
<figcaption>Every box is harness code around the model: it decides what enters the context, what can run, and what must be approved.</figcaption>
</figure>

### Source 9: https://arxiv.org/abs/2402.01030 and https://arxiv.org/abs/2407.16741 — CodeAct (Wang et al., Feb 2024) and OpenHands (Wang et al., Jul 2024)

**URLs:** https://arxiv.org/abs/2402.01030 · https://arxiv.org/abs/2407.16741

- CodeAct makes executable Python the action space instead of JSON or text tool calls: the agent writes code that calls tools, and the interpreter runs it. The paper reports up to 20% higher success rate than JSON-style actions.
- OpenHands is the open platform that grew out of it: an MIT-licensed agent with sandboxed code execution, a shell, a browser and an agent hub. It is a useful reference implementation of the loop in Figure 1 with a real sandbox.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Timeline from October 2023 to June 2026: SWE-bench, SWE-agent, MCP, Claude Code preview, Codex CLI, Claude Code GA, Gemini CLI, long-running harnesses, and the Gemini CLI consumer move to Antigravity CLI.">
<text class="h" x="20" y="22">From benchmark to terminal agent</text>
<path class="gr" d="M110,40 V370"/>
<circle class="fa" cx="110" cy="50" r="4"/>
<text class="s m" x="96" y="54" text-anchor="end">Oct 2023</text>
<text class="s" x="124" y="54">SWE-bench: 2,294 real GitHub issues</text>
<circle class="fa" cx="110" cy="88" r="4"/>
<text class="s m" x="96" y="92" text-anchor="end">May 2024</text>
<text class="s" x="124" y="92">SWE-agent: ACI, 18% on Lite</text>
<circle class="fa" cx="110" cy="126" r="4"/>
<text class="s m" x="96" y="130" text-anchor="end">Nov 2024</text>
<text class="s" x="124" y="130">MCP announced: one tool protocol</text>
<circle class="fa" cx="110" cy="164" r="4"/>
<text class="s m" x="96" y="168" text-anchor="end">Feb 2025</text>
<text class="s" x="124" y="168">Claude Code research preview</text>
<circle class="fa" cx="110" cy="202" r="4"/>
<text class="s m" x="96" y="206" text-anchor="end">Apr 2025</text>
<text class="s" x="124" y="206">Codex CLI: open source</text>
<circle class="fa" cx="110" cy="240" r="4"/>
<text class="s m" x="96" y="244" text-anchor="end">May 2025</text>
<text class="s" x="124" y="244">Claude Code GA; Opus 4 72.5%</text>
<circle class="fa" cx="110" cy="278" r="4"/>
<text class="s m" x="96" y="282" text-anchor="end">Jun 2025</text>
<text class="s" x="124" y="282">Gemini CLI: Apache 2.0</text>
<circle class="fa" cx="110" cy="316" r="4"/>
<text class="s m" x="96" y="320" text-anchor="end">Nov 2025</text>
<text class="s" x="124" y="320">Harnesses for long-running agents</text>
<circle class="fw" cx="110" cy="354" r="4"/>
<text class="s m" x="96" y="358" text-anchor="end">Jun 2026</text>
<text class="s" x="124" y="358">Gemini CLI consumer → Antigravity</text>
</svg>
<figcaption>Three years: a 2,294-issue benchmark, an academic interface paper, then product harnesses from every frontier lab.</figcaption>
</figure>

## The single fact

**A code agent is the model plus its interface: SWE-agent's ACI moved SWE-bench Lite from 11% (shell only) to 18%, and the 2025–26 terminal agents are that same loop wrapped in context files, subagents, hooks, MCP and a sandbox.**

## Source list

1. `arxiv-sweagent.md` — SWE-agent paper: ACI design, ablations, results
2. `arxiv-swebench.md` + `openai-swebench-verified.md` — the benchmark and its human-validated subset
3. `sweagent-readme.md` + `mini-swe-agent.md` — SWE-agent 1.0 and mini-SWE-agent
4. `claude-code-docs.md` + `anthropic-claude37.md` + `anthropic-claude4.md` — Claude Code harness and dates
5. `codex-docs.md` + `openai-codex.md` — Codex CLI, sandbox, approvals, subagents
6. `gemini-cli.md` + `gemini-cli-docs.md` — Gemini CLI launch and docs
7. `mcp-announcement.md` + `mcp-spec.md` — MCP roles and features
8. `anthropic-agents.md` + `anthropic-harnesses.md` — agent vs workflow, long-running harnesses
9. `arxiv-codeact.md` + `arxiv-openhands.md` — code as the action space, open platform
