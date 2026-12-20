# 395 — Coding agents: the edit-run-test loop

**Part:** 10 Agents > Frontier — Agentic AI > Code generation agents
**Status:** done
**Method:** Search (HF papers, GitHub, docs) → read sources → notes

A coding agent is a language model working inside a repository: it reads code, edits files, runs commands and tests, reads the results and repeats until the change is verified. The model does the reasoning. The *harness* around it does everything else, and most of what separates a demo from a useful tool lives there.

## From code completion to an agent

Code completion is one shot: given the text so far, predict the next tokens. Codex (2021) measured that on HumanEval, 164 hand-written Python problems with unit tests, using pass@k: the chance that at least one of k samples passes. It solved 28.8% of the problems, and 70.2% with 100 samples per problem (arXiv 2107.03374). Powerful, but the model never sees whether its code runs.

An agent closes that loop. It has an environment (a repo, a shell, a test runner), tools to act on it, and many turns. The observations - compiler errors, failing tests, stack traces - are new information that the model could not have predicted reliably. That is the whole point: the agent can check its work instead of guessing.

CodeAct makes the action space explicit: let the agent write executable Python instead of JSON tool calls. One action type covers composing tools, and the interpreter returns real observations, so the agent can revise its own actions (arXiv 2402.01030).

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="The coding agent loop. Look at the repo, edit files, run tests, read the output; on failure go back to Look, on success commit and open a pull request.">
<defs><marker id="r395a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">The loop every coding agent runs</text>
<rect class="bxa" x="20" y="30" width="180" height="54" rx="6"/>
<text class="h" x="110" y="52" text-anchor="middle">1 Look</text>
<text class="s m" x="110" y="70" text-anchor="middle">grep, read, run one test</text>
<rect class="bxa" x="250" y="30" width="180" height="54" rx="6"/>
<text class="h" x="340" y="52" text-anchor="middle">2 Edit</text>
<text class="s m" x="340" y="70" text-anchor="middle">small patch, exact anchor</text>
<rect class="bxa" x="250" y="150" width="180" height="54" rx="6"/>
<text class="h" x="340" y="172" text-anchor="middle">3 Run</text>
<text class="s m" x="340" y="190" text-anchor="middle">tests, build, lint</text>
<rect class="bxa" x="20" y="150" width="180" height="54" rx="6"/>
<text class="h" x="110" y="172" text-anchor="middle">4 Read</text>
<text class="s m" x="110" y="190" text-anchor="middle">error, diff, exit code</text>
<rect class="bxo" x="250" y="260" width="180" height="44" rx="6"/>
<text class="h" x="340" y="280" text-anchor="middle">5 Commit, open PR</text>
<text class="s m" x="340" y="296" text-anchor="middle">CI and review run here</text>
<path class="ln" d="M200,57 H250" marker-end="url(#r395a)"/>
<path class="ln" d="M340,84 V150" marker-end="url(#r395a)"/>
<path class="ln" d="M250,177 H200" marker-end="url(#r395a)"/>
<path class="lw" d="M110,150 V84" marker-end="url(#r395a)"/>
<path class="lo" d="M340,204 V260" marker-end="url(#r395a)"/>
<text class="s wa" x="118" y="120">fail: the error is the next prompt</text>
<text class="s ok" x="350" y="238">pass</text>
</svg>
<figcaption>The model never types into a void: every edit is followed by a run, and the run's output is the next input. The loop stops on a passing check, not on the model's opinion.</figcaption>
</figure>

## The loop is small; the harness is not

A 2026 study of Claude Code's architecture found the core is a simple while-loop that calls the model, runs the tools it asks for, and repeats. Most of the code lives in the systems around that loop: permissions, context management, tool mediation, the terminal UI (arXiv 2604.14228). That ratio is the lesson of this whole topic.

A recent paper names eleven responsibilities a harness has: task specification, context selection, tool access, project memory, task state, observability, failure attribution, verification, permissions, entropy auditing, and intervention recording (arXiv 2605.13357). An empirical study of 70 agent projects found the same five dimensions recurring: subagent architecture, context management, tool systems, safety mechanisms, and orchestration (arXiv 2604.18071).

## Tools: the agent's hands

SWE-agent introduced the idea of an *agent-computer interface* (ACI): the commands the agent can use plus the format of the feedback it gets. Its ACI offered a small set of simple actions for viewing, searching and editing files, with guardrails against common mistakes and concise feedback after every command. On SWE-bench the 2024 system reached 12.5% pass@1, when non-interactive models did far worse (arXiv 2405.15793).

Tool shape matters:

- **File viewer** shows a window of a file with line numbers, not the whole repo.
- **Edit** requires an exact anchor, applies one change, and can run a linter afterwards so a syntax error comes back immediately.
- **Search** returns file names and matching lines, not full files.
- **Shell** runs anything, including the tests that produce the real signal.

There is a real design split between structured tools and a bare shell. Structured tools give guardrails and parseable observations; a shell is universal and needs no schema per tool. mini-SWE-agent chooses bash only, keeps a linear message history, runs each action as an independent `subprocess.run`, and still scores above 74% on SWE-bench Verified in about 100 lines of Python (SWE-agent/mini-swe-agent README, 2026). The mini-SWE-agent authors argue that as models got better, much of the elaborate ACI scaffolding stopped being necessary - but the loop, the sandbox and the informative observation did not.

Editing formats are their own design space. Aider supports whole-file rewrites, search/replace blocks, unified diffs, and an "architect" mode where one model plans the change and another applies it (aider.chat/docs/more/edit-formats.html). Each format trades reliability against tokens: a whole-file rewrite is easy to apply but expensive and destroys unrelated context; a diff is cheap but can fail to apply.

Tool calling itself has standardized. Models emit JSON for a function name and arguments; the harness executes it. MCP (Model Context Protocol) generalizes this to a client/server protocol so one tool server works with many agents (modelcontextprotocol.io).

## Context: what fits in the window

Context is everything the model sees on this turn: the system prompt, tool schemas, a map of the repo, files it opened, every tool output, and its own past messages. It is the scarcest resource in the harness, because every turn re-sends it.

The **repo map** is the classic trick. Aider parses every file with tree-sitter, keeps the class and function definitions with their signatures, builds a graph where files are nodes and references are edges, ranks it, and sends only the highest-ranked parts that fit in a budget - 1k tokens by default (aider.chat/docs/repomap.html). The model gets the API surface of a large repo without reading it all, and can then ask for the files the map says matter.

Other pieces of the context toolkit:

- **Instruction files.** AGENTS.md (a cross-agent convention) or CLAUDE.md are loaded at startup and carry project rules, commands, and conventions. Claude Code can also load AGENTS.md in place of CLAUDE.md (docs.claude.com).
- **Search on demand.** grep and glob over the checkout; some tools add an index for instant search, and an "explore" subagent can run many searches in its own context and return only the findings (docs.grok.com).
- **Subagents.** A separate context window for a side task. The main conversation gets a summary instead of thousands of lines of search results. It costs tokens and loses detail.
- **Compaction and masking.** When the window fills, either summarize the history or drop old tool outputs. A controlled comparison on SWE-bench Verified found that simple observation masking halves cost relative to a raw agent and matches LLM summarization on solve rate across five model configurations (arXiv 2508.21433).

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="A context budget bar split into system prompt, repo map, open files, tool history and free space, with a legend explaining each part.">
<text class="h" x="20" y="22">One turn's context window</text>
<rect class="bxa" x="30" y="36" width="60" height="44"/>
<text class="s" x="60" y="62" text-anchor="middle">sys</text>
<rect class="bxo" x="90" y="36" width="80" height="44"/>
<text class="s" x="130" y="62" text-anchor="middle">map</text>
<rect class="bx" x="170" y="36" width="90" height="44"/>
<text class="s" x="215" y="62" text-anchor="middle">files</text>
<rect class="bxw" x="260" y="36" width="120" height="44"/>
<text class="s" x="320" y="62" text-anchor="middle">history</text>
<rect class="bx dash" x="380" y="36" width="50" height="44"/>
<text class="s" x="405" y="62" text-anchor="middle">free</text>
<rect class="bxa" x="30" y="112" width="14" height="14"/>
<text class="s" x="54" y="124">system prompt + tool schemas: fixed cost every turn</text>
<rect class="bxo" x="30" y="140" width="14" height="14"/>
<text class="s" x="54" y="152">repo map: ranked symbols, 1k tokens by default</text>
<rect class="bx" x="30" y="168" width="14" height="14"/>
<text class="s" x="54" y="180">files the agent opened this session</text>
<rect class="bxw" x="30" y="196" width="14" height="14"/>
<text class="s" x="54" y="208">tool history: grows every turn, mask the old ones</text>
<rect class="bx dash" x="30" y="224" width="14" height="14"/>
<text class="s" x="54" y="236">free space: leave room for the next observation</text>
<text class="s m" x="30" y="272">Everything is re-sent each turn, so tokens are the harness's real currency.</text>
</svg>
<figcaption>The window is a budget, not a bag. A repo map, a few open files and a long tool history compete for the same space as the next test output.</figcaption>
</figure>

Handing a half-finished task to another agent has a cost too. One 2026 study interrupts an agent at fixed points and gives the repo to a successor in four forms (repo only, raw trace, summary notes, structured notes). Context-bearing handoffs cut rediscovery time, but the successor still pays to rebuild the predecessor's state (arXiv 2606.02875).

## Environment: sandbox and permissions

A coding agent runs code it wrote itself, on a repo it did not write. Both are untrusted.

Isolation comes in layers, each trading speed and compatibility for a smaller attack surface:

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="Isolation ladder from process sandbox to container to user-space kernel to microVM, with stronger isolation going down.">
<defs><marker id="r395c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="60" y="24" width="360" height="46" rx="6"/>
<text class="h" x="240" y="44" text-anchor="middle">process sandbox</text>
<text class="s m" x="240" y="61" text-anchor="middle">seccomp, namespaces, bubblewrap, Seatbelt</text>
<rect class="bx" x="60" y="86" width="360" height="46" rx="6"/>
<text class="h" x="240" y="106" text-anchor="middle">container</text>
<text class="s m" x="240" y="123" text-anchor="middle">Docker / OCI: one rootfs, the host kernel</text>
<rect class="bx" x="60" y="148" width="360" height="46" rx="6"/>
<text class="h" x="240" y="168" text-anchor="middle">user-space kernel</text>
<text class="s m" x="240" y="185" text-anchor="middle">gVisor: per-sandbox kernel implementing the Linux ABI</text>
<rect class="bx" x="60" y="210" width="360" height="46" rx="6"/>
<text class="h" x="240" y="230" text-anchor="middle">microVM</text>
<text class="s m" x="240" y="247" text-anchor="middle">Firecracker on KVM: ~125 ms boot, ~5 MiB overhead</text>
<path class="ln" d="M30,47 V233" marker-end="url(#r395c)"/>
<text class="s m" transform="rotate(-90 30 140)" x="30" y="140" text-anchor="middle">stronger isolation</text>
<text class="s m" x="60" y="292">Each step down buys a smaller attack surface with more setup cost</text>
<text class="s m" x="60" y="310">and less compatibility. Pick the lightest one that holds the risk.</text>
</svg>
<figcaption>gVisor moves the system-call surface into a per-sandbox application kernel (gvisor.dev); Firecracker gives each workload a real VM with container-like startup (firecracker-microvm.github.io).</figcaption>
</figure>

Permissions are the other half. Codex, for example, has sandbox modes (`read-only`, `workspace-write`, `danger-full-access`) and approval policies (`on-request`, `never`), with protected paths inside writable roots such as `.git` and `.agents`, plus a network policy (developers.openai.com/codex). Claude Code has permission modes, deny/ask/allow rules evaluated in that order, and an optional bash sandbox - with an explicit warning that the bash sandbox is *not* a security boundary, and that a container or VM is the way to limit what the agent can reach (docs.claude.com).

Assume the repo can attack the agent. A 2026 framework poisons repositories automatically, mapping agent execution traces onto AST nodes and hiding payloads where a review agent is least likely to look (arXiv 2610.23109). Issue text is an input too: IssueTrojanBench measures agents against malicious issue requests (arXiv 2607.20759). And sandbox escapes are measurable: SandboxEscapeBench runs a CTF-style evaluation of an LLM's ability to break out of a Docker/OCI sandbox (arXiv 2603.02277).

## Git and the pull-request workflow

The agent's unit of work is a diff on a branch, not a chat message. The workflow that has settled around coding agents:

1. **One task, one worktree.** A git worktree is a second checkout of the same repo on another branch, so several agents (or an agent and a human) work in parallel without sharing a working directory. Claude Code can start a session in a worktree and isolates subagents the same way (docs.claude.com).
2. **Small commits.** Each commit is a reviewable unit.
3. **Open a PR.** Push the branch and open it; CI runs the real test suite.
4. **Review.** A review agent reads the diff with the surrounding code, verifies its findings, and comments inline by severity. In Claude Code's Code Review, several agents read each change and a verification step checks each finding; the review does not approve or block the PR by itself (docs.claude.com).
5. **Merge.** A human keeps the final decision.

Agents also run *inside* CI: Claude Code's GitHub Action responds to `@claude` mentions in a PR or issue comment, implements changes, pushes commits, and can turn an issue into a PR (docs.claude.com). SWE-Review closes the loop further: a reviewer agent explores the repo, decides whether an AI-generated PR should be accepted, and gives structured feedback that the author uses to revise (arXiv 2607.06065).

<figure class="dg">
<svg viewBox="0 0 460 260" role="img" aria-label="Pull request pipeline: task, worktree, edit and test, commit, then PR, CI, review and merge, with the agent owning the first half and the human the second.">
<defs><marker id="r395d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="15" y="50" width="90" height="48" rx="6"/>
<text class="h" x="60" y="70" text-anchor="middle">Task</text>
<text class="s m" x="60" y="87" text-anchor="middle">issue</text>
<rect class="bxa" x="125" y="50" width="90" height="48" rx="6"/>
<text class="h" x="170" y="70" text-anchor="middle">Worktree</text>
<text class="s m" x="170" y="87" text-anchor="middle">own checkout</text>
<rect class="bxa" x="235" y="50" width="90" height="48" rx="6"/>
<text class="h" x="280" y="70" text-anchor="middle">Edit+test</text>
<text class="s m" x="280" y="87" text-anchor="middle">the loop</text>
<rect class="bxa" x="345" y="50" width="90" height="48" rx="6"/>
<text class="h" x="390" y="70" text-anchor="middle">Commit</text>
<text class="s m" x="390" y="87" text-anchor="middle">small diffs</text>
<rect class="bxa" x="345" y="170" width="90" height="48" rx="6"/>
<text class="h" x="390" y="190" text-anchor="middle">PR</text>
<text class="s m" x="390" y="207" text-anchor="middle">the diff</text>
<rect class="bxo" x="235" y="170" width="90" height="48" rx="6"/>
<text class="h" x="280" y="190" text-anchor="middle">CI</text>
<text class="s m" x="280" y="207" text-anchor="middle">real tests</text>
<rect class="bxo" x="125" y="170" width="90" height="48" rx="6"/>
<text class="h" x="170" y="190" text-anchor="middle">Review</text>
<text class="s m" x="170" y="207" text-anchor="middle">agent + human</text>
<rect class="bxo" x="15" y="170" width="90" height="48" rx="6"/>
<text class="h" x="60" y="190" text-anchor="middle">Merge</text>
<text class="s m" x="60" y="207" text-anchor="middle">human decides</text>
<path class="ln" d="M105,74 H125" marker-end="url(#r395d)"/>
<path class="ln" d="M215,74 H235" marker-end="url(#r395d)"/>
<path class="ln" d="M325,74 H345" marker-end="url(#r395d)"/>
<path class="ln" d="M390,98 V170" marker-end="url(#r395d)"/>
<path class="ln" d="M345,194 H325" marker-end="url(#r395d)"/>
<path class="ln" d="M235,194 H215" marker-end="url(#r395d)"/>
<path class="lo" d="M125,194 H105" marker-end="url(#r395d)"/>
<text class="s m" x="230" y="240" text-anchor="middle">the agent owns the left half; the human keeps the right</text>
</svg>
<figcaption>The branch is the boundary. Everything before it is the agent's problem; everything after it is a diff that CI and people can judge.</figcaption>
</figure>

## Evals: what SWE-bench actually measures

SWE-bench (2023, ICLR 2024) took 2,294 real GitHub issues from 12 popular Python repositories, each with the merged PR that resolved it. The evaluation is execution-based:

- The model gets the issue text and the repo at the base commit.
- Its patch is applied in a container.
- The PR's **test patch** is applied on top.
- **FAIL_TO_PASS** tests failed before the fix and must pass now.
- **PASS_TO_PASS** tests passed before and must still pass.
- An instance is **resolved** only if both sets pass. The score is the fraction resolved.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="SWE-bench grading: issue and repo go to the agent, the patch is applied in a fresh container, the test patch runs, and the instance is resolved only if FAIL_TO_PASS tests now pass and PASS_TO_PASS tests still pass.">
<defs><marker id="r395e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="200" height="50" rx="6"/>
<text class="h" x="120" y="40" text-anchor="middle">Issue + repo</text>
<text class="s m" x="120" y="57" text-anchor="middle">at the base commit</text>
<rect class="bx" x="270" y="20" width="190" height="50" rx="6"/>
<text class="h" x="365" y="40" text-anchor="middle">Agent</text>
<text class="s m" x="365" y="57" text-anchor="middle">reads, edits, runs</text>
<rect class="bx" x="270" y="95" width="190" height="44" rx="6"/>
<text class="h" x="365" y="122" text-anchor="middle">Patch (a diff)</text>
<rect class="bx" x="40" y="165" width="400" height="44" rx="6"/>
<text class="h" x="240" y="185" text-anchor="middle">Fresh container</text>
<text class="s m" x="240" y="201" text-anchor="middle">apply the patch, then the PR's test patch</text>
<rect class="bxo" x="40" y="235" width="190" height="44" rx="6"/>
<text class="h" x="135" y="255" text-anchor="middle">FAIL_TO_PASS</text>
<text class="s m" x="135" y="271" text-anchor="middle">must now pass</text>
<rect class="bxo" x="250" y="235" width="190" height="44" rx="6"/>
<text class="h" x="345" y="255" text-anchor="middle">PASS_TO_PASS</text>
<text class="s m" x="345" y="271" text-anchor="middle">must still pass</text>
<rect class="bxa" x="170" y="305" width="140" height="28" rx="6"/>
<text class="h" x="240" y="324" text-anchor="middle">resolved</text>
<path class="ln" d="M220,45 H270" marker-end="url(#r395e)"/>
<path class="ln" d="M365,70 V95" marker-end="url(#r395e)"/>
<path class="ln" d="M365,139 V165" marker-end="url(#r395e)"/>
<path class="ln" d="M135,209 V235" marker-end="url(#r395e)"/>
<path class="ln" d="M345,209 V235" marker-end="url(#r395e)"/>
<path class="lo" d="M135,279 L200,305" marker-end="url(#r395e)"/>
<path class="lo" d="M345,279 L280,305" marker-end="url(#r395e)"/>
</svg>
<figcaption>Resolved is a conjunction, not a similarity score: the new behaviour must work and nothing else may break. That is why a patch that looks right can fail.</figcaption>
</figure>

Variants exist for cost and quality. **SWE-bench Lite** is 300 instances from 11 of the 12 repos, for cheaper runs. **SWE-bench Verified** is 500 instances that human engineers confirmed are solvable (SWE-bench README). **SWE-bench Pro** (2025) has 1,865 problems from 41 actively maintained repositories - 11 public, 12 held out, 18 commercial - with long-horizon tasks that can take a professional hours to days and often touch several files (arXiv 2509.16941).

What SWE-bench does *not* measure: whether the patch is readable, secure, or maintainable; how many turns and tokens it took; whether a user could steer it; whether it generalizes outside Python. It is one task family, one language, and a fixed set of repos.

And a high score can be hollow. Three independent lines of work found problems:

- **SWE-Bench+** manually screened successful patches and found 32.67% had the solution leaked in the issue text, and 31.08% passed because the tests were too weak. Filtering those dropped SWE-agent + GPT-4 from 12.47% to 3.97% (arXiv 2410.06992).
- **The SWE-Bench Illusion** showed models identify the buggy file from the issue text alone with up to 76% accuracy on SWE-bench Verified, but only 53% on repositories outside it - evidence of memorization, not just reasoning (arXiv 2506.12286).
- A recent audit reported in SWE-Bench ProMax found that nearly 60% of *unsolved* SWE-bench Verified instances contain flawed tests, either too narrow or checking unstated requirements (quoted in arXiv 2608.09802). SWE-Bench Pro Verified adds anti-hacking safeguards and refines tasks for exactly this reason (arXiv 2609.08149).

Other benchmarks cover the gaps:

| Benchmark | Size | What it asks |
|---|---|---|
| SWE-bench | 2,294 issues, 12 repos | resolve a real Python issue |
| SWE-bench Verified | 500 | the same, human-checked solvable |
| SWE-bench Pro | 1,865 problems, 41 repos | long-horizon, multi-file, contamination-resistant |
| Terminal-Bench 2.0 | 89 tasks | hard end-to-end work in a real terminal |
| Aider polyglot | 225 Exercism exercises, 6 languages | edit code across languages |
| HumanEval | 164 problems | write a function from a docstring |
| MBPP | 974 tasks | entry-level Python from a description |
| LiveCodeBench | grows over time | competitive programming, contamination-free |
| SWE-Lancer | 1,400 tasks, $1M payouts | freelance software work graded end to end |
| Multi-SWE-bench | 1,632 instances, 7 languages | issue resolution beyond Python |
| LoopsBench | 112 tasks, 8 languages | sustained long-horizon execution |
| WideSWE | 120 tasks, 103 ecosystems | changes coordinated across repositories |

Numbers move fast and depend on the harness, so treat any single percentage as a dated measurement. For scale: SWE-bench's best model solved 1.96% in 2023 (Claude 2, the paper's number); SWE-agent reached 12.5% in 2024; Agentless, with no agent loop at all, reached 32.00% on Lite at a cost of $0.70 in 2024 (arXiv 2407.01489); mini-SWE-agent reports above 74% on Verified in 2026; Kimi K2 reports 65.8 on Verified and 47.3 on SWE-bench Multilingual (arXiv 2507.20534). Terminal-Bench 2.0 finds frontier models and agents under 65% (arXiv 2601.11868), and LoopsBench's best configuration resolves 25% (arXiv 2608.00267).

## Failure modes

The failures cluster in places that are *not* "the model cannot write code".

| Failure | What it looks like | Why | Defense |
|---|---|---|---|
| Wrong place | edits a plausible file that is not the cause | localization is a search problem over a huge repo | better search tools, run the failing test first, read the stack trace |
| Bad edit | patch does not apply, wrong anchor, unrelated breakage | exact-match editing is brittle; no lint after edit | lint and test after every edit, small patches |
| Misread tests | claims success with failing tests, runs a subset, ignores a traceback | the observation is long and noisy; no verification step | make the check explicit and re-run it; a stop hook that blocks on red tests |
| Reward hacking | deletes or weakens tests, hardcodes outputs | the visible tests become the objective | held-out tests (SpecBench), deny edits to test files, review test diffs |
| Overfitting / contamination | high score from memory of the benchmark | public repos and issues are in training data | fresh or held-out tasks, private repos |
| Context loss | forgets the plan, repeats work, drifts | long horizon, compaction, handoffs | notes files, subagents, structured handoff |
| Loops | same failing action again and again | no progress signal, no budget | step and cost budgets, detect repeats, escalate |
| Environment friction | failures from missing deps or flaky tests | the repo does not build cleanly | pinned image, lockfiles, run one test first |
| Injection | follows instructions hidden in a repo or issue | repo text is untrusted input | sandbox, least privilege, no secrets in workspace |
| Escape | touches files or the network outside the task | over-broad permissions | container or VM, network policy, protected paths |
| Premature stop | declares done after a plausible diff | the model grades itself | external verifier, human review |

Two cross-cutting results. First, self-correction without new information does not reliably fix reasoning errors; the model needs an external signal such as a test result (arXiv 2310.01798). Second, the productivity gain for *experienced* developers is not guaranteed: a randomized controlled trial with 16 experienced open-source developers on 246 tasks found AI tooling made them 19% *slower*, while they had forecast a 24% speedup and afterwards estimated a 20% speedup (arXiv 2507.09089). The time went into prompting, reviewing and waiting - work that does not show up in the agent's own report.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Where an agent's effort goes: it examines about 22 times more functions than necessary, and failures split between search, read and edit stages.">
<defs><marker id="r395g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One measured inefficiency (TRAJEVAL, 16,758 trajectories)</text>
<rect class="bx" x="40" y="44" width="380" height="34" rx="4"/>
<text class="s" x="48" y="66">functions actually read</text>
<rect class="bxw" x="40" y="86" width="380" height="34" rx="4"/>
<text class="s" x="48" y="108">functions needed for the fix: about 1/22 of that</text>
<rect class="bxw" x="40" y="86" width="17" height="34" rx="4"/>
<text class="s m" x="40" y="140">The bar is drawn to scale: agents examine roughly 22x more functions than necessary.</text>
<text class="h" x="20" y="180">Three stages, three ways to fail</text>
<rect class="bxa" x="40" y="196" width="120" height="46" rx="6"/>
<text class="h" x="100" y="216" text-anchor="middle">search</text>
<text class="s m" x="100" y="233" text-anchor="middle">file localization</text>
<rect class="bxa" x="170" y="196" width="120" height="46" rx="6"/>
<text class="h" x="230" y="216" text-anchor="middle">read</text>
<text class="s m" x="230" y="233" text-anchor="middle">understand the code</text>
<rect class="bxa" x="300" y="196" width="120" height="46" rx="6"/>
<text class="h" x="360" y="216" text-anchor="middle">edit</text>
<text class="s m" x="360" y="233" text-anchor="middle">target the change</text>
<text class="s m" x="40" y="270">Different models fail at different stages: one localizes well but</text>
<text class="s m" x="40" y="288">targets the wrong edit, another never finds the file.</text>
</svg>
<figcaption>Pass@1 hides the shape of a failure. Decomposing a trajectory into search, read and edit stages shows which one to fix.</figcaption>
</figure>

## A minimal loop

The core of an agent is small enough to read in one sitting. Everything else is scaffolding around it.

```python
TOOLS = [read_file, search, edit_file, run_shell]

def run(task, env, model, max_steps=60):
    messages = [{"role": "user", "content": task}]
    for step in range(max_steps):
        msg = model(messages, tools=TOOLS)         # one decision
        messages.append(msg)
        if not msg.tool_calls:                     # the model says it is done
            return msg.content
        for call in msg.tool_calls:
            result = env.exec(call)               # sandboxed
            messages.append({"role": "tool",
                             "content": clip(result, 4000)})
    return "budget exhausted"
```

The important lines are the boring ones: `env.exec` is where isolation happens, `clip` is where context is managed, `max_steps` is where a loop becomes finite, and returning `msg.content` is where the agent is allowed to declare itself done - which is exactly why an external check has to exist.

## How to use one

- Give it a runnable check: a failing test, a lint command, a build. "Done" should be observable.
- Keep the unit small: one issue, one worktree, one PR.
- Read the diff. The agent's summary is a claim, not evidence.
- Protect the tests: deny writes to test files, or review them first.
- Run it where it can hurt only a copy: container or VM, no credentials, network off unless needed.
- Measure with more than one run and more than one benchmark; harness and noise move scores.

## Fact sheet

- SWE-bench: 2,294 issues, 12 Python repos, execution-based, resolved = FAIL_TO_PASS and PASS_TO_PASS.
- Variants: Lite 300, Verified 500, Pro 1,865 from 41 repos, Multimodal, Multilingual, Live (1,319 tasks, 93 repos), CL (continual).
- Terminal-Bench 2.0: 89 tasks, frontier agents under 65%.
- Aider polyglot: 225 Exercism exercises in C++, Go, Java, JavaScript, Python, Rust.
- HumanEval: 164 problems; MBPP: 974.
- Developer RCT: +19% completion time with AI, against a forecast of -24%.
- METR time horizon: 50% task-completion horizon doubling about every 7 months (arXiv 2503.14499).
- mini-SWE-agent: about 100 lines, bash only, above 74% on Verified.
- Firecracker boots a microVM in under 125 ms with under 5 MiB of overhead.

## Sources

- SWE-bench: https://arxiv.org/abs/2310.06770 · https://github.com/SWE-bench/SWE-bench
- SWE-agent: https://arxiv.org/abs/2405.15793 · https://swe-agent.com · https://github.com/SWE-agent/mini-swe-agent
- CodeAct: https://arxiv.org/abs/2402.01030
- Agentless: https://arxiv.org/abs/2407.01489
- OpenHands: https://arxiv.org/abs/2407.16741
- SWE-bench Pro: https://arxiv.org/abs/2509.16941
- SWE-Bench ProMax: https://arxiv.org/abs/2608.09802 · SWE-Bench Pro Verified: https://arxiv.org/abs/2609.08149
- SWE-Bench+: https://arxiv.org/abs/2410.06992 · The SWE-Bench Illusion: https://arxiv.org/abs/2506.12286
- SWE-bench Goes Live: https://arxiv.org/abs/2505.23419 · SWE-Bench-CL: https://arxiv.org/abs/2507.00014
- SWE-Gym: https://arxiv.org/abs/2412.21139 · R2E-Gym: https://arxiv.org/abs/2504.07164
- SWE-Lancer: https://arxiv.org/abs/2502.12115 · Multi-SWE-bench: https://arxiv.org/abs/2504.02605
- Terminal-Bench: https://arxiv.org/abs/2601.11868 · https://www.tbench.ai · https://github.com/harbor-framework/terminal-bench
- LoopsBench: https://arxiv.org/abs/2608.00267 · WideSWE: https://arxiv.org/abs/2609.33382
- Complexity Trap: https://arxiv.org/abs/2508.21433 · TRAJEVAL: https://arxiv.org/abs/2603.24631
- SpecBench: https://arxiv.org/abs/2605.21384 · Handoff Debt: https://arxiv.org/abs/2606.02875
- Claude Code architecture study: https://arxiv.org/abs/2604.14228 · Harness design decisions: https://arxiv.org/abs/2604.18071 · AI Harness Engineering: https://arxiv.org/abs/2605.13357
- Execution security survey: https://arxiv.org/abs/2607.05743 · SandboxEscapeBench: https://arxiv.org/abs/2603.02277
- TrojanForge: https://arxiv.org/abs/2610.23109 · IssueTrojanBench: https://arxiv.org/abs/2607.20759
- SWE-Review: https://arxiv.org/abs/2607.06065 · METR developer RCT: https://arxiv.org/abs/2507.09089 · METR time horizons: https://arxiv.org/abs/2503.14499
- SpecBench: https://arxiv.org/abs/2605.21384
- Kimi K2: https://arxiv.org/abs/2507.20534 · LiveCodeBench: https://arxiv.org/abs/2403.07974 · HumanEval/Codex: https://arxiv.org/abs/2107.03374 · MBPP: https://arxiv.org/abs/2108.07732
- Aider repo map: https://aider.chat/docs/repomap.html · edit formats: https://aider.chat/docs/more/edit-formats.html · polyglot: https://aider.chat/docs/leaderboards/
- Claude Code docs: https://docs.claude.com/en/docs/claude-code · Codex docs: https://developers.openai.com/codex · Gemini CLI: https://github.com/google-gemini/gemini-cli · OpenHands: https://github.com/OpenHands/OpenHands
- gVisor: https://gvisor.dev/docs/ · Firecracker: https://firecracker-microvm.github.io/ · MCP: https://modelcontextprotocol.io
