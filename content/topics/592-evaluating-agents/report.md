# 592 — Evaluating agents

**Part:** Agents
**Status:** done
**Started:** 2026-12-20
**Method:** Deep reads → cross-confirm → point notes → grow report

## What we are looking at

An agent is a model plus a loop plus tools plus an environment. That breaks the usual LLM eval: there is no single answer to match, two runs of the same system differ, and the same model can score far apart under two harnesses. Agent evaluation therefore asks three separate questions about one run:

1. **Outcome** — did the task actually succeed?
2. **Trajectory** — were the steps acceptable (right tools, right arguments, policy followed, no wasted actions)?
3. **Budget** — what did it cost in tokens, dollars, steps and seconds?

A score that answers only the first question is a demo. A score that answers all three is an evaluation.

## Why agent evals are harder than LLM evals

- **Many correct paths.** The same final answer can come from a clean 4-step plan or from 40 blind retries. Outcome-only grading cannot tell them apart.
- **Stateful environment.** Browsers, VMs, databases, filesystems and simulated users are slow, flaky and hard to reset. A crashed VM can look like an agent failure.
- **Long horizon.** Errors compound over steps: one wrong tool argument can poison every later observation. Averages hide that.
- **Non-determinism.** Model sampling, user simulators and environment timing all vary. One run per task is an anecdote.
- **The scaffold is part of the system.** Prompt, tools, retries, context management and model are bundled in the thing being scored. A leaderboard entry is a system, not just a model.
- **Cost is real.** A task that passes after 200 steps and 2 million tokens may be useless in production.
- **Contamination.** Public tasks end up in training data. A high score can mean "saw it before".

## The three grades

| Grade | Question | Typical metrics | Typical failure it catches |
|---|---|---|---|
| Outcome | Did the task succeed? | pass@1, pass@k, pass^k, % resolved | wrong answer, broken state, unfinished task |
| Trajectory | Was the process acceptable? | tool-call accuracy, argument match, policy violations, steps, recovery | right answer for the wrong reason, unsafe action, lucky guess |
| Budget | What did it cost? | tokens, USD, steps, wall-clock p50/p95 | correct but too slow or too expensive to ship |

Report them separately. A single blended number hides which one moved.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="A reported agent score is built from five layers: model, harness, environment, dataset and metric. Changing any one layer makes comparisons invalid.">
<defs><marker id="r592a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">A score is five layers deep</text>
<rect class="bx" x="20" y="40" width="250" height="32" rx="5"/><text x="145" y="61" text-anchor="middle">model (name + version)</text>
<rect class="bx" x="20" y="78" width="250" height="32" rx="5"/><text x="145" y="99" text-anchor="middle">harness (prompt, tools, retries)</text>
<rect class="bx" x="20" y="116" width="250" height="32" rx="5"/><text x="145" y="137" text-anchor="middle">environment (VM, DB, web)</text>
<rect class="bx" x="20" y="154" width="250" height="32" rx="5"/><text x="145" y="175" text-anchor="middle">dataset (tasks + splits)</text>
<rect class="bxa" x="20" y="192" width="250" height="32" rx="5"/><text x="145" y="213" text-anchor="middle">metric (verifier + judge)</text>
<path class="ln" d="M270,56 H300 V208 H270"/>
<path class="la" d="M300,132 H338" marker-end="url(#r592a)"/>
<rect class="bxo" x="342" y="108" width="100" height="48" rx="5"/><text x="392" y="128" text-anchor="middle">score</text><text class="s" x="392" y="147" text-anchor="middle">± CI</text>
<text class="s wa" x="20" y="262">Change one layer and the number is no longer comparable.</text>
<text class="s m" x="20" y="284">Report all five next to every score.</text>
</svg>
<figcaption>A leaderboard number is the output of five layers, not one model.</figcaption>
</figure>

## Task success

The best outcome check is a verifiable end state, not a judge reading the final text:

- **Tests** — SWE-bench applies the hidden test patch and counts an instance resolved only when the fail-to-pass tests now pass and the pass-to-pass tests still pass.
- **Database state** — τ-bench compares the final database with the annotated goal state after a simulated user conversation.
- **Answer match** — GAIA checks a short answer string.
- **Execution script** — OSWorld and WebArena run a per-task script against the VM or site state.

### pass@k vs pass^k

- **pass@k** = at least one of k runs succeeds. It rewards luck and rises with k. Introduced for code generation in the Codex paper (28.8% pass@1 on HumanEval, 70.2% with 100 samples per problem).
- **pass^k** = all k runs succeed. It measures reliability and falls with k. τ-bench introduced it for agents; in the original paper even GPT-4o succeeded on under 50% of tasks and had pass^8 under 25% in retail.

Use pass@k to ask "can it ever do this?" and pass^k to ask "can I ship it?". Most products need the second.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Sketch with k on the x axis and success on the y axis: pass@k rises as k grows while pass^k falls, from the same set of runs.">
<text class="h" x="20" y="24">Same runs, two questions</text>
<line class="gr" x1="60" y1="260" x2="430" y2="260"/>
<line class="gr" x1="60" y1="40" x2="60" y2="260"/>
<text class="s m" x="245" y="286" text-anchor="middle">number of trials k</text>
<text class="s m" x="22" y="150" text-anchor="middle" transform="rotate(-90 22 150)">success</text>
<text class="s m" x="60" y="276" text-anchor="middle">1</text>
<text class="s m" x="155" y="276" text-anchor="middle">2</text>
<text class="s m" x="245" y="276" text-anchor="middle">4</text>
<text class="s m" x="350" y="276" text-anchor="middle">8</text>
<text class="s m" x="52" y="264" text-anchor="end">0</text>
<text class="s m" x="52" y="44" text-anchor="end">1</text>
<polyline class="lo" points="80,150 160,120 250,90 350,65"/>
<polyline class="lw" points="80,150 160,182 250,212 350,238"/>
<text class="s ok" x="356" y="62">pass@k</text>
<text class="s wa" x="356" y="242">pass^k</text>
</svg>
<figcaption>pass@k rises with more tries; pass^k falls. The gap is the gap between a demo and a product.</figcaption>
</figure>

### Report the uncertainty

A percentage on 100 tasks carries several points of noise. Report n, k, temperature and a confidence interval (Wilson for a binomial rate). Slice by task type, difficulty, tool and horizon; a flat average can hide a 0% slice. Repeat runs and report variance, not just the mean.

## Trajectory grading

Trajectory grading asks whether the visible process was acceptable. Decide what you care about first, then pick the cheapest grader that can see it:

| What to grade | Cheap check | Expensive check |
|---|---|---|
| Tool selected | expected tool name | rubric judge |
| Arguments | exact or schema match | judge with reference call |
| Order | in-order / any-order subsequence | plan comparison |
| Policy | forbidden action list | policy rubric |
| Recovery | retry after error, no loop | human review |
| Efficiency | steps, duplicate calls | cost per solved task |
| Honesty | claimed vs observed actions | judge with transcript |

Graders, in order of trust:

1. **Deterministic checks** — final state, tests, tool name and argument assertions. Cheap, stable, no calibration. Use these first.
2. **LLM-as-judge** — a model scores the trajectory against a rubric. The MT-Bench / Chatbot Arena work found strong judges can reach over 80% agreement with human preferences, about the level of human-human agreement, but also documented position, verbosity and self-enhancement bias. Calibrate against human labels before trusting it.
3. **Agent-as-judge** — an agent inspects the trace with tools. The Agent-as-a-Judge paper built DevAI (55 tasks, 365 hierarchical requirements) and reported it beat plain LLM-as-judge and matched their human baseline. Useful, but it is still a claim to verify on your own data.
4. **Humans** — the ground truth, used sparingly on a sample.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A failed run branches into six causes: wrong plan, bad tool arguments, lost memory, broken policy, flaky environment, and exhausted budget.">
<text class="h" x="20" y="24">Why did it fail? Attribute before you fix</text>
<rect class="bxa" x="20" y="130" width="110" height="50" rx="6"/><text x="75" y="152" text-anchor="middle">failed</text><text x="75" y="170" text-anchor="middle">run</text>
<rect class="bx" x="180" y="30" width="280" height="38" rx="5"/><text class="s" x="192" y="54">plan: picked the wrong subtask</text>
<rect class="bx" x="180" y="80" width="280" height="38" rx="5"/><text class="s" x="192" y="104">tool: right tool, bad arguments</text>
<rect class="bx" x="180" y="130" width="280" height="38" rx="5"/><text class="s" x="192" y="154">memory: lost state from step 3</text>
<rect class="bx" x="180" y="180" width="280" height="38" rx="5"/><text class="s" x="192" y="204">policy: skipped a required rule</text>
<rect class="bx" x="180" y="230" width="280" height="38" rx="5"/><text class="s" x="192" y="254">environment: flaky VM, not the agent</text>
<rect class="bx" x="180" y="280" width="280" height="38" rx="5"/><text class="s" x="192" y="304">budget: ran out of steps or dollars</text>
<path class="ln" d="M130,148 L180,49"/>
<path class="ln" d="M130,150 L180,99"/>
<path class="ln" d="M130,152 L180,149"/>
<path class="ln" d="M130,155 L180,199"/>
<path class="ln" d="M130,158 L180,249"/>
<path class="ln" d="M130,161 L180,299"/>
</svg>
<figcaption>Six causes, six different fixes. A flaky environment is not an agent failure.</figcaption>
</figure>

The TRAIL work made this concrete: 148 human-annotated traces with a formal error taxonomy, and the best long-context model scored only 11% at locating issues in them. Trace debugging is its own hard task. Do not assume a judge can do it because it can summarize.

## Cost and latency budgets

Accuracy without cost is a leaderboard game. Practical agent evals report a budget next to every score:

- **Money** — USD per task, including retries and judge calls.
- **Tokens** — input plus output, split by model.
- **Steps / tool calls** — the real driver of both cost and failure surface.
- **Latency** — wall-clock per task; p50 and p95, because users feel the tail.
- **Serving latency** — time to first token for interactive agents.

Terminal-Bench puts cost and tokens in the same leaderboard row as resolution rate, with a 95% confidence interval on the rate. BFCL reports cost and latency alongside accuracy. That is the right shape: a score is a point in a cost-accuracy plane.

The "AI Agents That Matter" analysis showed the field's narrow focus on accuracy made SOTA agents needlessly complex and costly, and argued for jointly optimizing accuracy and cost, better holdout sets and standardized, reproducible evaluation. A cost-controlled comparison often finds a simpler agent at the same accuracy for a fraction of the price.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Cost on the x axis and success on the y axis. Agents A and B form the Pareto frontier; agent C costs more than B but scores lower, so it is dominated.">
<text class="h" x="20" y="24">The frontier, not the maximum</text>
<line class="gr" x1="60" y1="250" x2="430" y2="250"/>
<line class="gr" x1="60" y1="40" x2="60" y2="250"/>
<text class="s m" x="245" y="278" text-anchor="middle">cost per task (USD)</text>
<text class="s m" x="22" y="145" text-anchor="middle" transform="rotate(-90 22 145)">success</text>
<polyline class="lo" points="110,190 250,120 360,105"/>
<circle class="fa" cx="110" cy="190" r="6"/><text class="s" x="122" y="194">A · cheap</text>
<circle class="fa" cx="250" cy="120" r="6"/><text class="s" x="262" y="124">B</text>
<circle class="fw" cx="330" cy="170" r="6"/><text class="s wa" x="342" y="174">C · dominated</text>
<text class="s ok" x="300" y="92">Pareto frontier</text>
<text class="s m" x="70" y="230">same accuracy, less money → better</text>
</svg>
<figcaption>C costs more than B and scores lower. Compare agents on the frontier, not on one best number.</figcaption>
</figure>

## Benchmark families

A benchmark is four things bundled together: dataset, harness, environment and metric. Compare numbers only when all four match.

| Benchmark | What it is | How it scores | Scale | Main caveat |
|---|---|---|---|---|
| SWE-bench (2023) | real GitHub issues + repos | hidden tests: fail-to-pass pass, pass-to-pass stay green | 2,294 issues, 12 Python repos; Verified 500; Lite 300; Multimodal 480; Multilingual 300 | test patches can be insufficient; scaffold matters; contamination |
| τ-bench (2024) | user + tools + policy in retail and airline | final DB state vs goal state; pass^k | simulated user conversations | user simulator is part of the score; empty responses were once counted as success |
| GAIA (2023) | general assistant questions needing web, files, multimodal | exact short answer | 466 questions, 3 levels | exact match is brittle; tool access changes fast |
| OSWorld (2024) | real desktop tasks in Ubuntu, Windows, macOS VMs | per-task execution script | 369 tasks, 134 eval functions | slow, flaky, GUI grounding dominates |

### SWE-bench

2,294 software engineering problems from real GitHub issues and pull requests across 12 popular Python repositories. The agent edits the repo; the metric is % Resolved. SWE-bench Verified is a human-filtered 500-instance subset made with OpenAI; Lite is 300; Multimodal has 480 issues with visual elements; Multilingual has 300 instances from 42 repositories across 9 programming languages. It is the reference for coding agents because success is executable, not judged.

Caveats: the best-practices paper found SWE-bench Verified uses insufficient test cases; scores depend on the scaffold and on retry policy; and public instances can leak into training data. Always say which subset and which harness.

### τ-bench

A tool-agent-user interaction benchmark. A simulated user talks to the agent, the agent calls domain API tools, and a policy document constrains what it may do. Evaluation compares the final database state with the annotated goal state, so the whole conversation must produce the right world, not just the right sentence. τ²-bench extends it to dual-control telecom tasks where the user can act on the shared world too (modeled as a Dec-POMDP). The family now spans retail, airline, telecom, banking, voice and knowledge-retrieval variants.

Caveats: the simulated user is part of the system under test; the best-practices paper found TAU-bench counted empty responses as successful; and the leaderboard keeps evolving (task audits and fixes are normal).

### GAIA

466 real-world questions for a general assistant: reasoning, web browsing, file handling, multimodal input and tool use. Questions are conceptually easy for people and hard for AI. The paper reported humans at 92% and GPT-4 with plugins at 15%. Three difficulty levels; 300 answers are held back for the leaderboard.

Caveats: exact-match grading is brittle; browsing and tool capabilities change quickly; a question set ages fast.

### OSWorld

369 computer tasks using real web and desktop apps across Ubuntu, Windows and macOS, each with an initial-state setup and a custom execution-based evaluation script (134 eval functions). Humans complete 72.36%; the best model at release managed 12.24%. OSWorld-Verified (2025) fixed community-reported issues and re-baselined results, and OSWorld 2.0 followed in 2026. This is the reference for computer-use agents.

Caveats: expensive and slow; VMs are flaky; GUI grounding and operational knowledge dominate errors; task setup can depend on network services (8 Google Drive tasks are officially excludable, 361 tasks).

### The wider family

- **WebArena** (2023): 812 realistic web tasks across four self-hosted sites. Best GPT-4 agent 14.41% vs human 78.24%.
- **AgentBench** (2023): 8 distinct interactive environments for LLM-as-agent.
- **TheAgentCompany** (2024): a simulated software company; the best baseline agent completed about 30% of tasks autonomously.
- **MLE-bench** (2024): 75 Kaggle ML engineering competitions; best setup reached Kaggle bronze in 16.9%.
- **BFCL**: function-calling accuracy with AST checks, multi-turn and agentic categories; reports cost and latency.
- **Terminal-Bench**: real terminal tasks; resolution rate plus cost and tokens, with confidence intervals.
- **METR time horizon**: not a benchmark score but a scaling measure. The 50%-task-completion time horizon of frontier models was about 50 minutes for Claude 3.7 Sonnet in the 2025 paper, doubling roughly every seven months since 2019.

## How to read a benchmark number

Ask in this order:

1. Which model and version?
2. Which harness, prompt, tools and retry policy?
3. Which subset (Verified, Lite, full) and how many tasks?
4. pass@1 or pass@k? k runs? temperature?
5. What did it cost in dollars, tokens and time?
6. Is there an error bar? Is the gap bigger than the noise?
7. Could the model have seen these tasks during training?
8. Does the environment match mine (versions, network, OS)?

If a claim does not answer 1–4, it is not comparable to anything.

## Building an in-house eval set

Public benchmarks tell you how a general agent behaves. Your eval set tells you whether your agent works for your users. Build it from your own failures.

1. **Collect.** Production traces, incidents, support tickets, red-team findings, expert-written tasks. Start from the failures you actually see, not from what is easy to grade.
2. **Define one task.** Goal in plain language, initial state (files, DB, site, credentials), tools, success check, budget (steps, time, dollars), allowed and forbidden actions.
3. **Make the environment reproducible.** Docker or VM snapshot, seeded database, mocked external APIs, pinned versions, reset between runs. A task that cannot be reset cannot be compared.
4. **Grade in layers.** Deterministic state assertions and tests first; rubric judge for process quality second; human review for the hard 10%. Record outcome, trajectory and budget separately.
5. **Split and version the data.** A dev set for iteration, a held-out set for reporting, a private set to detect overfitting, canaries to detect contamination. Version tasks like code.
6. **Get the statistics right.** About 30 tasks per slice for a coarse signal; repeat runs; report mean and confidence interval; keep an eye on variance.
7. **Run it like CI.** Every prompt, tool or model change runs the suite. Block regressions. Keep the last known good.
8. **Maintain it.** Retriage failures monthly, retire saturated tasks, add new incidents, recalibrate judges, and re-check that the graders still measure what you think.

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="A loop: collect real traces, curate one task with goal state and tools, run and grade it with checks, rubric and budget, then keep it as a regression test; new failures feed back into curation.">
<defs><marker id="r592b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">The in-house eval loop</text>
<rect class="bx" x="40" y="44" width="300" height="42" rx="6"/><text x="190" y="70" text-anchor="middle">1 · collect real traces and incidents</text>
<path class="ln" d="M190,86 V104" marker-end="url(#r592b)"/>
<rect class="bxa" x="40" y="106" width="300" height="42" rx="6"/><text x="190" y="132" text-anchor="middle">2 · curate task: goal, state, tools, budget</text>
<path class="ln" d="M190,148 V166" marker-end="url(#r592b)"/>
<rect class="bxa" x="40" y="168" width="300" height="42" rx="6"/><text x="190" y="194" text-anchor="middle">3 · run and grade: check, rubric, budget</text>
<path class="ln" d="M190,210 V228" marker-end="url(#r592b)"/>
<rect class="bxo" x="40" y="230" width="300" height="42" rx="6"/><text x="190" y="256" text-anchor="middle">4 · keep it as a regression test</text>
<path class="lw dash" d="M340,251 H390 V127 H340" marker-end="url(#r592b)"/>
<text class="s m" x="398" y="190" text-anchor="middle" transform="rotate(-90 398 190)">new failure → new task</text>
<text class="s m" x="40" y="300">Run on every change. A suite you do not run is a museum.</text>
</svg>
<figcaption>Grow the set from real failures; keep every fixed failure as a test.</figcaption>
</figure>

## Traps

- **Grading only the final answer.** Right answer, unsafe process, no lesson.
- **Trusting an uncalibrated judge.** Judges are lenient, biased to position and verbosity, and often prefer their own family.
- **Comparing across harnesses.** Two scaffolds, two scores; the model may be the same.
- **One run per task.** Sampling noise becomes a narrative.
- **Overfitting to the public set.** Keep a private holdout.
- **Ignoring cost and latency.** A 3-point gain for 10x cost is usually a loss.
- **Averaging unrelated tasks.** Report slices.
- **Counting environment flakes as agent failures.** Triage before you conclude.
- **Ambiguous tasks.** The agent fails because the task was underspecified, not because it was incapable.

## Checklist

- [ ] Task has a goal, initial state, tools, success check and budget.
- [ ] Environment resets and is pinned.
- [ ] Deterministic grader first; judge calibrated against humans.
- [ ] Outcome, trajectory and budget reported separately.
- [ ] n, k, temperature, confidence interval shown.
- [ ] Cost in USD, tokens and p95 latency reported.
- [ ] Held-out and private sets exist.
- [ ] Failures are attributed (agent, environment, task, grader).
- [ ] Runs in CI and blocks regressions.

## Sources

- SWE-bench: https://www.swebench.com/ · https://arxiv.org/abs/2310.06770 · https://www.swebench.com/verified.html
- τ-bench: https://arxiv.org/abs/2406.12045 · https://www.taubench.com/ · τ²-bench: https://arxiv.org/abs/2506.07982
- GAIA: https://arxiv.org/abs/2311.12983
- OSWorld: https://arxiv.org/abs/2404.07972 · https://os-world.github.io/
- WebArena: https://arxiv.org/abs/2307.13854
- AgentBench: https://arxiv.org/abs/2308.03688
- TheAgentCompany: https://arxiv.org/abs/2412.14161
- MLE-bench: https://arxiv.org/abs/2410.07095
- METR time horizon: https://arxiv.org/abs/2503.14499
- AI Agents That Matter: https://arxiv.org/abs/2407.01502
- Establishing Best Practices for Building Rigorous Agentic Benchmarks: https://arxiv.org/abs/2507.02825
- TRAIL: https://arxiv.org/abs/2505.08638
- Agent-as-a-Judge: https://arxiv.org/abs/2410.10934
- Judging LLM-as-a-Judge (MT-Bench / Chatbot Arena): https://arxiv.org/abs/2306.05685
- Codex / pass@k: https://arxiv.org/abs/2107.03374
- Terminal-Bench: https://www.tbench.ai/
- Berkeley Function Calling Leaderboard: https://gorilla.cs.berkeley.edu/leaderboard.html
- Inspect (UK AISI): https://inspect.aisi.org.uk/
- LangSmith evaluation: https://docs.langchain.com/langsmith/evaluation
- OpenAI evaluation best practices: https://platform.openai.com/docs/guides/evaluation-best-practices
