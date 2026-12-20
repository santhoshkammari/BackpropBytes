# 393 — Evaluation & Observability

**Part:** 10 Agents › Evaluation, Reliability & Safety
**Status:** done
**Started:** 2026-12-20
**Method:** Read primary sources (papers, framework docs, standards), cross-check the numbers, then write the notes.

## What we are looking at

A normal model eval asks one question: is this text good? An **agent** eval has to ask three: did the agent reach the right end state, did it take a sane path, and what did that path cost? The agent is a loop of model calls and tool calls that change a world (files, a database, a browser). It is stochastic at every step, and errors compound: at 95% per-step reliability, a 10-step task succeeds about 0.95¹⁰ ≈ 60% of the time, and a 20-step task about 36% (the part 10 long read, *Agentic AI*, works this out).

So agent evaluation splits into two halves that feed each other:

- **Evaluation and testing** — a repeatable experiment that scores an agent on a dataset, with graders, metrics and statistics.
- **Observability and tracing** — a record of what actually happened in each run, so a failure can be found, explained and turned into a test.

The loop is the point: production traces → error analysis → dataset → eval → gate → deploy → new traces.

## 1. Evaluation and Testing

### 1.1 The question decides the metric

Before picking a tool, name the decision the eval serves. The common split:

| Kind | Question | Data | Runs |
|---|---|---|---|
| Unit test | Does this tool/parser/guardrail behave? | Assertions | Every commit |
| Capability eval | Can the agent do this at all? | Hard, curated tasks | When the model or scaffold changes |
| Regression eval | Did a change break something that worked? | Frozen set of past wins and bugs | Every PR, as a gate |
| Online eval | Is quality holding in production? | Live traces, no references | Continuously, on a sample |
| A/B test | Does it help users? | Real traffic, two variants | After offline evals agree |

LangSmith's docs make the same distinction between **offline** evaluation (datasets with reference outputs, used for benchmarking, regression testing, unit testing, backtesting) and **online** evaluation (runs and threads from production, without references, used for monitoring, anomaly detection and collecting new failure cases). Hamel Husain's three levels map onto the same ladder: unit tests → model and human eval → A/B testing, with cost rising at each level.

Two more distinctions matter:

- **Outcome vs trajectory vs step.** Grade the final state (tests pass, the booking exists), the path (right tools, right arguments, no wasteful loops), or individual steps (was this tool call valid?). Outcome grading is robust but blind to how; trajectory grading explains but is brittle; step grading is cheap but can reward the wrong plan.
- **Testing vs evaluation.** Testing asserts correctness (a system may not ship unless it passes). Evaluation measures quality against a metric and is usually comparative. LangSmith's docs put it plainly: evaluation metrics can be turned into tests (for example, "the new version must not score below the baseline").

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two grading panels. The left grades only the end state: a file and a database row are checked, the path is ignored. The right grades the path: a correct tool call, a wrong argument, a recovered error, and a final check.">
<defs><marker id="r393da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r393db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Grade the end state</text>
<text class="h" x="260" y="22">Grade the path</text>
<rect class="bxo" x="20" y="36" width="210" height="70" rx="6"/>
<text class="s" x="125" y="58" text-anchor="middle">final answer</text>
<text class="s" x="125" y="76" text-anchor="middle">file / DB state</text>
<text class="s" x="125" y="94" text-anchor="middle">tests pass?</text>
<text class="s ok" x="125" y="126" text-anchor="middle">robust to different paths</text>
<text class="s m" x="125" y="144" text-anchor="middle">blind to waste and cheating</text>
<rect class="bxa" x="260" y="36" width="200" height="70" rx="6"/>
<text class="s" x="360" y="56" text-anchor="middle">tool_1  search</text>
<text class="s ok" x="360" y="74" text-anchor="middle">right tool, right args</text>
<text class="s wa" x="360" y="92" text-anchor="middle">tool_2  book(date=...)   wrong arg</text>
<path class="lo" d="M125,112 V170" marker-end="url(#r393da)"/>
<path class="lw" d="M360,112 V170" marker-end="url(#r393db)"/>
<rect class="bxo" x="20" y="172" width="210" height="54" rx="6"/>
<text class="s" x="125" y="194" text-anchor="middle">score 1 / 1</text>
<text class="s" x="125" y="212" text-anchor="middle">one number per task</text>
<rect class="bxa" x="260" y="172" width="200" height="54" rx="6"/>
<text class="s" x="360" y="194" text-anchor="middle">retry, recover, finish</text>
<text class="s" x="360" y="212" text-anchor="middle">step scores + final score</text>
<text class="s m" x="20" y="258">Cheap first pass: deterministic checks (tests, schema, state).</text>
<text class="s m" x="20" y="278">Expensive second pass: judge or human reads the trajectory.</text>
<text class="s m" x="20" y="296">Best suites use both: outcome as the gate, trajectory to explain.</text>
</svg>
<figcaption>Outcome grading answers "did it work"; trajectory grading answers "how did it get there" and catches lucky or wasteful runs.</figcaption>
</figure>

### 1.2 The eval stack

Every harness, from Inspect to LangSmith to a home-grown script, has the same five parts:

1. **Dataset** of examples: inputs, optional reference output, metadata (difficulty, source, tags).
2. **Runner** that executes the agent (or a component) on each example, with a fixed model, prompt version, tools, temperature and seeds recorded.
3. **Grader** that turns a run into a score: code assertion, rubric judge, pairwise judge, or human label.
4. **Aggregation** into metrics with uncertainty: mean, pass rate, pass@k, pass^k, cost, latency.
5. **Comparison and gate**: experiment vs baseline, with a rule for ship / block.

Inspect AI (UK AI Security Institute and Meridian Labs) is a clean example of the vocabulary: a `Task` is a `dataset` + `solver` + `scorer`; it ships 200+ benchmark implementations; agents are solvers that run a ReAct loop with tools; scorers range from `includes()` and `exact()` to `model_graded_qa()`; and sandboxes (Docker, Kubernetes, Modal, …) make the tool environment reproducible. Its docs also separate the eval log (what was scored) from the runtime trace log (what the harness did: model calls, subprocesses, Docker commands, tool calls, with enter/exit timing and anomalies).

MLflow frames the same stack as **evaluation-driven development**: an evaluation = dataset + scorers + a predict function, with traces as the source of datasets and human feedback as one more scorer. LangSmith adds versions and splits for datasets, experiments as the comparison unit, and pairwise queues for A/B review.

### 1.3 Graders: the ladder from code to human

**Code graders** are deterministic and cheap: unit tests, `FAIL_TO_PASS` / `PASS_TO_PASS` test sets, database-state comparison, schema validation, exact match, regex, file existence. They are the backbone of code and tool agents. Their weakness: they only see what they assert, and a well-written test can still be gamed or over-specific.

**LLM-as-judge** scales subjective grading. The MT-Bench study (Zheng et al., 2023) found strong judges such as GPT-4 reach over 80% agreement with human preferences, about the same as humans agree with each other, but documented three biases to control: **position** (the first answer wins more), **verbosity** (longer answers win more) and **self-enhancement** (the judge prefers its own family's outputs), plus limited reasoning. Mitigations: swap order, control length, use a different judge family, ask for a critique and a binary decision, and few-shot with examples.

**Agent-as-judge** extends the judge with tools: it can inspect files, run tests, and look at intermediate steps instead of only the final text. Zhuge et al. (2024) introduce DevAI (55 realistic AI-development tasks with 365 hierarchical requirements) and report that agent judges beat plain LLM judges and are as reliable as their human baseline.

**Human graders** remain the calibration source. Practical advice from Hamel Husain: prefer a **binary** decision plus a written critique over a 1–5 scale (the 3-vs-4 boundary is noise), build a data viewer that shows everything about one case on one screen, and keep a running agreement check between the judge and the human.

One trap deserves its own line: **criteria drift**. Shankar et al. (2024, *Who Validates the Validators?*) observed that people need criteria to grade outputs, but grading outputs is how they discover the criteria. Evaluation criteria are therefore living documents, and an automated grader has to be re-aligned whenever they move.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A grading ladder with four rungs: code assertions at the bottom are cheap and deterministic, then LLM judge, then agent judge with tools, then human review at the top, which is expensive but the calibration source. A side arrow shows each rung calibrated against the one above.">
<defs><marker id="r393ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="30" y="214" width="300" height="40" rx="5"/>
<text x="180" y="239" text-anchor="middle">code: tests, state, schema, exact match</text>
<text class="s m" x="344" y="232">cheap, fast,</text>
<text class="s m" x="344" y="248">narrow</text>
<rect class="bxa" x="30" y="158" width="300" height="40" rx="5"/>
<text x="180" y="183" text-anchor="middle">LLM judge: rubric, pairwise</text>
<text class="s m" x="344" y="176">scales to open</text>
<text class="s m" x="344" y="192">ended output</text>
<rect class="bxa" x="30" y="102" width="300" height="40" rx="5"/>
<text x="180" y="127" text-anchor="middle">agent judge: judge + tools</text>
<text class="s m" x="344" y="120">sees the path,</text>
<text class="s m" x="344" y="136">runs checks</text>
<rect class="bxw" x="30" y="46" width="300" height="40" rx="5"/>
<text x="180" y="71" text-anchor="middle">human: binary + critique</text>
<text class="s m" x="344" y="64">slow, costly,</text>
<text class="s m" x="344" y="80">the ground truth</text>
<path class="ln" d="M16,214 V46" marker-end="url(#r393ga)"/>
<text class="s m" x="10" y="134" transform="rotate(-90 10 134)" text-anchor="middle">trust / cost</text>
<path class="la dash" d="M350,158 C420,158 420,102 350,102"/>
<path class="la dash" d="M350,102 C420,102 420,46 350,46"/>
<text class="s ac" x="430" y="134" transform="rotate(-90 430 134)" text-anchor="middle">calibrate</text>
</svg>
<figcaption>Start at the bottom for cheap coverage; climb only for what assertions cannot capture, and keep calibrating each rung against the one above.</figcaption>
</figure>

### 1.4 Metrics that match the question

**Task success rate** is the base metric: fraction of tasks where the end state matches the goal. For tasks with partial credit, score each requirement and average.

**pass@k** answers "can it ever?" — the chance at least one of k attempts succeeds. The Codex paper (Chen et al., 2021) introduced the unbiased estimator used everywhere:

```text
pass@k = E_task[ 1 - C(n - c, k) / C(n, k) ]
```

where a task gets `n` samples, `c` of them correct, and `C` is the binomial coefficient. It is a capability metric, and it rewards diversity of attempts.

**pass^k** answers "will it succeed every time?" — the chance that all k attempts succeed, `E_task[C(c, k) / C(n, k)]`. τ-bench proposed it for reliability. The same model can look great on pass@k and bad on pass^k: more attempts help the first and hurt the second.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Line chart for a task with 70 percent success per attempt. pass@k climbs quickly from 70 percent at k=1 to almost 100 percent at k=8. pass^k falls from 70 percent to about 6 percent at k=8. Same runs, opposite stories: capability versus reliability.">
<text class="h" x="20" y="20">One task, p = 0.70 per attempt</text>
<line class="gr" x1="60" y1="30" x2="60" y2="240"/>
<line class="gr" x1="60" y1="240" x2="440" y2="240"/>
<line class="gr dash" x1="60" y1="135" x2="440" y2="135"/>
<text class="s m" x="54" y="139" text-anchor="end">50%</text>
<text class="s m" x="54" y="244" text-anchor="end">0</text>
<text class="s m" x="54" y="34" text-anchor="end">100%</text>
<text class="s m" x="250" y="262" text-anchor="middle">attempts k</text>
<polyline class="lo" points="60,93 114,49 168,36 222,32 276,30 330,30 384,30 438,30"/>
<polyline class="lw" points="60,93 114,137 168,168 222,190 276,205 330,215 384,223 438,228"/>
<circle class="fo" cx="60" cy="93" r="3.5"/><circle class="fo" cx="168" cy="36" r="3.5"/><circle class="fo" cx="438" cy="30" r="3.5"/>
<circle class="fw" cx="60" cy="93" r="3.5"/><circle class="fw" cx="168" cy="168" r="3.5"/><circle class="fw" cx="438" cy="228" r="3.5"/>
<text class="s ok" x="300" y="26">pass@k  (at least one succeeds)</text>
<text class="s wa" x="250" y="150">pass^k  (all k succeed)</text>
<text class="s m" x="66" y="90">70%</text>
<text class="s m" x="66" y="108">70%</text>
<text class="s" x="70" y="252">1</text>
<text class="s" x="430" y="252">8</text>
</svg>
<figcaption>Same eight runs, two questions: capability rises with more attempts while reliability collapses. Report both, and say which one the product needs.</figcaption>
</figure>

Reliability is the metric τ-bench was built to expose: even the best tool-calling agents solve well under half of the airline tasks, and in retail the best model drops from pass^1 = 0.692 to pass^4 = 0.462 (Claude 3.5 Sonnet, τ-bench README). A product that must work every time cares about the second column, not the first.

Beyond success, log the cost side of every run: **tokens** (input, output, cached, reasoning), **money**, **wall-clock latency** (and time to first token for streaming), **number of steps / tool calls**, **tool error rate**, **retry count**, and **guardrail triggers**. A perfect agent that costs $2 and 20 steps is not automatically better than a good-enough one at $0.05 and 4 steps.

### 1.5 Benchmarks worth knowing

| Benchmark | What it measures | Numbers to remember |
|---|---|---|
| **SWE-bench / Verified** (Jimenez et al., 2023) | Resolve real GitHub issues in 12 Python repos, graded by the repo's tests | 2,294 problems; Claude 2 solved 1.96% at release. Verified is a 500-sample human-validated subset (68.3% filtered for underspecified issues or unfair tests); GPT-4o went from 16% to 33.2% on the best scaffold |
| **τ-bench / τ²-bench** (Yao et al., 2024; Barres et al., 2025) | Tool-agent-user conversations under domain policy, graded by final database state | pass^k; τ²-bench adds dual-control Telecom (both agent and user act), where performance drops sharply |
| **GAIA** (Mialon et al., 2023) | Real-world assistant questions needing browsing, multimodal handling and tool use | 466 questions; humans 92%, GPT-4 with plugins 15% |
| **WebArena** (Zhou et al., 2023) | Long-horizon tasks on self-hosted realistic websites | Best GPT-4 agent 14.41% vs human 78.24% |
| **OSWorld** (Xie et al., 2024) | Open-ended computer tasks in real OS environments, execution-based checks | 369 tasks; humans 72.36%, best model 12.24% |
| **AgentBench** (Liu et al., 2023) | 8 interactive environments, LLM-as-agent | 8 environments; large gap between top commercial and 70B-class OSS models |
| **BFCL** (Patil et al., 2025) | Function/tool calling, AST-based matching, multi-turn and agentic variants | V4; leaderboard also reports cost and latency |
| **Terminal-Bench** | End-to-end terminal work in a container | Leaderboard reports resolution rate with **95% confidence intervals**, plus cost and tokens |
| **HELM** (Liang et al., 2022) | Holistic model evaluation across scenarios and 7 metrics | 30 models on 42 scenarios; 96.0% scenario coverage vs 17.9% before |

The pattern across the agent benchmarks: humans are far ahead (78% vs 14%, 72% vs 12%, 92% vs 15%), and the gap is about grounding, planning and operational knowledge, not language. Benchmarks are also how the field agrees on progress: SWE-bench went from ~2% to 70–80% on Verified in under two years, which is exactly why it had to be curated.

### 1.6 Benchmark traps

Kapoor et al. (2024), *AI Agents That Matter*, list what goes wrong when agent research is driven by leaderboards:

- **Accuracy only.** Cost is ignored, so SOTA agents get needlessly complex and expensive, and the community misattributes where the gains came from. Jointly optimize accuracy and cost.
- **Conflated needs.** Model developers and downstream developers need different benchmarks; one leaderboard cannot tell you which agent fits your app.
- **No holdout.** With little or no private test set, agents overfit (and can even take shortcuts in the environment).
- **No standardization.** Scaffolds, prompts, retries and budgets differ, so numbers are not reproducible.

Add the classics: **contamination** (public tasks leak into training data), **flaky environments** (a broken Docker setup fails a correct patch), **over-specific tests** (a correct solution rejected because it does not match the original PR's message), **simulated users** (the user simulator is itself a model with its own failure modes, as τ²-bench's dual-control results show), and **scaffold effects** (the same model swings by tens of points across harnesses).

The SWE-bench Verified story is the best case study in fixing a benchmark: 93 professional developers annotated 1,699 samples, each sample was labeled three times, and the worst label won. 38.3% of samples had underspecified issues and 61.1% had potentially unfair tests. The result was a smaller, fairer benchmark, not an easier one: scores rose *within* each difficulty bucket, not just because easy tasks were kept.

### 1.7 Statistical hygiene

Evals are experiments, not measurements of a constant. Miller (2024), *Adding Error Bars to Evals*, treats the evaluation questions as drawn from a super-population and gives formulas for:

- the standard error of an accuracy estimate (the binomial `sqrt(p(1-p)/n)` is the starting point),
- the uncertainty of a difference between two models (pair on the same examples to cut variance),
- and the sample size needed to detect an effect before you run (power analysis).

Practical rules: run multiple trials with fixed seeds where possible; report n and confidence intervals, not a single decimal; compare paired examples, not just means; never declare a winner on a difference smaller than the noise; and separate capability evals (hard, low pass rate, informative) from regression evals (near 100%, meant to stay there).

### 1.8 Building your own eval set

The recurring advice from practitioners:

1. **Start with error analysis, not tools.** Look at real traces, write open-ended notes on every failure, cluster the notes into a taxonomy, count frequencies. In one case study three issues accounted for over 60% of problems, and a date-handling fix moved success from 33% to 95%.
2. **Prefer bottom-up criteria.** Top-down generic metrics (toxicity, hallucination) miss domain-specific failures; let the labels emerge from data.
3. **Curate 10–20 examples per critical component first.** Then grow from production traces: negative feedback, errors, long latency, judge-flagged runs.
4. **Use synthetic data for inputs, not expected outputs.** Cover features × scenarios × personas, grounded in real system constraints.
5. **Keep graders honest.** Align the LLM judge with human labels, measure precision and recall separately when classes are imbalanced, and re-check after criteria drift.
6. **Put the cheap tests in CI.** Unit tests and regression evals on every change; model/human evals on a cadence; A/B only after both agree.

## 2. Observability and Tracing

### 2.1 Why tracing is the foundation

A failed agent gives you one bad answer. The trace gives you the prompt, the tool arguments, the tool result, the retry, the timeout, and the token count at each step. Without it, debugging is guesswork; with it, a failure is a reproducible case.

OpenTelemetry's own definition is the cleanest: a **trace** is the path of a request through the application; a **span** is one unit of work. Spans carry a name, a parent span ID (empty for the root), start/end timestamps, a span context (trace ID, span ID, flags, trace state), attributes, events, links and a status. Span kind is one of `Client`, `Server`, `Internal`, `Producer`, `Consumer`. Context propagation is what stitches spans from different processes into one trace.

For agents, the tree usually looks like: `invoke_agent` (root) → `chat` (LLM call) → `execute_tool` (tool call) → `chat` → `execute_tool` → … → final `chat`. A multi-turn conversation groups many traces into a **thread** or **session**; a **trajectory** is the same session flattened into the ordered message list.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Trace tree of one agent run. The root invoke_agent span has five children in order: chat, execute_tool search, chat, execute_tool book (which fails), and a final chat. Each span carries timing and token count, and the failing tool carries the error.">
<defs><marker id="r393ta" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="40" y="30" width="260" height="34" rx="5"/>
<text class="mono" x="170" y="52" text-anchor="middle">invoke_agent</text>
<text class="s m" x="310" y="52" text-anchor="end">planner  ·  2.9 s</text>
<path class="ln" d="M52,64 V286"/>
<path class="ln" d="M52,86 H82" marker-end="url(#r393ta)"/>
<rect class="bx" x="84" y="70" width="230" height="30" rx="4"/>
<text class="mono s" x="199" y="90" text-anchor="middle">chat</text>
<text class="s m" x="326" y="90" text-anchor="end">1.2 s · 1.8k tok</text>
<path class="ln" d="M52,130 H82" marker-end="url(#r393ta)"/>
<rect class="bx" x="84" y="114" width="230" height="30" rx="4"/>
<text class="mono s" x="199" y="134" text-anchor="middle">execute_tool  search</text>
<text class="s m" x="326" y="134" text-anchor="end">0.3 s</text>
<path class="ln" d="M52,174 H82" marker-end="url(#r393ta)"/>
<rect class="bx" x="84" y="158" width="230" height="30" rx="4"/>
<text class="mono s" x="199" y="178" text-anchor="middle">chat</text>
<text class="s m" x="326" y="178" text-anchor="end">0.9 s · 1.1k tok</text>
<path class="ln" d="M52,218 H82" marker-end="url(#r393ta)"/>
<rect class="bxw" x="84" y="202" width="230" height="30" rx="4"/>
<text class="mono s" x="199" y="222" text-anchor="middle">execute_tool  book</text>
<text class="s m" x="326" y="222" text-anchor="end">0.4 s · error</text>
<path class="ln" d="M52,262 H82" marker-end="url(#r393ta)"/>
<rect class="bx" x="84" y="246" width="230" height="30" rx="4"/>
<text class="mono s" x="199" y="266" text-anchor="middle">chat  (retries, final answer)</text>
<text class="s m" x="326" y="266" text-anchor="end">0.1 s</text>
<text class="s m" x="20" y="304">same trace_id on every span; parent_id builds the tree;</text>
<text class="s m" x="20" y="318">attributes (tool name, args, error.type) explain each node.</text>
</svg>
<figcaption>One trace, one tree: the repeated chat/tool pairs show the loop, and the failing tool span carries the error instead of hiding in a log line.</figcaption>
</figure>

The vendor docs converge on the same model with different names. LangSmith: **runs** (a span), **traces** (runs for one operation, capped at 25,000 runs), **threads** (a multi-turn session), **trajectories** (flat message view). Langfuse: **observations** (LLM calls, tool calls, retrieval, nested), **traces** (one request, sharing a trace_id), **sessions** (a conversation). OpenInference: an `openinference.span.kind` attribute (`LLM`, `AGENT`, `TOOL`, `RETRIEVER`, …) on ordinary OTel spans, plus AI-specific attributes for messages, token counts, tool calls and evaluations.

### 2.2 The OpenTelemetry GenAI conventions

The GenAI semantic conventions (currently **Development** status, split into their own repository) define the shared vocabulary:

**Operations** (`gen_ai.operation.name`): `chat`, `generate_content`, `text_completion`, `realtime_inference` for inference; `execute_tool`; `invoke_agent` and `create_agent` for agents; also `plan`, `retrieval` and memory operations.

**Key span attributes**: `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.agent.name`, `gen_ai.tool.name`, `gen_ai.tool.type` (`function` / `extension` / `datastore`), `gen_ai.tool.call.id`, `gen_ai.conversation.id`, `gen_ai.usage.input_tokens` / `output_tokens`, and `error.type` when a call fails (including when a tool *result* says `is_error: true` / `isError` / `status: error`). `gen_ai.agent.name` is required to be low-cardinality; framework type names such as `StateGraph` must not be used.

**Metrics**: `gen_ai.client.inference.usage.*` token counters (broken down by modality; cache read/write and reasoning counters are subsets), plus per-operation token histograms, and for agents `gen_ai.invoke_agent.duration`, `gen_ai.invoke_agent.inference_calls` and `gen_ai.invoke_agent.tool_calls`.

**Evaluation events**: `gen_ai.evaluation.result`, parented to the span being evaluated (or linked by `gen_ai.response.id`).

**Content capture** is opt-in and off by default. `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` accepts `NO_CONTENT` (default), `SPAN_ONLY`, `EVENT_ONLY`, `SPAN_AND_EVENT`. Message content, tool arguments and tool results are sensitive and can be huge; production guidance is to either not record them, or upload them to external storage and keep only `*_ref` URIs on the span.

Two operational warnings from the spec are worth memorizing:

- **Do not sum `gen_ai.usage.*` over all spans.** Agent and inference spans can report the same tokens; filter by `gen_ai.operation.name` (and group by service) so each token is counted once. Metrics are the reliable source for totals because they are not affected by trace sampling.
- Record attributes needed for sampling decisions (operation, agent, tool name) at span creation.

### 2.3 What a useful agent trace records

A practical checklist for a home-grown or vendor trace:

- **Identity and context**: trace/session/conversation id, user id, environment (prod/staging/dev), release version, agent name and version, prompt template version.
- **Each model call**: provider, model, system prompt hash, input messages (or ref), output, finish reason, input/output/cached/reasoning tokens, time to first token, total latency, retries.
- **Each tool call**: tool name, call id, arguments (or ref), result (or ref), duration, error type, whether it was retried or approved by a human.
- **Control flow**: handoffs between agents, guardrail checks and outcomes, planning steps, max-step or budget termination.
- **Result and cost**: final answer, success flag, total tokens, estimated cost, wall time, step count.
- **Feedback**: user thumbs, human annotation, judge scores, linked to the trace and its span.

Redaction belongs in the pipeline, not after it: mask PII before export, keep content off by default in production, and use per-field masking (OpenInference defines privacy settings for exactly this). Retention matters too: teams store traces for days to months and keep curated datasets forever.

### 2.4 Metrics, cost and what to alert on

Traces explain one run; metrics watch all runs. From the OTel GenAI metrics and the vendor docs, the useful set is:

- **Quality**: task success (from evals), judge score on a sample, user feedback rate, thumbs-down rate, guardrail triggers, refusal rate.
- **Cost**: tokens per task, dollars per task, dollars per user, cache hit rate.
- **Performance**: p50/p95/p99 latency, time to first token, queue time, tool latency, retries.
- **Reliability**: error rate by type, tool failure rate, timeout rate, step-count outliers, tasks hitting the max-step cap.

Cost is just a price table times token counts, but the details bite: cached input tokens are cheaper, reasoning tokens are billed as output, and a single agent workflow can produce many LLM spans. Datadog, for example, bills Agent Observability by LLM spans ingested. Alert on the p95, not the average, and on error *types*, not just the error count.

### 2.5 From traces to evaluations

This is where the two halves join:

1. **Sample and score production traffic** with online judges (reference-free) and collect user feedback.
2. **Find failures** by filtering: low score, errors, long traces, high cost, thumbs down.
3. **Annotate** a small set by hand in an annotation queue, with a binary label and a critique.
4. **Promote** the annotated traces into a dataset with reference outputs or assertions.
5. **Run offline evals** on the candidate change; compare against the baseline experiment.
6. **Gate** the deploy on no regression, then watch the same online metrics after release.

Braintrust describes this as its workflow loop (capture traces → find problems → build evals → improve and deploy → monitor results), and LangSmith, Langfuse and MLflow document the same cycle. The important cultural rule: a production failure is not closed when it is fixed; it is closed when it is a test.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The eval-observability loop. Production traces flow into error analysis, then a dataset, then graders, then an experiment, then a release gate, then deploy, and a dashed arrow returns to production traces. A side branch shows online judges and user feedback also feeding error analysis.">
<defs><marker id="r393ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r393eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="150" height="40" rx="5"/><text class="s" x="95" y="55" text-anchor="middle">production traces</text>
<rect class="bx" x="20" y="100" width="150" height="40" rx="5"/><text class="s" x="95" y="125" text-anchor="middle">error analysis</text>
<rect class="bx" x="20" y="170" width="150" height="40" rx="5"/><text class="s" x="95" y="195" text-anchor="middle">dataset + references</text>
<rect class="bxa" x="20" y="240" width="150" height="40" rx="5"/><text class="s" x="95" y="265" text-anchor="middle">graders</text>
<rect class="bx" x="200" y="240" width="120" height="40" rx="5"/><text class="s" x="260" y="265" text-anchor="middle">experiment</text>
<rect class="bx" x="340" y="240" width="120" height="40" rx="5"/><text class="s" x="400" y="265" text-anchor="middle">release gate</text>
<rect class="bxo" x="340" y="170" width="120" height="40" rx="5"/><text class="s" x="400" y="195" text-anchor="middle">deploy</text>
<rect class="bx" x="200" y="100" width="260" height="40" rx="5"/><text class="s" x="330" y="125" text-anchor="middle">online judges · user feedback · annotation</text>
<path class="ln" d="M95,70 V98" marker-end="url(#r393ea)"/>
<path class="ln" d="M95,140 V168" marker-end="url(#r393ea)"/>
<path class="ln" d="M95,210 V238" marker-end="url(#r393ea)"/>
<path class="ln" d="M170,260 H198" marker-end="url(#r393ea)"/>
<path class="ln" d="M320,260 H338" marker-end="url(#r393ea)"/>
<path class="ln" d="M400,240 V212" marker-end="url(#r393ea)"/>
<path class="la dash" d="M460,190 H470 V40 H172" marker-end="url(#r393eb)"/>
<path class="ln" d="M200,120 H172" marker-end="url(#r393ea)"/>
<text class="s m" x="30" y="306">Every failure should end as a test; every test should run before release;</text>
<text class="s m" x="30" y="322">every release should produce traces to analyse again.</text>
</svg>
<figcaption>The two halves are one loop: traces feed evals, evals gate releases, and releases produce new traces.</figcaption>
</figure>

### 2.6 Tooling map

| Layer | Examples | What they give you |
|---|---|---|
| Standard | OpenTelemetry + GenAI semconv, OpenInference (Arize), OpenLLMetry (Traceloop) | Vendor-neutral spans and attributes; export to any backend |
| Eval + trace platform | LangSmith, Langfuse, Braintrust, Arize Phoenix, MLflow, W&B Weave, AgentOps, Comet Opik | Datasets, experiments, judges, annotation, dashboards, alerts |
| Eval harness | Inspect AI, OpenAI Evals, DeepEval, Ragas, promptfoo | Task/runner/scorer abstractions, benchmark suites, report files |
| Observability / APM | Datadog Agent Observability, Grafana, New Relic | Traces next to infrastructure metrics, alerts, retention |
| Model-side | OpenAI Agents SDK tracing, Claude / Gemini / Bedrock agent traces | Built-in spans from the provider's own agent runtime |

Two integration facts from the OpenAI Agents SDK docs are typical of the whole category: tracing is **on by default**, it records task, turn, agent, generation, function-tool, guardrail and handoff spans, and `trace_include_sensitive_data` defaults to **True** (so turn it off or configure redaction before production). Its batch processor also needs `flush_traces()` at the end of a short-lived job, exactly like Langfuse's `flush()`.

## 3. Putting it together

The shortest useful mental model:

- **Eval without observability** measures a model on a test set and cannot explain a failure.
- **Observability without eval** shows traces but cannot tell you whether a change helped.
- **Both** give you the loop: look at data → name the failure → write a test → measure the fix → gate the release → look again.

If you only build three things, build: (1) a trace viewer that shows one case on one screen, (2) a frozen regression set made of real failures, and (3) a judge that is checked against your own labels.

## Sources

Primary sources read for these notes:

1. OpenTelemetry, *Traces* concepts: https://opentelemetry.io/docs/concepts/signals/traces/
2. OpenTelemetry GenAI semantic conventions (repo + docs): https://github.com/open-telemetry/semantic-conventions-genai
3. OpenTelemetry GenAI conventions README (content capture, token aggregation): https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/main/docs/README.md
4. OpenTelemetry GenAI, *Invoke agent*: https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/main/docs/gen-ai/invoke-agent.md
5. OpenTelemetry GenAI, *Execute tool*: https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/main/docs/gen-ai/execute-tool.md
6. OpenTelemetry GenAI, *Evaluation*: https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/main/docs/gen-ai/evaluation.md
7. Yao et al., *τ-bench*, arXiv:2406.12045: https://arxiv.org/abs/2406.12045
8. τ-bench README and pass^k leaderboard: https://github.com/sierra-research/tau-bench
9. Barres et al., *τ²-bench*, arXiv:2506.07982: https://arxiv.org/abs/2506.07982
10. Jimenez et al., *SWE-bench*, arXiv:2310.06770: https://arxiv.org/abs/2310.06770
11. OpenAI, *Introducing SWE-bench Verified*: https://openai.com/index/introducing-swe-bench-verified/
12. Mialon et al., *GAIA*, arXiv:2311.12983: https://arxiv.org/abs/2311.12983
13. Zhou et al., *WebArena*, arXiv:2307.13854: https://arxiv.org/abs/2307.13854
14. Xie et al., *OSWorld*, arXiv:2404.07972: https://arxiv.org/abs/2404.07972
15. Liu et al., *AgentBench*, arXiv:2308.03688: https://arxiv.org/abs/2308.03688
16. Patil et al., *BFCL*: https://gorilla.cs.berkeley.edu/leaderboard.html
17. *Terminal-Bench*: https://www.tbench.ai/
18. Liang et al., *HELM*, arXiv:2211.09110: https://arxiv.org/abs/2211.09110
19. Chen et al., *Evaluating LLMs Trained on Code* (pass@k), arXiv:2107.03374: https://arxiv.org/abs/2107.03374
20. Kapoor et al., *AI Agents That Matter*, arXiv:2407.01502: https://arxiv.org/abs/2407.01502
21. Miller, *Adding Error Bars to Evals*, arXiv:2411.00640: https://arxiv.org/abs/2411.00640
22. Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, arXiv:2306.05685: https://arxiv.org/abs/2306.05685
23. Zhuge et al., *Agent-as-a-Judge*, arXiv:2410.10934: https://arxiv.org/abs/2410.10934
24. Shankar et al., *Who Validates the Validators?*, arXiv:2404.12272: https://arxiv.org/abs/2404.12272
25. Inspect AI documentation (task/solver/scorer, tracing): https://inspect.aisi.org.uk/
26. LangSmith, *Observability concepts*: https://docs.smith.langchain.com/observability/concepts
27. LangSmith, *Evaluation concepts*: https://docs.langchain.com/langsmith/evaluation-concepts.md
28. Langfuse, *AI observability overview*: https://langfuse.com/docs/observability/overview
29. Langfuse, *Observability data model*: https://langfuse.com/docs/observability/data-model
30. Langfuse, *Evaluation overview*: https://langfuse.com/docs/evaluation/overview
31. OpenInference specification: https://arize-ai.github.io/openinference/spec/
32. MLflow, *Evaluating LLMs and agents*: https://mlflow.org/docs/latest/genai/eval-monitor/
33. Braintrust documentation: https://braintrust.dev/docs
34. Datadog, *Agent Observability*: https://docs.datadoghq.com/llm_observability/
35. OpenAI Agents SDK, *Tracing*: https://openai.github.io/openai-agents-python/tracing/
36. Hamel Husain, *Your AI Product Needs Evals*: https://hamel.dev/blog/posts/evals/
37. Hamel Husain, *A Field Guide to Rapidly Improving AI Products*: https://hamel.dev/blog/posts/field-guide/
38. Anthropic, *Building effective agents*: https://www.anthropic.com/engineering/building-effective-agents
39. Ragas, *Metrics*: https://docs.ragas.io/en/stable/concepts/metrics/
