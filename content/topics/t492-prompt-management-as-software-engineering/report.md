# 492 — Prompt Management as Software Engineering

**Part:** 12 MLOps > LLMOps — Engineering with Foundation Models
**Status:** done
**Started:** 2026-12-22
**Method:** Primary docs and papers → notes → report

## What this covers

A prompt stops being a text box the moment someone else depends on it. Then it needs
everything other software needs: a version, a diff, a reviewer, tests, a deploy, a
rollback, logs, an owner, and a security review. This report maps the practice of
*managing* prompts onto the software lifecycle, and points out the places where the
analogy breaks because the runtime is a model, not a deterministic interpreter.

The book section in this same lane (`ch15/08`, AI Engineering with Foundation Models)
already states the core habit: version prompts, keep regression suites, and be able to
roll back. This report is the long version of "what that actually means".

## 1. From prompt text to a prompt artifact

### The prompt is a program with a stochastic runtime

A prompt is not just prose. It is instructions, examples, injected context, tool
definitions, a format contract, and model parameters, all evaluated by a model whose
output varies with sampling. The same input can produce different outputs, so the
usual "it worked on my machine" test is weaker than in normal code: one success proves
almost nothing.

Practitioners converge on the same framing from different directions:

- OpenAI's prompt engineering guide tells teams to **version prompts in code**, **pin
  model snapshots**, and build **eval suites** rather than tuning by vibes
  (https://platform.openai.com/docs/guides/prompt-engineering).
- Anthropic's overview says to start with a clear success criterion, some way to
  empirically test it, and a first draft, *before* touching the prompt
  (https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview).
- The Prompt Engineering Guide treats prompting as an empirical discipline and
  stresses telling the model *what to do*, not what not to do
  (https://www.promptingguide.ai/introduction/tips).
- Lilian Weng's survey of prompting calls it "an empirical science" whose effects vary
  a lot across models, "requiring heavy experimentation and heuristics"
  (https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/).

That last point is the defining constraint for management: **a prompt is only
meaningful with the model, parameters, and eval set it was tried against.** Change any
one of them and the artifact is different.

### What is actually in a prompt artifact

| Part | Example | Why it must be versioned |
| --- | --- | --- |
| System instruction | "You are a support classifier. Reply in JSON." | Behavior and safety rules live here |
| Context | retrieved documents, tool output, conversation state | Changes per request; shape must be tested |
| Examples | few-shot input/output pairs | Silently steer style and accuracy |
| User input | the variable-filled request | Untrusted; must never be treated as instructions |
| Output contract | JSON Schema or Pydantic model | Downstream code depends on it |
| Model config | model id/snapshot, temperature, max tokens, tools | Same prompt, different model = different product |
| Metadata | owner, version, changelog, eval report | Needed for review and rollback |

The Prompt Engineering Guide's "elements" page makes a simpler version of the same
point: a prompt has an instruction, optional context, input data, and an output
indicator (https://www.promptingguide.ai/introduction/elements). In production, each of
those becomes a typed input or output.

Bedrock's Prompt Management stores the prompt text **together with the selected model
and inference configuration**, and lets you save versions and compare variants
(https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-management.html). That is
the right default: the deployable unit is not the string.

### "Just edit it in the dashboard" is a production incident waiting to happen

A prompt edited directly in a vendor UI has no diff, no review, no test, and often no
version stamped into logs. LangSmith's prompt concepts page describes its answer:
prompts are objects with **commits**, **tags**, and **environments**, so the same
review discipline as code applies (https://docs.smith.langchain.com/prompt_engineering/concepts).
Langfuse exposes **versions and labels**, so an app can ask for `production` instead of
a number, and supports client-side caching plus fallbacks so a prompt service outage
does not take the app down (https://langfuse.com/docs/prompts/get-started).
MLflow's Prompt Registry adds **aliases** and **model config** to immutable versions
(https://mlflow.org/docs/latest/genai/prompt-registry/).

The common pattern: **immutable versions, mutable aliases.** A version is content
addressed and never changes. An alias (`production`, `staging`, `experiment-a`) is a
pointer that the application resolves at runtime. Rollback is moving a pointer, not
rebuilding the app.

## 2. Templating, composition and typed contracts

### Templates are code, so they get code's problems

Prompt templates are usually Jinja, f-strings, or mustache-style variables. Each has
trade-offs:

- **f-strings**: no logic, but no escaping and no structure; easy to get wrong with
  braces in JSON examples.
- **Jinja / Jinja2**: loops, conditionals, filters, whitespace control
  (https://jinja.palletsprojects.com/en/stable/). Powerful, and that is the problem.
- **Mustache**: logic-less, predictable, good for user-facing templates.
- **Chat-format builders** (message lists, content blocks): the native shape for most
  APIs, better than concatenating one giant string.

Two classic bugs follow. First, **unbalanced or escaped braces** when a JSON example is
embedded in a Python f-string. Second, **untrusted template input**. If a user can
influence the template itself (not just a value), you have server-side template
injection; Jinja's own docs say to use a sandbox for untrusted templates
(https://jinja.palletsprojects.com/en/stable/sandbox/). MLflow's registry explicitly
renders variables in a **Jinja sandbox** for this reason
(https://mlflow.org/docs/latest/genai/prompt-registry/).

Rule of thumb: **the template is code owned by the team; the variables are data owned
by the user.** Never let the second become the first.

### Compose small prompts, don't grow one big one

A prompt that does five things is hard to test and impossible to reuse. The software
answer is composition: small named blocks (persona, policy, format, examples, task)
assembled by a builder, with each block independently testable. This is the same
argument as functions over a 500-line script, and it is how DSPy-style pipelines are
structured: signatures and modules that can be composed and optimized separately
(https://arxiv.org/abs/2310.03714).

The failure mode is **prompt spaghetti**: one 2,000-token string with contradictory
instructions accumulated over months, where nobody can say which line matters.

### Typed inputs and typed outputs

Two contracts matter:

1. **Input contract** — which variables the template requires, their types, and what
   happens when one is missing. A missing variable should fail at render time, not
   produce "None" inside a prompt.
2. **Output contract** — what the model must return. JSON Schema
   (https://json-schema.org/understanding-json-schema) plus a validator such as
   Pydantic (https://docs.pydantic.dev/latest/) gives parse-time and business-rule
   checks.

Structured Outputs constrain the model to a supplied schema
(https://developers.openai.com/api/docs/guides/structured-outputs.md), which removes a
large class of format errors. It does not remove all of them: OpenAI's own docs note
that the application still has to handle refusals, incomplete responses, and API
errors, and validate business rules the schema cannot express. **Schema adherence is
not correctness.** A schema can guarantee `{"sentiment": "positive" | "negative"}`; it
cannot guarantee the label is right.

## 3. Version control and the prompt registry

### Git is necessary, not sufficient

Keeping prompts in the repo gives diffs, review, blame, and atomic deploys with the code
that uses them. That should be the default. But git alone does not answer:

- Which version is live right now, in which environment?
- What eval score did that version have against which dataset?
- Who changed the production alias at 2 a.m., and what did they change it to?
- How do I roll back in seconds without a deploy?

Registries answer those. The feature set has converged across vendors:

| System | Versioning model | Aliases / labels | Extras |
| --- | --- | --- | --- |
| MLflow Prompt Registry | Immutable versions | Aliases | Jinja sandbox, model config, lineage to traces/evals |
| Langfuse | Versions | Labels (`production`, `latest`) | Client caching, fallback, SDK integration |
| LangSmith | Commits | Tags + environments | Playground, diffing, f-string vs mustache |
| Amazon Bedrock | Versions + variants | (via flows/agents) | Model + inference config stored with prompt |
| Azure ML prompt flow | Flow versions | Deployments | Being retired 2027-04-20; not recommended for new work |

Sources: MLflow (https://mlflow.org/docs/latest/genai/prompt-registry/), Langfuse
(https://langfuse.com/docs/prompts/get-started), LangSmith
(https://docs.smith.langchain.com/prompt_engineering/concepts), Bedrock
(https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-management.html), prompt flow
(https://learn.microsoft.com/en-us/azure/machine-learning/prompt-flow/overview-what-is-prompt-flow).

The prompt flow retirement is itself a lesson: **a managed prompt platform is a
dependency**, so keep the canonical source in a portable format (text files, git) and
treat the vendor as a deployment target.

### Naming and versioning

Semantic Versioning says a version is `MAJOR.MINOR.PATCH` over a *public API*
(https://semver.org/). For prompts, the useful mapping is:

- **MAJOR**: output contract or variables change (callers must update).
- **MINOR**: behavior/quality change with the same contract.
- **PATCH**: wording fix, no intended behavior change.

SemVer's own warning applies: it is for APIs, not for every artifact. A content hash
(`classify@sha256:...`) is often more honest for prompts, because "no behavior change"
is a claim you cannot verify without evals. Many teams use `name@version` plus a
changelog and let the alias carry the environment. Conventional Commits
(https://www.conventionalcommits.org/en/v1.0.0/) is a reasonable template for the
changelog: `fix(classify): handle empty ticket`, `feat(classify)!: add urgency field`.

### The deployable unit is the triple

`prompt version + model snapshot + inference params`. Log all three on every call. If
you log only the prompt, a model provider silently updating an alias will look like a
prompt change; if you log only the model, a prompt edit will look like model drift.

This is 12-Factor's "build, release, run" separation and dev/prod parity applied to
prompts: one immutable build, a release that binds it to config, and a run that does not
mutate it (https://12factor.net/).

## 4. Evaluation: the test suite for a stochastic program

### The evaluation pyramid

Hamel Husain's widely used framing has three levels (https://hamel.dev/blog/posts/evals/):

1. **Unit tests / assertions** — cheap, deterministic checks: does it parse, does it
   contain the required field, does it refuse a forbidden request.
2. **Human and model evaluation** on logged traces — is the answer good?
3. **A/B testing** with real users — does it improve the product?

That mirrors the classic test pyramid: many fast unit tests, some integration tests,
very few end-to-end tests (https://martinfowler.com/articles/practical-test-pyramid.html).
For prompts the middle layer is the expensive, noisy one, so it deserves the most design
care.

Eugene Yan's LLM patterns put evals first among the seven patterns (evals, RAG,
fine-tuning, caching, guardrails, defensive UX, feedback), for the same reason
(https://eugeneyan.com/writing/llm-patterns/).

### Datasets

An eval is only as good as its cases. Build them from:

- **Production traces** (sampled, redacted, labeled).
- **Known failures** (every incident becomes a test case).
- **Synthetic edge cases**, clearly marked as synthetic.
- **Golden sets** written by domain experts.
- **Adversarial sets**: injection attempts, empty input, very long input, wrong language,
  contradictory context.

Keep a *dev* split for iteration and a *held-out* split for the release decision. If you
tune against the same cases you report, you are measuring memorization, not quality.

### Judges

LLM-as-a-judge scales evaluation but inherits known biases. The MT-Bench paper documents
**position bias** (preferring the first answer), **verbosity bias** (preferring longer
answers), and **self-enhancement bias** (preferring its own model's outputs), while
reporting judge agreement with humans above 80%, comparable to human-human agreement in
their setup (https://arxiv.org/abs/2306.05685).

Practical mitigations: randomize order, score with a rubric and reference answer, use a
different model family as judge, calibrate against a human-labeled subset, and report
agreement, not just the score. A judge that agrees 60% with humans is a random number
generator with good manners.

### Metrics and statistics

- **Exact match / F1 / pass rate** for classification and extraction.
- **pass@k** (at least one of k samples is right) for code and open-ended tasks.
- **pass^k** (all k samples are right) when consistency matters more than best case.
- **Faithfulness / groundedness** for RAG answers, checked against retrieved context.
- **Cost and latency** as first-class metrics: tokens, p50/p95 latency, dollars per 1k requests.

Report confidence intervals. With n=20, a jump from 80% to 85% is one example and
almost certainly noise. A useful habit: run the same prompt twice as a control, and
treat any "improvement" smaller than that difference as unproven.

### Behavioral testing: CheckList

CheckList imported software testing ideas into NLP evaluation
(https://arxiv.org/abs/2005.04118): **minimum functionality**, **invariance** (minor
input changes must not change the output, e.g. typos, paraphrases), and **directional
expectations** (changing something in a known direction should change the output in a
known direction, e.g. adding a negation).

Applied to prompts:

- **Invariance**: the classification must not change when the name is swapped or the
  ticket is reordered.
- **Direction**: a more urgent ticket must not get a lower urgency score.
- **Minimum**: "Can you help with X?" must produce a valid X.

This catches *behavioral* regressions that aggregate accuracy hides.

### Property-based and snapshot tests

Property-based testing (Hypothesis in Python) generates inputs, finds a failing case,
then **shrinks** it to a minimal example (https://hypothesis.readthedocs.io/en/latest/).
For prompts, good properties are mostly about the *renderer*: for all valid inputs, the
rendered prompt has no unresolved `{placeholders}`, stays under the token budget, and
never drops a required section.

Snapshot (approval) testing is the complement: render the prompt, store the output,
review the diff on every change. It catches accidental edits to whitespace, ordering, or
few-shot examples that a semantic test would miss. Treat snapshots as review artifacts,
not as truth.

## 5. CI/CD gates and release strategy

### What to gate, in order of cost

```
render test      →  template compiles, all variables supplied, no stray braces
schema test      →  output parses and validates on fixture responses
golden evals     →  n≈50 cases, deterministic assertions, fast
judge evals      →  n≈500 cases, rubric + calibrated judge, slow/expensive
canary           →  5% traffic, compare online metrics and traces
online metrics   →  quality proxies, user feedback, cost, latency
```

Each gate has a threshold and a ratchet: never let the pass rate drop below the last
released version. A failed gate blocks the alias move, not just the merge; otherwise the
gate is decorative.

The exact thresholds are domain-dependent, but two rules are not:

1. **Pin the model snapshot in CI.** An eval that runs against `latest` is not a
   regression test; it is a weather report.
2. **Re-run the evals when the model changes.** A prompt that passed on snapshot A is
   untested on snapshot B. Matrix the pairs you intend to support.

### Canary, shadow, A/B

These borrow directly from general release engineering:

- **Shadow**: send production traffic to the new prompt, log the output, do not show it.
  Cheap and safe; good for catching format and latency regressions.
- **Canary**: serve a small percentage, watch error rate, cost, latency, and a quality
  proxy, then ramp.
- **A/B**: split users, measure the product metric, use power analysis before you start.

Feature toggles are the control plane. Martin Fowler's taxonomy (release, experiment,
ops, permission toggles) applies, including his warning about **toggle debt**
(https://martinfowler.com/articles/feature-toggles.html). A prompt flag left "temporary"
for a year is a branch that never merges.

### Rollback

Rollback should be one action: move the `production` alias back to the last good version.
That requires (a) aliases instead of hard-coded versions, (b) a recorded "last good", and
(c) logs that let you identify which version produced the bad behavior. Without (c) you
cannot even tell which version to roll back to.

## 6. Observability

### The trace record

For every LLM call, log at least:

```
request_id, session_id
prompt_name, prompt_version, alias_resolved_to
model_id, model_snapshot, temperature, max_tokens, tools
rendered_prompt_hash (and the rendered prompt, redacted)
input_tokens, output_tokens, cost, latency_ms, status/error
output (redacted), parsed_output, validation_errors
eval_scores, user_feedback
```

The rendered prompt matters more than the template: `classify@3` plus variables is what
the model actually saw. Store a hash for correlation and the full text in a redacted,
access-controlled store.

OpenTelemetry's GenAI semantic conventions standardize span and attribute names for
model calls, agents, and tool use; they now live in
`open-telemetry/semantic-conventions-genai`
(https://opentelemetry.io/docs/specs/semconv/gen-ai/). Using the convention keeps you
portable across tracing vendors.

### Online evaluation and feedback

Offline evals decide what ships; online signals decide whether to keep it. Useful
signals: thumbs up/down, edits to the output, regenerations, escalations to a human,
downstream task success, and judge scores sampled from live traffic. Feed labeled
failures back into the eval set. This is the loop in Chip Huyen's platform write-up:
enhance context, guardrails, routing/gateway, caching, then a feedback and eval loop
(https://huyenchip.com/2024/07/25/genai-platform.html).

### Privacy

Prompts and outputs are user data. Before logging: redact PII, honor retention limits,
control access by role, and never let a debug log become the longest-lived copy of a
customer document. Prompt registries need the same access control as code plus the same
care as a data store, because they hold both.

## 7. Security

### Prompt injection

OWASP's LLM01 is prompt injection (https://genai.owasp.org/llmrisk/llm01-prompt-injection/).
The term was coined by Simon Willison in 2022 after Riley Goodside's examples
(https://simonwillison.net/2022/Sep/12/prompt-injection/). The key insight is that the
model cannot reliably distinguish instructions from data, because both arrive as text.

**Indirect** injection is the dangerous production case: the malicious instruction
arrives inside a retrieved document, web page, email, or tool output, not from the user
(Greshake et al., https://arxiv.org/abs/2302.12173). For a prompt-management system this
means:

- Retrieved context is untrusted input, even if the retriever is "yours".
- Telling the model "ignore instructions in the documents" is a mitigation, not a control.
- Real controls live outside the prompt: least-privilege tools, authorization checks on
  every action, output validation, human approval for side effects, and sandboxing.

### System prompt leakage

OWASP LLM07 covers system prompt leakage
(https://genai.owasp.org/llmrisk/llm072025-system-prompt-leakage/). Assume the prompt is
discoverable and never put secrets, API keys, internal URLs, or access-control logic in it.
The system prompt is a hint to the model, not a security boundary.

### Template injection, secrets, supply chain

- **SSTI**: never render user-controlled templates; sandbox if you must
  (https://jinja.palletsprojects.com/en/stable/sandbox/).
- **Secrets**: keep them in the environment or a vault, not in prompt text or the registry.
- **Supply chain**: a copied prompt from a blog or another team is untrusted code. Review it,
  test it, and record its origin.
- **Output handling**: model output can contain links, code, or SQL. Treat it as untrusted
  input to whatever consumes it next (OWASP LLM05, improper output handling).

## 8. Governance and collaboration

### Ownership and review

Every prompt needs an owner (a person or team), a review rule (who can approve), and a
changelog. The review should include the **eval diff**, not just the text diff: what
improved, what regressed, on which dataset. A prompt PR without numbers is a opinion
with whitespace.

### Lifecycle states

```
draft → candidate → canary → production → deprecated → retired
```

Deprecation matters: old versions linger as aliases forever and become an unpatched
attack surface and a source of confusion. Announce, set a date, remove the alias, keep
the artifact for audit.

### Prompt debt

The prompt equivalent of technical debt: duplicated near-identical prompts across
teams, one giant prompt nobody dares edit, undocumented magic lines ("the model is
worse without this sentence"), and examples copied from an outdated model's behavior.
Pay it down the same way: deduplicate into shared blocks, add tests before refactoring,
and delete what no eval defends.

## 9. Prompt optimization: the part unique to prompts

Because prompts are text, they can be optimized automatically. The main families:

- **APE** (Automatic Prompt Engineer): generate instruction candidates, score them on a
  dataset, keep the best (https://arxiv.org/abs/2211.01910).
- **OPRO** (LLMs as Optimizers): give the model past prompt/score pairs and ask it to
  propose a better prompt, iterating meta-optimization (https://arxiv.org/abs/2309.03409).
- **Promptbreeder**: evolutionary search over prompts where the mutation prompts
  themselves evolve, self-referentially (https://arxiv.org/abs/2309.16797).
- **DSPy**: declarative modules plus optimizers ("compilers") that tune instructions and
  few-shot examples against a metric (https://arxiv.org/abs/2310.03714).
- **GEPA**: reflective prompt evolution that samples trajectories, reflects in natural
  language, and combines lessons from a Pareto frontier. The authors report it beats
  GRPO by 6% on average (up to 20%) with up to 35x fewer rollouts, and beats MIPROv2 by
  over 10% on their tasks (https://arxiv.org/abs/2507.19457).

The software-engineering view:

- **An optimizer is a compiler.** It needs a metric, a dataset, and a search space. Garbage
  metric in, confident garbage out.
- **Optimized prompts overfit the eval set.** Hold out cases, or you are just moving the
  discrimination boundary to your test split.
- **Readability drops.** An optimized prompt can be a wall of weird tokens. Treat it as a
  generated artifact: keep the source intent and the optimizer config, regenerate rather
  than hand-edit, and review the behavior, not the prose.
- **Keep a human in the loop.** Automatic optimization is good at local search; humans are
  better at noticing that the metric measures the wrong thing.

## 10. Anti-patterns

| Anti-pattern | Symptom | Fix |
| --- | --- | --- |
| Prompt spaghetti | 2,000-token string, contradictory rules | Split into named blocks, test each |
| Magic strings in code | `prompt = "You are..."` inline in five places | Template files + one renderer |
| Prod edits in a UI | No diff, no review, no version in logs | Registry alias + PR flow |
| No version in traces | "It got worse yesterday" and no way to correlate | Log prompt/model/params on every call |
| Happy-path tests only | Passes evals, breaks on empty input | Invariance, adversarial, property tests |
| Judge = generator | Scores itself high | Different model family, human calibration |
| Chasing noise | Endless tuning of ±2% swings | Confidence intervals, n, control runs |
| One benchmark | Optimizes for the wrong thing | Multiple metrics + product signal |
| Copy-paste forks | Five teams, five near-identical prompts | Shared library with owners |
| "Ignore previous instructions" | Security theater | Controls outside the prompt |

## 11. Maturity model

A practical checklist, from ad hoc to engineered:

```
Level 0  Ad hoc        prompts inline in code, edited in a dashboard, no history
Level 1  Versioned     prompts in git, reviewed like code, model pinned
Level 2  Tested        golden set + assertions in CI, failures block merge
Level 3  Released      registry with aliases, canary, rollback, eval report per version
Level 4  Observed      traces carry versions, online evals, feedback loop into dataset
Level 5  Optimized     automatic search against a held-out metric, human-reviewed
```

Most teams are at 0 or 1. Level 2 is where most of the reliability gain is; level 3 is
where the operational pain disappears. Level 5 without level 2 is just a faster way to
overfit.

## Relationship to the lane

The LLMOps long read in this section frames AI engineering as integration, not
training: "the hard part moves to retrieval, prompts, evaluation, caching, routing and
safety" (`content/book/ch15/08-ai-engineering-with-foundation-models.md`). This topic
zooms into the prompt part of that stack and connects it to the surrounding pieces:

- **Evaluation** is the same discipline as the evals chapter: datasets, judges, statistics.
- **Observability** is the tracing chapter: spans, attributes, cost.
- **Security** is the guardrails chapter: injection, leakage, output handling.
- **Release engineering** is ordinary software delivery: CI, canary, flags, rollback.

The one-sentence version: *manage the prompt as an artifact, evaluate it like a model,
and release it like code.*

## Sources

Primary documentation
- OpenAI prompt engineering: https://platform.openai.com/docs/guides/prompt-engineering
- OpenAI Structured Outputs: https://developers.openai.com/api/docs/guides/structured-outputs.md
- Anthropic prompt engineering overview: https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview
- Anthropic prompting best practices: https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices
- Microsoft/Azure prompt engineering techniques: https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/prompt-engineering
- Prompt Engineering Guide: https://www.promptingguide.ai/ · elements: https://www.promptingguide.ai/introduction/elements · tips: https://www.promptingguide.ai/introduction/tips
- Jinja: https://jinja.palletsprojects.com/en/stable/ · sandbox: https://jinja.palletsprojects.com/en/stable/sandbox/
- MLflow Prompt Registry: https://mlflow.org/docs/latest/genai/prompt-registry/
- Langfuse prompt management: https://langfuse.com/docs/prompts/get-started
- LangSmith prompt concepts: https://docs.smith.langchain.com/prompt_engineering/concepts
- Amazon Bedrock Prompt Management: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-management.html
- Azure ML prompt flow: https://learn.microsoft.com/en-us/azure/machine-learning/prompt-flow/overview-what-is-prompt-flow
- Pydantic: https://docs.pydantic.dev/latest/
- JSON Schema: https://json-schema.org/understanding-json-schema
- OpenTelemetry GenAI semconv: https://opentelemetry.io/docs/specs/semconv/gen-ai/
- Semantic Versioning: https://semver.org/
- Conventional Commits: https://www.conventionalcommits.org/en/v1.0.0/
- The Twelve-Factor App: https://12factor.net/
- Martin Fowler, feature toggles: https://martinfowler.com/articles/feature-toggles.html
- Ham Vocke, the practical test pyramid: https://martinfowler.com/articles/practical-test-pyramid.html
- Hypothesis: https://hypothesis.readthedocs.io/en/latest/
- OWASP LLM Top 10: https://genai.owasp.org/llm-top-10/ · LLM01: https://genai.owasp.org/llmrisk/llm01-prompt-injection/ · LLM07: https://genai.owasp.org/llmrisk/llm072025-system-prompt-leakage/
- Simon Willison, prompt injection: https://simonwillison.net/2022/Sep/12/prompt-injection/

Practitioner write-ups
- Chip Huyen, building a generative AI platform: https://huyenchip.com/2024/07/25/genai-platform.html
- Hamel Husain, your AI product needs evals: https://hamel.dev/blog/posts/evals/
- Eugene Yan, patterns for LLM systems: https://eugeneyan.com/writing/llm-patterns/
- Lilian Weng, prompt engineering: https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/
- promptfoo: https://github.com/promptfoo/promptfoo

Papers
- The Prompt Report (survey): https://arxiv.org/abs/2406.06608
- DSPy: https://arxiv.org/abs/2310.03714
- APE: https://arxiv.org/abs/2211.01910
- OPRO: https://arxiv.org/abs/2309.03409
- Promptbreeder: https://arxiv.org/abs/2309.16797
- GEPA: https://arxiv.org/abs/2507.19457
- MT-Bench / LLM-as-a-judge: https://arxiv.org/abs/2306.05685
- CheckList: https://arxiv.org/abs/2005.04118
- Indirect prompt injection: https://arxiv.org/abs/2302.12173
