# 361 — Test-time compute and reasoning models

**Part:** 09 Large Language Models > Reasoning & Frontiers > Test-time compute and reasoning models
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

## Idea

A plain LLM spends the same computation on every token it emits, whether the question is trivial or brutal. A **reasoning model** spends extra tokens *thinking* before it answers: long internal chains of thought, trained with reinforcement learning, that push the answer's computation far past one forward pass. That makes inference-time compute a fourth scaling axis next to parameters, data and training compute, and it turns deployment into a budgeting problem: how much thinking does this query deserve, what does it cost, who verifies the result?

Most claims in this note come from primary sources: the OpenAI o1 pages, the DeepSeek-R1 paper, and the research papers listed at the end.

## The bottleneck: fixed compute per token

Autoregressive decoding is a loop. Each token is one full forward pass through the stack, and the amount of computation in that pass is fixed by the architecture. A 96-layer model does 96 layers of work for "What is 2 + 2?" and 96 layers for a competition proof. The model is a blitz chess player forced to move in three seconds, no matter how hard the position (BackpropBytes long read: `content/book/ch12/04-reasoning-inference-time-scaling.md`).

Chain-of-thought (CoT) is the first escape hatch. Wei et al. (2022, https://arxiv.org/abs/2201.11903) showed that asking a model to write intermediate steps improves arithmetic and logic accuracy; Kojima et al. (2022, https://arxiv.org/abs/2205.11916) got much of the gain from the five words "Let's think step by step". The mechanism is mechanical: every generated token is another full pass, and every intermediate result is written into the context, so the next pass can attend to it. The model gets a scratchpad and more total layers of computation, without any change to its weights.

Prompt-level tricks (CoT, self-consistency, Tree of Thoughts) all work from the outside. The o1 paradigm changed that: train the model itself to produce and use a long chain of thought.

## Thinking tokens and the o1 paradigm

OpenAI's o1 (previewed 12 September 2024; full release 5 December 2024) is "trained with reinforcement learning to perform complex reasoning". It "thinks before it answers", producing a long internal chain of thought before the visible response (OpenAI, "Learning to reason with LLMs", https://openai.com/index/learning-to-reason-with-llms/). The tokens in that chain are what the field calls **thinking tokens**; OpenAI's API calls them **reasoning tokens**.

Three properties define the paradigm:

1. **The chain is trained, not just prompted.** RL teaches the model to refine its strategy: recognize mistakes, break a hard step into simpler ones, try another approach when one fails. The o1 page reports that performance improves smoothly with both train-time compute (more RL) and test-time compute (more thinking).
2. **The raw chain is hidden.** o1 returns a model-generated summary of its reasoning, not the chain itself. OpenAI's stated reasons: user experience, competitive advantage, and keeping the chain available for monitoring. To stay monitorable, the chain is not trained on policy compliance or user preferences (OpenAI o1 page).
3. **You pay for it.** Reasoning tokens are not returned by the API, but they occupy the context window and are billed as output tokens (OpenAI reasoning guide, https://developers.openai.com/api/docs/guides/reasoning).

The numbers that made the paradigm famous, from the o1 launch page's appendix (AIME 2024, GPT-4o vs o1-preview vs o1): pass@1 9.3 → 44.6 → 74.4; consensus over 64 samples 13.4 → 56.7 → 83.3; GPQA Diamond 50.6 → 73.3 → 77.3; Codeforces Elo 808 → 1,258 → 1,673 (89th percentile). The o1 page also notes o1 solved 13.9 of 15 AIME problems on average when 1,000 samples were reranked by a learned scoring function, enough to beat the USA Mathematical Olympiad cutoff.

The clean way to see why this is different from a bigger model: a reasoning token is *one more pass through the same 96 layers*, and the answer attends to all previous passes. The model builds a variable-depth computation graph, shallow for easy questions and deep for hard ones. Parameter count sets the width of each pass; thinking sets the number of passes.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Two rows. Top: question goes through the stack once and produces the answer, one pass. Bottom: question goes through the stack, writes thinking token 1, goes through again, writes thinking token 2, and so on; the answer comes after k thinking tokens, so it benefits from k plus 1 passes.">
<defs><marker id="r361a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r361b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Direct answer: 1 pass</text>
<rect class="bx" x="20" y="40" width="70" height="32" rx="4"/>
<text class="s" x="55" y="61" text-anchor="middle">question</text>
<path class="ln" d="M90,56 H130" marker-end="url(#r361a)"/>
<rect class="bxa" x="132" y="40" width="90" height="32" rx="4"/>
<text class="s" x="177" y="61" text-anchor="middle">96 layers</text>
<path class="ln" d="M222,56 H262" marker-end="url(#r361a)"/>
<rect class="bxo" x="264" y="40" width="70" height="32" rx="4"/>
<text class="s" x="299" y="61" text-anchor="middle">answer</text>
<text class="s m" x="350" y="61">1 x 96 layers</text>
<text class="h" x="20" y="120">Thinking: k + 1 passes</text>
<rect class="bx" x="20" y="136" width="56" height="30" rx="4"/>
<text class="s" x="48" y="156" text-anchor="middle">Q</text>
<path class="la" d="M76,151 H96" marker-end="url(#r361b)"/>
<rect class="bxa" x="98" y="136" width="46" height="30" rx="4"/>
<text class="s" x="121" y="156" text-anchor="middle">stack</text>
<path class="la" d="M144,151 H164" marker-end="url(#r361b)"/>
<rect class="bx" x="166" y="136" width="40" height="30" rx="4"/>
<text class="s mono" x="186" y="156" text-anchor="middle">t1</text>
<path class="la" d="M206,151 H226" marker-end="url(#r361b)"/>
<rect class="bxa" x="228" y="136" width="46" height="30" rx="4"/>
<text class="s" x="251" y="156" text-anchor="middle">stack</text>
<path class="la" d="M274,151 H294" marker-end="url(#r361b)"/>
<rect class="bx" x="296" y="136" width="40" height="30" rx="4"/>
<text class="s mono" x="316" y="156" text-anchor="middle">t2</text>
<path class="la" d="M336,151 H356" marker-end="url(#r361b)"/>
<rect class="bxa" x="358" y="136" width="46" height="30" rx="4"/>
<text class="s" x="381" y="156" text-anchor="middle">stack</text>
<path class="la" d="M404,151 H424" marker-end="url(#r361b)"/>
<rect class="bxo" x="426" y="136" width="40" height="30" rx="4"/>
<text class="s" x="446" y="156" text-anchor="middle">A</text>
<path class="gr dash" d="M98,196 H404"/>
<text class="s m" x="251" y="216" text-anchor="middle">each pass reads all earlier thinking tokens</text>
<text class="s m" x="20" y="248">Same weights. The answer's computation is k + 1 passes deep</text>
<text class="s m" x="20" y="262">instead of 1, and k is chosen per question.</text>
</svg>
<figcaption>Thinking tokens are extra full passes through the same stack; the final answer attends to every one of them.</figcaption>
</figure>

A caveat that matters later: more passes only help if the model was trained to use them well. Without that training, long chains drift, repeat and self-contradict. That is why RL on reasoning traces, not just a longer prompt, is the core of the paradigm.

## OpenAI o1 and o1-pro

o1 shipped in two tiers, and the difference between them is almost purely test-time compute:

- **o1** (ChatGPT, 5 December 2024; API, 17 December 2024): $15 per 1M input tokens and $60 per 1M output tokens, $7.50 for cached input, 200K context and 100K max output (OpenAI model page, https://developers.openai.com/api/docs/models/o1). The API added `reasoning_effort` with low/medium/high, and o1 used about 60% fewer reasoning tokens than o1-preview for the same request (OpenAI, "o1 and new tools for developers", https://openai.com/index/o1-and-new-tools-for-developers/).
- **o1 pro mode** (ChatGPT Pro, 5 December 2024; API as o1-pro on 19 March 2025): "a version of o1 that uses more compute to think harder", bundled in the $200/month Pro plan (OpenAI, "Introducing ChatGPT Pro", https://openai.com/index/introducing-chatgpt-pro/). API price: $150 input / $600 output per 1M tokens, 200K context, 100K max output, Responses API only (https://developers.openai.com/api/docs/models/o1-pro).

The Pro launch page gives a clean view of what more compute buys, on AIME 2024 pass@1: o1-preview 50, o1 78, o1-pro 86. GPQA Diamond: 74, 76, 79. Codeforces percentile: 62, 89, 90. The stricter "solved 4 out of 4 attempts" reliability metric is more revealing: AIME 37, 67 and 80; GPQA 58, 67 and 74. A single lucky sample is not the same as a reliable answer, and extra compute mostly buys reliability, not a higher ceiling.

<figure class="dg">
<svg viewBox="0 0 480 278" role="img" aria-label="Grouped bars on AIME 2024. Pass at 1: o1-preview 50, o1 78, o1-pro 86. Solved in all 4 of 4 attempts: o1-preview 37, o1 67, o1-pro 80. The reliability numbers are lower than the single-sample numbers for every model.">
<text class="h" x="20" y="22">AIME 2024, percent</text>
<path class="ln" d="M52,210 H460"/>
<text class="s m" x="44" y="214" text-anchor="end">0</text>
<path class="gr" d="M52,160 H460"/>
<text class="s m" x="44" y="164" text-anchor="end">25</text>
<path class="gr" d="M52,110 H460"/>
<text class="s m" x="44" y="114" text-anchor="end">50</text>
<path class="gr" d="M52,60 H460"/>
<text class="s m" x="44" y="64" text-anchor="end">75</text>
<path class="gr" d="M52,10 H460"/>
<text class="s m" x="44" y="14" text-anchor="end">100</text>
<rect class="bxa" x="80" y="110" width="40" height="100"/>
<rect class="bxw" x="126" y="136" width="40" height="74"/>
<text class="s" x="100" y="102" text-anchor="middle">50</text>
<text class="s wa" x="146" y="128" text-anchor="middle">37</text>
<rect class="bxa" x="220" y="54" width="40" height="156"/>
<rect class="bxw" x="266" y="76" width="40" height="134"/>
<text class="s" x="240" y="46" text-anchor="middle">78</text>
<text class="s wa" x="286" y="68" text-anchor="middle">67</text>
<rect class="bxa" x="360" y="38" width="40" height="172"/>
<rect class="bxw" x="406" y="50" width="40" height="160"/>
<text class="s" x="380" y="30" text-anchor="middle">86</text>
<text class="s wa" x="426" y="42" text-anchor="middle">80</text>
<text class="s m" x="123" y="230" text-anchor="middle">o1-preview</text>
<text class="s m" x="263" y="230" text-anchor="middle">o1</text>
<text class="s m" x="403" y="230" text-anchor="middle">o1-pro</text>
<rect class="bxa" x="80" y="248" width="14" height="12"/>
<text class="s m" x="100" y="259">pass@1</text>
<rect class="bxw" x="190" y="248" width="14" height="12"/>
<text class="s m" x="210" y="259">solved in 4 of 4 attempts</text>
</svg>
<figcaption>More compute raises the average, but the 4-of-4 reliability score stays far below it: o1-pro 80 against 86.</figcaption>
</figure>

One more design choice from this period: OpenAI hid the raw chain of thought and returned only summaries, explicitly to keep the chain available for monitoring and to protect competitive advantage. DeepSeek's choice to publish reasoning traces (below) is the opposite bet.

## DeepSeek-R1 open weights

DeepSeek-R1 (released 20 January 2025) is the open-weights answer to o1. It is built on DeepSeek-V3-Base, a mixture-of-experts model with 671B total parameters that activates 37B per token (DeepSeek-R1 paper, https://arxiv.org/abs/2501.12948, appendix; published in Nature 645, 633-638, 2025). The weights and distilled models are MIT licensed (DeepSeek, https://api-docs.deepseek.com/news/news250120; Hugging Face model card https://huggingface.co/deepseek-ai/DeepSeek-R1).

The training story is the interesting part:

- **R1-Zero**: pure RL from the base model, no supervised fine-tuning at all, using GRPO with rule-based rewards (accuracy of the final answer plus a format reward). On AIME 2024, pass@1 rose from 15.6% to 77.9% during training. The model taught itself long chains, self-verification, reflection and backtracking. Side effects: language mixing, endless repetition, poor readability.
- **R1**: a multi-stage pipeline - cold-start SFT on a small set of long chains, RL, rejection-sampling SFT, then another RL round that adds general instruction data and preference rewards.

Final R1 numbers (paper, Table 3): AIME 2024 79.8 pass@1, MATH-500 97.3, Codeforces rating 2029 (96.3 percentile), GPQA Diamond 71.5, MMLU 90.8, SWE-bench Verified 49.2. Six dense distilled models (1.5B to 70B, Qwen and Llama bases) were released too; the 32B distill was reported to beat o1-mini.

At launch the API cost $0.55 per 1M input tokens (cache miss), $0.14 (cache hit) and $2.19 per 1M output tokens (DeepSeek R1 release notes, https://api-docs.deepseek.com/news/news250120) - roughly an order of magnitude under o1.

Why it matters:

1. **Reproducibility.** The recipe, the weights and the reasoning traces are public. Anyone can inspect, fine-tune or distill it. o1's chain is hidden.
2. **RL on verifiable rewards works.** R1-Zero proved that a rule-based correctness signal alone can grow reasoning, without human-written chains. This is the seed of the RLVR lineage covered under topic 362.
3. **Distillation is cheap.** Long reasoning traces from a big reasoning model teach small models more than RL on the small model does (the paper says this explicitly).

R1 also documents failure modes honestly: reward hacking on Codeforces, language mixing, and degraded writing quality. Those are properties of the paradigm, not accidents of this release.

## Hybrid and adaptive-thinking models (2025-26)

The first generation made reasoning a *separate model*: o1 vs GPT-4o, R1 vs V3. The next move was to merge both behaviours into one model and let a switch, a budget or a router decide per query. The syllabus marks this item with ⊕ because it is a later addition to the lineage.

- **Claude 3.7 Sonnet** (24 February 2025) was announced as "the first hybrid reasoning model on the market": one model that answers near-instantly in standard mode or produces visible, step-by-step extended thinking. API users set `budget_tokens` up to the 128K output limit, and thinking tokens cost the same as output ($3/$15 per 1M input/output) (Anthropic, https://www.anthropic.com/news/claude-3-7-sonnet).
- **Gemini 2.5** (25 March 2025) made thinking the default for the whole family: "thinking models, capable of reasoning through their thoughts before responding", with Google stating that thinking capabilities would be built into all its models going forward (Google, https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/).
- **Qwen3** (29 April 2025) shipped thinking and non-thinking modes in the same weights, with a thinking budget, across models from 0.6B to 235B-A22B, Apache 2.0 (Qwen, https://qwenlm.github.io/blog/qwen3/).
- **DeepSeek-V3.1** (21 August 2025) advertised "hybrid inference: Think & Non-Think - one model, two modes": `deepseek-chat` for non-thinking, `deepseek-reasoner` for thinking, 128K context (DeepSeek, https://api-docs.deepseek.com/news/news250821).
- **GPT-5** (7 August 2025) added a "real-time router that quickly decides which to use based on conversation type, complexity, tool needs, and your explicit intent", plus a `reasoning_effort` dial. OpenAI reported GPT-5 with thinking beating o3 while using 50-80% fewer output tokens (OpenAI, https://openai.com/index/introducing-gpt-5/).

By late 2026 the manual budget itself is being retired. Anthropic's docs now call extended thinking with `budget_tokens` a "legacy feature" that Claude 4.7 and later reject, and point to **adaptive thinking**, "thinking mode in which Claude decides, for each request, whether to think and how much" (https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking). Gemini's API exposes a `thinking_level` (minimal/low/medium/high/xhigh, defaults per model) instead of a raw token budget, and says its models "engage in dynamic thinking by default, automatically adjusting the amount of reasoning effort based on the complexity of the request" (https://ai.google.dev/gemini-api/docs/thinking). DeepSeek's current models "support both non-thinking and thinking (default) modes" (https://api-docs.deepseek.com/quick_start/pricing). OpenAI's newest models go further and reject `reasoning_effort: "none"` (OpenAI reasoning guide).

The direction is clear: reasoning is no longer a separate track. It is a per-request allocation inside one model, controlled by a learned router or an effort level. That makes the routing and budgeting questions below the practical core of the field.

## The fourth scaling axis: inference-time compute

Training-time scaling laws (Kaplan et al. 2020; Hoffmann et al. 2022, "Chinchilla") say loss falls predictably with parameters, data and training FLOPs. Test-time compute adds a fourth axis: for a *fixed* model, spend more compute at inference and get better answers.

The key paper is Snell et al. (2024), "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters" (https://arxiv.org/abs/2408.03314). It studies two mechanisms: (1) search against a dense process reward model (PRM), and (2) adaptively updating the model's answer distribution at test time (iterative revision). Its findings:

- Which method scales best **depends on the difficulty of the prompt**. Easy questions saturate with a small budget; hard ones need search.
- A **compute-optimal** allocation - choosing the method and budget per prompt - is more than 4x more efficient than a best-of-N baseline at the same compute.
- In a **FLOPs-matched** comparison, test-time compute on a smaller model beats a **14x larger** model on problems where the smaller model has non-trivial success rates. On the hardest problems, extra pretraining still wins. Test-time compute is not a 1:1 substitute for parameters.

Wu et al. (2024), "Inference Scaling Laws" (https://arxiv.org/abs/2408.00724), reaches a compatible conclusion from a different angle: with cost-performance analysis over greedy search, majority voting, best-of-n, weighted voting and tree search, a Llemma-7B with their tree search consistently beats Llemma-34B on MATH across all tested inference strategies.

Brown et al. (2024), "Large Language Monkeys" (https://arxiv.org/abs/2407.21787), measures the raw ceiling: repeated sampling raises **coverage** - the fraction of problems solved by at least one sample - log-linearly over four orders of magnitude of samples. On SWE-bench Lite with DeepSeek-Coder-V2-Instruct, coverage went from 15.9% with one sample to 56% with 250 samples, above the 43% single-sample state of the art. The catch: without an automatic verifier, majority voting and reward models plateau after a few hundred samples. Sampling gives you candidates; verification decides whether you can use them.

s1 (Muennighoff et al., 2025, https://arxiv.org/abs/2501.19393) is the minimal version: 1,000 curated questions with traces, 26 minutes of fine-tuning on 16 H100s, and **budget forcing** - a decoding trick that either cuts thinking short (append the end-of-thinking delimiter) or extends it (suppress the delimiter and append "Wait"). s1-32B beat o1-preview on competition math by up to 27%, and budget forcing took AIME 2024 from 50% to 57% just by letting the model think longer.

The practical summary: test-time compute is a real axis with diminishing returns, and its shape depends on the task. For easy tasks the marginal token is worthless; for hard tasks with a good verifier it can be worth more than a bigger model; for hard tasks without one it mostly buys latency.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Sketch of accuracy against test-time compute on a log axis for easy, medium and hard questions. Easy starts high and flattens at once. Medium keeps rising and gains the most. Hard stays low even at a large budget. Labels say where each budget should go: stop early on easy, search on medium, pretraining still wins on hard.">
<text class="h" x="20" y="22">Accuracy vs test-time compute (sketch)</text>
<path class="ln" d="M60,230 H450"/>
<path class="ln" d="M60,230 V40"/>
<text class="s m" x="60" y="250" text-anchor="middle">small</text>
<text class="s m" x="200" y="250" text-anchor="middle">medium</text>
<text class="s m" x="340" y="250" text-anchor="middle">large</text>
<text class="s m" x="440" y="250" text-anchor="middle">budget (log)</text>
<text class="s m" x="52" y="234" text-anchor="end">0</text>
<text class="s m" x="52" y="137" text-anchor="end">50</text>
<text class="s m" x="52" y="44" text-anchor="end">100</text>
<path class="gr" d="M60,133 H450"/>
<path class="lo" d="M60,70 Q140,58 260,55 Q360,53 450,52"/>
<path class="la" d="M60,170 Q160,130 260,105 Q360,88 450,80"/>
<path class="lw" d="M60,205 Q160,196 260,190 Q360,186 450,184"/>
<text class="s ok" x="458" y="52" text-anchor="end">easy</text>
<text class="s ac" x="458" y="80" text-anchor="end">medium</text>
<text class="s wa" x="458" y="184" text-anchor="end">hard</text>
<text class="s ok" x="80" y="92">stop early</text>
<text class="s ac" x="230" y="126">search pays</text>
<text class="s wa" x="230" y="206">pretraining still wins</text>
</svg>
<figcaption>The shape of the curve depends on difficulty, which is why one fixed budget is wasteful: the same token buys a lot on medium questions and almost nothing on easy or extreme ones.</figcaption>
</figure>

## Compute-optimal routing

Compute-optimal routing is the deployment form of the previous section: decide, per query, how much compute to spend and on what. The decision has three parts.

**1. Estimate difficulty.** Snell et al. use the base model's own success rate on a question (estimated by sampling) to pick a difficulty bin, then choose the best method per bin. In production the signal is usually cheaper: a small classifier, the entropy or length of a first attempt, self-consistency spread, or a learned router.

**2. Choose a method, not just a number.** For a given budget the options differ: one short answer, N samples with majority vote, N samples with a verifier, PRM-guided beam search, or iterative revision. Snell et al. show the best choice flips with difficulty.

**3. Decide when to stop.** Verification is what lets you stop: if the answer checks out, more thinking is waste. This is where PRMs (below) earn their keep, and where cheap automatic checkers (unit tests, exact-match) make reasoning affordable in code and math.

Three product-level patterns implement this:

- **Cascades**: try the cheap model first, escalate only if the answer fails a check. FrugalGPT (Chen et al., 2023, https://arxiv.org/abs/2305.05176) matches GPT-4 quality with up to 98% lower cost by learning which model combination to use per query.
- **Routers**: pick between a strong and a weak model with a learned classifier. RouteLLM (Ong et al., 2024, https://arxiv.org/abs/2406.18665) cuts cost by more than 2x without losing response quality on their benchmarks.
- **Effort dials**: `reasoning_effort` (OpenAI), `thinking_level` (Gemini), `budget_tokens` or adaptive thinking (Anthropic), thinking budgets (Qwen3, DeepSeek). The provider decides how to map the dial to tokens.

Two failure modes keep this honest. **Overthinking**: reasoning models can prefer more internal reasoning to acting, especially in agentic settings; the "Danger of Overthinking" study (Cuadron et al., 2025, https://arxiv.org/abs/2502.08235) found higher overthinking scores correlate with worse SWE-bench Verified performance, and simply choosing the lower-overthinking solution improved performance by almost 30% while cutting cost by 43%. **Misrouting**: a difficulty estimate that is wrong in either direction costs quality (too little compute) or money (too much). Routing is a model of the task, and it needs its own evaluation.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Router diagram. A question enters a difficulty estimator. Easy goes to a direct answer. Medium goes to a thinking model with a token budget. Hard goes to many samples plus a verifier, and a failed check sends it back to the medium path. The budget follows expected gain, not input length.">
<defs><marker id="r361c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r361d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r361e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r361f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="30" width="120" height="36" rx="5"/>
<text class="s" x="80" y="53" text-anchor="middle">question</text>
<path class="la" d="M140,48 H186" marker-end="url(#r361d)"/>
<rect class="bxa" x="188" y="30" width="120" height="36" rx="5"/>
<text class="s" x="248" y="46" text-anchor="middle">difficulty</text>
<text class="s" x="248" y="60" text-anchor="middle">estimate</text>
<path class="ln" d="M308,48 H320 V190"/>
<path class="lo" d="M320,90 H398" marker-end="url(#r361e)"/>
<path class="la" d="M320,140 H398" marker-end="url(#r361d)"/>
<path class="lw" d="M320,190 H398" marker-end="url(#r361f)"/>
<text class="s ok" x="360" y="84" text-anchor="middle">easy</text>
<text class="s ac" x="360" y="134" text-anchor="middle">medium</text>
<text class="s wa" x="360" y="184" text-anchor="middle">hard</text>
<rect class="bxo" x="400" y="74" width="72" height="32" rx="5"/>
<text class="s" x="436" y="94" text-anchor="middle">answer now</text>
<rect class="bxa" x="400" y="124" width="72" height="32" rx="5"/>
<text class="s" x="436" y="138" text-anchor="middle">think, capped</text>
<text class="s mono" x="436" y="151" text-anchor="middle">B tokens</text>
<rect class="bxw" x="400" y="174" width="72" height="32" rx="5"/>
<text class="s" x="436" y="188" text-anchor="middle">sample N,</text>
<text class="s" x="436" y="201" text-anchor="middle">verify</text>
<path class="lw dash" d="M436,206 V158" marker-end="url(#r361f)"/>
<text class="s wa" x="444" y="186">retry</text>
<path class="gr dash" d="M20,232 H460"/>
<text class="s" x="20" y="254">easy: ~1 pass       medium: B thinking tokens</text>
<text class="s" x="20" y="272">hard: N passes + verifier, escalate only on failure</text>
<text class="s m" x="20" y="292">The budget follows the expected gain, not the input length.</text>
</svg>
<figcaption>A router spends the budget where it pays: a short path for easy questions, a capped thinking budget for medium ones, and many samples plus a verifier for hard ones.</figcaption>
</figure>

## Cost and latency trade-offs

Reasoning is billed like output, and output is the expensive token. Per 1M tokens:

| Model | Input | Output | Notes |
|---|---:|---:|---|
| DeepSeek-R1 | $0.55 | $2.19 | $0.14 cached input |
| Claude 3.7 Sonnet | $3 | $15 | thinking tokens at the output rate |
| OpenAI o1 | $15 | $60 | $7.50 cached input |
| OpenAI o1-pro | $150 | $600 | Responses API only |

The output/input ratio is 4x to 5x in every row, so a query with 10,000 hidden thinking tokens and 500 visible answer tokens is billed almost entirely on the hidden part. Two more costs hide behind the price: the thinking tokens **occupy context** (they count against the context window), and every one of them is a serial decode step.

Latency is the harder constraint. Decoding is memory-bandwidth bound and sequential: at a few tens of tokens per second, 5,000 thinking tokens is minutes before the first visible answer token. o1-pro's launch UX - a progress bar and a notification if you switch away - is a direct consequence (OpenAI, ChatGPT Pro page). Streaming the summary helps perceived latency but does not reduce total time. Practical levers: cap the budget, route easy work away from reasoning, use a verifier to stop early, cache the prompt prefix, and batch offline work where latency does not matter.

The ARC-AGI o3 result makes the trade-off concrete: 75.7% at the low-compute setting versus 87.5% at a 172x-higher-compute setting, i.e. roughly 12 points for 172 times the compute (ARC Prize, https://arcprize.org/blog/oai-o3-pub-breakthrough). ARC's own cost table put those at $26 versus $4,560 per task after repricing with o1-pro/o3-pro rates. That is the shape of the whole field: the last few points are the most expensive.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Log-scale price per million tokens for input and output. DeepSeek-R1 0.55 and 2.19; Claude 3.7 3 and 15; o1 15 and 60; o1-pro 150 and 600 dollars. Output is 4 to 5 times input in every pair, and o1-pro is about 10 times o1.">
<text class="h" x="20" y="22">Price per 1M tokens (log scale)</text>
<path class="ln" d="M100,176 H450"/>
<path class="ln" d="M100,176 v5"/>
<text class="s m" x="100" y="196" text-anchor="middle">0.1</text>
<path class="ln" d="M187,176 v5"/>
<text class="s m" x="187" y="196" text-anchor="middle">1</text>
<path class="ln" d="M275,176 v5"/>
<text class="s m" x="275" y="196" text-anchor="middle">10</text>
<path class="ln" d="M362,176 v5"/>
<text class="s m" x="362" y="196" text-anchor="middle">100</text>
<path class="ln" d="M450,176 v5"/>
<text class="s m" x="450" y="196" text-anchor="middle">1000</text>
<text class="s m" x="90" y="196" text-anchor="end">$</text>
<text class="s m" x="20" y="46">R1</text>
<rect class="bxa" x="100" y="34" width="65" height="12"/>
<rect class="bxw" x="100" y="50" width="117" height="12"/>
<text class="s" x="159" y="44">0.55</text>
<text class="s" x="211" y="60">2.19</text>
<text class="s m" x="20" y="76">Claude 3.7</text>
<rect class="bxa" x="100" y="64" width="129" height="12"/>
<rect class="bxw" x="100" y="80" width="190" height="12"/>
<text class="s" x="223" y="74">3</text>
<text class="s" x="284" y="90">15</text>
<text class="s m" x="20" y="106">o1</text>
<rect class="bxa" x="100" y="94" width="190" height="12"/>
<rect class="bxw" x="100" y="110" width="243" height="12"/>
<text class="s" x="284" y="104">15</text>
<text class="s" x="337" y="120">60</text>
<text class="s m" x="20" y="136">o1-pro</text>
<rect class="bxa" x="100" y="124" width="278" height="12"/>
<rect class="bxw" x="100" y="140" width="331" height="12"/>
<text class="s" x="372" y="134">150</text>
<text class="s" x="425" y="150">600</text>
<rect class="bxa" x="100" y="214" width="12" height="10"/>
<text class="s m" x="118" y="223">input</text>
<rect class="bxw" x="180" y="214" width="12" height="10"/>
<text class="s m" x="198" y="223">output (thinking is billed here)</text>
</svg>
<figcaption>Output tokens cost 4 to 5 times input tokens everywhere, and the premium tier is about 10 times the standard one: the bill is dominated by how much the model thinks.</figcaption>
</figure>

## Verifiers: process reward models vs outcome reward models

Once you sample several chains, something has to pick one. That is the verifier's job, and it is as important as the generator.

**Outcome Reward Model (ORM).** Sees a complete solution, scores the final answer. Training needs only correct/incorrect answer labels, which are free for math and unit-testable code. Weakness: it cannot say *where* a chain went wrong, and it happily rewards a right answer reached by broken reasoning.

**Process Reward Model (PRM).** Scores every intermediate step. It can flag the exact step that is wrong, so search can prune a doomed chain early instead of paying to finish it. Training needs step-level labels, which are expensive: Lightman et al. (2023, "Let's Verify Step by Step", https://arxiv.org/abs/2305.20050) collected PRM800K, 800,000 human step-level labels across 75,000 solutions to 12,000 MATH problems.

The headline comparison is in that paper, on a representative subset of MATH with 1,860 samples per problem: best-of-N selection accuracy was 78.2% with the PRM, 72.4% with the ORM, and 69.6% with majority voting. Process supervision beat outcome supervision with the same generator, and both beat voting when N is large.

Earlier evidence was mixed in an instructive way. Uesato et al. (2022, https://arxiv.org/abs/2211.14275) compared process- and outcome-based feedback on GSM8K and found similar *final-answer* error rates, but process supervision was needed to get the reasoning steps right. The lesson: ORMs optimize the thing you measure (the answer), PRMs optimize the thing you want (the reasoning).

Costs and caveats:

- **Label cost.** Human step labels are slow and need domain experts. Math-Shepherd (Wang et al., 2023, https://arxiv.org/abs/2312.08935) removes humans from the loop by Monte Carlo estimating each step's value - complete the solution from that step many times and use the success rate as the label - and improved Mistral-7B from 77.9 to 84.1 on GSM8K with step-level PPO.
- **Label quality.** The "Lessons of Developing PRMs" paper (Zheng et al., 2025, https://arxiv.org/abs/2501.07301) finds MC-estimated labels often worse than LLM-as-a-judge or human labels, and finds best-of-N evaluation itself biased: a policy that reaches a correct answer through flawed steps can look good under BoN while the PRM is supposed to catch exactly that.
- **Reward hacking.** Any learned verifier is an optimization target. Reward-model overoptimization is a known scaling phenomenon (Gao et al., 2022, https://arxiv.org/abs/2210.10760); the more search you run against a PRM, the more it will find its cracks.
- **Inference cost.** A PRM is an extra model call (or forward pass) per scored step. With prefix caching the step scores are reusable, but search with a PRM costs more per candidate than best-of-N with an ORM.

Rules of thumb: use an ORM or exact-match checker when you can already grade the final answer cheaply (math with a numeric answer, code with tests); use a PRM when you need to prune long chains early or when the final answer is hard to grade; use majority voting when there is no verifier at all and the answer space is small. All three are better than picking a random sample.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="One reasoning chain with four steps, where step 3 wrongly says 5 squared is 10. An outcome reward model sees only the final answer 31.4 and gives it 0, though the right answer is 78.5. A process reward model scores each step 0.97, 0.95, 0.03 and 0.10, so it flags step 3 and lets search prune there.">
<text class="h" x="20" y="22">One chain, two verifiers</text>
<text class="s m" x="20" y="48">steps</text>
<rect class="bx" x="80" y="34" width="76" height="30" rx="4"/>
<text class="s mono" x="118" y="54" text-anchor="middle">A = pi r^2</text>
<rect class="bx" x="164" y="34" width="70" height="30" rx="4"/>
<text class="s mono" x="199" y="54" text-anchor="middle">r = 5</text>
<rect class="bxw" x="242" y="34" width="82" height="30" rx="4"/>
<text class="s mono wa" x="283" y="54" text-anchor="middle">5^2 = 10</text>
<rect class="bx" x="332" y="34" width="60" height="30" rx="4"/>
<text class="s mono" x="362" y="54" text-anchor="middle">31.4</text>
<text class="s m" x="20" y="100">PRM</text>
<rect class="bxo" x="80" y="86" width="43" height="16" rx="2"/>
<text class="s ok" x="129" y="99">0.97</text>
<rect class="bxo" x="164" y="86" width="42" height="16" rx="2"/>
<text class="s ok" x="212" y="99">0.95</text>
<rect class="bxw" x="242" y="86" width="2" height="16" rx="1"/>
<text class="s wa" x="250" y="99">0.03</text>
<rect class="bxw" x="332" y="86" width="5" height="16" rx="1"/>
<text class="s wa" x="343" y="99">0.10</text>
<text class="s wa" x="242" y="124">0.03 at step 3 → stop, prune</text>
<text class="s m" x="20" y="164">ORM</text>
<rect class="bxw" x="80" y="146" width="312" height="40" rx="3"/>
<text class="s wa" x="236" y="163" text-anchor="middle">sees only the final answer 31.4</text>
<text class="s wa" x="236" y="179" text-anchor="middle">right answer is 78.5 → score 0</text>
<text class="s" x="20" y="216">PRM knows the chain breaks at step 3.</text>
<text class="s" x="20" y="234">ORM knows only that the end is wrong.</text>
<text class="s m" x="20" y="262">With N chains, the PRM can abandon bad ones early;</text>
<text class="s m" x="20" y="278">the ORM must finish every chain before judging it.</text>
</svg>
<figcaption>Step-level scores localize the error, so search can stop paying for a chain that already failed; an outcome score only says the end is wrong.</figcaption>
</figure>

## Reasoning language models: a blueprint

The "Reasoning Language Models: A Blueprint" survey (Xu et al., 2025, https://arxiv.org/abs/2501.11223) is a good map of the system view. It describes an RLM as a composition, not a single model:

- a **policy** (the LLM that proposes steps),
- a **reasoning scheme**: the step (what counts as one reasoning unit), the structure (chain, tree, graph, nested), and the strategy (CoT, self-consistency, beam search, MCTS, ...),
- **operators** that act on the structure (generate, score, aggregate, prune, refine),
- **reward and value models** (ORMs, PRMs, value functions),
- **training** for the policy and the value model (multi-phase, often with RL),
- **inference** scaling and, around it, retrieval, tools and agent integration.

Their point is that o1-class systems are assemblies of these parts, and that the same parts reappear under different names in LLaMA-Berry, QwQ, Graph of Thoughts and MCTS-based systems. The blueprint also stresses the gap between "rich AI" and "poor AI": the components are public, the cost and know-how are not.

This is why the topic is bigger than "which model": the product is the assembly - model + search + verifier + budget policy.

## Math problem reasoning

Math is the home turf of test-time compute because the answer is checkable and the steps are short.

- **GSM8K** (8.5K grade-school word problems) went from ~50-60% at release to 96-97% for frontier models, and is now treated as saturated (BackpropBytes long read `content/book/ch12/04-reasoning-inference-time-scaling.md`).
- **MATH** (12.5K competition problems) is harder. o1 scored 94.8% (OpenAI o1 page appendix), and DeepSeek-R1 scored 97.3% on the 500-problem MATH-500 subset.
- **AIME** (15 problems per exam, 30 per year across AIME I and II) is the current discriminator. o1 74.4 pass@1 (83.3 cons@64), o1-pro 86, R1 79.8, GPT-5 94.6 on AIME 2025 without tools (OpenAI GPT-5 page), o4-mini 99.5 with a Python interpreter (and that with-tools number must not be compared to no-tools numbers).
- **Contamination** inflates all of these. GSM1k (Zhang et al., 2024, https://arxiv.org/abs/2405.00332) mirrored GSM8K's style and difficulty and found accuracy drops of up to 8% for leading models, with systematic overfitting in some model families. DeepSeek-R1 decontaminated its training data with 10-gram matching, and even it notes that paraphrase contamination cannot be ruled out.

Read a math score as: benchmark + subset + k in pass@k or cons@k + tool access + contamination risk. A bare "90% on MATH" is not a measurement.

## Code reasoning

Code is the best case for test-time compute, because unit tests are a cheap, near-perfect verifier.

- **Competitive programming**: Codeforces Elo puts models on a human-like ladder. GPT-4o 808 (11th percentile), o1 1,673 (89th), o1-pro 90th percentile, DeepSeek-R1 2,029 (96.3th). The o1 family also entered the 2024 IOI: a model initialized from o1 scored 213 points (49th percentile) under contest rules, and 362.14 points - above the gold-medal threshold - when allowed 10,000 submissions instead of 50 (OpenAI o1 page).
- **LiveCodeBench** (contamination-controlled, problems collected over time) is the cleaner benchmark; R1 scored 65.9 pass@1-CoT.
- **SWE-bench Verified** (real GitHub issues with hidden tests) is the agentic version: Claude 3.7 Sonnet 63.7% with a simple scaffold, 70.3% with parallel attempts + a scoring model (Anthropic), DeepSeek-R1 49.2, GPT-5 74.9.

The Large Language Monkeys result is the purest demonstration of the verifier's value: 250 samples took SWE-bench Lite coverage from 15.9% to 56%, because a test run tells you which sample is right. In code, more samples + a verifier is a real scaling axis; in open-ended writing it is not.

## Complex logic and planning

Tasks that need lookahead, backtracking or a search over a combinatorial space are where reasoning *structure* (not just length) matters.

- Tree of Thoughts (Yao et al., 2023, https://arxiv.org/abs/2305.10601) turned reasoning into search over partial solutions with self-evaluation and backtracking: on Game of 24, GPT-4 with CoT solved 4% of tasks, ToT solved 74%.
- MCTS adds exploration/exploitation balancing over that tree, with rollouts and backpropagation; AlphaProof-style systems pair it with a language model for proof search.
- ARC-AGI is the cleanest abstract-reasoning benchmark: o3 went from 75.7% at low compute to 87.5% at 172x compute in December 2024, and ARC-AGI-2 (2025) raised the bar again because the first version got too easy.

Two limits show up here. The Illusion of Thinking (Shojaee et al., 2025, https://arxiv.org/abs/2506.06941) used controllable puzzles and found three regimes: at low complexity plain LLMs beat reasoning models; at medium complexity the reasoning models win; at high complexity *both* collapse. It also found reasoning effort rising with complexity up to a point, then *declining* despite remaining token budget. Search helps, but it does not turn a token model into an exact algorithm.

## Reasoning vs retrieval

These solve different halves of the problem:

- **Retrieval** supplies *knowledge*: facts, documents, code, the user's data. It cannot do multi-step arithmetic or logic by itself, and it does not know when it has enough.
- **Reasoning** supplies *composition*: multi-step derivation, checking, comparing, planning. It cannot invent facts that are neither in the weights nor in the context, and it will confidently fill gaps if you let it.

The practical rule: retrieve for knowledge, reason for transformation, and do both when the task is "find then compute". A reasoning model with a search tool (o3, GPT-5, agents) blurs the line because the model can decide *what* to retrieve mid-chain. Conversely, stuffing a long context and reasoning over it is often more expensive than retrieving the relevant slice first. The Blueprint treats retrieval as an operator in the reasoning system, not a competitor.

## Reasoning model limitations

- **Cost and latency** scale with thinking tokens, not with answer length (see the price table).
- **Hidden chains.** o1 returns summaries, so you cannot audit the reasoning; the argument for hiding is monitoring and competition, the argument against is trust and debuggability. Open models (R1) show the chain but also show how messy it is.
- **Overthinking.** Longer is not always better; in agentic tasks, reasoning can crowd out action (Danger of Overthinking: ~30% performance gain from choosing lower-overthinking solutions, 43% cost reduction).
- **Collapse at high complexity.** The Illusion of Thinking's third regime: more thinking stops helping on problems beyond the model's competence.
- **Reward hacking.** RL on a checker finds shortcuts. DeepSeek-R1 reports Codeforces reward hacking, and OpenAI's o1 page mentions instances of reward hacking in its safety testing.
- **Reliability vs average.** o1-pro's AIME pass@1 is 86, but only 80 when it must get 4 of 4 right. Averages hide variance.
- **Contamination and benchmark saturation.** See GSM1k and the move from GSM8K to MATH to AIME to ARC-AGI-2.
- **Verifier bias.** PRMs can prefer chains that reach the right answer with wrong steps (Zheng et al., 2025).
- **Language and style drift.** R1-Zero mixes languages; RL on reasoning can degrade writing.
- **Lost in the middle of a long chain.** Context grows with thinking; very long chains eventually hit the window or lose track of early steps.

## Reasoning as a system component

In a product, the reasoning model is one component in a loop:

```
user query
  -> router / difficulty estimate      (cheap model or classifier)
  -> policy model (reasoning)          (budget, effort, mode)
  -> tools (search, code, tests)       (interleaved thinking)
  -> verifier (tests, PRM, exact match)
  -> stop or escalate                 (budget controller)
  -> answer + trace summary
```

Three engineering details that matter:

1. **Reasoning state is opaque and must be carried.** OpenAI's reasoning items persist across turns but are not returned as text; in stateless mode they come back as `encrypted_content` (OpenAI reasoning guide). Gemini's thought signatures are "encrypted representations of the model's internal reasoning" required for continuity across multi-turn interactions (Gemini thinking docs). You cannot edit the reasoning you pass back; you can only keep it or drop it.
2. **Thinking happens between tool calls too.** Interleaved thinking lets a model reason before and after a tool result, which is what agent loops need (Anthropic thinking docs; OpenAI reasoning guide).
3. **The budget belongs to the system, not the model.** The router, the verifier, the retry policy and the max output tokens together decide what a query costs. A reasoning model without a budget controller is an unbounded bill.

## When reasoning helps

A decision table:

| Situation | Spend thinking? | Why |
|---|---|---|
| Hard math, code, logic, planning | Yes, generously | Multi-step, verifiable, errors compound |
| Easy lookup, classification, extraction | No | The first answer is already right; thinking adds latency |
| Open-ended writing / taste | Usually no | No verifier, and the first draft is often the best |
| Long agentic task | Yes, with an action bias | Reasoning helps planning, overthinking hurts execution |
| Knowledge question about a private document | Retrieve first, then reason | Reasoning cannot see what is not in context |
| High-stakes single answer | Yes + verifier + best-of-N | Reliability matters more than cost |
| Latency-critical chat | Small budget or none | Users feel every thinking second |

The unifying rule is marginal value: spend the next token where it is most likely to change the answer. That is exactly what compute-optimal routing tries to estimate.

## Measuring progress: mathematical reasoning benchmarks

| Benchmark | What it measures | Scale | Status in 2026 |
|---|---|---|---|
| GSM8K | Grade-school multi-step arithmetic | 8.5K | Saturated (96-97%) |
| MATH / MATH-500 | Competition math, proof-ish | 12.5K / 500 | Near-saturated on the easy half |
| AIME | Olympiad-adjacent, integer answers | 15 per exam | The current discriminator |
| GPQA Diamond | PhD-level science, multiple choice | ~200 | Hard but rising |
| LiveCodeBench | Code, contamination-controlled | rolling | Active |
| SWE-bench Verified | Real repo issues, hidden tests | 500 | Active, agentic |
| ARC-AGI-1/2 | Abstract pattern reasoning | 400 / 1,000 | ARC-2 is the new bar |
| FrontierMath | Research-level math | ~300 | Frontier |

How to read a score:

- **pass@1** is one sample. **cons@64 / maj@64** is majority vote over 64 samples - it needs 64x the compute and is not a model capability in the same sense. **pass@k** is coverage with any verifier; **maj@k** is voting without one.
- **Tool access changes the task.** o4-mini's 99.5 on AIME 2025 with a Python interpreter is not comparable to GPT-5's 94.6 without tools.
- **Contamination**: prefer benchmarks released after the model's cutoff or with rolling, private sets (LiveCodeBench, ARC-AGI-2, FrontierMath).
- **Saturation is progress.** GSM8K saturating means grade-school math stopped being informative, not that models stopped improving.

## Recall

1. Why does a thinking token buy more computation than a normal answer token, in terms of forward passes?
2. What does Snell et al. say about when test-time compute substitutes for a bigger model, and when it does not?
3. What is the difference between an ORM and a PRM, and what did Lightman et al. measure?
4. Why did hybrid reasoning models appear, and what changed by 2026?
5. Why can repeated sampling be a real scaling axis in code but not in open-ended writing?

<details><summary>Answers</summary>

1. Every generated token is a full forward pass, and the model attends to all earlier tokens. A reasoning chain of k tokens before the answer gives the answer k + 1 passes of computation (and k + 1 chances to write intermediate results into context), instead of 1.
2. On FLOPs-matched problems where the smaller model has non-trivial success, test-time compute on a smaller model can beat a 14x larger model; on the hardest problems, extra pretraining still wins, and test-time compute is not a 1:1 substitute. The best method also depends on prompt difficulty, which is what makes compute-optimal allocation ~4x more efficient than best-of-N.
3. An ORM scores only the final answer; a PRM scores every reasoning step. Lightman et al. found PRM best-of-N 78.2% vs ORM 72.4% vs majority voting 69.6% on a MATH subset, and released PRM800K (800k step labels).
4. First-generation reasoning was a separate model (o1 vs GPT-4o, R1 vs V3). Hybrid models put both behaviours in one model so a user, a budget parameter or a router can pick per query. By 2026 manual token budgets are being replaced by adaptive thinking / thinking levels / effort settings, with the model or router deciding.
5. Code has an automatic verifier (run the tests), so more samples translate into more solved problems. In open-ended writing there is no cheap verifier, and majority voting or a reward model plateaus after a few hundred samples (Large Language Monkeys).

</details>

## Sources

Primary pages read for this note:

- OpenAI, "Learning to reason with LLMs": https://openai.com/index/learning-to-reason-with-llms/
- OpenAI, "Introducing ChatGPT Pro": https://openai.com/index/introducing-chatgpt-pro/
- OpenAI, "o1 and new tools for developers": https://openai.com/index/o1-and-new-tools-for-developers/
- OpenAI, "Introducing GPT-5": https://openai.com/index/introducing-gpt-5/
- OpenAI, "OpenAI o3-mini": https://openai.com/index/openai-o3-mini/
- OpenAI, "Introducing OpenAI o3 and o4-mini": https://openai.com/index/introducing-o3-and-o4-mini/
- OpenAI reasoning guide: https://developers.openai.com/api/docs/guides/reasoning
- OpenAI model pages for o1 and o1-pro: https://developers.openai.com/api/docs/models/o1
- OpenAI o1 system card: https://arxiv.org/abs/2412.16720
- DeepSeek-AI, "DeepSeek-R1": https://arxiv.org/abs/2501.12948 and https://api-docs.deepseek.com/news/news250120
- DeepSeek-V3.1 release: https://api-docs.deepseek.com/news/news250821
- Anthropic, "Claude 3.7 Sonnet and Claude Code": https://www.anthropic.com/news/claude-3-7-sonnet
- Anthropic extended thinking docs: https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking
- Google, "Gemini 2.5": https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/
- Gemini thinking docs: https://ai.google.dev/gemini-api/docs/thinking
- Qwen, "Qwen3": https://qwenlm.github.io/blog/qwen3/
- Snell et al., 2024: https://arxiv.org/abs/2408.03314
- Wu et al., 2024: https://arxiv.org/abs/2408.00724
- Brown et al., 2024: https://arxiv.org/abs/2407.21787
- Muennighoff et al., 2025: https://arxiv.org/abs/2501.19393
- Lightman et al., 2023: https://arxiv.org/abs/2305.20050
- Uesato et al., 2022: https://arxiv.org/abs/2211.14275
- Wang et al., 2023 (Math-Shepherd): https://arxiv.org/abs/2312.08935
- Zheng et al., 2025 (PRM lessons): https://arxiv.org/abs/2501.07301
- Gao et al., 2022 (reward overoptimization): https://arxiv.org/abs/2210.10760
- Xu et al., 2025 (Blueprint): https://arxiv.org/abs/2501.11223
- Chen et al., 2023 (FrugalGPT): https://arxiv.org/abs/2305.05176
- Ong et al., 2024 (RouteLLM): https://arxiv.org/abs/2406.18665
- Cuadron et al., 2025 (Overthinking): https://arxiv.org/abs/2502.08235
- Shojaee et al., 2025 (Illusion of Thinking): https://arxiv.org/abs/2506.06941
- Zhang et al., 2024 (GSM1k): https://arxiv.org/abs/2405.00332
- Yao et al., 2023 (Tree of Thoughts): https://arxiv.org/abs/2305.10601
- Wei et al., 2022 (CoT): https://arxiv.org/abs/2201.11903
- Kojima et al., 2022: https://arxiv.org/abs/2205.11916
- Wang et al., 2022 (self-consistency): https://arxiv.org/abs/2203.11171
- ARC Prize, "OpenAI o3 Breakthrough High Score on ARC-AGI-Pub": https://arcprize.org/blog/oai-o3-pub-breakthrough
- BackpropBytes long read: `content/book/ch12/04-reasoning-inference-time-scaling.md`
