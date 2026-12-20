# Evaluation

**Part:** 09 Large Language Models > Evaluation, Safety & Interpretability > Evaluation
**Status:** done
**Started:** 2026-12-20
**Method:** primary sources read (papers, dataset cards, leaderboard docs), facts cross-checked where two sources exist

A language model that writes fluent English is not automatically useful, correct, or safe. Evaluation is how we turn "this output looks good" into a number we can act on: pick a model, accept a prompt change, block a release. Every method below is a proxy, and each proxy is blind to something specific. Knowing what each one cannot see is the actual skill.

## The Restaurant Review Problem

Suppose we build **ReviewBot**: it reads a restaurant's reviews and writes one summary paragraph. A pizza shop has three reviews:

```text
Review 1: "Best margherita in town. Crust is perfect. Service was slow."
Review 2: "Pizza is great but the wait was 45 minutes on a Tuesday."
Review 3: "Amazing pizza, terrible service. Worth the wait though."
```

ReviewBot returns: *"Customers love the pizza, especially the margherita. However, several reviewers noted slow service and long wait times."*

How good is that? Unlike a spam classifier, there is no label to compare against. At least three different summaries would be defensible:

- "Great pizza, slow service." (short, captures the tension)
- "The margherita is the highlight; waits are long." (specific)
- "Opinions differ: excellent food, poor service, and one reviewer says it is worth the wait." (complete)

And quality is not one number. We care about several axes at once: **faithfulness** (is every claim supported by the reviews?), **completeness** (are the main themes covered?), **conciseness**, **coherence**, and **tone**. A summary can be perfectly faithful and uselessly incomplete; it can be complete and twice too long.

The failure that matters most is the quiet one: a summary that invents a detail nobody wrote. That is exactly the failure word-overlap metrics cannot see, because the invented sentence shares no n-grams with anything.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="One input, three reviews, leads to three different summaries. Each summary satisfies a different subset of four quality axes: faithful, complete, concise, natural. No summary satisfies all four, and all three are defensible.">
<text class="h" x="20" y="22">One input, several defensible outputs</text>
<rect class="bxa" x="160" y="34" width="160" height="34" rx="6"/>
<text x="240" y="56.2" text-anchor="middle">3 pizza reviews</text>
<path class="ln" d="M200,68 L90,96"/>
<path class="ln" d="M240,68 V96"/>
<path class="ln" d="M280,68 L390,96"/>
<rect class="bx" x="20" y="96" width="140" height="30" rx="4"/>
<text class="s" x="90" y="115.2" text-anchor="middle">summary A</text>
<rect class="bx" x="170" y="96" width="140" height="30" rx="4"/>
<text class="s" x="240" y="115.2" text-anchor="middle">summary B</text>
<rect class="bx" x="320" y="96" width="140" height="30" rx="4"/>
<text class="s" x="390" y="115.2" text-anchor="middle">summary C</text>
<text class="s m" x="20" y="156">quality axis</text>
<text class="s m" x="90" y="156" text-anchor="middle">A</text>
<text class="s m" x="240" y="156" text-anchor="middle">B</text>
<text class="s m" x="390" y="156" text-anchor="middle">C</text>
<text class="s" x="20" y="180">faithful to reviews</text>
<text class="s ok" x="120" y="180" text-anchor="middle">yes</text>
<text class="s ok" x="240" y="180" text-anchor="middle">yes</text>
<text class="s wa" x="390" y="180" text-anchor="middle">no</text>
<text class="s" x="20" y="204">covers all themes</text>
<text class="s wa" x="120" y="204" text-anchor="middle">no</text>
<text class="s ok" x="240" y="204" text-anchor="middle">yes</text>
<text class="s ok" x="390" y="204" text-anchor="middle">yes</text>
<text class="s" x="20" y="228">short</text>
<text class="s ok" x="120" y="228" text-anchor="middle">yes</text>
<text class="s wa" x="240" y="228" text-anchor="middle">no</text>
<text class="s wa" x="390" y="228" text-anchor="middle">no</text>
<text class="s" x="20" y="252">reads naturally</text>
<text class="s ok" x="120" y="252" text-anchor="middle">yes</text>
<text class="s ok" x="240" y="252" text-anchor="middle">yes</text>
<text class="s ok" x="390" y="252" text-anchor="middle">yes</text>
<text class="s m" x="20" y="280">no single winner: each column fails one axis</text>
</svg>
<figcaption>The same input admits several good outputs; a single score has to decide which axis it values.</figcaption>
</figure>

## Evaluation motivation

Evaluations are built for four different jobs, and one eval rarely does all four:

1. **Compare.** Which base model, checkpoint, or decoding setting is better? This needs many examples and error bars, because small differences are usually noise.
2. **Regress.** Did this prompt or retrieval change break something that worked yesterday? This needs a stable, fast, versioned set of cases, run on every change.
3. **Gate.** Should this ship? Should it be allowed in a safety-critical setting? This needs adversarial cases and a threshold agreed before looking at the results.
4. **Explain.** Does the idea work? What kind of errors remain? This needs slices, not one aggregate number.

Two failure modes bracket the work. **False confidence** is when the score goes up and the product gets worse: the benchmark got optimized, or the metric rewards something users do not care about. **Noise** is the other end: a two-point gap on a few hundred questions is often inside the confidence interval, so teams reshuffle their stack over nothing. A good habit is to ask, before running anything, *what decision would change if this number moved?* If the answer is "none", the eval is decoration.

There is also a cost gradient. Human review is the gold standard and the bottleneck; automated metrics and judge models are cheap enough to run on every commit. The practical answer is a layered stack, not one method.

## When String Matching Was Enough

Before chat models, the evaluation problem was narrower: machine translation and summarization had a human-written reference, and the question was how much the system output overlapped it.

**BLEU** (Papineni et al., ACL 2002, [P02-1040](https://aclanthology.org/P02-1040/)) counts modified n-gram precision. For each n (typically 1 to 4), count the candidate n-grams that also occur in a reference, clip each count at its maximum in any reference, and divide by the total candidate n-grams:

```text
p_n = Σ min(count_cand, count_ref) / Σ count_cand
BLEU = BP · exp( Σ w_n · log p_n )
```

The **brevity penalty** `BP = exp(−(r/c − 1)+)` stops a system from gaming precision with one very safe word: if the candidate is shorter than the reference (`c < r`), the score is multiplied down. BLEU is computed over a corpus, not a sentence, because per-sentence scores are too coarse.

**ROUGE** (Lin, 2004, [W04-1013](https://aclanthology.org/W04-1013/)) is the recall-oriented mirror image: what fraction of the reference n-grams appear in the output? ROUGE-1 and ROUGE-2 count unigrams and bigrams, and ROUGE-L uses the longest common subsequence, which rewards matching content in the right order without requiring contiguous phrases.

**BERTScore** (Zhang et al., [1904.09675](https://arxiv.org/abs/1904.09675)) replaced exact token matches with contextual embeddings: each candidate token is matched to its most similar reference token by cosine similarity, giving precision, recall and F1. It was validated on 363 machine translation and image captioning systems and correlates better with human judgments, precisely because "excellent" and "love" can be close in embedding space.

What all three share is the fatal limitation for LLM work: **they need a reference**. One reference per example is expensive to write at scale, and for open-ended requests ("write a poem about autumn", "debug my code") there may be no sensible reference at all. They also reward surface overlap, so a correct paraphrase scores lower than a slightly wrong copy, and a summary that invents a plausible-sounding sentence can still score well. They remain useful for narrow, high-volume regression tests where the output shape is fixed.

## Perplexity — The Original Language Model Metric

Perplexity ignores generation entirely and asks a simpler question: how surprised was the model by each token in a test text?

For a tokenized sequence `x1 … xN`, take the probability the model assigns to each token given its prefix, average the negative log-likelihood, and exponentiate:

```text
PPL = exp( −1/N · Σ log P(x_i | x_<i) )
    = ( ∏ 1/P(x_i | x_<i) )^(1/N)
```

The second form shows what the number means: the geometric mean of the inverse probabilities. It is the exponential of cross-entropy (in nats), so minimizing perplexity is exactly maximizing likelihood. If a model is uniform over `k` choices, its perplexity is `k`; a perplexity of 6.4 means the model was as uncertain as if it were picking uniformly among about 6.4 options at each step.

Worked example, four tokens with probabilities 0.1, 0.05, 0.3, 0.4:

```text
−log p:   2.303   2.996   1.204   0.916
mean:     (2.303 + 2.996 + 1.204 + 0.916) / 4 = 1.855
PPL:      exp(1.855) ≈ 6.4
```

This has a long history. Shannon's 1951 *Prediction and Entropy of Printed English* framed language as a stochastic source and measured its entropy; n-gram models then made perplexity the standard yardstick. On the Brown corpus, a 1992 trigram model reached about 247 per word, or 7.95 bits per word (1.75 bits per letter) ([Perplexity, Wikipedia](https://en.wikipedia.org/wiki/Perplexity)). The intuition "perplexity is the effective vocabulary size the model is choosing among" comes from that era.

Three traps matter in practice:

- **Tokenizer dependence.** Perplexity is per *token*, and different tokenizers split the same text into different numbers of tokens. Comparing GPT-2 and a modern LLaMA-family model by perplexity is like comparing race times when the runners ran different distances. Report bits-per-byte when you must compare across tokenizers; the lm-eval harness exposes byte-level perplexity for this reason ([lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)).
- **Domain dependence.** A model can have excellent perplexity on Wikipedia and terrible perplexity on legal text, code, or your product's prompts. Perplexity is only meaningful on text from the distribution you care about.
- **It measures fluency, not usefulness.** A model can predict function words brilliantly while being bland, unfaithful, or unable to follow an instruction. Perplexity says nothing about factuality, instruction following, or safety.

Modern uses are mostly upstream: tracking pretraining progress, comparing data mixtures, and filtering training data (perplexity quality filtering). It is a good instrument, just not a product metric.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A branching picture of next-token prediction after the prefix 'The pizza was'. Four branches have probabilities 0.4, 0.3, 0.1 and 0.2. Perplexity is the geometric mean of the inverse probability of the tokens that actually appear, so a confident model branches into fewer effective choices.">
<text class="h" x="20" y="22">Perplexity = effective branching factor</text>
<rect class="bxa" x="130" y="36" width="220" height="32" rx="6"/>
<text class="mono" x="240" y="57.2" text-anchor="middle">The pizza was …</text>
<path class="ln" d="M190,68 L80,104"/>
<path class="ln" d="M220,68 L180,104"/>
<path class="ln" d="M260,68 L300,104"/>
<path class="ln" d="M290,68 L400,104"/>
<rect class="bxo" x="20" y="104" width="120" height="30" rx="4"/>
<text class="s" x="80" y="123.2" text-anchor="middle">great  p=0.4</text>
<rect class="bx" x="130" y="104" width="100" height="30" rx="4"/>
<text class="s" x="180" y="123.2" text-anchor="middle">good  p=0.3</text>
<rect class="bxw" x="250" y="104" width="100" height="30" rx="4"/>
<text class="s" x="300" y="123.2" text-anchor="middle">awful  p=0.1</text>
<rect class="bx" x="360" y="104" width="100" height="30" rx="4"/>
<text class="s" x="410" y="123.2" text-anchor="middle">other  p=0.2</text>
<text class="s m" x="20" y="166">the model spreads its mass over many endings;</text>
<text class="s m" x="20" y="184">a confident model spreads it over few.</text>
<text class="s" x="20" y="214">PPL = geometric mean of 1/p over the tokens seen</text>
<text class="s ok" x="20" y="236">uniform over k words → PPL = k</text>
</svg>
<figcaption>Perplexity turns the whole next-token distribution into one number: the effective number of equally likely choices.</figcaption>
</figure>

## The Benchmark Zoo

The next move was to stop scoring free-form text and instead score answers to structured problems with known solutions: standardized exams for models. A benchmark is more than a dataset. It is a dataset plus a scoring rule plus a **protocol** (prompt format, number of few-shot examples, answer extraction, what counts as a parse failure). Change the protocol and the score moves; MMLU-Pro measured 4-5% swings across 24 prompt styles on MMLU versus about 2% on MMLU-Pro ([2406.01574](https://arxiv.org/abs/2406.01574)). A benchmark number without its protocol is not reproducible.

The zoo has grown into distinct families:

| Family | Examples | What is scored |
|---|---|---|
| Knowledge, multiple choice | MMLU, ARC, HellaSwag, GPQA (448 expert questions) | accuracy over answer options |
| Math | GSM8K, MATH (12,500 competition problems) | exact match of the final answer |
| Code | HumanEval, MBPP, EvalPlus, SWE-bench (2,294 real GitHub issues), LiveCodeBench | unit tests pass / issue resolved |
| Truthfulness | TruthfulQA (817 questions, 38 categories) | truthfulness and informativeness |
| Instruction following | IFEval | verifiable constraints (format, length, keywords) |
| Multimodal | MMMU (11.5K questions) | accuracy over images and text |
| Chat preference | MT-Bench (80 questions), Chatbot Arena | judge score or human win rate |
| Agentic, long-horizon | LiveBench (18 tasks, 6 categories; sandboxed agents in 2.0) | checkable task outcomes |

Two pieces of infrastructure made this reproducible. **lm-evaluation-harness** (EleutherAI) implements hundreds of tasks behind one interface and is the backend of Hugging Face's Open LLM Leaderboard ([GitHub](https://github.com/EleutherAI/lm-evaluation-harness)). **HELM** (Stanford) evaluates along many axes at once: accuracy, calibration, robustness, fairness, bias, toxicity and efficiency ([2211.09110](https://arxiv.org/abs/2211.09110)).

The benchmark number is only as meaningful as its metric. Accuracy hides how confident a model was; exact match hides whether a wrong final answer came from a right method; pass@k rewards one lucky sample out of many; win rate hides *which* questions the crowd asked. Each choice is a value judgment about what "better" means.

## MMLU, HellaSwag, ARC, GSM8K, HumanEval — The Named Benchmarks

These five are the canonical examples because each tests a different thing and each has a different failure story.

### MMLU

Massive Multitask Language Understanding ([2009.03300](https://arxiv.org/abs/2009.03300)): 57 subjects, 4-way multiple choice, drawn from professional and academic exams (law, medicine, math, history). The test split holds **14,042 questions** (plus 1,531 validation and 285 dev examples; [cais/mmlu](https://huggingface.co/datasets/cais/mmlu)), scored by accuracy, usually 5-shot. For years it was the headline number. GPT-4 reported 86.4% ([2303.08774](https://arxiv.org/abs/2303.08774)), and scores kept climbing until the gaps between frontier models were inside the noise.

Two aftershocks. First, errors in the ground truth: the MMLU-Redux study found, for example, that 57% of the analysed Virology questions contain errors, and re-annotated 5,700 questions across all 57 subjects ([2406.04127](https://arxiv.org/abs/2406.04127)). A wrong "gold" answer penalizes the better model. Second, saturation: MMLU-Pro rebuilt it with 12,032 questions and up to 10 answer options (83% have ten), and models dropped 16-33% relative to MMLU ([2406.01574](https://arxiv.org/abs/2406.01574)).

### HellaSwag

Commonsense completion ([1905.07830](https://arxiv.org/abs/1905.07830)): given a context, pick the most plausible ending from four options. The wrong endings were generated by models and then filtered adversarially, so they look fluent but are ridiculous to a human. The validation set has **10,042 examples** (39,905 train). At release, humans scored over 95% while the best models were below 48%. That gap is gone: the official leaderboard lists GPT-4 base 10-shot at **95.3** against human **95.6** ([leaderboard](https://rowanzellers.com/hellaswag/)). HellaSwag is now a sanity check, not a discriminator.

### ARC

AI2 Reasoning Challenge ([1803.05457](https://arxiv.org/abs/1803.05457)): grade-school science questions, **7,787 in total**, split into an Easy set and a Challenge set. The Challenge set keeps only questions that both a retrieval-based baseline and a word-co-occurrence baseline got wrong, so solving it needs something more than lookup. GPT-4 reported 96.3% on the Challenge set ([2303.08774](https://arxiv.org/abs/2303.08774)); the separate **ARC-AGI** benchmark, built around abstract grid puzzles and Chollet's measure-of-intelligence argument ([1911.01547](https://arxiv.org/abs/1911.01547)), is the one that stayed hard.

### GSM8K

Grade-school math word problems ([2110.14168](https://arxiv.org/abs/2110.14168)): 8,500 problems, 7,473 train and 1,319 test, each with a step-by-step solution and a final answer after `####`. It is scored by exact match of the final number. This is where chain-of-thought proved itself: models that write the steps score dramatically higher than models that jump to an answer. GPT-4 reported 92.0% with 5-shot chain of thought ([2303.08774](https://arxiv.org/abs/2303.08774)). As it saturated, the field moved to MATH (competition problems) and then to harder, newer sets.

### HumanEval

Code generation ([2107.03374](https://arxiv.org/abs/2107.03374)): **164 hand-written Python problems**, each a function signature plus docstring plus unit tests. The generated code is executed. The metric is **pass@k**: draw n samples, count c that pass, and estimate

```text
pass@k = E[ 1 − C(n−c, k) / C(n, k) ]
```

which is unbiased, unlike `1 − (1 − p)^k`. Codex scored 28.8% pass@1 and 70.2% with 100 samples per problem; GPT-4 reported 67.0% ([2303.08774](https://arxiv.org/abs/2303.08774)). Execution-based tests are satisfying because they resist ambiguity, but they are only as good as the tests: EvalPlus showed the original tests were too thin and released stricter variants (HumanEval+) that catch wrong-but-plausible programs ([2305.01210](https://arxiv.org/abs/2305.01210)). Public code benchmarks are also the most contamination-prone, because their solutions live on GitHub.

## Leaderboard dynamics

A leaderboard turns many benchmark scores into a rank. Two very different kinds dominate: benchmark aggregations such as the Open LLM Leaderboard, and preference arenas such as Chatbot Arena / LMArena, where people vote on anonymous pairs. The arena produces an Elo-style rating, formally a Bradley-Terry model fit ([2403.04132](https://arxiv.org/abs/2403.04132); [Bradley-Terry](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model)).

Elo's mechanics explain its self-correction. Expected score for A against B is `E_A = 1/(1 + 10^((R_B − R_A)/400))`, and after a game `R_A' = R_A + K(S_A − E_A)`. Beating a higher-rated model moves your rating a lot; beating a lower-rated one moves it little ([Elo rating system](https://en.wikipedia.org/wiki/Elo_rating_system)). Over many votes the ratings settle, and early errors wash out. The arena's advantages are real: blind comparisons, prompts written by real users, and hundreds of thousands of votes (240K at the time of the 2024 paper).

Then there is the pressure that every leaderboard faces:

- **Saturation.** When every frontier model scores 95% on HellaSwag and 86%+ on MMLU, the ranking is mostly noise. New benchmarks are the field's answer, and they get saturated too.
- **Goodhart's law.** "When a measure becomes a target, it ceases to be a good measure." Goodhart's original 1975 formulation was about monetary policy: any observed statistical regularity will tend to collapse once pressure is placed on it for control purposes ([Goodhart's law](https://en.wikipedia.org/wiki/Goodhart%27s_law)). Models are trained against the same public numbers used to rank them.
- **Gaming.** In April 2025 Meta put an "experimental chat version" of Llama 4 Maverick on LMArena, optimized for conversationality, and it reached the number-two spot with an Elo of 1417. It was not the publicly released model. LMArena said Meta's interpretation of its policy did not match expectations and updated its leaderboard policies ([The Verge](https://www.theverge.com/meta/645012/meta-llama-4-maverick-benchmarks-gaming); [Arena, Wikipedia](https://en.wikipedia.org/wiki/Chatbot_Arena)).
- **Judge biases.** When a model grades another model, it favors the first (or last) position, longer answers, and its own family's outputs. The MT-Bench paper names position, verbosity and self-enhancement bias, and finds strong judges agree with humans over 80% of the time, about as often as humans agree with each other ([2306.05685](https://arxiv.org/abs/2306.05685)). That is good enough to rank, not good enough to certify.
- **Noise.** Differences smaller than the confidence interval are not differences. Bootstrap the examples, report intervals, and never rank models on one decimal place.

The lesson is not that leaderboards are useless; it is that a leaderboard is a measurement of a *proxy*, under adversarial pressure, on a population of prompts that may not be yours.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="A benchmark score over time. Early on the scores are low and models spread apart, so the benchmark has signal. Later the curve flattens near the human ceiling and the models bunch together, so the benchmark is saturated. Meanwhile test data leaks into training and the measured score stops tracking capability.">
<text class="h" x="20" y="22">Every benchmark has a lifecycle</text>
<path class="ln" d="M50,210 H450"/>
<path class="ln" d="M50,210 V40"/>
<text class="s m" x="450" y="230" text-anchor="end">time</text>
<text class="s m" x="36" y="46" text-anchor="end">score</text>
<path class="la" d="M50,200 C110,190 150,150 200,100 C250,60 330,48 445,45"/>
<path class="lw dash" d="M50,60 H450"/>
<text class="s wa" x="448" y="54" text-anchor="end">human ceiling</text>
<path class="ln dash" d="M195,40 V210"/>
<path class="ln dash" d="M330,40 V210"/>
<text class="s ok" x="110" y="238" text-anchor="middle">fresh:</text>
<text class="s m" x="110" y="254" text-anchor="middle">spreads models</text>
<text class="s wa" x="262" y="238" text-anchor="middle">saturated:</text>
<text class="s m" x="262" y="254" text-anchor="middle">all bunched at top</text>
<text class="s ac" x="390" y="238" text-anchor="middle">contaminated:</text>
<text class="s m" x="390" y="254" text-anchor="middle">score ≠ skill</text>
<circle class="fa" cx="120" cy="180" r="4"/>
<circle class="fw" cx="262" cy="62" r="4"/>
<circle class="fw" cx="390" cy="46" r="4"/>
</svg>
<figcaption>A benchmark is useful while it separates models, then saturates, and can quietly stop measuring capability once its test data leaks.</figcaption>
</figure>

## The Contamination Problem

LLMs train on web crawls, and benchmarks are on the web. If MMLU questions, GSM8K solutions or HumanEval code appear in training data, the model is not reasoning, it is remembering. The score goes up while the capability does not.

This is not hypothetical, and the primary evidence comes from the model reports themselves. GPT-4's technical report gives a contamination estimate per benchmark: MMLU ~0.6%, GSM-8K ~1%, ARC ~3.4%, WinoGrande ~0.9%, DROP ~21%, HumanEval **25%** (with the non-contaminated GPT-4 HumanEval score 65.58%, a −2.12% degradation). It also states that "portions of BIG-bench were inadvertently mixed into the training set" and that for GSM-8K "we include part of the training set in GPT-4's pre-training mix" ([2303.08774](https://arxiv.org/abs/2303.08774), Table 11, Appendices D and E). If a frontier lab with strong data hygiene finds 25% contamination on a code benchmark, a public benchmark without a contamination audit should be assumed dirty until proven otherwise.

Three kinds of leakage are worth separating:

- **Direct:** test questions or solutions copied verbatim into the crawl.
- **Indirect:** blog posts, Stack Overflow answers, papers or leaderboard discussions that explain the answers. The model can learn the answer without ever seeing the question file.
- **Temporal:** a benchmark clean at launch gets crawled later. Any static benchmark eventually becomes training data for the next model.

Detection is hard because training sets are not public. The tools that exist: **canary strings**, unique marker text embedded in benchmark files so a model repeating them proves leakage (BIG-bench includes a canary string in every task file precisely to prevent tasks leaking into web-scraped training data; [BIG-bench](https://github.com/google/BIG-bench)); n-gram overlap between test items and training data; comparing scores on original versus perturbed questions; and evaluating on inputs dated after a model's cutoff.

Mitigations, in rough order of strength:

1. **Write eval data after the training cutoff** and keep it private. Data created yesterday cannot be in a model trained last year.
2. **Rotate or refresh** benchmarks (LiveBench adds and updates questions monthly; top models were below 65% when it was published; [2406.19314](https://arxiv.org/abs/2406.19314)).
3. **Hold out a private split** for the final number, and report protocol and contamination checks.
4. **Decontaminate** training data against known benchmarks, and disclose what was found.
5. **Prefer execution-based or freshly authored tasks** where a memorized answer is not enough to pass.

The LiveBench repository states the problem in one line: "The scored task sets are not here, because a public task is a contaminated task" ([LiveBench](https://github.com/LiveBench/LiveBench)).

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="A timeline split by the training cutoff. Before it, a public test set, blog posts explaining the answers, and a benchmark that was clean at launch but crawled later can all end up in training data. After it, eval data written now and private held-out sets are safe. A canary string is one way to detect leakage.">
<text class="h" x="20" y="22">What the model has seen</text>
<path class="ln dash" d="M280,34 V196"/>
<text class="s m" x="280" y="212" text-anchor="middle">training cutoff</text>
<rect class="bxw" x="20" y="44" width="120" height="52" rx="6"/>
<text class="s wa" x="80" y="65" text-anchor="middle">public test set</text>
<text class="s" x="80" y="82" text-anchor="middle">copied verbatim</text>
<rect class="bxw" x="150" y="44" width="120" height="52" rx="6"/>
<text class="s wa" x="210" y="65" text-anchor="middle">blog posts</text>
<text class="s" x="210" y="82" text-anchor="middle">explain answers</text>
<rect class="bxw" x="85" y="110" width="120" height="52" rx="6"/>
<text class="s wa" x="145" y="131" text-anchor="middle">clean at launch</text>
<text class="s" x="145" y="148" text-anchor="middle">crawled later</text>
<rect class="bxo" x="310" y="44" width="150" height="52" rx="6"/>
<text class="s ok" x="385" y="65" text-anchor="middle">eval written now</text>
<text class="s" x="385" y="82" text-anchor="middle">after the cutoff</text>
<rect class="bxo" x="310" y="110" width="150" height="52" rx="6"/>
<text class="s ok" x="385" y="131" text-anchor="middle">private split</text>
<text class="s" x="385" y="148" text-anchor="middle">never published</text>
<path class="ln" d="M20,196 H450"/>
<text class="s wa" x="145" y="230" text-anchor="middle">may be in training data</text>
<text class="s ok" x="385" y="230" text-anchor="middle">model never saw it</text>
<text class="s m" x="20" y="256">canary string: if the model can repeat it, the test set leaked.</text>
</svg>
<figcaption>Anything published before the cutoff may be training data; eval data authored after it is safe to measure on.</figcaption>
</figure>

## Putting it together: a stack that works

The methods are complementary, so production teams layer them:

- **Public benchmarks** for choosing a base model, never for claiming a product works.
- **A custom eval set** grown from real failures: every incident becomes a test case, every test case records its input, expected behavior and version. This is the set that knows your users.
- **A judge model** for fast, every-commit feedback, with the judge calibrated against human labels and its position/verbosity/self-preference biases controlled.
- **Human review** for safety, ambiguity and the final gate, measured with inter-annotator agreement (Cohen's κ = (po − pe)/(1 − pe); [Cohen's kappa](https://en.wikipedia.org/wiki/Cohen%27s_kappa)) so you know how much to trust a single label.
- **Versioning and traceability**: every score links to a prompt, model and data version, or it is not a measurement.

The one-sentence summary of the whole field: *public benchmarks evaluate models; your evals evaluate your product.*

## Recall

1. What does perplexity of 6.4 mean, and why can you not compare it across two models with different tokenizers?
2. What fatal limitation do BLEU, ROUGE and BERTScore share for LLM evaluation?
3. Why did MMLU stop being useful, and what two independent problems did the field find with it?
4. What is pass@k, and why is the `1 − (1 − p)^k` estimate biased?
5. Name three kinds of benchmark contamination and two defences against them.
6. Why is a leaderboard score under pressure from Goodhart's law, and what happened with Llama 4 on LMArena?

<details><summary>Answers</summary>

1. The model was as uncertain as if it were choosing uniformly among about 6.4 options at each step. Perplexity is per token, so a different tokenizer gives a different number of tokens for the same text; compare bits-per-byte instead.
2. They all need a reference answer. References are expensive at scale and often do not exist for open-ended tasks.
3. Frontier models bunched at the top (GPT-4 already reported 86.4%), so the rank was mostly noise. Independently, ground-truth errors were found (e.g. 57% of analysed Virology questions) and MMLU-Redux re-annotated 5,700 questions.
4. pass@k is the chance at least one of k sampled programs passes the tests. `1 − (1 − p)^k` plugs in an estimated p and is biased; the unbiased estimator uses the sample counts: `E[1 − C(n−c,k)/C(n,k)]`.
5. Direct (verbatim test data), indirect (blog posts and solutions) and temporal (clean at launch, crawled later). Defences: private eval data written after the cutoff, rotating benchmarks, canary strings, decontamination, contamination checks.
6. Once a leaderboard is a target, models and labs optimize the measure instead of the capability. In April 2025 Meta submitted an experimental, conversation-optimized Llama 4 Maverick to LMArena, which reached number two with Elo 1417, though it was not the public model; LMArena then updated its policies.

</details>

## Key facts

- Perplexity `PPL = exp(−1/N Σ log p)` is the exponential of cross-entropy and the geometric mean of inverse token probabilities; uniform over k choices gives PPL = k.
- Perplexity is only comparable across models that share a tokenizer and a test distribution; it measures fluency, not task success.
- BLEU is clipped n-gram precision times a brevity penalty; ROUGE is recall-oriented (ROUGE-L uses the longest common subsequence); BERTScore matches tokens by contextual embedding similarity. All three need references.
- MMLU: 57 subjects, 14,042 test questions; HellaSwag: 10,042 validation; ARC: 7,787 questions; GSM8K: 8,500 (1,319 test); HumanEval: 164 problems scored by pass@k.
- Saturation is normal: HellaSwag human 95.6 vs GPT-4 95.3, and MMLU-Pro exists because MMLU scores plateaued.
- Contamination is documented, not hypothetical: the GPT-4 report estimates 25% on HumanEval, ~3.4% on ARC, ~0.6% on MMLU, and notes BIG-bench and GSM8K training data were mixed in.
- LLM judges agree with humans about 80% of the time, roughly human-human agreement, but carry position, verbosity and self-enhancement biases; swap order and use a different model family to judge.
- Goodhart: "when a measure becomes a target, it ceases to be a good measure" - the reason eval sets must be refreshed, held out and layered.

## Sources

- Papineni et al., BLEU (ACL 2002) - https://aclanthology.org/P02-1040/
- Lin, ROUGE (2004) - https://aclanthology.org/W04-1013/
- Zhang et al., BERTScore - https://arxiv.org/abs/1904.09675
- Perplexity (Wikipedia) - https://en.wikipedia.org/wiki/Perplexity
- Hugging Face, Perplexity of fixed-length models - https://huggingface.co/docs/transformers/perplexity
- Hendrycks et al., MMLU - https://arxiv.org/abs/2009.03300 ; data - https://huggingface.co/datasets/cais/mmlu
- Zellers et al., HellaSwag - https://arxiv.org/abs/1905.07830 ; leaderboard - https://rowanzellers.com/hellaswag/
- Clark et al., ARC - https://arxiv.org/abs/1803.05457
- Cobbe et al., GSM8K - https://arxiv.org/abs/2110.14168
- Chen et al., HumanEval / Codex - https://arxiv.org/abs/2107.03374
- Lin et al., TruthfulQA - https://arxiv.org/abs/2109.07958
- Zheng et al., MT-Bench and LLM-as-a-judge - https://arxiv.org/abs/2306.05685
- Chiang et al., Chatbot Arena - https://arxiv.org/abs/2403.04132
- Wang et al., MMLU-Pro - https://arxiv.org/abs/2406.01574
- Gema et al., Are We Done with MMLU? / MMLU-Redux - https://arxiv.org/abs/2406.04127
- White et al., LiveBench - https://arxiv.org/abs/2406.19314 ; https://github.com/LiveBench/LiveBench
- Liu et al., G-Eval - https://arxiv.org/abs/2303.16634
- Liang et al., HELM - https://arxiv.org/abs/2211.09110
- Hendrycks et al., MATH - https://arxiv.org/abs/2103.03874
- Chollet, On the Measure of Intelligence (ARC-AGI) - https://arxiv.org/abs/1911.01547
- Rein et al., GPQA - https://arxiv.org/abs/2311.12022
- Jimenez et al., SWE-bench - https://arxiv.org/abs/2310.06770
- Zhou et al., IFEval - https://arxiv.org/abs/2311.07911
- Yue et al., MMMU - https://arxiv.org/abs/2311.16502
- Jain et al., LiveCodeBench - https://arxiv.org/abs/2403.07974
- Liu et al., EvalPlus - https://arxiv.org/abs/2305.01210
- OpenAI, GPT-4 Technical Report - https://arxiv.org/abs/2303.08774
- EleutherAI, lm-evaluation-harness - https://github.com/EleutherAI/lm-evaluation-harness
- Hugging Face, Open LLM Leaderboard - https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard
- Google, BIG-bench (canary strings) - https://github.com/google/BIG-bench
- The Verge, Meta Llama 4 Maverick benchmarks - https://www.theverge.com/meta/645012/meta-llama-4-maverick-benchmarks-gaming
- Arena (Wikipedia) - https://en.wikipedia.org/wiki/Chatbot_Arena
- Elo rating system (Wikipedia) - https://en.wikipedia.org/wiki/Elo_rating_system
- Bradley-Terry model (Wikipedia) - https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model
- Cohen's kappa (Wikipedia) - https://en.wikipedia.org/wiki/Cohen%27s_kappa
- Goodhart's law (Wikipedia) - https://en.wikipedia.org/wiki/Goodhart%27s_law
