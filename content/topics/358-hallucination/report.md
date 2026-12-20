# Hallucination

**Part:** 09 Large Language Models
**Section:** Evaluation, Safety & Interpretability
**Status:** research complete, 35 primary sources

## What we are looking at

A **hallucination** is fluent output that is not supported by its source, or is not true. The word covers two different failures, and they need different fixes:

- **Unfaithful** output: the answer contradicts the document it was given, or invents details the document never contained. Fix with grounding, citation and verification.
- **Unfactual** output: the answer is wrong about the world. Fix with better knowledge, retrieval, calibration and training.

The definitions come from [Maynez et al. (2020)](https://arxiv.org/abs/2005.00661), and the two surveys by [Ji et al. (2023)](https://arxiv.org/abs/2202.03629) and [Huang et al. (2024)](https://arxiv.org/abs/2311.05232). A useful working rule: a hallucination is a claim the system presents as known when it is not actually supported by either its evidence or its parameters.

## Intrinsic vs extrinsic

Maynez et al. annotated summaries and split hallucinations into two classes:

- **Intrinsic**: the generated text directly contradicts the source. Source says Einstein was born in Ulm; output says Munich.
- **Extrinsic**: the generated text adds information that is not in the source. It may be true (Einstein won the 1921 Nobel Prize) or false, but the source cannot verify it.

They found hallucinated content in all the abstractive summarizers they studied, and that **textual entailment correlates better with faithfulness than ROUGE does** - an early signal that NLI would become the backbone of groundedness metrics.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="A source sentence about Einstein is shown. One output changes Ulm to Munich and is labelled intrinsic, because it contradicts the source. Another keeps Ulm and adds the Nobel Prize, labelled extrinsic, because the source does not contain it even though it is true.">
<defs><marker id="r358a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same source, two kinds of unfaithful</text>
<rect class="bx" x="20" y="36" width="440" height="44" rx="5"/>
<text class="s mono" x="34" y="62">Source: "Einstein was born in Ulm in 1879."</text>
<path class="ln" d="M150,80 L120,112" marker-end="url(#r358a)"/>
<path class="ln" d="M330,80 L360,112" marker-end="url(#r358a)"/>
<rect class="bxw" x="20" y="116" width="210" height="62" rx="5"/>
<text class="s" x="125" y="139" text-anchor="middle">"born in Munich, 1879"</text>
<text class="s wa" x="125" y="160" text-anchor="middle">intrinsic: contradicts</text>
<rect class="bxa" x="250" y="116" width="210" height="62" rx="5"/>
<text class="s" x="355" y="139" text-anchor="middle">"born in Ulm, won Nobel 1921"</text>
<text class="s wa" x="355" y="160" text-anchor="middle">extrinsic: unsupported</text>
<text class="s m" x="240" y="206" text-anchor="middle">Both are unfaithful, even when the added fact is true.</text>
<text class="s m" x="240" y="230" text-anchor="middle">Factuality (true in the world) is a separate axis.</text>
<text class="s m" x="240" y="254" text-anchor="middle">Grounded QA cares about the source; open QA cares about the world.</text>
</svg>
<figcaption>Intrinsic means the source is contradicted; extrinsic means the source does not cover the claim.</figcaption>
</figure>

The orthogonal axis, from Ji et al.:

| | faithful to source | not faithful to source |
|---|---|---|
| **true in the world** | normal grounded answer | extrinsic hallucination (true but unsupported) |
| **false in the world** | intrinsic hallucination caused by a bad source | intrinsic or extrinsic hallucination, and factually wrong |

Ji et al. call the first axis **faithfulness hallucination** (intrinsic or extrinsic) and the second **factual hallucination** (contradictory or baseless). A claim can be in both cells: a summary can contradict the document *and* be false.

Why the split matters: "the capital of France is Paris" is true, but it is a hallucination when the retrieved premise says the capital is Berlin. [Vectara's HHEM model card](https://huggingface.co/vectara/hallucination_evaluation_model) uses exactly this example to explain "factual but hallucinated". Detection against evidence and detection against the world are different jobs.

A narrower term is **confabulation**: answers that are both wrong and arbitrary, in the sense that they change with the random seed. [Farquhar et al. (Nature, 2024)](https://www.nature.com/articles/s41586-024-07421-0) focus on this subset because it is detectable from the model's own uncertainty. It deliberately excludes consistently wrong answers learned from bad data, and deliberate deception.

## Why models hallucinate

There is no single cause. The main ones are data, the training/inference mismatch, frozen knowledge, and post-training incentives.

<figure class="dg">
<svg viewBox="0 0 480 344" role="img" aria-label="Four causes feed a central box: training data noise, exposure bias from teacher forcing, a frozen knowledge cutoff, and preference tuning that rewards confident agreeable answers. The central box says the next-token guess is fluent but unverified, and it leads to a hallucinated claim.">
<defs><marker id="r358b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Where hallucination enters</text>
<rect class="bxw" x="20" y="38" width="210" height="54" rx="5"/>
<text class="s" x="125" y="60" text-anchor="middle">training data noise</text>
<text class="s m" x="125" y="79" text-anchor="middle">errors, duplicates, myths</text>
<rect class="bxa" x="250" y="38" width="210" height="54" rx="5"/>
<text class="s" x="355" y="60" text-anchor="middle">exposure bias</text>
<text class="s m" x="355" y="79" text-anchor="middle">trained on gold, run on self</text>
<rect class="bxa" x="20" y="106" width="210" height="54" rx="5"/>
<text class="s" x="125" y="128" text-anchor="middle">knowledge cutoff</text>
<text class="s m" x="125" y="147" text-anchor="middle">weights frozen in time</text>
<rect class="bxw" x="250" y="106" width="210" height="54" rx="5"/>
<text class="s" x="355" y="128" text-anchor="middle">post-training pressure</text>
<text class="s m" x="355" y="147" text-anchor="middle">reward confidence, agreement</text>
<path class="ln" d="M125,160 L170,196" marker-end="url(#r358b)"/>
<path class="ln" d="M355,160 L310,196" marker-end="url(#r358b)"/>
<path class="ln" d="M125,92 L170,196" marker-end="url(#r358b)"/>
<path class="ln" d="M355,92 L310,196" marker-end="url(#r358b)"/>
<rect class="bx" x="110" y="200" width="260" height="52" rx="5"/>
<text class="s" x="240" y="222" text-anchor="middle">next-token guess is fluent,</text>
<text class="s" x="240" y="241" text-anchor="middle">but nothing checks it</text>
<path class="ln" d="M240,252 V282" marker-end="url(#r358b)"/>
<rect class="bxw" x="130" y="286" width="220" height="38" rx="5"/>
<text class="s wa" x="240" y="310" text-anchor="middle">a confident, wrong claim</text>
</svg>
<figcaption>Four independent pressures all end in the same failure: a plausible continuation that was never verified.</figcaption>
</figure>

### Training data noise

Pretraining corpora are scraped web text. They contain factual errors, stale pages, satire, contradictions, spam and near-duplicates, and a model trained to imitate them learns the errors too.

- **Myths are learnable.** [TruthfulQA](https://arxiv.org/abs/2109.07958) was built from questions where many humans answer falsely from a misconception. The best model was truthful on **58%** of its **817** questions (38 categories) against **94%** for humans, and larger models were often *less* truthful. That is the signature of imitation: the training distribution contains the false answer.
- **Duplicates amplify.** [Lee et al. (2022)](https://arxiv.org/abs/2107.06499) found that over **1%** of unprompted LM output was copied verbatim from training data, including a 61-word sentence repeated **60,000** times in C4. Deduplication cut memorized text by about **10x** and also reduced train/test overlap, which affected over **4%** of standard validation sets.
- **Rare facts are hard.** [Kandpal et al. (2023)](https://arxiv.org/abs/2211.08411) counted pretraining documents mentioning the entities in a question and found a strong correlational *and causal* relationship with QA accuracy. Larger models learn long-tail facts better, but reaching competitive accuracy on rare questions would need many orders of magnitude more scale. Retrieval reduces the dependence on pretraining frequency.
- **Preference data can add flattery.** [Sharma et al. (2023)](https://arxiv.org/abs/2310.13548) found sycophancy in five assistants across four tasks, and showed that humans and preference models sometimes prefer a convincing sycophantic answer over a correct one.

### Exposure bias and drift

Teacher forcing trains the model to predict the next token given a **gold** prefix. At inference the prefix is the model's own output. The two distributions differ, and once a wrong entity, number or date is emitted, every later token conditions on it.

The classic description and remedy is [scheduled sampling](https://arxiv.org/abs/1506.03099) (Bengio et al., 2015): a curriculum that gradually feeds the model its own predictions during training. Modern LLMs still have the mismatch, and it shows up as compounding errors in long answers and conversations.

- **Multi-turn drift.** [Laban et al. (2025)](https://arxiv.org/abs/2505.06120) ran 200,000+ simulated conversations: every top model they tested did worse in multi-turn than single-turn, with an average **39%** drop across six tasks. Most of the loss was unreliability, not aptitude - models made early assumptions and then over-relied on them. "When LLMs take a wrong turn, they get lost and do not recover."
- **Long-context drift.** [Lost in the Middle](https://arxiv.org/abs/2307.03172) shows accuracy is highest when the relevant passage is at the start or end of the context and drops when it sits in the middle, even for long-context models.
- **Self-correction is not a free fix.** [Huang et al. (2024)](https://arxiv.org/abs/2310.01798) found that without external feedback, models struggle to correct their own reasoning, and sometimes get worse after trying.

### Knowledge cutoff

Parametric knowledge is frozen at the training cutoff. The world keeps moving, so the model's most confident answer can be an old one.

- [TimeQA](https://arxiv.org/abs/2108.06314) builds time-sensitive questions from time-evolving WikiData facts. The best model in the paper (FiD) reached **46%** against **87%** for humans.
- [RealTimeQA](https://arxiv.org/abs/2207.13332) asks about the current world every week. GPT-3 could update its answer from fresh retrieved documents, but when retrieval did not contain the answer it tended to return an **outdated** one instead of saying it did not know.
- [FreshQA and FreshLLMs](https://arxiv.org/abs/2310.03214) added fast-changing questions and false-premise questions. All models, regardless of size, struggled. Search augmentation (FreshPrompt) helped a lot, and two details mattered: the **number and order** of retrieved evidence, and asking for **concise** answers (verbose answers hallucinated more).

The cutoff is not only about dates. Private entities, niche products and long-tail facts are effectively "after the cutoff" for a model that never saw enough documents about them.

## Groundedness evaluation

**Groundedness** (also called faithfulness in RAG evaluation) asks: is every claim in the answer supported by the evidence the system was given? It is not the same as truth. A grounded answer can still be wrong if the evidence is wrong, and an ungrounded answer can be right by luck.

The measurement pipeline is almost always the same:

1. **Decompose** the answer into claims or atomic facts.
2. **Check** each claim against the evidence (NLI model, QA model, LLM judge, or search).
3. **Aggregate** supported / total, or precision and recall over citations.

[RAGAS](https://arxiv.org/abs/2309.15217) defines faithfulness exactly that way: identify the claims, check whether each can be inferred from the retrieved context, and compute supported claims / total claims. It also scores answer relevance and context relevance. [ARES](https://arxiv.org/abs/2311.09476) evaluates context relevance, answer faithfulness and answer relevance, using synthetic training data for lightweight judges plus prediction-powered inference with a few hundred human labels. [ALCE](https://arxiv.org/abs/2305.14627) scores fluency, correctness and **citation quality**; even the best systems lacked complete citation support **50%** of the time on ELI5.

For attributability, [AIS](https://arxiv.org/abs/2112.12870) (Attributable to Identified Sources) asks whether a generic listener would judge that the cited source supports the statement. [Q²](https://arxiv.org/abs/2104.08202) generates questions from the claim, answers them from the knowledge, and compares the answers with NLI instead of token overlap. [FRANK](https://arxiv.org/abs/2104.13346) provides a typology of factual errors and a benchmark for factuality metrics.

### NLI-based detection

Natural language inference is the workhorse: premise = evidence, hypothesis = claim, label = entailment / neutral / contradiction. A claim is grounded if the evidence entails it.

- [SummaC](https://arxiv.org/abs/2111.09525): the key insight was a granularity mismatch - NLI is trained on sentences but inconsistency detection is document-level. It splits documents into sentences, scores all sentence pairs, aggregates, and reaches **74.4%** balanced accuracy on six datasets, about 5 points over prior work.
- [AlignScore](https://arxiv.org/abs/2305.16739): one alignment function trained on **4.7M** examples from 7 tasks (NLI, QA, paraphrase, fact verification, retrieval, semantic similarity, summarization), **355M** parameters. It matches or beats ChatGPT/GPT-4-based metrics across 22 datasets, 19 of them unseen in training.
- [MiniCheck](https://arxiv.org/abs/2404.10774): a **770M** FT5 model with GPT-4-level fact-checking accuracy at roughly **400x** lower cost, trained on synthetic data and evaluated on the unified LLM-AggreFact benchmark.
- [Lynx](https://arxiv.org/abs/2407.08488): a hallucination-detection LLM evaluated on HaluBench (**15k** samples), reported to beat GPT-4o, Claude-3-Sonnet and other judge models.
- [HHEM-2.1-Open](https://huggingface.co/vectara/hallucination_evaluation_model): a **0.1B** T5 classifier that returns a 0-1 support score for a (premise, hypothesis) pair. It has unlimited context, runs in under 600 MB of RAM, takes about 1.5 s for a 2k-token input on CPU, and on RAGTruth-QA reaches **74.28%** balanced accuracy against GPT-4's **74.11%**.

The limits are real. NLI judges are weakest exactly where hallucinations are most damaging: numbers, dates, entity swaps, negation, and claims that require combining several sentences. A long premise can hide the relevant sentence. Domain shift hurts. And NLI only answers "does the evidence support this?", never "is the evidence true?".

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="An answer is split into three claims. Each claim is checked by NLI against the same evidence passage. Two claims are entailed and one is not supported, giving a groundedness score of two thirds.">
<defs><marker id="r358c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Claim-level groundedness</text>
<rect class="bx" x="20" y="36" width="440" height="42" rx="5"/>
<text class="s mono" x="34" y="61">Evidence: "Einstein was born in Ulm in 1879; Nobel Prize 1921."</text>
<rect class="bx" x="20" y="96" width="250" height="34" rx="5"/>
<text class="s mono" x="34" y="118">claim: born in Ulm, 1879</text>
<path class="ln" d="M270,113 H318" marker-end="url(#r358c)"/>
<rect class="bxo" x="322" y="96" width="138" height="34" rx="5"/>
<text class="s ok" x="391" y="118" text-anchor="middle">entails</text>
<rect class="bx" x="20" y="146" width="250" height="34" rx="5"/>
<text class="s mono" x="34" y="168">claim: Nobel in 1921</text>
<path class="ln" d="M270,163 H318" marker-end="url(#r358c)"/>
<rect class="bxo" x="322" y="146" width="138" height="34" rx="5"/>
<text class="s ok" x="391" y="168" text-anchor="middle">entails</text>
<rect class="bx" x="20" y="196" width="250" height="34" rx="5"/>
<text class="s mono" x="34" y="218">claim: joined Harvard</text>
<path class="ln" d="M270,213 H318" marker-end="url(#r358c)"/>
<rect class="bxw" x="322" y="196" width="138" height="34" rx="5"/>
<text class="s wa" x="391" y="218" text-anchor="middle">not supported</text>
<text class="s" x="20" y="262">groundedness = supported / total = 2 / 3 = 0.67</text>
<text class="s m" x="20" y="286">The score says nothing about whether the evidence itself is true.</text>
</svg>
<figcaption>Each claim is checked separately against the evidence; the aggregate is just the supported fraction.</figcaption>
</figure>

### Self-consistency checks

If a model knows a fact, independent samples tend to agree. If it is making something up, samples tend to wander. That is the whole idea behind consistency-based detection.

- [Self-consistency](https://arxiv.org/abs/2203.11171) (Wang et al., 2022) samples diverse reasoning paths and takes the majority answer. It is a reasoning method, not a hallucination detector, and it improved GSM8K by **17.9** points, SVAMP by **11.0**, AQuA by **12.2**, StrategyQA by **6.4** and ARC-challenge by **3.9**.
- [SelfCheckGPT](https://arxiv.org/abs/2303.08896) applies the same intuition to factuality with no external database: sample several responses, and score a sentence by whether the other samples agree with it. It beat grey-box baselines on sentence-level AUC-PR and passage-level factuality ranking.
- **Semantic entropy** ([Kuhn et al., 2023](https://arxiv.org/abs/2302.09664); [Farquhar et al., Nature 2024](https://www.nature.com/articles/s41586-024-07421-0)) clusters samples by bidirectional entailment, then computes entropy over the meaning clusters instead of exact strings. Across 30 task-model combinations it reached **AUROC 0.790**, versus **0.691** for naive entropy, **0.698** for P(True) and **0.687** for an embedding-regression baseline, using **10** samples. High entropy is a good reason to abstain, search or ask a human.

The failure mode is important: consistency catches *arbitrary* errors, not *systematic* ones. A model that confidently believes the same wrong fact every time will look perfectly consistent. Semantic entropy's authors say this explicitly - it detects confabulation, not all hallucination. Sampling also costs N generations, and clustering choices (entailment model, threshold) change the score.

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="One question is sampled five times. Four answers mean Tolkien, one means C. S. Lewis. After clustering by meaning, the Tolkien cluster has four samples and the other has one, so the semantic entropy is low but not zero: the answer is probably right, but worth checking.">
<defs><marker id="r358d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Sample, cluster, score</text>
<text class="s mono" x="20" y="48">Q: Who wrote "The Hobbit"?</text>
<rect class="bx" x="20" y="62" width="80" height="30" rx="4"/>
<text class="s mono" x="60" y="82" text-anchor="middle">Tolkien</text>
<rect class="bx" x="110" y="62" width="80" height="30" rx="4"/>
<text class="s mono" x="150" y="82" text-anchor="middle">Tolkien</text>
<rect class="bx" x="200" y="62" width="80" height="30" rx="4"/>
<text class="s mono" x="240" y="82" text-anchor="middle">J.R.R.T.</text>
<rect class="bx" x="290" y="62" width="80" height="30" rx="4"/>
<text class="s mono" x="330" y="82" text-anchor="middle">Tolkien</text>
<rect class="bxw" x="380" y="62" width="80" height="30" rx="4"/>
<text class="s mono" x="420" y="82" text-anchor="middle">C. S. L.</text>
<path class="ln" d="M60,92 L110,128" marker-end="url(#r358d)"/>
<path class="ln" d="M150,92 L140,128" marker-end="url(#r358d)"/>
<path class="ln" d="M240,92 L170,128" marker-end="url(#r358d)"/>
<path class="ln" d="M330,92 L200,128" marker-end="url(#r358d)"/>
<path class="ln" d="M420,92 L380,128" marker-end="url(#r358d)"/>
<rect class="bxo" x="40" y="132" width="230" height="46" rx="5"/>
<text class="s" x="155" y="151" text-anchor="middle">means "Tolkien"</text>
<text class="s ok" x="155" y="169" text-anchor="middle">4 samples</text>
<rect class="bxw" x="290" y="132" width="150" height="46" rx="5"/>
<text class="s" x="365" y="151" text-anchor="middle">means "Lewis"</text>
<text class="s wa" x="365" y="169" text-anchor="middle">1 sample</text>
<rect class="bx" x="40" y="204" width="400" height="24" rx="4"/>
<rect class="bxo" x="42" y="206" width="318" height="20" rx="3"/>
<rect class="bxw" x="362" y="206" width="76" height="20" rx="3"/>
<text class="s m" x="40" y="248">semantic entropy: low, but not zero</text>
<text class="s ok" x="40" y="274">answer, but check the rare cluster</text>
<text class="s m" x="40" y="298">Consistent wrongness is invisible to this check.</text>
</svg>
<figcaption>Agreement is evidence, not proof: cluster the samples by meaning, then treat disagreement as uncertainty.</figcaption>
</figure>

### Factuality benchmarks

Benchmarks measure different things, so pair them:

| Benchmark | What it measures | Why it is useful |
|---|---|---|
| [TruthfulQA](https://arxiv.org/abs/2109.07958) | truthfulness on misconception traps | 817 questions, human 94% vs best model 58% |
| [FActScore](https://arxiv.org/abs/2305.14251) | factual precision of long-form biographies | atomic facts supported by a knowledge source; ChatGPT 58% |
| [SimpleQA](https://arxiv.org/abs/2411.04368) | short fact-seeking QA | 4,326 questions, single indisputable answer, graded correct / incorrect / not attempted; GPT-4o under 40% |
| [HaluEval](https://arxiv.org/abs/2305.11747) | recognizing hallucinated text | generated plus human-annotated samples; ChatGPT fabricated unverifiable info in about 19.5% of responses |
| [RAGTruth](https://arxiv.org/abs/2401.00396) | word-level hallucination in RAG | ~18,000 responses, manual span annotations |
| [FreshQA](https://arxiv.org/abs/2310.03214) / [RealTimeQA](https://arxiv.org/abs/2207.13332) / [TimeQA](https://arxiv.org/abs/2108.06314) | time-sensitive and fast-changing facts | measure staleness, not just error |

[SimpleQA](https://openai.com/index/introducing-simpleqa/) is deliberately adversarial against GPT-4 answers, and its own authors estimate about a 3% inherent error rate in the labels. Benchmarks contaminate, saturate and get gamed; a benchmark score is not a deployment guarantee.

## Hallucination reduction

The syllabus item **10. Hallucination Reduction** is the practical half. Interventions stack in three layers: what the model knows, what it does while decoding, and what the system checks afterwards.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A clockwise loop: retrieve and narrow evidence, generate with citations, verify each claim, then revise or abstain. A side arrow from verify to a log box says failures become training data.">
<defs><marker id="r358e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Grounded verification loop</text>
<rect class="bxa" x="20" y="44" width="200" height="56" rx="5"/>
<text class="s" x="120" y="67" text-anchor="middle">1. retrieve &amp; narrow</text>
<text class="s m" x="120" y="86" text-anchor="middle">few passages, close to the question</text>
<rect class="bxa" x="260" y="44" width="200" height="56" rx="5"/>
<text class="s" x="360" y="67" text-anchor="middle">2. generate + cite</text>
<text class="s m" x="360" y="86" text-anchor="middle">one source per claim</text>
<rect class="bxa" x="260" y="150" width="200" height="56" rx="5"/>
<text class="s" x="360" y="173" text-anchor="middle">3. verify each claim</text>
<text class="s m" x="360" y="192" text-anchor="middle">NLI, search, code, unit test</text>
<rect class="bxa" x="20" y="150" width="200" height="56" rx="5"/>
<text class="s" x="120" y="173" text-anchor="middle">4. revise or abstain</text>
<text class="s m" x="120" y="192" text-anchor="middle">bounded retries, then "I don't know"</text>
<path class="ln" d="M220,72 H252" marker-end="url(#r358e)"/>
<path class="ln" d="M360,100 V142" marker-end="url(#r358e)"/>
<path class="ln" d="M260,178 H228" marker-end="url(#r358e)"/>
<path class="ln" d="M120,150 V108" marker-end="url(#r358e)"/>
<rect class="bx" x="290" y="248" width="170" height="48" rx="5"/>
<text class="s" x="375" y="269" text-anchor="middle">log the failures</text>
<text class="s m" x="375" y="287" text-anchor="middle">DPO, evals, new retrievers</text>
<path class="ln dash" d="M360,206 V240" marker-end="url(#r358e)"/>
</svg>
<figcaption>The loop only helps if verification is independent of generation; otherwise the same mistake is approved twice.</figcaption>
</figure>

### RAG narrowing

Retrieval adds non-parametric memory to a parametric model ([Lewis et al., 2020](https://arxiv.org/abs/2005.11401)), and a survey of the field splits it into naive, advanced and modular RAG ([Gao et al., 2024](https://arxiv.org/abs/2312.10997)). "Narrowing" means the context should be small, relevant and placed where the model actually attends:

- Retrieve broadly, then rerank and filter. A short evidence set beats a dump of twenty passages.
- Put evidence near the question. Lost in the Middle shows position matters.
- Ask for concise answers. FreshLLMs found verbosity increases hallucination.
- Let the model decide when to retrieve. [Self-RAG](https://arxiv.org/abs/2310.11511) trains reflection tokens for "retrieve?", "is it relevant?", "is it supported?", "is it useful?" and adaptively retrieves on demand.

RAG is not a cure. [RAGTruth](https://arxiv.org/abs/2401.00396) exists because RAG models still produce unsupported and contradictory claims against their own retrieved context. Retrieval can also return the wrong document, and models can prefer their parametric memory over the context. [Xie et al. (2024)](https://arxiv.org/abs/2305.13300) found models are surprisingly willing to follow coherent external evidence that conflicts with what they know, but show confirmation bias when the evidence mixes correct and conflicting pieces. Grounding is only as good as the retrieved premise.

### Citations and constrained decoding

Citations turn an answer into a set of checkable claims. [ALCE](https://arxiv.org/abs/2305.14627) is the benchmark, and its result is sobering: citation quality lags correctness, with full support missing half the time on ELI5. [WebGPT](https://arxiv.org/abs/2112.09332) showed the stronger version - browse, collect references while answering, and train with human feedback; its answers were preferred over human demonstrations 56% of the time and over the top Reddit answer 69% of the time.

**Constrained decoding** reduces the space of possible strings:

- Copy entity names, numbers and dates from the evidence instead of generating them token by token.
- Constrain structured output with a grammar or JSON schema.
- Use an allowed-entity list or a lexical constraint for names and codes.
- Contrast layers at decode time. [DoLa](https://arxiv.org/abs/2309.03883) contrasts late-layer and early-layer logits and improved LLaMA-family TruthfulQA by **12-17 absolute points** without retrieval or fine-tuning.

The trade-off: hard constraints can hurt fluency and coverage, and a model that is forced to cite *something* will happily cite the wrong passage. Always allow an explicit "no supporting evidence" option.

### Grounded verification loops

Generate, check, revise - but make the check depend on something other than the generator's opinion.

- [Chain-of-Verification](https://arxiv.org/abs/2309.11495) (CoVe): draft an answer, plan verification questions, answer them **independently** (so the draft does not bias the check), then write the final verified answer. It reduced hallucination on Wikidata lists, MultiSpanQA and long-form generation.
- [CRITIC](https://arxiv.org/abs/2305.11738): the model critiques its output with external tools (search engine, code interpreter, calculator) and revises. The lesson is that tool feedback, not self-talk, is what makes correction work.
- [SAFE](https://arxiv.org/abs/2403.18802): decompose a long answer into individual facts, send search queries for each, and judge support. It agreed with crowdsourced human annotators **72%** of the time, won **76%** of a 100-case disagreement sample, and was over **20x** cheaper than human annotation.
- [CoVe](https://arxiv.org/abs/2309.11495) and CRITIC both fail when the verifier is as wrong as the generator. Bound retries, keep the verifier's evidence, and surface the citations to the user.

### RLHF and carefulness

Post-training decides whether the model would rather guess or admit uncertainty.

- **Reward carefulness, not confidence.** Preference data that rewards a confident tone teaches sycophancy ([Sharma et al., 2023](https://arxiv.org/abs/2310.13548)). Reward supported answers and calibrated abstention instead.
- **Factuality-aware preference tuning.** [Tian et al. (2023)](https://arxiv.org/abs/2311.08401) build automatic preference pairs from retrieval or model confidence and train with DPO. At 7B, they report a **58%** reduction in factual error rate for biographies and **40%** for medical questions versus Llama-2-chat.
- **Edit specific facts.** [ROME](https://arxiv.org/abs/2202.05262) locates factual associations in mid-layer feed-forward blocks and edits them rank-one; [MEMIT](https://arxiv.org/abs/2210.07229) scales this to thousands of associations in GPT-J (6B) and GPT-NeoX (20B). Editing fixes a targeted fact, not the surrounding distribution, and can have side effects.
- **Intervene in activations.** [ITI](https://arxiv.org/abs/2306.03341) shifts a few attention-head directions at inference and raised Alpaca's TruthfulQA from **32.5%** to **65.1%**, with a measurable helpfulness trade-off.
- **Abstain with a score.** Semantic entropy gives a per-question uncertainty that can be used to refuse, search more, or ask a human. In the Nature paper, rejecting the highest-entropy questions improved accuracy on the rest.

A practical stack for a product: retrieve and narrow, answer with per-claim citations or abstain, verify claims with an independent checker, sample when the cost allows, log every failure, and feed the failures back into evaluation and preference tuning. No single layer is sufficient; the layers fail in different ways.

## Numbers that stuck

| Number | Meaning | Source |
|---|---|---|
| 58% vs 94% | best model vs human on TruthfulQA | [Lin et al.](https://arxiv.org/abs/2109.07958) |
| 58% | ChatGPT's FActScore on biographies | [Min et al.](https://arxiv.org/abs/2305.14251) |
| 4,326 / <40% | SimpleQA questions / GPT-4o accuracy | [OpenAI](https://openai.com/index/introducing-simpleqa/) |
| ~18,000 | annotated RAG responses in RAGTruth | [Niu et al.](https://arxiv.org/abs/2401.00396) |
| 0.790 vs 0.691 | semantic entropy vs naive entropy AUROC | [Farquhar et al.](https://www.nature.com/articles/s41586-024-07421-0) |
| 74.4% | SummaCConv balanced accuracy | [Laban et al.](https://arxiv.org/abs/2111.09525) |
| 400x | MiniCheck cost reduction at GPT-4-level accuracy | [Tang et al.](https://arxiv.org/abs/2404.10774) |
| 39% | average multi-turn performance drop | [Laban et al.](https://arxiv.org/abs/2505.06120) |
| 10x | less memorized text after deduplication | [Lee et al.](https://arxiv.org/abs/2107.06499) |

## Open problems

- **Evaluators hallucinate too.** LLM judges and NLI models make mistakes, especially on numbers, dates, entities and long evidence. Human spot checks are still needed.
- **Groundedness is not truth.** A perfectly grounded answer over a bad document is still wrong. Systems need both a support check and a knowledge check.
- **Consistent errors are invisible to consistency checks.** Confident, repeatable wrongness needs external evidence or training fixes.
- **Benchmarks saturate and leak.** SimpleQA was built to be hard now; the next benchmark will be needed soon. Contamination inflates scores.
- **Multilingual, multimodal, agentic.** Each adds a new evidence type (image, tool result, another language) and new ways to hallucinate.
- **Citations can be fabricated.** A citation is only useful if it is checked; ALCE shows how far current systems are from complete support.
- **Reasoning traces may not be faithful.** A chain of thought that reads well is not proof that the answer came from it; treat the trace as another generated claim.

## Sources

Primary sources read for this note (all links above): Maynez et al. 2020; Ji et al. 2023; Huang et al. 2024; Lin et al. 2022 (TruthfulQA); Min et al. 2023 (FActScore); Wei et al. 2024 (SimpleQA); Li et al. 2023 (HaluEval); Niu et al. 2024 (RAGTruth); Manakul et al. 2023 (SelfCheckGPT); Kuhn et al. 2023 and Farquhar et al. 2024 (semantic entropy); Wang et al. 2023 (self-consistency); Laban et al. 2022 (SummaC); Zha et al. 2023 (AlignScore); Tang et al. 2024 (MiniCheck); Ravi et al. 2024 (Lynx); Es et al. 2024 (RAGAS); Saad-Falcon et al. 2024 (ARES); Rashkin et al. 2022 (AIS); Honovich et al. 2021 (Q²); Pagnoni et al. 2021 (FRANK); Gao et al. 2023 (ALCE); Nakano et al. 2022 (WebGPT); Asai et al. 2024 (Self-RAG); Dhuliawala et al. 2023 (CoVe); Gou et al. 2024 (CRITIC); Wei et al. 2024 (SAFE); Tian et al. 2023 (factuality DPO); Meng et al. 2022/2023 (ROME, MEMIT); Li et al. 2023 (ITI); Chuang et al. 2024 (DoLa); Bengio et al. 2015 (scheduled sampling); Huang et al. 2024 (cannot self-correct); Kasai et al. 2023 (RealTimeQA); Vu et al. 2023 (FreshLLMs); Chen et al. 2021 (TimeQA); Kandpal et al. 2023 (long-tail); Lee et al. 2022 (dedup); Sharma et al. 2023 (sycophancy); Liu et al. 2024 (Lost in the Middle); Xie et al. 2024 (knowledge conflicts); Laban et al. 2025 (multi-turn); Lewis et al. 2020 and Gao et al. 2024 (RAG); Vectara HHEM-2.1-Open model card.
