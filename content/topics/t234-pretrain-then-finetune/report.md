# 234 — The pretrain-then-finetune paradigm

**Part:** 06 Sequence Models & Transformers
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The two-stage recipe that replaced task-specific NLP models: first train one large network on a broad, unlabeled corpus with a self-supervised objective (the *pretraining* stage), then adapt that network to a specific task with a much smaller labeled dataset (the *fine-tuning* stage). The single fact underneath it: a good proxy task forces the model to represent the structure that downstream tasks need, so the expensive part is paid once and reused many times. The idea runs from 2015 semi-supervised sequence learning through 2018's trio (ELMo, GPT-1, BERT) and ULMFiT, into 2019's objective zoo (XLNet, RoBERTa, T5, BART, ELECTRA), 2020's few-shot turn (GPT-3), the 2021 name *foundation model*, and the 2022-onward split between prompting, post-training and the "emergent abilities" debate. The pretraining objective is always a denoising objective: hide part of a sequence, predict it from the rest. What changes is *which part* is hidden and *what is allowed to see it*.

## Why pretraining is necessary

Supervised learning is bottlenecked by labels. A sentiment dataset has maybe 10^4–10^5 examples; a corpus of raw text has 10^12–10^13 tokens. Pretraining converts the abundant resource into the scarce one: it learns from text alone, then fine-tuning spends a small label budget on top.

- **Dense supervision, free labels.** A causal language model computes a loss at every position, so a 1T-token corpus yields on the order of 1T training signals per epoch. Masked language modeling uses only the selected 15%, still ~150B signals. A 10k-example classifier yields 10k signals.
- **One body, many heads.** The pretrained weights are task-agnostic; only the head and a small amount of adaptation are task-specific. GPT-1's pretraining took about a month on 8 GPUs (0.96 petaflop-days), but fine-tuning on a downstream task took hours on far less hardware (Radford et al., 2018). BERT-large fine-tuned in about an hour on one Cloud TPU for many GLUE tasks.
- **The transfer is measurable.** ULMFiT matched training from scratch on 100× more data using only 100 labeled examples, and cut error 18–24% on six classification tasks (Howard & Ruder, 2018). Scaling Laws for Transfer quantify the same thing: pretraining effectively multiplies the fine-tuning dataset size, with the benefit following a power law in parameters and fine-tuning data (Hernandez et al., 2021).
- **The learning-theory view.** Pretraining selects a hypothesis-space bias from a family of tasks; fine-tuning selects a hypothesis inside that space. Baxter's bias-learning model is the formal version: a bias learned over sufficiently many tasks generalizes to unseen tasks from the same environment (Baxter, 2000, via Ruder's 2018 essay).

The necessity is conditional, not absolute. Pretraining helps when the pretraining distribution overlaps the deployment distribution; when it does not, the usual fix is continued or domain-adaptive pretraining (Gururangan et al., 2020). And at large enough scale, adaptation may not be fine-tuning at all: GPT-2 and GPT-3 showed that prompting can substitute for weight updates on many tasks (Radford et al., 2019; Brown et al., 2020).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A timeline of the pretrain-then-finetune paradigm: static word vectors in 2013, semi-supervised sequence learning in 2015, the Transformer in 2017, ULMFiT, ELMo, GPT-1 and BERT in 2018, the objective zoo in 2019, GPT-3 in 2020, foundation models and FLAN in 2021, Chinchilla, InstructGPT, UL2 and emergent abilities in 2022, the mirage critique and GPT-4 in 2023, and ModernBERT and open-weight reasoning models in 2024 to 2026.">
<text class="h" x="20" y="22">From word vectors to foundation models</text>
<line class="gr" x1="64" y1="40" x2="64" y2="282"/>
<circle class="fa" cx="64" cy="50" r="4"/>
<text class="s mono ac" x="20" y="55">2013</text>
<text class="s" x="82" y="55">word2vec, GloVe: static vectors, first layer only</text>
<circle class="fa" cx="64" cy="78" r="4"/>
<text class="s mono ac" x="20" y="83">2015</text>
<text class="s" x="82" y="83">semi-supervised sequence learning: pretrain LSTM, fine-tune</text>
<circle class="fa" cx="64" cy="106" r="4"/>
<text class="s mono ac" x="20" y="111">2017</text>
<text class="s" x="82" y="111">Transformer: one block, three possible masks</text>
<circle class="fa" cx="64" cy="134" r="4"/>
<text class="s mono ac" x="20" y="139">2018</text>
<text class="s" x="82" y="139">ULMFiT, ELMo, GPT-1, BERT: the paradigm lands</text>
<circle class="fa" cx="64" cy="162" r="4"/>
<text class="s mono ac" x="20" y="167">2019</text>
<text class="s" x="82" y="167">GPT-2, RoBERTa, XLNet, T5, BART, ELECTRA: objectives fan out</text>
<circle class="fa" cx="64" cy="190" r="4"/>
<text class="s mono ac" x="20" y="195">2020</text>
<text class="s" x="82" y="195">GPT-3: few-shot prompting, no gradient updates</text>
<circle class="fa" cx="64" cy="218" r="4"/>
<text class="s mono ac" x="20" y="223">2021</text>
<text class="s" x="82" y="223">foundation models; FLAN and T0: instruction tuning</text>
<circle class="fa" cx="64" cy="246" r="4"/>
<text class="s mono ac" x="20" y="251">2022</text>
<text class="s" x="82" y="251">Chinchilla, InstructGPT, UL2, emergent abilities</text>
<circle class="fa" cx="64" cy="274" r="4"/>
<text class="s mono ac" x="20" y="279">2023+</text>
<text class="s" x="82" y="279">mirage critique, GPT-4, ModernBERT, reasoning models</text>
</svg>
<figcaption>The paradigm did not arrive in one paper: the recipe, the objectives, the scale and the critique each landed in a different year.</figcaption>
</figure>

## Pretraining objectives: one family, many masks

Write a sequence as x = (x₁, …, x_T). Every objective in this section is an instance of

**L(θ) = − Σ_{i ∈ M} log p_θ(x_i | x_{C(i)})**

where M is the set of positions that get a loss and C(i) is the context visible to position i. The mask defines C; the choice of M defines the objective; the two together define what the model can learn.

| Objective | Predicts (M) | Sees (C) | Canonical model |
|---|---|---|---|
| Causal language modeling | every position | only the past | GPT, LLaMA |
| Masked language modeling | random 15% | everything else | BERT, RoBERTa |
| Prefix language modeling | positions after a prefix | full prefix + past | UniLM |
| Span corruption / denoising | contiguous spans | corrupted input (encoder), past (decoder) | T5, BART, mBART |
| Permutation LM | every position in a random order | all positions, permuted order | XLNet |
| Replaced token detection | every position (binary) | all positions, corrupted | ELECTRA |
| Mixture of denoisers | mixed | mixed | UL2 |
| Autoregressive blank infilling | spans, in any order | bidirectional context | GLM |

Three consequences worth carrying:

1. **All of these are denoising.** Corrupt a sequence, then predict the corrupted part from what remains. T5 makes this explicit by casting every task as text-to-text, and UL2 goes further by interpolating between objectives and showing they can be cast as one another (Raffel et al., 2020; Tay et al., 2022).
2. **The mask is the model family.** Bidirectional context permits masked prediction but not natural left-to-right generation; causal context permits generation but cannot condition on the right side; encoder-decoder gets both by splitting the work between two stacks. The architecture is just the mask made permanent.
3. **Objectives trade compute for signal.** MLM puts loss on only 15% of tokens, so it wastes the other 85% as context. ELECTRA makes the loss dense by turning prediction into binary detection at every position. XLNet points out BERT's pretrain–finetune discrepancy: `[MASK]` appears in pretraining but never at inference, and masked positions are predicted independently rather than jointly.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Three rows over the sentence the cat sat on the mat. Causal predicts mat from the five tokens before it. Masked predicts sat from both sides. Span corruption replaces sat with a sentinel and asks the model to reconstruct the span.">
<text class="h" x="20" y="22">Same sentence, three objectives</text>
<text class="s mono m" x="20" y="49">causal</text>
<rect class="bx" x="88" y="32" width="50" height="26" rx="3"/><text class="s mono" x="113" y="50" text-anchor="middle">the</text>
<rect class="bx" x="142" y="32" width="50" height="26" rx="3"/><text class="s mono" x="167" y="50" text-anchor="middle">cat</text>
<rect class="bx" x="196" y="32" width="50" height="26" rx="3"/><text class="s mono" x="221" y="50" text-anchor="middle">sat</text>
<rect class="bx" x="250" y="32" width="50" height="26" rx="3"/><text class="s mono" x="275" y="50" text-anchor="middle">on</text>
<rect class="bx" x="304" y="32" width="50" height="26" rx="3"/><text class="s mono" x="329" y="50" text-anchor="middle">the</text>
<rect class="bxa" x="358" y="32" width="50" height="26" rx="3"/><text class="s mono" x="383" y="50" text-anchor="middle">mat</text>
<text class="s ok" x="414" y="50">← predict</text>
<text class="s m" x="88" y="75">only the left side is visible</text>
<text class="s mono m" x="20" y="105">masked</text>
<rect class="bx" x="88" y="88" width="50" height="26" rx="3"/><text class="s mono" x="113" y="106" text-anchor="middle">the</text>
<rect class="bx" x="142" y="88" width="50" height="26" rx="3"/><text class="s mono" x="167" y="106" text-anchor="middle">cat</text>
<rect class="bxa" x="196" y="88" width="50" height="26" rx="3"/><text class="s mono" x="221" y="106" text-anchor="middle">[M]</text>
<rect class="bx" x="250" y="88" width="50" height="26" rx="3"/><text class="s mono" x="275" y="106" text-anchor="middle">on</text>
<rect class="bx" x="304" y="88" width="50" height="26" rx="3"/><text class="s mono" x="329" y="106" text-anchor="middle">the</text>
<rect class="bx" x="358" y="88" width="50" height="26" rx="3"/><text class="s mono" x="383" y="106" text-anchor="middle">mat</text>
<text class="s ok" x="414" y="106">← "sat"</text>
<text class="s m" x="88" y="131">both sides are visible</text>
<text class="s mono m" x="20" y="161">span</text>
<rect class="bx" x="88" y="144" width="50" height="26" rx="3"/><text class="s mono" x="113" y="162" text-anchor="middle">the</text>
<rect class="bx" x="142" y="144" width="50" height="26" rx="3"/><text class="s mono" x="167" y="162" text-anchor="middle">cat</text>
<rect class="bxa" x="196" y="144" width="50" height="26" rx="3"/><text class="s mono" x="221" y="162" text-anchor="middle">&lt;X&gt;</text>
<rect class="bx" x="250" y="144" width="50" height="26" rx="3"/><text class="s mono" x="275" y="162" text-anchor="middle">on</text>
<rect class="bx" x="304" y="144" width="50" height="26" rx="3"/><text class="s mono" x="329" y="162" text-anchor="middle">the</text>
<rect class="bx" x="358" y="144" width="50" height="26" rx="3"/><text class="s mono" x="383" y="162" text-anchor="middle">mat</text>
<text class="s ok" x="414" y="162">← "sat"</text>
<text class="s m" x="88" y="187">encoder reads the input, decoder writes the span</text>
<text class="s m" x="20" y="210">same Transformer body; only the mask and the loss change</text>
</svg>
<figcaption>Three ways to hide part of one sentence: the hidden part is always predicted from the visible part, but the visible part differs.</figcaption>
</figure>

## ELMo, BERT, GPT: three ways to consume a pretrained model

The 2018 papers differ less in what they pretrain than in how they *attach* the result to a task.

- **ELMo: frozen features.** A two-layer bidirectional LSTM is trained as a forward and a backward language model. For a downstream task, the pretrained weights stay frozen; the task model consumes a learned weighted sum of the layer states as contextual embeddings. The task architecture is still custom. This is the *feature-based* route, and it won the NAACL 2018 outstanding paper award (Peters et al., 2018).
- **ULMFiT: fine-tune everything, carefully.** Pretrain an LSTM language model on a general corpus, fine-tune it on the target corpus, then fine-tune a classifier. Its three tricks (discriminative learning rates, slanted triangular schedule, gradual unfreezing) made full fine-tuning work and became folk knowledge for every later model (Howard & Ruder, 2018).
- **GPT-1: a decoder plus a task head.** Pretrain a 12-layer decoder with next-token prediction on BooksCorpus, then fine-tune with task-specific input transformations and a small head. It set state of the art on 9 of 12 tasks at 117M parameters (Radford et al., 2018).
- **BERT: an encoder plus a task head.** Pretrain with masked LM and next-sentence prediction, then fine-tune one extra output layer for eleven tasks. At 110M (base) and 340M (large) parameters it pushed GLUE to 80.5 (Devlin et al., 2018).

The axis that matters is **how much of the pretrained network moves**: nothing (ELMo, linear probes), a little (adapters, LoRA, BitFit), everything (BERT/GPT fine-tuning), or nothing but the prompt (GPT-2/GPT-3 in-context learning). The field has walked the whole axis.

## The Fork in the Road

The fork is the attention mask. Once you choose what a token may see, the rest follows:

| Choice | What it buys | What it costs | Family |
|---|---|---|---|
| Bidirectional (full mask) | Rich representations from both sides; best for understanding and embeddings | Cannot generate left-to-right | Encoder-only (BERT) |
| Causal (lower-triangular mask) | Matches generation; one objective for every task; scales simply | Cannot condition on the right side; weaker for some understanding tasks | Decoder-only (GPT) |
| Bidirectional encoder + causal decoder | Reads the input fully, writes the output autoregressively | Two stacks; harder to scale; cross-attention plumbing | Encoder-decoder (T5, BART) |
| Prefix bidirectional, suffix causal | A middle point; prompt/prefix can be read both ways | Less standard; the prefix boundary is a hyperparameter | Prefix LM (UniLM) |

The historical swing: 2018–2019 was a two-paradigm race (BERT for understanding, GPT for generation), 2020 onward tilted decoder-only as GPT-style models proved they could do understanding via prompting, and encoders retained the latency/cost/embedding niche. T5 is the reminder that the fork is not just two prongs: encoder-decoder with span corruption is a third, and it is the most natural fit for translation and summarization.

## A Tiny Language for a Big Idea

Take the five movie reviews from the long read in this section, including the ambiguous words: "dark" in "The movie was dark but the ending was bright" versus "The dark theater made the movie feel immersive"; "bright" in a literal versus evaluative sense.

```
Review 1: "The movie was dark but the ending was bright"     → mixed
Review 2: "The acting felt flat and lifeless"                 → negative
Review 3: "A bright and moving performance"                   → positive
Review 4: "The dark theater made the movie feel immersive"    → positive
Review 5: "Flat acting ruined an otherwise bright script"     → negative
```

A static embedding gives "dark" one vector in both reviews. Every pretraining objective above forces something better, because the word must be predicted from, or used to predict, its neighbors:

- **Causal:** given "The movie was dark but the ending was", predict "bright".
- **Masked:** given "The movie was dark but the [M] was bright", predict "ending".
- **Span:** given "The movie was dark but &lt;X&gt; was bright", predict "the ending".

Each objective requires the representation of "dark" to encode something about the sentence it sits in. That is the whole "big idea": meaning is a function of context, and the proxy task is what forces the function to be learned.

Now count the signals. Five reviews at about nine tokens each is ~45 tokens. Causal pretraining gives ~45 predictions per epoch; MLM at 15% gives ~7. Fine-tuning on the five labels gives 5. The pretraining signal is denser and can be repeated over billions of tokens; the fine-tuning signal is sparse and expensive. The paradigm is a machine for converting the first into the second.

## From pretrained model to foundation model

"Foundation model" is the 2021 name for the thing the paradigm produces: a model "trained on broad data at scale and adaptable to a wide range of downstream tasks" (Bommasani et al., 2021). The report adds two properties that matter more than the definition:

- **Emergence:** behaviors that appear at scale and were not explicitly trained for.
- **Homogenization:** one model becomes the base of many systems, so its biases and defects are inherited everywhere downstream.

The scale ladder that made the name necessary: GPT-1 117M (2018) → BERT-large 340M (2018) → GPT-2 1.5B (2019) → T5 11B (2019) → GPT-3 175B (2020) → PaLM 540B (2022) → GPT-4 (2023, size undisclosed).

Two corrections to the naive "bigger is better" story:

- **Chinchilla (2022):** for a fixed compute budget, parameters and tokens should be scaled together, roughly 20 tokens per parameter. GPT-3 (175B, ~300B tokens) was undertrained by that rule; Chinchilla (70B, 1.4T tokens) beat the 280B Gopher with the same compute (Hoffmann et al., 2022).
- **Post-training:** the modern pipeline is pretrain → supervised fine-tuning → preference optimization. InstructGPT's 1.3B model was preferred by humans over 175B GPT-3 after this stage, which is the strongest evidence that "pretrain-then-finetune" is not one step but a family of adaptation steps (Ouyang et al., 2022).

## Emergent capabilities

Wei et al. (2022) define an ability as *emergent* if it "is not present in smaller models but is present in larger models", so it cannot be predicted by extrapolating smaller-model performance. Examples they discuss: arithmetic, chain-of-thought reasoning, instruction following, and in-context learning. The PaLM paper reports "discontinuous improvements" on a number of BIG-bench tasks. The practical claim is that scaling is not just gradual improvement; it crosses thresholds.

The critique is as important as the claim. Schaeffer, Miranda and Koyejo (2023) argue that the apparent discontinuity is often an artifact of the metric: exact-match accuracy is all-or-nothing, so a smooth improvement in token-level likelihood looks like a step when the model finally gets the whole answer right. Switch to a continuous metric and the curve is smooth. They test this in three ways: on InstructGPT/GPT-3 tasks, in a meta-analysis of BIG-bench, and by *creating* apparent emergence in vision tasks just by choosing a nonlinear metric. Their conclusion: "alleged emergent abilities evaporate with different metrics or with better statistics".

Where does that leave a practitioner? Both sides can be true. A capability can be continuous in loss and discontinuous in usability: a model that gets 90% of a reasoning chain right produces a wrong answer, so the *task* metric really does jump. The honest claim is not "emergence is real" or "emergence is a mirage" but "report the metric, the scale range and more than one metric, and do not extrapolate a curve you have only measured on one side of the jump".

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Two panels over the same model scale range. On the left, exact-match accuracy stays near zero and then jumps sharply at one scale. On the right, token log-likelihood rises smoothly across the whole range. The same models look emergent or gradual depending on the metric.">
<text class="h" x="130" y="22" text-anchor="middle">exact match</text>
<text class="h" x="360" y="22" text-anchor="middle">token log-likelihood</text>
<line class="ln" x1="40" y1="170" x2="220" y2="170"/>
<line class="ln" x1="40" y1="170" x2="40" y2="45"/>
<text class="s m" x="130" y="192" text-anchor="middle">model scale (log)</text>
<text class="s m" x="18" y="110" transform="rotate(-90 18 110)" text-anchor="middle">accuracy</text>
<path class="la" d="M40,168 H130 L150,160 L162,90 L172,52 L220,48"/>
<circle class="fa" cx="162" cy="90" r="3"/>
<text class="s wa" x="166" y="120">looks like a jump</text>
<line class="ln" x1="270" y1="170" x2="450" y2="170"/>
<line class="ln" x1="270" y1="170" x2="270" y2="45"/>
<text class="s m" x="360" y="192" text-anchor="middle">model scale (log)</text>
<text class="s m" x="248" y="110" transform="rotate(-90 248 110)" text-anchor="middle">likelihood</text>
<path class="lo" d="M270,164 Q310,150 340,128 T400,92 T450,70"/>
<text class="s ok" x="330" y="112">the same models, smooth</text>
<text class="s m" x="20" y="218">the metric decides whether a continuous improvement looks like a phase transition</text>
</svg>
<figcaption>Schaeffer et al.'s point in one picture: all-or-nothing metrics can manufacture a jump that a continuous metric does not show.</figcaption>
</figure>

## Practitioner mental models

1. **Prior plus evidence.** Pretraining is a prior over language; fine-tuning is the likelihood of task data. With 1k labels the prior dominates, with 1M the task data does. Choose the amount of adaptation to match the second number.
2. **One body, many heads.** Share the trunk, specialize the head. If two tasks need different output structures, that is a head change, not a new model.
3. **Adaptation is a dial, not a switch.** Prompt (0 weights) → frozen features → linear probe → adapters/LoRA (a few %) → full fine-tune (100%). More labels and more distribution shift push you right; latency and multi-task serving push you left.
4. **Small learning rate, short schedule.** Full fine-tuning typically uses 2e-5 to 5e-5 for a few epochs. A large rate overwrites pretrained features (catastrophic forgetting); a tiny rate barely adapts.
5. **Pretraining compresses, fine-tuning edits.** The base model holds knowledge and language; the fine-tune holds the task. Do not expect a small fine-tune to add knowledge the base never saw.
6. **Base model is not an assistant.** A base model is a next-token engine. Instruction tuning and preference tuning turn it into a chat model. Evaluate the stage you actually deploy.
7. **Budget in tokens and labels.** Pretraining is ~20 tokens per parameter for compute-optimal training; SFT is 10^3–10^6 examples; preference tuning is 10^4–10^5 comparisons. These are different currencies.
8. **Metric first, claim second.** Emergence, SOTA and "capability" are statements about a metric. Report which one.

## Open questions

- Why does next-token prediction transfer so broadly? The compression view (predicting well means modeling the data-generating structure) is plausible but not a proof.
- How much of "emergence" is metric artifact, and how much is a genuine threshold in usability?
- Will pretraining data run out, and does synthetic data or repeated epochs substitute for fresh tokens?
- Can fine-tuning add knowledge, or only surface what pretraining stored? Parameter-efficient tuning results (BitFit: bias terms alone are competitive) suggest much of adaptation is about *eliciting* rather than *learning*.
- Continual learning: how do you adapt without forgetting, and without retraining from scratch?
- Evaluation: contamination, benchmark overfitting, and the gap between benchmark scores and deployment behavior.

## Sources

- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, 2018. https://arxiv.org/abs/1810.04805
- Peters et al., *Deep contextualized word representations* (ELMo), 2018. https://arxiv.org/abs/1802.05365
- Radford et al., *Improving Language Understanding by Generative Pre-Training* (GPT-1), 2018. https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3), 2020. https://arxiv.org/abs/2005.14165
- Howard & Ruder, *Universal Language Model Fine-tuning for Text Classification* (ULMFiT), 2018. https://arxiv.org/abs/1801.06146
- Dai & Le, *Semi-supervised Sequence Learning*, 2015. https://arxiv.org/abs/1511.01432
- Vaswani et al., *Attention Is All You Need*, 2017. https://arxiv.org/abs/1706.03762
- Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5), 2019. https://arxiv.org/abs/1910.10683
- Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach*, 2019. https://arxiv.org/abs/1907.11692
- Lan et al., *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations*, 2019. https://arxiv.org/abs/1909.11942
- He et al., *DeBERTa: Decoding-enhanced BERT with Disentangled Attention*, 2020. https://arxiv.org/abs/2006.03654
- Clark et al., *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*, 2020. https://arxiv.org/abs/2003.10555
- Yang et al., *XLNet: Generalized Autoregressive Pretraining for Language Understanding*, 2019. https://arxiv.org/abs/1906.08237
- Dong et al., *Unified Language Model Pre-training for Natural Language Understanding and Generation* (UniLM), 2019. https://arxiv.org/abs/1905.03197
- Lewis et al., *BART: Denoising Sequence-to-Sequence Pre-training*, 2019. https://arxiv.org/abs/1910.13461
- Liu et al., *Multilingual Denoising Pre-training for Neural Machine Translation* (mBART), 2020. https://arxiv.org/abs/2001.08210
- Tay et al., *UL2: Unifying Language Learning Paradigms*, 2022. https://arxiv.org/abs/2205.05131
- Du et al., *GLM: General Language Model Pretraining with Autoregressive Blank Infilling*, 2021. https://arxiv.org/abs/2103.10360
- Joshi et al., *SpanBERT: Improving Pre-training by Representing and Predicting Spans*, 2019. https://arxiv.org/abs/1907.10529
- Warner et al., *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder* (ModernBERT), 2024. https://arxiv.org/abs/2412.13663
- Bommasani et al., *On the Opportunities and Risks of Foundation Models*, 2021. https://arxiv.org/abs/2108.07258
- Wei et al., *Emergent Abilities of Large Language Models*, 2022. https://arxiv.org/abs/2206.07682
- Schaeffer, Miranda & Koyejo, *Are Emergent Abilities of Large Language Models a Mirage?*, 2023. https://arxiv.org/abs/2304.15004
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla), 2022. https://arxiv.org/abs/2203.15556
- Kaplan et al., *Scaling Laws for Neural Language Models*, 2020. https://arxiv.org/abs/2001.08361
- Hernandez et al., *Scaling Laws for Transfer*, 2021. https://arxiv.org/abs/2102.01293
- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT), 2022. https://arxiv.org/abs/2203.02155
- Wei et al., *Finetuned Language Models Are Zero-Shot Learners* (FLAN), 2021. https://arxiv.org/abs/2109.01652
- Sanh et al., *Multitask Prompted Training Enables Zero-Shot Task Generalization* (T0), 2021. https://arxiv.org/abs/2110.08207
- Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (adapters), 2019. https://arxiv.org/abs/1902.00751
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. https://arxiv.org/abs/2106.09685
- Zaken et al., *BitFit: Simple Parameter-efficient Fine-tuning*, 2021. https://arxiv.org/abs/2106.10199
- Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*, 2022. https://arxiv.org/abs/2204.02311
- Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, 2023. https://arxiv.org/abs/2302.13971
- OpenAI, *GPT-4 Technical Report*, 2023. https://arxiv.org/abs/2303.08774
- Ruder, *NLP's ImageNet moment has arrived*, The Gradient, 2018. https://thegradient.pub/nlp-imagenet/
- Alammar, *The Illustrated BERT, ELMo, and co.*, 2018. https://jalammar.github.io/illustrated-bert/
- Alammar, *The Illustrated GPT-2*, 2019. https://jalammar.github.io/illustrated-gpt2/
- OpenAI, *Improving language understanding with unsupervised learning*, 2018. https://openai.com/index/language-unsupervised/
- OpenAI, *Better language models and their implications*, 2019. https://openai.com/index/better-language-models/
- Long read in this section: *BERT & GPT: The Two Paradigms*, content/book/ch10/04-bert-gpt-the-two-paradigms.md
