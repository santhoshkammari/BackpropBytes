# 334 — Supervised Finetuning and Instruction Tuning

**Part:** 09 Large Language Models
**Section:** Post-Training — From Base Model to Aligned Assistant

## What this note covers

Pretraining leaves a model that is very good at one thing: continuing text. This note is about the
next step, where we teach it to *answer*: supervised fine-tuning (SFT) on instruction/response
pairs, the shift from pretraining data to instruction data, the multi-task version of the idea
(FLAN, T0, Super-NaturalInstructions), the cheap synthetic datasets that democratized it
(Self-Instruct, Alpaca, ShareGPT), and the long argument about whether data quality or data
quantity matters more.

The one-sentence version: **SFT does not add knowledge; it selects and formats the behavior the
pretrained model already contains, using a small, expensive, carefully shaped dataset.**

---

## 1. The fluency gap

A pretrained decoder is trained on one objective:

```
L_pretrain(θ) = − Σ_t log p_θ(x_t | x_<t)
```

Every document in the corpus is both input and target. The model learns to continue any prefix:
a news article, a Python file, a Stack Exchange thread, a half-finished sentence. That is a
surprisingly strong skill. It is also not the skill a user wants.

Give a base model a question and it treats the question as a *prefix of a document*. Sometimes the
document that follows is an answer. Often it is a list of more questions, a quiz, an essay that
starts by restating the prompt, or a dialogue between two invented characters. The model is fluent
the whole time. Fluency is the problem: the continuation is always plausible, and "plausible" is
not "responsive".

InstructGPT states the gap directly: *"Making language models bigger does not inherently make them
better at following a user's intent. For example, large language models can generate outputs that
are untruthful, toxic, or simply not helpful to the user. In other words, these models are not
aligned with their users."* [S1]

Three ways to close the gap:

| Approach | What changes | Cost | Limit |
|---|---|---|---|
| Prompting / few-shot | Nothing; examples go in the context | Cheap, no training | Eats context, brittle to wording, no new behavior |
| SFT | Weights, on demonstrations | One small training run | Imitates examples; no preference signal |
| Preference tuning (RLHF, DPO) | Weights, on comparisons | Expensive, unstable | Comes after SFT; see the next topic |

<figure class="dg">
<svg viewBox="0 0 480 238" role="img" aria-label="Two panels with the same prompt. The base model continues the document with facts about other countries. The SFT model answers the question and emits an end-of-turn token.">
<defs><marker id="p334d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same prompt, two behaviors</text>
<text class="s m" x="20" y="46">Base model: continue the document</text>
<rect class="bx" x="20" y="54" width="150" height="48" rx="5"/>
<text class="s mono" x="95" y="84" text-anchor="middle">Capital of France?</text>
<path class="ln" d="M170,78 H206" marker-end="url(#p334d1)"/>
<rect class="bxw" x="210" y="54" width="260" height="48" rx="5"/>
<text class="s mono" x="340" y="74" text-anchor="middle">…of Spain is Madrid.</text>
<text class="s mono" x="340" y="92" text-anchor="middle">…of Italy is Rome.</text>
<text class="s wa" x="20" y="120">fluent, but may never answer</text>
<text class="s m" x="20" y="150">SFT: answer the user</text>
<rect class="bx" x="20" y="158" width="150" height="48" rx="5"/>
<text class="s mono" x="95" y="188" text-anchor="middle">Capital of France?</text>
<path class="la" d="M170,182 H206" marker-end="url(#p334d1)"/>
<rect class="bxo" x="210" y="158" width="260" height="48" rx="5"/>
<text class="s mono" x="340" y="178" text-anchor="middle">The capital of France is Paris.</text>
<text class="s mono" x="340" y="196" text-anchor="middle">⟨end of turn⟩</text>
<text class="s ok" x="20" y="226">answers once, then stops</text>
</svg>
<figcaption>The base model continues the text; the tuned model answers the request and emits a stop token. Same weights class, different behavior.</figcaption>
</figure>

Why does a little SFT go so far? The **Superficial Alignment Hypothesis** of LIMA: *"A model's
knowledge and capabilities are learnt almost entirely during pretraining, while alignment teaches
it which subdistribution of formats should be used when interacting with users."* [S6] If that is
right, SFT is closer to *style transfer with a stop button* than to learning. The base model can
already answer; SFT shows it the shape of an answer and when to stop.

That hypothesis also predicts its own limits: SFT can expose bad knowledge as easily as good
knowledge, and it cannot teach the model which of two fluent answers a human would prefer. That is
why the post-training pipeline continues with preference optimization.

---

## 2. Supervised fine-tuning (SFT)

### 2.1 The objective

SFT is next-token prediction on a different dataset. Given a prompt `x` and a demonstrated
response `y = (y_1 … y_T)`, with the prompt tokens held fixed:

```
L_SFT(θ) = − Σ_{t=1..T} log p_θ(y_t | x, y_<t)
```

It is the same cross-entropy as pretraining, with two changes: the data distribution, and
**which tokens are in the sum**. In practice the prompt is part of the input sequence but its
tokens are masked out of the loss (labels set to `-100` in PyTorch / Hugging Face). Vicuna's
recipe says it plainly: *"we adjust the training loss to account for multi-turn conversations and
compute the fine-tuning loss solely on the chatbot's output."* [S7]

Why mask? If you score the user's own prompt, you teach the model to generate user messages, and
you dilute the gradient on the answer. In multi-turn data the effect is large: most tokens are
user tokens.

### 2.2 The mechanics

A single training example is a token sequence assembled from a chat template:

```
<s> [user] Explain overfitting to a ten-year-old. </s>
<s> [assistant] Overfitting is memorizing the practice test… </s>
```

The role markers (`[user]`, `[assistant]`) are ordinary tokens the tokenizer knows; the turn
separator is usually a special token (LIMA uses a dedicated end-of-turn token rather than the
pretraining EOS, *"to avoid conflation with any other meaning that the pretrained model may have
imbued into the preexisting EOS token"* [S6]). Hugging Face's chat-template docs put the point
bluntly: *"All causal LMs, whether chat-trained or not, continue a sequence of tokens… The chat is
still just a sequence of tokens"* [S15].

Labels for the same example, after masking:

```
tokens: <s> [user] Explain overfitting to a ten-year-old. </s> <s> [assistant] Overfitting is …
labels: -100 -100   -100    -100        -100        -100  -100 -100     -100     Overfitting is …
```

The model shifts logits left by one: the logit at position `t−1` is scored against the label at
`t`. So the assistant header predicts the first answer token, and the final answer token predicts
`</s>`.

```python
import torch.nn.functional as F

def sft_loss(logits, labels):          # labels: prompt/header = -100
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
```

Other common choices: pack several short examples into one sequence (with block-diagonal
attention or just document boundaries), truncate to a max length, shuffle the mixture each epoch,
and keep a small held-out set for early stopping.

### 2.3 What the numbers look like

| Recipe | Base | Data | Compute | Result |
|---|---|---|---|---|
| InstructGPT SFT [S1] | GPT-3 | ~13k prompts | 16 epochs, dropout 0.2 | Starting point for RLHF |
| Alpaca [S10] | LLaMA 7B | 52k synthetic | 3 h on 8×A100-80GB, <$100 | Tied with text-davinci-003 in a blind pairwise study (90 vs 89 wins) |
| Vicuna [S7] | LLaMA 13B | ~70k ShareGPT chats | 1 day on 8×A100, ~$300 | Claimed ~90% of ChatGPT quality (GPT-4 judge, authors call it non-scientific) |
| LIMA [S6] | LLaMA 65B | 1,000 curated | 1 epoch-ish, no RL | 43% ≥ GPT-4, 58% ≥ Bard, 65% ≥ DaVinci003 |

InstructGPT is worth reading for one counter-intuitive detail: the SFT models *overfit on
validation loss after one epoch*, but training longer still improved reward-model scores and
human preference. SFT is not a generalization problem in the usual sense; it is behavior shaping,
and the validation loss is a poor proxy for "does the human like the answer".

### 2.4 What SFT does and does not teach

Taught: the response format, roles, turn boundaries, when to stop, refusal style, tone, the habit
of answering rather than continuing.

Not taught: which answer is better when both are fluent, when to admit uncertainty, how to
recover from its own error. Those come from preference data or from better SFT data. SFT also
inherits everything in the demonstrations: hallucinations, sycophancy, and the teacher's style.
Alpaca's authors report exactly that: hallucination *"seems to be a common failure mode for
Alpaca, even compared to text-davinci-003"* [S10].

---

## 3. The instruction dataset shift

There are two shifts worth separating.

### 3.1 Pretraining distribution → SFT distribution

| | Pretraining | SFT |
|---|---|---|
| Unit | Document | Turn / dialogue |
| Input | Any prefix | User message + role markers |
| Target | Every token | Assistant tokens only |
| Size | Trillions of tokens | 1k – 1M examples |
| Source | Web crawl, books, code | Human demos, synthetic, real chats |
| Loss | All tokens | Masked to the response |

The SFT set is a *tiny, deliberately biased sample* of text: short, polite, structured, and
always followed by a good answer. That bias is the point. You are re-weighting the model's output
distribution toward the "helpful assistant" mode. The risk is that the bias is too narrow and the
model loses capabilities it had (the *alignment tax*: InstructGPT measured regressions on SQuAD,
DROP, HellaSwag and WMT-15 during RLHF, and reduced them by mixing pretraining gradients into PPO
[P1]).

### 3.2 One instruction dataset → the next

The other shift is historical. Each generation moved the training distribution closer to real
user input:

- **Task templates (2021–22).** FLAN, T0 and Super-NaturalInstructions take *existing NLP
  datasets* and wrap them in natural-language instructions. The model learns "read the
  instruction, do the task", but the tasks are classification, QA, summarization, translation.
- **Synthetic user instructions (2022–23).** Self-Instruct generates new tasks from 175 seeds;
  Alpaca regenerates 52k with `text-davinci-003`. Now the data looks like arbitrary requests
  (write an email, plan a trip), not NLP benchmarks.
- **Real conversations (2023).** ShareGPT is actual ChatGPT conversations shared by users;
  Vicuna trains on ~70k of them. Multi-turn, messy, real distribution.
- **Curated and filtered mixtures (2023–25).** LIMA hand-picks 1,000; AlpaGasus filters 52k down
  to 9k; Tülu 3 mixes 939k prompts across skills and decontaminates against the evals.

Each step is a reaction to the previous one's mismatch. Synthetic data is cheap but inherits the
teacher's errors; real data is realistic but noisy, private and legally murky; curated data is
clean but expensive and small.

<figure class="dg">
<svg viewBox="0 0 480 332" role="img" aria-label="A vertical timeline of instruction datasets: FLAN and T0 in 2021 with 60-plus NLP datasets, Super-NaturalInstructions in 2022 with 1,616 tasks, Self-Instruct in December 2022 with 175 seeds and 52k instructions, Alpaca in March 2023 with 52k synthetic examples for under 500 dollars, ShareGPT and Vicuna in March 2023 with 70k real conversations, LIMA in May 2023 with 1,000 curated examples, and Tülu 3 in 2024 with 939k SFT prompts.">
<text class="h" x="20" y="22">Instruction data, 2021 → 2025</text>
<path class="gr" d="M90,50 V302"/>
<circle class="fa" cx="90" cy="62" r="4"/>
<text class="s mono m" x="78" y="66" text-anchor="end">2021</text>
<text class="s" x="104" y="60">FLAN / T0</text>
<text class="s m" x="104" y="76">60+ and 62 NLP datasets, templates, held-out tasks</text>
<circle class="fa" cx="90" cy="102" r="4"/>
<text class="s mono m" x="78" y="106" text-anchor="end">2022</text>
<text class="s" x="104" y="100">Super-NaturalInstructions</text>
<text class="s m" x="104" y="116">1,616 tasks, 76 task types, 55 languages</text>
<circle class="fa" cx="90" cy="142" r="4"/>
<text class="s mono m" x="78" y="146" text-anchor="end">Dec 2022</text>
<text class="s" x="104" y="140">Self-Instruct</text>
<text class="s m" x="104" y="156">175 seeds → 52k instructions, 82k instances</text>
<circle class="fa" cx="90" cy="182" r="4"/>
<text class="s mono m" x="78" y="186" text-anchor="end">Mar 2023</text>
<text class="s" x="104" y="180">Alpaca</text>
<text class="s m" x="104" y="196">52k synthetic, text-davinci-003, under $500</text>
<circle class="fa" cx="90" cy="222" r="4"/>
<text class="s mono m" x="78" y="226" text-anchor="end">Mar 2023</text>
<text class="s" x="104" y="220">ShareGPT → Vicuna</text>
<text class="s m" x="104" y="236">70k real user conversations, $300 to train 13B</text>
<circle class="fa" cx="90" cy="262" r="4"/>
<text class="s mono m" x="78" y="266" text-anchor="end">May 2023</text>
<text class="s" x="104" y="260">LIMA</text>
<text class="s m" x="104" y="276">1,000 curated examples, no RL</text>
<circle class="fa" cx="90" cy="302" r="4"/>
<text class="s mono m" x="78" y="306" text-anchor="end">2024</text>
<text class="s" x="104" y="300">Tülu 3</text>
<text class="s m" x="104" y="316">939k SFT prompts, 425k used again in DPO</text>
</svg>
<figcaption>The datasets move from benchmark-style task templates toward real user conversations, then toward curated mixtures.</figcaption>
</figure>

---

## 4. FLAN: multi-task tuning

FLAN ("Finetuned Language Net", Wei et al., 2021 [S2]) is the cleanest experiment on whether
instruction tuning *generalizes*.

Setup: take LaMDA-PT, a 137B decoder-only model. Take more than 60 NLP datasets. Verbalize each
one with several natural-language instruction templates ("Is the sentiment of this movie review
positive or negative?"). Fine-tune on a mixture. Then evaluate on *task clusters that were held
out of the mixture*: the model has never seen NLI data, for example, when it is tested on NLI.

That held-out design is the whole point. Plain multi-task training measures whether the model can
do the tasks it trained on. Held-out clusters measure whether it learned the *instruction* part:
read a description of a new task, do the task.

Results [S2]:

- FLAN 137B beats **zero-shot GPT-3 175B on 20 of 25** evaluated datasets.
- It beats **few-shot GPT-3** by a large margin on ANLI, RTE, BoolQ, AI2-ARC, OpenbookQA and
  StoryCloze.
- Ablations: the number of task clusters, model scale, and whether natural-language instructions
  were used all matter. *"the benefits of instruction tuning emerge only with sufficient model
  scale"*: at small scale, instruction tuning can even hurt.

The follow-up scaled it up (Chung et al., 2022 [S3]): 1.8K tasks, 540B PaLM, plus chain-of-thought
data. Flan-PaLM 540B improved over PaLM by **+9.4% on average** and reached **75.2% five-shot
MMLU**. The same recipe on T5 produced Flan-T5 (80M–11B), which was released publicly and became
the default encoder-decoder baseline for instruction following.

Two sibling experiments:

- **T0** (Sanh et al., 2021 [S4]): 62 datasets, 12 task types, many prompts per dataset collected
  through PromptSource. T0 11B often outperforms models up to **16× larger** on held-out tasks.
- **Super-NaturalInstructions** (Mishra et al., 2022 [S5]): 1,616 tasks with expert-written
  instructions across 76 task types and 55 languages. Tk-Instruct 11B outperforms the 175B
  InstructGPT by **9.9 ROUGE-L** on 119 unseen English tasks.

<figure class="dg">
<svg viewBox="0 0 480 255" role="img" aria-label="Three task boxes labelled NLI, QA and summarize feed an instruction-following model, which is then tested on a held-out translation task. FLAN 137B beats zero-shot GPT-3 175B on 20 of 25 datasets.">
<defs><marker id="p334d5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Train on some tasks, test on a new one</text>
<text class="s m" x="20" y="44">seen in tuning</text>
<rect class="bx" x="30" y="52" width="120" height="34" rx="5"/><text class="s" x="90" y="74" text-anchor="middle">NLI</text>
<rect class="bx" x="170" y="52" width="120" height="34" rx="5"/><text class="s" x="230" y="74" text-anchor="middle">QA</text>
<rect class="bx" x="310" y="52" width="120" height="34" rx="5"/><text class="s" x="370" y="74" text-anchor="middle">summarize</text>
<path class="ln" d="M90,86 V104 H180" marker-end="url(#p334d5)"/>
<path class="ln" d="M230,86 V104" marker-end="url(#p334d5)"/>
<path class="ln" d="M370,86 V104 H300" marker-end="url(#p334d5)"/>
<rect class="bxa" x="120" y="110" width="240" height="44" rx="5"/>
<text class="s" x="240" y="128" text-anchor="middle">instruction-following model</text>
<text class="s m" x="240" y="144" text-anchor="middle">reads the instruction</text>
<path class="la" d="M240,154 V182" marker-end="url(#p334d5)"/>
<rect class="bxw dash" x="150" y="188" width="180" height="36" rx="5"/>
<text class="s" x="240" y="211" text-anchor="middle">held out: translation</text>
<text class="s ok" x="20" y="246">FLAN 137B beats zero-shot GPT-3 175B on 20 of 25 datasets.</text>
</svg>
<figcaption>Held-out task clusters are the honest test: the model must do a task it never saw, from its instruction alone.</figcaption>
</figure>

Why does multi-task instruction tuning generalize? The working explanation is that the model
learns a *task-conditional* mapping: the instruction text becomes a high-level control signal,
and the diversity of tasks prevents it from collapsing each prompt into a memorized template.
Prompt diversity matters for the same reason (T0 explicitly studies it): many phrasings per task
teach "do what the sentence says", one phrasing teaches "complete this exact string".

---

## 5. Self-Instruct: generating instruction data

Human instruction data is expensive, and worse, *narrow*: a few annotators produce a few kinds of
task. Self-Instruct (Wang et al., 2022 [S8]) bootstraps instruction data from the model itself.

The algorithm, as described in the paper:

1. **Seed pool.** Start with 175 hand-written tasks, each with one instruction and one instance.
2. **Generate instructions.** Sample a few seed/previous tasks as in-context examples and ask the
   model for a new instruction. Skip it if it is too similar (ROUGE-L) to anything in the pool.
3. **Classify.** Ask the model whether the new instruction is a classification task (limited
   output space) or not.
4. **Generate instances.** For classification, generate the output first, then the input; for
   open-ended tasks, input first, then output.
5. **Filter.** Drop invalid, malformed, or duplicate (instruction, input, output) triples.
6. **Add to the pool and repeat.**

The run produced **52,445 instructions** and **82,439 instances** [S8]. Fine-tuning GPT-3 on that
data gave a **33% absolute improvement** over the base model on Super-NaturalInstructions, on par
with InstructGPT-001; a human evaluation on new user-oriented instructions left a 5% gap to
InstructGPT-001.

The catch is in the name: the data is generated by a model, so it is *distillation with extra
steps*. Errors, biases and style of the teacher are copied. The Self-Instruct paper later
regenerated the outputs with InstructGPT-003 and got a further 10% improvement, which is exactly
what you would expect if the teacher's quality sets the ceiling.

Variants followed quickly:

- **Unnatural Instructions** (Honovich et al., 2022 [S13]): 64k examples from 3 seed examples,
  no task-specific human labor; an 11B T5 trained on it beats T0++ and Tk-Instruct on several
  benchmarks despite the noise (>50% of examples judged correct).
- **Evol-Instruct / WizardLM** (Xu et al., 2023 [S14]): rewrite instructions to be harder
  (add constraints, deepen, add reasoning steps), producing a difficulty ladder instead of more
  of the same.
- **GPT-4-generated data** (Peng et al., 2023 [S16]): 52k English/Chinese instructions generated
  by GPT-4 outperform earlier generated sets on zero-shot tasks.

---

## 6. Alpaca and ShareGPT

**Alpaca** (Taori et al., 2023 [S10]) is Self-Instruct with a stronger teacher and a tighter
budget. Starting from the same 175 seeds, they prompted `text-davinci-003` to generate 52k
instruction/input/output triples for **under $500**, then fine-tuned LLaMA 7B for **3 hours on 8
A100-80GB** (under $100). Their own blind pairwise evaluation against `text-davinci-003` ended
90 vs 89, essentially a tie. The release mattered because it was reproducible: data, generation
code and training code, all open (the data under CC BY-NC).

Their prompt format is the ancestor of many chat templates:

```
Below is an instruction that describes a task, paired with an input that provides further context.
Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
```

The `input` field is optional (about 40% of Alpaca examples have one). That single template, plus
a stop at the next `###`, is the entire "instruction dataset shift" in miniature: the model learns
to recognize a header, and to fill the section after `### Response:`.

**ShareGPT** is the opposite data source: a website where users shared their own ChatGPT
conversations. Vicuna [S7] collected ~70k of them, converted the HTML back to markdown, filtered
low-quality and inappropriate samples, and split long conversations to fit the context. Training
on 8 A100s took about a day; cost was ~$140 for 7B and ~$300 for 13B. Their claim of ~90% ChatGPT
quality came from a GPT-4 judge on 80 questions, and the authors themselves label it *"fun and
non-scientific"*. The lasting contribution was less the number than the recipe: multi-turn data,
loss only on assistant turns, longer context (2048 vs Alpaca's 512), and gradient checkpointing.

The contrast is the lesson: Alpaca is *synthetic task-shaped* data, ShareGPT is *real
conversation-shaped* data. Both are ~50–70k examples and both produce large behavioral jumps. What
changed was the shape of the distribution, not the scale.

---

## 7. Data quality versus quantity

The field has swung between "more data" and "better data" several times. The honest summary: for
*style and format*, a little high-quality data goes very far; for *skills and coverage*, scale and
diversity still matter.

**Evidence for quality.**

- **LIMA** [S6]: 1,000 examples (750 curated Stack Exchange/wikiHow answers + 250 written),
  ~750k tokens, no RL, competitive with RLHF models on human preference. Its authors argue that
  alignment is mostly format learning.
- **AlpaGasus** [S9]: use a strong LLM to score each of Alpaca's 52k triples 0–5, keep the 9k above
  a threshold. The resulting model beats Alpaca on four test sets, with **5.7× faster training**
  (80 → 14 minutes). Their diagnosis: a majority of Alpaca's data has low-quality responses.
- **Duplication and contamination**: deduplicating prompts and removing eval overlap consistently
  helps; Tülu 3 spends a whole section on 8-gram decontamination [S12].

**Evidence for quantity and diversity.**

- **Tülu 3** [S12]: its SFT mix has 939k prompts; taking stratified subsamples, performance kept
  improving on average as data increased, with big gains on GSM8K. TruthfulQA got *worse* with
  more data, which is a useful reminder that "more" is not uniform. It also found that scaling the
  number of *unique prompts* helped downstream DPO more than duplicating the same prompts.
- **How Far Can Camels Go?** [S11]: 12 instruction corpora, models from 6.7B to 65B. Different
  datasets promote different skills; no single dataset or mix wins everywhere; the base model
  matters more than the dataset; the best tuned model reached 87% of ChatGPT and 73% of GPT-4 on
  their suite. They also warn that model- and human-preference evaluations did *not* track the
  capability differences that benchmark evaluations exposed.

**Reconciling them.** The two camps measure different things.

- Preference evals (GPT-4 judge, pairwise human) reward style, formatting and length. LIMA's
  1,000 polished examples optimize exactly that. They are also easy to game.
- Benchmark evals (MMLU, GSM8K, code, safety) reward capability and coverage, which need scale,
  diversity and targeted data.
- "Quality" is not "small". It means correct, relevant, diverse, decontaminated, and balanced
  across skills. A 9k set can be higher quality than a 52k set; a 939k set can be higher quality
  than a 9k one if it covers more skills.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A funnel: 52,000 Alpaca examples are scored 0 to 5 by a strong LLM, the low-scoring ones are dropped, and 9,000 kept examples train AlpaGasus, which beats the 52k Alpaca model and trains 5.7 times faster.">
<defs><marker id="p334d4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same teacher data, filtered</text>
<rect class="bx" x="20" y="40" width="210" height="46" rx="5"/>
<text class="s" x="125" y="60" text-anchor="middle">Alpaca: 52k examples</text>
<text class="s m" x="125" y="78" text-anchor="middle">from text-davinci-003</text>
<path class="ln" d="M125,86 V110" marker-end="url(#p334d4)"/>
<rect class="bxw" x="20" y="112" width="210" height="46" rx="5"/>
<text class="s" x="125" y="132" text-anchor="middle">score each example 0–5</text>
<text class="s m" x="125" y="150" text-anchor="middle">with a strong LLM judge</text>
<path class="ln" d="M230,135 H266" marker-end="url(#p334d4)"/>
<rect class="bxo" x="270" y="112" width="190" height="46" rx="5"/>
<text class="s" x="365" y="132" text-anchor="middle">keep the top 9k</text>
<text class="s m" x="365" y="150" text-anchor="middle">above a threshold</text>
<path class="ln dash" d="M125,158 V184" marker-end="url(#p334d4)"/>
<rect class="bxw dash" x="20" y="186" width="210" height="36" rx="5"/>
<text class="s wa" x="125" y="208" text-anchor="middle">the rest: dropped</text>
<path class="ln" d="M365,158 V184" marker-end="url(#p334d4)"/>
<rect class="bxo" x="270" y="186" width="190" height="46" rx="5"/>
<text class="s ok" x="365" y="206" text-anchor="middle">AlpaGasus beats Alpaca</text>
<text class="s ok" x="365" y="222" text-anchor="middle">5.7× faster to train</text>
<text class="s m" x="20" y="252">LIMA goes further still: 1,000 hand-curated examples.</text>
</svg>
<figcaption>Filtering is the cheapest quality intervention: the same teacher, a judge, and a threshold. The 9k student beats the 52k student.</figcaption>
</figure>

---

## 8. Multi-task generalization

The instruction-tuning results all point at one claim: **training on many described tasks improves
performance on an undescribed one**. What makes that credible, and what limits it?

**What is established.**

- Held-out task performance improves with the number of tuning tasks (FLAN, T0, Flan-T5).
- Benefits grow with model scale; small models can get worse (FLAN's scale ablation).
- Instruction phrasing matters: multiple templates per task > one template (T0, FLAN).
- The effect survives across architectures (decoder-only LaMDA-PT, encoder-decoder T5) and
  languages (mTk-Instruct).
- Chain-of-thought data in the mixture preserves reasoning ability that plain instruction tuning
  degrades (Chung et al. [S3]).

**What limits it.**

- **Negative transfer.** A narrow SFT set can hurt skills it does not cover. This is the
  alignment tax in miniature.
- **Contamination.** Pretraining saw the test sets. FLAN's authors check for overlap and find no
  substantial impact [S2], but every later benchmark needs decontamination (Tülu 3's 8-gram
  matching is a good example).
- **Evaluation illusion.** Preference-based evals reward length and confidence; benchmark evals
  miss what users care about. Camels' finding that the two rankings disagree [S11] is the most
  useful caution in this literature.
- **Saturation.** Once the format is learned, more of the same data does little; new skills,
  harder prompts or better responses do more.

**A working mental model.** Pretraining gives a huge conditional distribution. SFT does not
create new mass; it reweights: up on "answer the user in this format", down on "continue the
document", and down on "generate the user's turn". Multi-task instruction tuning makes that
reweighting *conditional on the instruction text* rather than on a single template. The more
diverse the tasks, the more the model is forced to read the instruction instead of memorizing the
format. That is why FLAN's held-out design is the right experiment, and why "more tasks" keeps
helping until the model's capacity or the data quality runs out.

---

## 9. A practical checklist

If you are about to run an SFT:

1. **Format first.** Pick the chat template, the role tokens, the end-of-turn token, and whether
   the header tokens are masked. Keep it identical at training and inference. Most "the model
   ignores instructions" bugs are template bugs.
2. **Mask the prompt.** Score only assistant tokens. For multi-turn data, score every assistant
   turn.
3. **Clean the data.** Deduplicate, decontaminate against your evals, drop empty/refused/
   truncated responses, check for teacher artifacts ("As an AI…"), and balance the skills.
4. **Small and diverse beats huge and repetitive.** Start with a few thousand high-quality,
   diverse examples (LIMA, AlpaGasus). Add data where the eval says you are weak (Tülu 3).
5. **Train gently.** LR ~1e-5 to 2e-5, 1–3 epochs, cosine schedule, warmup, no weight decay on
   norms and biases. Watch val loss but trust the eval, not the loss (InstructGPT overfit at
   epoch 1 and still improved).
6. **Evaluate on held-out prompts and on capability benchmarks.** A pairwise judge alone will
   tell you your model is polite, not that it is correct.
7. **Know what is next.** SFT is the setup, not the finish: preference alignment (RLHF/DPO) and
   parameter-efficient tuning are the next two topics.

---

## Sources

- [S1] Ouyang et al., *Training language models to follow instructions with human feedback*
  (InstructGPT), arXiv:2203.02155. https://arxiv.org/abs/2203.02155
- [S2] Wei et al., *Finetuned Language Models Are Zero-Shot Learners* (FLAN), arXiv:2109.01652.
  https://arxiv.org/abs/2109.01652
- [S3] Chung et al., *Scaling Instruction-Finetuned Language Models* (Flan-T5/Flan-PaLM),
  arXiv:2210.11416. https://arxiv.org/abs/2210.11416
- [S4] Sanh et al., *Multitask Prompted Training Enables Zero-Shot Task Generalization* (T0),
  arXiv:2110.08207. https://arxiv.org/abs/2110.08207
- [S5] Mishra et al., *Cross-Task Generalization via Natural Language Crowdsourcing Instructions*
  (Super-NaturalInstructions), arXiv:2204.07705. https://arxiv.org/abs/2204.07705
- [S6] Zhou et al., *LIMA: Less Is More for Alignment*, arXiv:2305.11206.
  https://arxiv.org/abs/2305.11206
- [S7] Chiang et al., *Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%* ChatGPT
  Quality*, LMSYS blog, 2023. https://lmsys.org/blog/2023-03-30-vicuna/
- [S8] Wang et al., *Self-Instruct: Aligning Language Models with Self-Generated Instructions*,
  arXiv:2212.10560. https://arxiv.org/abs/2212.10560
- [S9] Chen et al., *AlpaGasus: Training a Better Alpaca with Fewer Data*, arXiv:2307.08701.
  https://arxiv.org/abs/2307.08701
- [S10] Taori et al., *Alpaca: A Strong, Replicable Instruction-Following Model*, Stanford CRFM,
  2023. https://crfm.stanford.edu/2023/03/13/alpaca.html and
  https://github.com/tatsu-lab/stanford_alpaca
- [S11] Wang et al., *How Far Can Camels Go? Exploring the State of Instruction Tuning on Open
  Resources*, arXiv:2306.04751. https://arxiv.org/abs/2306.04751
- [S12] Lambert et al., *Tülu 3: Pushing Frontiers in Open Language Model Post-Training*,
  arXiv:2411.15124. https://arxiv.org/abs/2411.15124
- [S13] Honovich et al., *Unnatural Instructions: Tuning Language Models with (Almost) No Human
  Labor*, arXiv:2212.09689. https://arxiv.org/abs/2212.09689
- [S14] Xu et al., *WizardLM: Empowering Large Language Models to Follow Complex Instructions*,
  arXiv:2304.12244. https://arxiv.org/abs/2304.12244
- [S15] Hugging Face, *Chat templates*, Transformers docs.
  https://huggingface.co/docs/transformers/chat_templating
- [S16] Peng et al., *Instruction Tuning with GPT-4*, arXiv:2304.03277.
  https://arxiv.org/abs/2304.03277
- [P1] InstructGPT's pretraining-mix result (PPO-ptx) is in [S1], Section 4.
- Local long read in this section: `content/book/ch12/06-alignment-safety.md` (SFT → RLHF → DPO →
  GRPO, with the StudyBuddy running example).

## Gaps

- LIMA's headline comparison is a human preference study with 300 prompts; it measures style as
  much as substance. Treat "1,000 is enough" as "1,000 is enough to learn the format".
- The exact composition of most industrial SFT mixes is not public; Tülu 3 is the best open
  approximation.
- Numbers for ShareGPT are self-reported by the Vicuna team and the dataset itself has been
  taken down and re-uploaded several times, so the "70k conversations" figure is a snapshot.
