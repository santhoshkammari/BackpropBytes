# 285 — The foundation-model paradigm

**Part:** 07 Computer Vision > Representation Learning & Foundation Models
**Status:** done
**Started:** 2026-12-22
**Method:** primary sources (arXiv abstracts and papers, CRFM, Sutton) → notes → report

## What we are looking at

A **foundation model** is a big model trained once on broad data, then adapted to many
tasks. The Stanford CRFM group coined the term in 2021: "a foundation model is any model
that is trained on broad data (generally using self-supervision at scale) that can be
adapted (e.g., fine-tuned) to a wide range of downstream tasks"
(Bommasani et al., https://arxiv.org/abs/2108.07258;
https://crfm.stanford.edu/report.html).

The word "foundation" was picked on purpose. They say a foundation model is
**emergent** (its capabilities come from many contributors, not one), **homogenized**
(one model underlies many applications), and **incomplete** (it is not a product on its
own; it becomes useful through adaptation and the systems built on it)
(https://hai.stanford.edu/news/reflections-foundation-models). That last point is the
whole paradigm in one word: pretraining is the beginning of the work, not the end.

This topic is the "so what" of the two before it (self-supervised and CLIP-style
pretraining): what changes in how we build ML systems once a single pretrained backbone
can serve many tasks.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two phases of a foundation model. Phase one, pretrain: broad data goes into a large model with a self-supervised or language-supervised objective, giving one base model. Phase two, adapt: the same base model is reused by zero-shot prompting, a linear probe, parameter-efficient tuning, or full fine-tuning, each producing many downstream tasks.">
<defs><marker id="r285d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">1. Pretrain once</text>
<rect class="bx" x="20" y="40" width="120" height="38" rx="5"/><text class="s" x="80" y="57" text-anchor="middle">broad data</text><text class="s m" x="80" y="71" text-anchor="middle">images · text</text>
<path class="ln" d="M140,59 H180" marker-end="url(#r285d1a)"/>
<rect class="bxa" x="180" y="40" width="130" height="38" rx="5"/><text class="s" x="245" y="57" text-anchor="middle">large model</text><text class="s m" x="245" y="71" text-anchor="middle">learn from data</text>
<path class="ln" d="M310,59 H350" marker-end="url(#r285d1a)"/>
<rect class="bxo" x="350" y="40" width="110" height="38" rx="5"/><text class="s" x="405" y="57" text-anchor="middle">one base</text><text class="s m" x="405" y="71" text-anchor="middle">model</text>
<line class="gr dash" x1="20" y1="105" x2="460" y2="105"/>
<text class="h" x="20" y="130">2. Adapt many times</text>
<rect class="bx" x="20" y="144" width="95" height="34" rx="5"/><text class="s" x="67" y="165" text-anchor="middle">zero-shot</text>
<rect class="bx" x="130" y="144" width="95" height="34" rx="5"/><text class="s" x="177" y="165" text-anchor="middle">linear probe</text>
<rect class="bx" x="240" y="144" width="95" height="34" rx="5"/><text class="s" x="287" y="165" text-anchor="middle">LoRA / adapter</text>
<rect class="bx" x="350" y="144" width="110" height="34" rx="5"/><text class="s" x="405" y="165" text-anchor="middle">full fine-tune</text>
<path class="la" d="M405,80 V136" marker-end="url(#r285d1a)"/>
<text class="s m" x="20" y="205">cheap, no labels</text><text class="s m" x="350" y="205" text-anchor="middle">expensive, labelled</text>
<text class="s m" x="20" y="230">The same weights serve every task; only the adaptation changes.</text>
</svg>
<figcaption>Two phases: one expensive pretraining run, then many cheap adaptations of the same base model.</figcaption>
</figure>

## The paradigm shift: from fine-tuning to prompting

**Before (task-specific era).** You trained one model per task. Even with pretraining,
the usual recipe was: take a backbone, bolt on a task head, and fine-tune all the weights
on a labelled dataset for that task. BERT (110M / 340M) in 2018 made "pretrain, then
fine-tune on each downstream task" the standard
(https://arxiv.org/abs/1810.04805). T5 pushed the same idea as text-to-text with an
11B model (https://arxiv.org/abs/1910.10683). Each task had its own copy of the weights.

**After (foundation-model era).** One model, many tasks, no new weights per task. GPT-3
(175B, 10x the largest prior non-sparse LM) was applied "without any gradient updates or
fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction"
(https://arxiv.org/abs/2005.14165). The task moved from the *weights* into the *input*.

Why this matters:

- **Adaptation cost collapses.** A new task is a prompt, a small probe, or a small
  adapter, not a full training run. LoRA reduces trainable parameters by 10,000x and GPU
  memory by 3x versus fine-tuning GPT-3 175B with Adam, and matches or beats full
  fine-tuning quality on RoBERTa, DeBERTa, GPT-2 and GPT-3
  (https://arxiv.org/abs/2106.09685). Adapters reached within 0.4% of full fine-tuning on
  GLUE while adding only 3.6% new parameters (https://arxiv.org/abs/1902.00751).
- **Alignment becomes a stage of its own.** InstructGPT fine-tuned GPT-3 on human
  demonstrations and rankings (RLHF). The 1.3B InstructGPT was preferred over the 175B
  GPT-3 "despite having 100x fewer parameters"
  (https://arxiv.org/abs/2203.02155). More parameters did not equal more useful.
- **Instruction following transfers.** FLAN fine-tuned a 137B model on many tasks phrased
  as instructions and beat zero-shot GPT-3 on 20 of 25 evaluated tasks
  (https://arxiv.org/abs/2109.01652).
- **Prompting becomes an interface.** Prompt engineering grew as a discipline
  (Lilian Weng, https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/;
  "Pre-train, Prompt, and Predict", https://arxiv.org/abs/2107.13586; the
  survey https://arxiv.org/abs/2406.06608).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Before and after. Before: three tasks, three separate copies of the model plus a task head, each fine-tuned on its own labelled set. After: one large model, and each task is just a prompt in the input, with no weight change.">
<defs><marker id="r285d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Before: one model per task</text>
<rect class="bx" x="20" y="40" width="90" height="34" rx="5"/><text class="s" x="65" y="61" text-anchor="middle">backbone</text>
<rect class="bx" x="130" y="40" width="90" height="34" rx="5"/><text class="s" x="175" y="61" text-anchor="middle">backbone</text>
<rect class="bx" x="240" y="40" width="90" height="34" rx="5"/><text class="s" x="285" y="61" text-anchor="middle">backbone</text>
<path class="ln" d="M65,74 V96" marker-end="url(#r285d2a)"/><path class="ln" d="M175,74 V96" marker-end="url(#r285d2a)"/><path class="ln" d="M285,74 V96" marker-end="url(#r285d2a)"/>
<rect class="bxa" x="20" y="96" width="90" height="30" rx="5"/><text class="s" x="65" y="116" text-anchor="middle">head A</text>
<rect class="bxa" x="130" y="96" width="90" height="30" rx="5"/><text class="s" x="175" y="116" text-anchor="middle">head B</text>
<rect class="bxa" x="240" y="96" width="90" height="30" rx="5"/><text class="s" x="285" y="116" text-anchor="middle">head C</text>
<text class="s m" x="175" y="146" text-anchor="middle">3 copies · 3 labelled sets · 3 training runs</text>
<line class="gr dash" x1="20" y1="164" x2="460" y2="164"/>
<text class="h" x="20" y="188">After: one model, task in the input</text>
<rect class="bx" x="20" y="202" width="130" height="34" rx="5"/><text class="s" x="85" y="223" text-anchor="middle">prompt: "A → B?"</text>
<rect class="bxa" x="190" y="202" width="120" height="34" rx="5"/><text class="s" x="250" y="223" text-anchor="middle">one model</text>
<rect class="bxo" x="350" y="202" width="110" height="34" rx="5"/><text class="s" x="405" y="223" text-anchor="middle">answer</text>
<path class="la" d="M150,219 H190" marker-end="url(#r285d2a)"/><path class="la" d="M310,219 H350" marker-end="url(#r285d2a)"/>
</svg>
<figcaption>The shift: task-specific weights (before) versus one shared model steered by the input (after).</figcaption>
</figure>

## The adaptation ladder

Not every adaptation is a prompt. In practice there is a ladder from cheapest to most
expensive, and the right rung depends on how much labelled data and compute you have.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Adaptation ladder from cheapest to most expensive: zero-shot prompt, few-shot in-context, linear probe, parameter-efficient tuning such as LoRA or adapters, full fine-tuning, and instruction tuning with human feedback. Cost and labels grow from top to bottom.">
<defs><marker id="r285d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="24" y="24" width="432" height="32" rx="5"/><text class="s" x="40" y="45">zero-shot prompt</text><text class="s m" x="440" y="45" text-anchor="end">"a photo of a {class}"</text>
<rect class="bx" x="24" y="62" width="432" height="32" rx="5"/><text class="s" x="40" y="83">few-shot in-context</text><text class="s m" x="440" y="83" text-anchor="end">examples in the prompt</text>
<rect class="bx" x="24" y="100" width="432" height="32" rx="5"/><text class="s" x="40" y="121">linear probe</text><text class="s m" x="440" y="121" text-anchor="end">frozen backbone + small head</text>
<rect class="bxa" x="24" y="138" width="432" height="32" rx="5"/><text class="s" x="40" y="159">LoRA / adapters / prompt tuning</text><text class="s m" x="440" y="159" text-anchor="end">~1% of weights</text>
<rect class="bx" x="24" y="176" width="432" height="32" rx="5"/><text class="s" x="40" y="197">full fine-tune</text><text class="s m" x="440" y="197" text-anchor="end">all weights</text>
<rect class="bxo" x="24" y="214" width="432" height="32" rx="5"/><text class="s" x="40" y="235">instruction tuning + feedback</text><text class="s m" x="440" y="235" text-anchor="end">RLHF / DPO</text>
<path class="la" d="M240,262 H440" marker-end="url(#r285d3a)"/>
<text class="s m" x="340" y="282" text-anchor="middle">cost and data grow this way</text>
<text class="s m" x="24" y="300">The top rungs change no weights; the bottom rungs change all of them.</text>
</svg>
<figcaption>The adaptation ladder: each rung trains more weights and needs more labels than the one above it.</figcaption>
</figure>

Rungs, with what the papers show:

1. **Zero-shot / prompting.** No weights change. CLIP classifies by comparing an image
   embedding to text embeddings of class names
   (https://arxiv.org/abs/2103.00020).
2. **Few-shot in-context learning.** Examples go in the context window; GPT-3 showed this
   works well enough to compete with fine-tuning on some tasks
   (https://arxiv.org/abs/2005.14165). Debate continues about *why* it works: one view is
   that the model implicitly performs gradient-like updates
   (https://arxiv.org/abs/2211.15661).
3. **Linear probe.** Freeze the backbone, train a small classifier on its features. This
   is the standard honesty check for representation quality (used by ViT, DINOv2, CLIP).
4. **Parameter-efficient tuning (PEFT).** LoRA, adapters, prompt tuning
   (https://arxiv.org/abs/2104.08691), BitFit (bias only,
   https://arxiv.org/abs/2106.10199). LoRA's numbers are above; adapters' 3.6% is above.
   Survey: https://arxiv.org/abs/2403.14608; tooling: https://huggingface.co/docs/peft/index.
5. **Full fine-tuning.** All weights move. Best when you have a lot of data and the
   domain is far from pretraining, but it is the most expensive to store and can
   **forget** (https://arxiv.org/abs/1612.00796).
6. **Instruction tuning + human feedback (RLHF / DPO).** Teach the model to *follow
   requests*, not just predict text. InstructGPT is above; DPO does it without a separate
   reward model (https://arxiv.org/abs/2305.18290).

The ordering is not strict. A linear probe can beat a prompt on a narrow task, and
fine-tuning can beat retrieval when the task needs style or format, while retrieval wins
for factual recall (https://arxiv.org/abs/2312.05934).

## Why it works: scale, data, and the bitter lesson

The paradigm rests on empirical scaling laws, not a theorem.

- **Loss is a power law in compute, data and parameters** (Kaplan et al.,
  https://arxiv.org/abs/2001.08361). Bigger models and more data keep lowering loss
  smoothly.
- **Allocate compute evenly.** Chinchilla trained 400+ models from 70M to 16B+ and found
  model size and tokens should scale equally: double the model, double the tokens. Its
  70B model with 4x more data beat Gopher (280B), GPT-3 (175B), Jurassic-1 (178B) and
  Megatron-Turing NLG (530B), with 67.5% average on MMLU
  (https://arxiv.org/abs/2203.15556). "Bigger" alone was not the recipe; "bigger with
  enough data" was.
- **Compute is the fuel.** Training compute doubled about every 6 months after 2010,
  versus about every 20 months before (Moore's law), with a third "large-scale" era after
  2015 (https://arxiv.org/abs/2202.05924).
- **The bitter lesson.** Sutton: "general methods that leverage computation are
  ultimately the most effective, and by a large margin" and "the only thing that matters
  in the long run is the leveraging of computation"
  (http://incompleteideas.net/IncIdeas/BitterLesson.html). Foundation models are that
  lesson applied: less hand-built domain knowledge, more general architecture plus
  compute plus data.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two curves. Left: a compute trend on a log scale, doubling about every 20 months before 2010 and about every 6 months after. Right: a sketch of loss falling as a power law with scale, with an emergent-ability jump drawn as a dashed step and a note that the step may be a metric artifact.">
<defs><marker id="r285d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Compute doubles fast</text>
<line class="ln" x1="34" y1="160" x2="220" y2="160"/><line class="ln" x1="34" y1="160" x2="34" y2="44"/>
<path class="ln" d="M38,150 L110,120" /><path class="la" d="M110,120 L210,50"/>
<text class="s m" x="60" y="140">~20 mo</text><text class="s ac" x="150" y="96">~6 mo</text>
<text class="s m" x="34" y="178">pre-2010</text><text class="s m" x="180" y="178">now</text>
<text class="h" x="260" y="22">Loss falls with scale</text>
<line class="ln" x1="274" y1="160" x2="460" y2="160"/><line class="ln" x1="274" y1="160" x2="274" y2="44"/>
<path class="la" d="M280,60 Q340,110 456,140"/>
<text class="s m" x="300" y="52">loss</text><text class="s m" x="420" y="180">scale</text>
<path class="lo dash" d="M350,132 L350,84 L400,84"/>
<text class="s wa" x="356" y="78">"emergence"</text>
<text class="s m" x="274" y="204">Smooth power law …</text>
<text class="s m" x="274" y="222">… or a jump? It can be</text>
<text class="s m" x="274" y="240">an artifact of the metric.</text>
</svg>
<figcaption>Left: compute grows exponentially, faster after deep learning. Right: loss falls smoothly, while "emergent" jumps may depend on the metric chosen.</figcaption>
</figure>

## Emergence, and the critique

Wei et al. reported **emergent abilities**: capabilities that are "not present in smaller
models but are present in larger models", appearing sharply with scale
(https://arxiv.org/abs/2206.07682). This is the popular story behind "just scale it".

Schaeffer, Miranda and Koyejo push back: apparent emergence can be a **mirage** created
by the choice of metric. A model's per-token accuracy may improve smoothly while an exact
match metric stays at zero and then jumps (https://arxiv.org/abs/2304.15004). Change the
metric and the jump often disappears. The lesson for interviews: say "sharp gains are
partly real, partly a measurement artifact; smooth underlying improvement plus a
thresholded metric".

Evaluation itself became a field because of this. HELM evaluates many models on many
scenarios with many metrics (https://arxiv.org/abs/2211.09110), BIG-bench crowdsourced
220+ diverse tasks (https://arxiv.org/abs/2206.04615), and MMLU measures broad knowledge
across 57 subjects (https://arxiv.org/abs/2009.03300). A single number is not a
foundation model's report card.

## The same paradigm in vision

Vision followed the same path, and this section is why the topic sits in part 07.

- **Architecture stopped being the bottleneck.** ViT showed a pure transformer on 16x16
  patches (196 tokens for a 224 image, each 16·16·3 = 768 numbers) matches or beats CNNs
  when pretraining data is large (https://arxiv.org/abs/2010.11929). Data scale then
  mattered more than inductive bias: BiT pretrained on 300M images transferred well
  (https://arxiv.org/abs/1912.11370), and ViT-22B showed "LLM-like" scaling in vision,
  versus the largest prior dense ViT at 4B (https://arxiv.org/abs/2302.05442).
- **Three supervision routes, one backbone role.**
  - *Self-supervised:* DINOv2 trains a 1B ViT with no labels and distills it into smaller
    models that beat OpenCLIP on most benchmarks at image and pixel level
    (https://arxiv.org/abs/2304.07193). Its predecessor DINO is
    https://arxiv.org/abs/2104.14294.
  - *Language-supervised:* CLIP learns from 400M image-text pairs and matches ResNet-50
    on ImageNet zero-shot without any of its 1.28M training examples
    (https://arxiv.org/abs/2103.00020). SigLIP replaces softmax with a pairwise sigmoid
    loss, better at small batches; a SigLiT model reached 84.5% ImageNet zero-shot on
    just four TPUv4 chips in two days (https://arxiv.org/abs/2303.15343).
  - *Promptable:* SAM is trained to be promptable (points, boxes, masks) and built the
    largest segmentation dataset, 1B+ masks on 11M images, transferring zero-shot to new
    distributions and tasks (https://arxiv.org/abs/2304.02643). SAM 2 extends it to
    video and is much faster (https://arxiv.org/abs/2408.00714).
- **Adaptation is the same ladder.** Linear probe on frozen features, prompt-based
  classification with CLIP, LoRA on a ViT, or full fine-tuning for detection and
  segmentation heads. CLIP-style models also became the vision encoder inside
  vision-language models such as Flamingo (https://arxiv.org/abs/2204.14198) and LLaVA
  (https://arxiv.org/abs/2304.08485).

<figure class="dg">
<svg viewBox="0 0 500 280" role="img" aria-label="Three supervision routes in vision. Self-supervised DINOv2, language-supervised CLIP and SigLIP, and promptable SAM all produce a shared backbone. The backbone is then adapted by a linear probe, a prompt, LoRA, or a task head for detection and segmentation.">
<defs><marker id="r285d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="130" height="36" rx="5"/><text class="s" x="85" y="42" text-anchor="middle">DINOv2 · no labels</text>
<rect class="bx" x="20" y="70" width="130" height="36" rx="5"/><text class="s" x="85" y="92" text-anchor="middle">CLIP · image + text</text>
<rect class="bx" x="20" y="120" width="130" height="36" rx="5"/><text class="s" x="85" y="142" text-anchor="middle">SAM · prompts</text>
<path class="ln" d="M150,38 H200 V74" marker-end="url(#r285d5a)"/>
<path class="ln" d="M150,88 H200" marker-end="url(#r285d5a)"/>
<path class="ln" d="M150,138 H200 V102" marker-end="url(#r285d5a)"/>
<rect class="bxa" x="200" y="60" width="120" height="52" rx="5"/><text class="s" x="260" y="82" text-anchor="middle">shared</text><text class="s" x="260" y="98" text-anchor="middle">backbone</text>
<path class="la" d="M320,86 H370" marker-end="url(#r285d5a)"/>
<rect class="bxo" x="370" y="20" width="110" height="30" rx="5"/><text class="s" x="425" y="40" text-anchor="middle">linear probe</text>
<rect class="bxo" x="370" y="58" width="110" height="30" rx="5"/><text class="s" x="425" y="78" text-anchor="middle">prompt</text>
<rect class="bxo" x="370" y="96" width="110" height="30" rx="5"/><text class="s" x="425" y="116" text-anchor="middle">LoRA</text>
<rect class="bxo" x="370" y="134" width="110" height="30" rx="5"/><text class="s" x="425" y="154" text-anchor="middle">task head</text>
<text class="s m" x="20" y="196">Different pretraining objectives,</text>
<text class="s m" x="20" y="214">same downstream move: freeze, then adapt.</text>
<text class="s m" x="20" y="240">1B masks (SAM) · 400M pairs (CLIP) · 1B params (DINOv2)</text>
</svg>
<figcaption>In vision, self-supervised, language-supervised and promptable pretraining all feed the same adaptation ladder.</figcaption>
</figure>

## Costs, risks, and why "foundation" is a loaded word

The CRFM report is as much about risks as capabilities. Keep these in mind:

- **Homogenization.** One model behind many products means one bug, one bias, and one
  security hole propagates everywhere.
- **Opacity and documentation debt.** You rarely know the pretraining data. The
  Foundation Model Transparency Index scores models on exactly this
  (https://arxiv.org/abs/2310.12941), and "open foundation models" is itself a
  contested category (https://arxiv.org/abs/2403.07918).
- **Data.** Datasets like DataComp study how data curation changes results at scale
  (https://arxiv.org/abs/2304.14108); CLIP-style scaling laws show data quality matters
  as much as model size (https://arxiv.org/abs/2212.07143).
- **Adaptation is not free of failure.** Fine-tuning can forget, overfit small sets, or
  inherit the base model's biases with new confidence.

## The interview lens

How this topic shows up in interviews, and the answer shape that scores:

1. **"What is a foundation model?"** Say the CRFM definition (broad data, self-supervision
   at scale, adaptable to many tasks), then add the two-phase framing: pretrain once,
   adapt many times. Mention "incomplete on its own" if you want to sound like you read
   the source, not a blog.
2. **"How is this different from pretraining + fine-tuning?"** The usual fine-tuning
   recipe still trained one model per task. The shift is that the *task* moves into the
   input (prompt) and adaptation becomes cheap (probe, PEFT), with one shared model.
3. **"Why did it happen?"** Scale (power-law loss), data (Chinchilla: tokens scale with
   params), compute (6-month doubling), and the bitter lesson (general methods beat
   hand-built knowledge). Give a number: 70B Chinchilla beat 280B Gopher.
4. **"When would you fine-tune instead of prompt?"** Narrow domain, strict output format,
   latency or cost constraints, lots of labelled data, or when the base model lacks the
   skill entirely. Mention LoRA as the middle ground (10,000x fewer trainable params).
5. **"How do you evaluate one?"** Many tasks and metrics (HELM, BIG-bench, MMLU), plus
   the metric artifact caveat for emergence. A single benchmark number is a red flag.
6. **"What are the risks?"** Homogenization, opacity of data, bias amplification,
   evaluation gaps, and cost concentration.
7. **Vision-specific:** "CLIP vs DINOv2 vs SAM?" Language-supervised zero-shot classifier
   vs self-supervised all-purpose features vs promptable segmenter; all are backbones
   adapted the same way.

A one-line summary to keep: **a foundation model is a pretrained, general, adaptable
model; the paradigm is that you invest once in pretraining and then reuse it through
prompts, probes and small adapters instead of retraining per task.**

## Sources

Primary papers (arXiv):
- Bommasani et al., *On the Opportunities and Risks of Foundation Models*: https://arxiv.org/abs/2108.07258
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3): https://arxiv.org/abs/2005.14165
- Radford et al., *CLIP*: https://arxiv.org/abs/2103.00020
- Zhai et al., *SigLIP*: https://arxiv.org/abs/2303.15343
- Oquab et al., *DINOv2*: https://arxiv.org/abs/2304.07193
- Kirillov et al., *Segment Anything*: https://arxiv.org/abs/2304.02643
- Dosovitskiy et al., *ViT*: https://arxiv.org/abs/2010.11929
- Devlin et al., *BERT*: https://arxiv.org/abs/1810.04805
- Raffel et al., *T5*: https://arxiv.org/abs/1910.10683
- Kaplan et al., *Scaling Laws*: https://arxiv.org/abs/2001.08361
- Hoffmann et al., *Chinchilla*: https://arxiv.org/abs/2203.15556
- Ouyang et al., *InstructGPT*: https://arxiv.org/abs/2203.02155
- Wei et al., *FLAN*: https://arxiv.org/abs/2109.01652
- Wei et al., *Emergent Abilities*: https://arxiv.org/abs/2206.07682
- Schaeffer et al., *Emergent Abilities ... Mirage?*: https://arxiv.org/abs/2304.15004
- Hu et al., *LoRA*: https://arxiv.org/abs/2106.09685
- Houlsby et al., *Adapters*: https://arxiv.org/abs/1902.00751
- Lester et al., *Prompt Tuning*: https://arxiv.org/abs/2104.08691
- Zaken et al., *BitFit*: https://arxiv.org/abs/2106.10199
- Han et al., *PEFT survey*: https://arxiv.org/abs/2403.14608
- Kirkpatrick et al., *Catastrophic Forgetting*: https://arxiv.org/abs/1612.00796
- Akyürek et al., *What learning algorithm is in-context learning?*: https://arxiv.org/abs/2211.15661
- Ovadia et al., *Fine-Tuning or Retrieval?*: https://arxiv.org/abs/2312.05934
- Sevilla et al., *Compute Trends*: https://arxiv.org/abs/2202.05924
- Kolesnikov et al., *BiT*: https://arxiv.org/abs/1912.11370
- Dehghani et al., *ViT-22B*: https://arxiv.org/abs/2302.05442
- Liang et al., *HELM*: https://arxiv.org/abs/2211.09110
- Srivastava et al., *BIG-bench*: https://arxiv.org/abs/2206.04615
- Hendrycks et al., *MMLU*: https://arxiv.org/abs/2009.03300
- Bommasani et al., *FMTI*: https://arxiv.org/abs/2310.12941
- Bommasani et al., *Open Foundation Models*: https://arxiv.org/abs/2403.07918
- Gadre et al., *DataComp*: https://arxiv.org/abs/2304.14108
- Cherti et al., *OpenCLIP scaling laws*: https://arxiv.org/abs/2212.07143
- Rafailov et al., *DPO*: https://arxiv.org/abs/2305.18290
- Liu et al., *LLaVA*: https://arxiv.org/abs/2304.08485
- Alayrac et al., *Flamingo*: https://arxiv.org/abs/2204.14198
- Ravi et al., *SAM 2*: https://arxiv.org/abs/2408.00714
- Liu et al., *Pre-train, Prompt, and Predict*: https://arxiv.org/abs/2107.13586
- Schulhoff et al., *The Prompt Report*: https://arxiv.org/abs/2406.06608

Other primary sources:
- CRFM, *On the Opportunities and Risks of Foundation Models* (report): https://crfm.stanford.edu/report.html
- Stanford HAI, *Reflections on Foundation Models*: https://hai.stanford.edu/news/reflections-foundation-models
- Sutton, *The Bitter Lesson*: http://incompleteideas.net/IncIdeas/BitterLesson.html
- Lilian Weng, *Prompt Engineering*: https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/
- Hugging Face PEFT docs: https://huggingface.co/docs/peft/index
- Wikipedia, *Foundation model*: https://en.wikipedia.org/wiki/Foundation_model
- Wikipedia, *Fine-tuning (deep learning)*: https://en.wikipedia.org/wiki/Fine-tuning_(deep_learning)

## Next

11 LLMs › multimodal / vision-language models: Flamingo, LLaVA, SigLIP-based VLMs, and
how a vision backbone is wired to a language model.
