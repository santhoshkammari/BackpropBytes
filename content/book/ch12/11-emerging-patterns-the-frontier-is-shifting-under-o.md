# Emerging Patterns — The Frontier Is Shifting Under Our Feet

## Idea
The LLM field is moving fast. This section follows a health assistant, MediPal, through the newest patterns: multimodal models, world models, synthetic data, distillation, small and on-device models, federated and continual learning, model merging, and the open-source ecosystem.

## Picture
```mermaid
flowchart TD
  A["MediPal needs"] --> B["See, hear, read<br/>multimodal models"]
  A --> C["More training data<br/>synthetic data, model collapse risk"]
  C --> D["Teacher to student<br/>distillation, dark knowledge"]
  D --> E["Small models<br/>data quality over size"]
  E --> F["Run on phone<br/>INT4 quantization, hybrid cloud"]
  A --> G["Learn across hospitals<br/>federated learning + LoRA"]
  G --> H["Keep old knowledge<br/>continual learning"]
  H --> I["Combine specialists<br/>model merging: soups, TIES, DARE"]
  F --> J["All made possible by<br/>open-source ecosystem"]
  I --> J
```

Kept dodging "emerging patterns." Field moves fast. Write today, obsolete next Tuesday. New model drops every week. New technique blows up on Twitter. Benchmarks reshuffle. Kept waiting for things to settle. They didn’t. So: moving target. Dive now.

Patterns here reshape how teams build, train, and deploy language models. Not speculative research. Production reality now. Multimodal models that see and hear. Tiny models that hit above weight. Methods that stitch separate models together and beat each part alone. Open-source ecosystem moving fast enough to rattle closed-model providers.

Make it concrete. Build personal health assistant called **MediPal**. It must read text (patient notes), inspect images (photos of skin conditions), hear audio (spoken symptom descriptions), run on phone without internet when needed, and learn new medical guidelines without forgetting old ones. MediPal forces every emerging pattern in this section.

## Multimodal Models — Teaching Machines to See, Hear, and Read

Text alone not enough. Patient says “this rash appeared yesterday” and shows arm. MediPal must process words plus image together, in context, as one thought. Multimodal problem.

Old approach: **duct-tape method**. Train vision model here. Train language model there. Glue with small projection layer. Vision encoder (say, Vision Transformer) turns image into embedding-vector sequence. Projection layer maps those vectors into same space as language model token embeddings. Then feed image embeddings plus text tokens into language model as one long sequence. Language model treats both with same attention mechanism.

Models like LLaVA (Large Language and Vision Assistant) work this way. Modular. Practical. Swappable pieces. But ceiling exists. Vision encoder trained separately with its own objectives. Language model trained separately with its own objectives. Projection layer must bridge two independently built worlds. Like translator between minds built differently. Communication works. Nuance leaks away.

Alternative: Gemini-style. Train one model on text, images, and audio from start. Every modality tokenized into shared embedding space. No projection layer because no gap exists. Model learns from first step that visual rash pattern, word “rash”, and spoken sound /ræʃ/ point to same concept.

First reaction to "natively multimodal": marketing for duct-tape method plus bigger budget. Wrong. Architectural difference real. In natively multimodal model, attention flows across modalities at every layer, not only input boundary. Image patch can attend directly to word in question, and reverse, through full network depth.

Toy example. MediPal gets three inputs: text prompt (“Is this melanoma?”), mole photo, audio clip describing when it appeared.

```python
# Modular approach (duct-tape)
image_tokens = vision_encoder(photo)           # 256 embedding vectors
text_tokens  = tokenizer("Is this melanoma?")  # 5 token embeddings
audio_tokens = whisper_encoder(audio_clip)      # 80 embedding vectors

# Project image and audio into LLM's space
image_projected = projection_layer_img(image_tokens)  # 256 vectors, now in LLM-dim
audio_projected = projection_layer_aud(audio_tokens)   # 80 vectors, now in LLM-dim

# Concatenate everything into one sequence
combined = concat(image_projected, audio_projected, text_tokens)
# Shape: (341 tokens, d_model)

answer = language_model(combined)

# Unified approach (Gemini-style)
# All inputs go through one shared tokenizer/encoder
all_tokens = unified_tokenizer(photo, audio_clip, "Is this melanoma?")
# Shape: (341 tokens, d_model) — but ALL learned jointly from scratch

answer = unified_model(all_tokens)
```

Code looks similar. Difference: what learned together versus apart. Modular version: vision encoder never “heard” language. Unified version: every parameter shaped by all three modalities together.

Practical choice depends on budget. Training natively multimodal model needs huge compute—thousands of GPUs for months. Modular approach lets us take strong existing LLM, attach pre-trained vision encoder, fine-tune projection layer. Team of five engineers can do that in week. Most production systems use modular approach today. Unified approach belongs mostly to frontier labs with frontier budgets.

Limit sets up next problem: multimodal models big. GPT-4V estimated above trillion parameters. Even modest modular setup lands in tens of billions. MediPal cannot run that on phone. Need much smaller models.

## World Models — Imagining Before Acting

Before shrinking models, one ambitious idea matters. It may change what “understanding” means for AI.

Doctor examining rash does not only pattern-match against memorized lookup table. Doctor has internal model of skin—how infections spread, how allergic reactions progress, what delayed treatment does. Doctor simulates future. “If this is contact dermatitis and patient keeps seeing allergen, it spreads to nearby areas over next days.” AI researchers call that internal simulation a **world model**.

Current LLMs lack this. They predict next token. Spectacular at that. But no internal representation of how world works. They can write well about gravity without concept of objects falling.

Yann LeCun at Meta pushes this hardest. His proposed architecture, **JEPA** (Joint Embedding Predictive Architecture), differs from standard language models. Instead of predicting raw pixels or raw tokens, JEPA predicts future states in abstract representation space. Goal: predict gist of what happens next, not exact pixels.

Tiny example. MediPal watches 3-second video of wound cleaning.

```text
# Standard next-frame prediction (what most video models do):
# Input: frame_1, frame_2, frame_3
# Predict: every pixel of frame_4
# Problem: there are millions of pixels, most are irrelevant background

# JEPA-style prediction:
# Input: encode frame_1, frame_2, frame_3 into compact representations
# z1 = encoder(frame_1)  → 512-dimensional vector
# z2 = encoder(frame_2)  → 512-dimensional vector
# z3 = encoder(frame_3)  → 512-dimensional vector
#
# Predict: z4_predicted = predictor(z1, z2, z3)
# This is a 512-dimensional vector capturing the "essence"
# of what happens next — not the exact pixels.
#
# Train by: making z4_predicted close to encoder(frame_4)
# in representation space, NOT in pixel space.
```

Key difference: abstraction level. Exact-pixel prediction wastes capacity on irrelevant detail—background wall texture, nurse-hand shadow. Representation-space prediction focuses on what matters: wound being cleaned, gauze absorbing fluid, bleeding slowing.

Why this may improve planning: if model predicts abstract future states, it can “mentally rehearse” actions and choose best predicted outcome. Closer to human planning than next-token prediction.

OpenAI’s Sora hints at practical world models. Sora makes physically consistent videos—objects fall, reflections behave, physics mostly works. Debate remains: real physics understanding or spectacular pattern memorization? Boundary between memorization and understanding still unclear.

World models still early. MediPal cannot use them in production yet. But frontier points here—away from “predict next token” toward “build internal simulation of reality.” If that works, AI system design changes everywhere.

For now, bigger problem: training data. Need lots. Real medical data expensive, scarce, privacy-restricted. Next step: generate our own.

## Synthetic Data — When Models Train Models

Uncomfortable truth: internet is running out of high-quality text. Researchers at Epoch AI estimate publicly available, high-quality English text may run out by 2026. Model hunger keeps growing. Something must change.

Industry answer: synthetic data—training data generated by AI models. Strange part: it works far better than expected.

MediPal example. Need tens of thousands of doctor-patient dialogues. Cannot use real conversations because of privacy rules. So use strong teacher model (say GPT-4) to generate synthetic dialogues.

```python
# Step 1: Create diverse patient personas
personas = [
    "45-year-old construction worker, lower back pain, skeptical of doctors",
    "22-year-old college student, recurring headaches, anxious",
    "68-year-old retired teacher, joint stiffness, hard of hearing",
]

# Step 2: Generate synthetic dialogues with a teacher model
for persona in personas:
    prompt = f"""You are a patient: {persona}
    Generate a realistic dialogue between this patient and a primary
    care physician during a 10-minute appointment.
    Include medical terminology where a doctor naturally would.
    Include realistic moments of confusion or miscommunication."""

    dialogue = teacher_model.generate(prompt)

# Step 3: Quality filtering — this is where the magic lives
# Not every generated dialogue is good.
# Filter by: medical accuracy, dialogue realism, diversity
for dialogue in generated_dialogues:
    accuracy_score = medical_verifier(dialogue)
    diversity_score = compare_to_existing(dialogue, all_dialogues)
    if accuracy_score > 0.85 and diversity_score > 0.3:
        training_data.append(dialogue)
```

Step 3 filtering matters most. Difference between useful synthetic data and garbage-model fuel is mostly filtering. Unfiltered synthetic data brings repetitive patterns, factual errors, and bland uniformity that slowly erodes capability.

That erosion has name: **model collapse**. Recursive training does it—model A generates data, model B trains on it, model B generates data, model C trains on that. Distribution narrows each generation. Rare but important patterns disappear. Like photocopying photocopy. Each round loses fidelity. Repeat enough and text becomes unreadable.

Oxford and Cambridge researchers showed this in 2023. After several recursive generations, models lose distribution tails. Unusual, rare, nuanced patterns fade. What remains: bland, confident, homogeneous output. Model does not crash. Worse: it keeps sounding fluent, so degradation can hide until critical moment.

Mitigation is practical. Mix synthetic data with real data—even small amount of genuine human text anchors distribution. Enforce diversity during generation—vary prompts, personas, temperature. Filter hard against existing dataset to reject near-duplicates.

For MediPal, synthetic data solves privacy problem. We can generate hundreds of thousands of realistic medical conversations without touching real patient record. But teacher model doing that is huge. Every synthetic example costs API money. Next step: compress that knowledge into smaller model.

## Distillation at Scale — Compressing Giants into Pocket-Sized Models

Knowledge distillation sounds almost fake: take large expensive teacher model, train small cheap student to mimic it. Student does not learn straight from raw data. Student learns teacher behavior—output probabilities, intermediate representations, even teacher “thought process.”

Core idea simple. Teacher predicting next token does not output one answer. It outputs full probability distribution over vocabulary. “fever” might get 0.62, “temperature” 0.20, “heat” 0.05, and so on. That distribution carries more information than hard label (“answer is fever”). Student learns right answer, teacher confidence, and plausible alternatives. This is **dark knowledge**—information hidden in distribution shape, not visible in top-1 prediction.

MediPal distillation at scale looks like this:

```python
# Teacher: a large 70B parameter model
# Student: our target 3B parameter model for on-device deployment

# Phase 1: Generate teacher outputs with full probability distributions
for prompt in medical_prompts:
    teacher_logits = teacher_model(prompt)  # raw scores over vocabulary
    # Shape: (seq_len, vocab_size) — e.g., (128, 32000)

    # We keep the FULL distribution, not only the top answer
    teacher_probs = softmax(teacher_logits / temperature)
    # temperature > 1 "softens" the distribution
    # making the dark knowledge more visible

# Phase 2: Train student to match teacher's distributions
for prompt, teacher_probs in distillation_dataset:
    student_logits = student_model(prompt)
    student_probs = softmax(student_logits / temperature)

    # KL divergence: how different are student and teacher distributions?
    distill_loss = kl_divergence(teacher_probs, student_probs)

    # Also train on hard labels for grounding
    hard_loss = cross_entropy(student_logits, correct_token)

    # Combined objective
    total_loss = 0.7 * distill_loss + 0.3 * hard_loss
    total_loss.backward()
```

**temperature** matters. Temperature 1 gives normal output distribution. Raise to 2 or 3, distribution flattens—low-probability alternatives rise, dark knowledge shows up better. Student sees more teacher uncertainty. Like making teacher think out loud instead of blurting answer.

This is how models like Phi-3 and Gemma were trained. Microsoft did not train Phi-3 on raw web text. They used larger models to generate “textbook-quality” training data and distilled capabilities from stronger systems. Result: 3.8 billion parameter model competing with models ten times larger.

Distillation has limits. Infinite knowledge does not fit in finite small model. Student always loses something. For MediPal, distilled 3B model may handle common conditions well but struggle on rare diseases. Real question: how small can model get and still stay useful?

## Small Language Models — The Data Quality Revolution

For years, LLM story was simple: more parameters = better performance. GPT-2 had 1.5 billion. GPT-3 jumped to 175 billion. Scaling laws seemed clear. Then Microsoft released Phi-2 at 2.7 billion parameters, and it matched models 10 to 25 times larger on reasoning benchmarks. Assumption about size cracked.

First reaction: skepticism. Models that “match GPT-3.5” often match only on cherry-picked tasks and fail elsewhere. But more SLMs kept arriving—Phi-3, Gemma, Qwen-2, SmolLM—and pattern held across broader evaluations. Something real was happening.

Shift was from “scale model” to “scale data quality.” Phi team described training on “textbook-quality” data. Instead of billions of raw internet tokens—Reddit comments, dead forums, SEO spam—they curated and generated data that teaches reasoning step by step, like strong textbook. This is **curriculum learning**—presenting examples in deliberate order, from basics to advanced use.

Toy example for data quality over quantity. Train MediPal to separate common cold from flu.

```text
# Low-quality web-scraped training example:
# "ugh flu season is the worst lol my throat hurts 🤧
#  anyone else feel like death?? taking dayquil rn"
#
# What does the model learn from this?
# Maybe that "flu" correlates with informal language.
# Maybe that emoji appear near illness words. Not useful.

# High-quality textbook-style training example:
# "Patient presents with sudden onset of high fever (>101°F),
#  body aches, and fatigue. Key differentiator from common cold:
#  cold symptoms develop gradually over 1-3 days with predominant
#  nasal congestion, while influenza onset is abrupt with systemic
#  symptoms preceding respiratory ones."
#
# What does the model learn from this?
# Diagnostic reasoning. Differential features. Clinical logic.
# One example like this is worth thousands of Reddit posts.
```

Implication big. 3B model trained on 3 trillion carefully curated tokens can beat 30B model trained on 3 trillion unfiltered web tokens. Parameters are hardware. Data is software deciding what that hardware can do.

For MediPal, this matters directly. We cannot run 70B model on phone. But 3B model trained on medical-domain textbook-quality data and distilled from frontier model? Feasible. Maybe even better than general-purpose 13B model on our task. Core SLM lesson: when domain is known, data curation beats parameter count.

But 3B model still exceeds 6 GB in full precision. Phone maybe has 6-8 GB RAM total, shared with OS and other apps. Need next step: shrink more.

## On-Device AI — Intelligence Without the Cloud

Putting MediPal on phone means solving three constraints at once: model must fit memory, run fast enough for real-time conversation, and stay medically useful. These constraints fight each other constantly.

Main tool is **quantization**: store weights with fewer bits. FP32 uses 32 bits, or 4 bytes, per weight. FP16 uses 2 bytes. 4-bit quantization uses half byte. 3B parameter model drops from 12 GB (FP32) to 6 GB (FP16) to about 1.5 GB (4-bit). Last number fits on modern phone.

```text
# Memory math for MediPal's on-device model
#
# Model: 3 billion parameters
#
# FP32: 3B × 4 bytes = 12 GB   ← won't fit on any phone
# FP16: 3B × 2 bytes = 6 GB    ← tight, leaves no room for OS
# INT4: 3B × 0.5 bytes = 1.5 GB ← fits with room to spare
#
# Quality comparison (roughly):
# FP32 → FP16: negligible quality loss (~0.1% on benchmarks)
# FP16 → INT4: noticeable but manageable (~1-3% quality drop)
#
# At INT4, our 3B MediPal takes ~1.5 GB RAM
# A typical modern phone has 8 GB
# Leaving ~5 GB for the OS, apps, and KV-cache during inference
```

Modern phones also ship with dedicated AI accelerators—Apple Neural Engine, Qualcomm Hexagon NPU, Google Tensor Processing Unit. These chips handle transformer matrix multiplications far faster than general-purpose CPU.

Important limit: on-device does not mean on-par. 3B quantized phone model is strong engineering, not replacement for 70B cloud model on hard medical reasoning. Honest MediPal design is hybrid. On-device model handles fast common tasks—symptom triage, medication reminders, basic Q&A—with zero latency and full privacy. Hard cases—rare conditions, complex drug interactions, ambiguous imaging—route to stronger cloud model. Small model is first-pass filter. Cloud model is specialist.

Industry is converging on this hybrid pattern: on-device for speed and privacy, cloud for capability. That split requires knowing what small model can do and where it fails. In practice, build confidence calibration so model knows when to say “I should escalate this.”

## Federated Learning for LLMs — Training Without Sharing Secrets

MediPal runs across 50 hospitals. Each hospital has thousands of patient interactions that could improve model. But patient data is regulated—HIPAA in US, GDPR in Europe. We cannot pull all data into central server. Data must stay local.

**Federated learning** flips workflow. Instead of bringing data to model, bring model to data. Each hospital gets MediPal copy and fine-tunes on local data. Hospitals share only model updates—weight changes—not raw data. Central server aggregates updates into improved global model. Actual patient conversations never leave hospital.

```text
# Federated learning: one round
#
# Start: global model with weights W_global
#
# Hospital A: fine-tunes on local data → gets W_A
# Hospital B: fine-tunes on local data → gets W_B
# Hospital C: fine-tunes on local data → gets W_C
#
# Central server receives only the DELTAS (changes):
# ΔW_A = W_A - W_global
# ΔW_B = W_B - W_global
# ΔW_C = W_C - W_global
#
# Aggregate (simplest version — FedAvg):
# W_new_global = W_global + (1/3)(ΔW_A + ΔW_B + ΔW_C)
#
# Send W_new_global back to all hospitals
# Repeat for many rounds
```

Most common aggregation algorithm is **Federated Averaging** (FedAvg): each client trains a few local epochs, then server averages resulting weights. Simple. Surprisingly effective. Still hides real problems.

Biggest problem is **data heterogeneity**. Hospital A may be pediatric. Hospital B geriatric. Hospital C trauma. Data distributions differ radically. Average all updates and you can get model mediocre at everything instead of strong at anything. This is **non-IID problem** (non-independent and identically distributed). It remains one of hardest federated learning problems.

For LLMs, full fine-tuning in federated setting is impractical. Shipping billions of weight updates back and forth is slow and expensive. Practical answer: federated fine-tuning with parameter-efficient methods like LoRA. Each hospital trains only small adapter weights—maybe 0.1% of full model—and shares only those. Communication cost drops by orders of magnitude while personalization remains useful.

Privacy guarantee has catch. Data staying on device sounds airtight. But model updates can still leak training information—attackers can sometimes reconstruct examples from gradient updates alone. Defense is **differential privacy**: add carefully calibrated noise before sharing updates. This provably bounds influence of any one data point. Tradeoff: more privacy noise hurts model quality. Tuning privacy versus utility is hard.

Federated learning protects data privacy. But new problem appears: MediPal keeps updating. Every update can overwrite older knowledge.

## Continual Learning — The Catastrophic Forgetting Problem

Fine-tune MediPal on dermatology. It gets great at skin conditions. Fine-tune on cardiology. It gets great at heart conditions. Test dermatology again and half knowledge is gone. Cardiology training overwrote dermatology knowledge. This is **catastrophic forgetting**. Stubborn deep learning problem.

Cause: neural networks store knowledge across shared parameters. New task training changes those parameters for new data, and distorts representations encoding old data. Like one notebook for all medical notes, where learning cardiology means erasing dermatology pages to make room.

Concrete example of catastrophic forgetting:

```text
# Before cardiology fine-tuning
medipal("Describe treatment for contact dermatitis")
→ "Contact dermatitis is treated by identifying and avoiding the
   allergen. Topical corticosteroids reduce inflammation. For severe
   cases, oral prednisone tapers over 2-3 weeks..."
# Accurate, detailed, clinically sound.

# After 3 epochs of cardiology fine-tuning
medipal("Describe treatment for contact dermatitis")
→ "Contact dermatitis treatment involves... monitoring cardiac
   rhythms and... applying appropriate interventions for the
   presenting condition..."
# The model is leaking cardiology language into dermatology answers.
# The dermatology knowledge has been partially overwritten.
```

Three solution families emerged. Each has tradeoffs.

First family is **regularization-based**. Idea: find weights important for old tasks and penalize changing them. **Elastic Weight Consolidation** (EWC) uses Fisher information matrix to estimate how important each weight is for previous tasks. New training adds penalty against large changes to important weights. Problem: Fisher matrix for billions of parameters is costly to compute and store, and system becomes rigid as tasks accumulate.

Second family is **replay-based**. Keep small buffer of old-task examples and mix them into new training. Crude. Also very effective. Replaying even 1-5% of old data during new training cuts forgetting sharply. For MediPal, keep curated dermatology examples and mix them into every future run. Downside: storage grows with each task, and privacy-sensitive settings may forbid keeping old examples.

Third family is **architecture-based**. Instead of forcing same parameters to do everything, allocate separate parameters per task. LoRA adapters fit this naturally: one small adapter for dermatology, one for cardiology, one for neurology. Base model stays frozen—untouched, unforgotten. At inference, load adapter matching task. Elegant, but requires knowing task at inference time, which is not always obvious.

Expected one clear winner. None exists. Field still unsettled. In production, most systems combine methods—often replay plus adapter isolation—and accept some forgetting. Continual learning for LLMs remains active, humbling research.

Another path exists for combining knowledge from multiple models. Skip training fix entirely. Ask different question: can we merge separately trained models after training?

## Model Merging — Frankenstein, but It Works

This part makes people stare twice. Take two separately fine-tuned models—one strong at dermatology, one strong at cardiology—and average their weights. That is whole trick. Result can be one model good at both. No extra training. No replay buffer. No adapter switching.

First reaction: disbelief. Sounds like averaging French chef and Japanese chef and expecting both cuisines. But it works. Reason lives in neural-network loss landscape structure.

Simplest version is **model soups**, from Wortsman et al. in 2022. Recipe is simple:

```text
# Model Soups: simplest model merging
#
# Start with: base_model (pre-trained, same for all)
#
# Fine-tune separately:
# model_derm = fine_tune(base_model, dermatology_data)
# model_card = fine_tune(base_model, cardiology_data)
# model_neuro = fine_tune(base_model, neurology_data)
#
# Merge by averaging weights:
# merged_weights = (model_derm.weights + model_card.weights
#                   + model_neuro.weights) / 3
#
# That's it. merged_model now has capabilities from all three.
```

Why does this work? All models started from same base model. Fine-tuning moves each one a short distance through weight space from common start. Picture loss landscape as terrain. Fine-tuned models sit in neighboring valleys. Averaging puts you in middle. If landscape is smooth—often true for well-trained large models—middle is also good.

Useful analogy: paint mixing. Three paint tubes—red, blue, green—made by same manufacturer with same base mix predictably. Different manufacturers with different bases make mud. Same rule here. Model merging needs shared base model. Models trained from scratch with different data and initializations cannot be meaningfully averaged.

Uniform averaging is baseline. Better methods improve on it.

**TIES-Merging** (Trim, Elect Sign, and Merge) targets one problem: two fine-tuned models may push same weight in opposite directions. Naive averaging cancels both and loses both signals. TIES computes “task vectors” (difference between each fine-tuned model and base model), trims small deltas as noise, resolves sign conflicts by majority vote, then merges only surviving sign-consistent deltas.

```text
# TIES-Merging walkthrough
#
# Base model weight for one parameter: 0.50
# Dermatology model pushed it to: 0.65  → task vector: +0.15
# Cardiology model pushed it to: 0.38   → task vector: -0.12
#
# Naive average: (0.65 + 0.38) / 2 = 0.515
# The two changes nearly cancel out — knowledge destroyed.
#
# TIES approach:
# 1. TRIM: drop task vectors smaller than a threshold
#    If threshold = 0.10, both survive (|+0.15| > 0.10, |-0.12| > 0.10)
#
# 2. ELECT SIGN: majority vote on direction
#    Two vectors: +0.15 and -0.12. One positive, one negative.
#    If more task vectors across all models vote positive: keep positive.
#    Say positive wins → discard the -0.12 vector.
#
# 3. MERGE: average the surviving vectors
#    Result: 0.50 + 0.15 = 0.65
#    The dermatology knowledge is preserved instead of being cancelled.
```

**DARE** (Drop And REscale) uses different trick: randomly zero some task-vector elements, then rescale survivors. Sounds destructive. In practice, it regularizes and reduces interference between merged models. Similar to dropout during training—randomness forces surviving parameters to carry more independent information.

For MediPal, model merging opens useful workflow. Train dermatology specialist. Train cardiology specialist. Train pediatrics specialist. Merge them. Ship one model instead of three—no adapter switching, no routing logic, no extra infrastructure. Use merged model like any single model. If merge underperforms, try different merge method or weights. Iteration takes minutes, not days of retraining.

Why some merges work beautifully and others fail? Honest answer: theory is incomplete. We know models fine-tuned from same base often merge well. We know very different domains are riskier than similar ones. Beyond that, much is empirical. Try, evaluate, iterate. Model merging is most “let’s see what happens” tool in modern LLM kit, and somehow it works.

## The Open-Source Ecosystem — An Acceleration Nobody Predicted

Everything in this section—multimodal models, SLMs, distillation, model merging—would stay academic curiosity for many practitioners without open-source ecosystem making them accessible.

When Meta released LLaMA in February 2023, landscape changed. Within weeks, community turned it into instruction-following models (Alpaca, Vicuna), quantized it for consumer GPUs (GPTQ, GGML), and started merging variants on Hugging Face. Explosion of experimentation. No single company could have orchestrated it.

By 2024, open-source landscape had matured into real ecosystem. Llama 3 from Meta. Mistral and Mixtral from Mistral AI. Qwen from Alibaba. DeepSeek from Chinese startup that shocked community with reasoning near much larger closed models. Each release pushed others forward. Each raised baseline of what was freely available.

Infrastructure around models matters too. Hugging Face became GitHub for model weights—500,000+ hosted models, searchable and downloadable. vLLM made high-throughput inference accessible. llama.cpp brought LLM inference to CPUs and consumer hardware through aggressive quantization. GGUF became standard for sharing quantized models. LoRA and QLoRA made single-GPU fine-tuning possible. LMSYS Chatbot Arena gave crowd-based evaluation many people trust more than corporate benchmarks.

For MediPal, open-source ecosystem makes project feasible. We can take Llama 3 8B as base, fine-tune with LoRA on medical data, quantize to 4-bit with GGUF, merge with separately trained specialist using TIES, and deploy on-device with llama.cpp. Every link in chain is open source. Two years ago, any one step needed team inside well-funded company. Now solo developer can do it over weekend with rented A100.

One direct warning: open-weight is not same as open-source. Most model releases ship weights under usable licenses but do not release training data or training code. You can use model, but cannot reproduce how it was built. Safety concerns are real too—openly released capable model can be fine-tuned past safety guardrails. Community is still negotiating where lines belong. Ongoing, imperfect, very important balance between capability and responsibility.

Trajectory is clear. Gap between closed frontier models and best open models has shrunk quarter by quarter. DeepSeek V2 and Llama 3 70B trade blows with GPT-4 on many benchmarks. In specific fine-tuned domains, open models often win. Era where closed APIs were only serious production option is ending. Not fully ended—closed frontier models still lead hardest tasks—but trend is unmistakable.

## Recall
1. How does the modular (duct-tape) multimodal approach differ from the natively multimodal (Gemini-style) approach?
2. What does JEPA predict, and why is that better than predicting pixels?
3. What is model collapse, and how do you mitigate it?
4. What is dark knowledge in distillation, and why raise the temperature?
5. What made small models like Phi-2 match models many times larger?
6. How much memory does a 3B model need at FP32, FP16 and INT4, and what hybrid design does the section suggest?
7. In federated learning, what is shared, and what are the non-IID and privacy problems?
8. Name the three families of continual-learning solutions.
9. Why does model merging work, and what does TIES-Merging add over plain averaging?

<details><summary>Answers</summary>

1. Modular: a separately trained vision encoder plus a projection layer feed embeddings into a separately trained LLM. Native: one model trained on text, images and audio from the start in a shared embedding space, so attention flows across modalities at every layer.
2. It predicts future states in an abstract representation space (for example a 512-dimensional vector), not raw pixels. It does not waste capacity on irrelevant detail like background texture and focuses on what matters.
3. Recursive training on model-generated data narrows the distribution each generation, so rare patterns in the tails disappear and output becomes bland but fluent. Mitigate by mixing in real data, enforcing diversity in generation, and filtering near-duplicates.
4. Dark knowledge is the information in the shape of the teacher's full probability distribution (confidence and plausible alternatives), not just the top answer. A temperature of 2 or 3 flattens the distribution so low-probability alternatives become more visible to the student.
5. Scaling data quality instead of parameters: curated and generated textbook-quality data and curriculum learning, from basics to advanced use.
6. 12 GB at FP32, 6 GB at FP16, about 1.5 GB at INT4. Hybrid: the on-device model handles fast common tasks with privacy, and hard cases route to a stronger cloud model.
7. Only model updates (weight deltas, or just small LoRA adapters) are shared, never raw data. Non-IID: different hospitals have very different data, so averaging can give a mediocre model. Privacy: updates can still leak data, so differential privacy adds calibrated noise, at some cost to quality.
8. Regularization-based (for example EWC with the Fisher information matrix), replay-based (mix 1–5% of old data into new training), and architecture-based (separate parameters per task, such as one LoRA adapter per domain).
9. Models fine-tuned from the same base sit in neighboring valleys of a smooth loss landscape, so their average is also good. TIES trims small task-vector deltas, elects a sign by majority vote, and merges only sign-consistent deltas, so opposite pushes do not cancel out.

</details>

## Related on BackpropBytes
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [Lineage: training precision formats](../learn/27-lineage-training-precision-formats.html)
- [07 Computer Vision](../parts/07-computer-vision.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
- [12 MLOps](../parts/12-mlops.html)
