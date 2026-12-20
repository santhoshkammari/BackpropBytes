# 427 — Synthetic Data for Training

**Part:** 11 Retrieval, Search & Generative Models
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Synthetic data is training data produced by a model or a simulator instead of collected from the world. The loop is always the same shape: a **generator** writes examples, a **filter or verifier** decides which ones survive, and the survivors train the **next model** (which may become the next generator). Every stage is a design choice, and every choice shows up later as capability, bias, or collapse.

Three forces made this central:

- **The data wall.** High-quality human text is finite. Scaling experiments show that repeating data for up to about four epochs is nearly as good as unique data at fixed compute, but the value of extra epochs decays to zero after that (Muennighoff et al., 2305.16264). Models now need more tokens than the web can cleanly supply.
- **Cost and control.** A teacher can write a million examples for far less than a human can label them, and the mix can be steered: harder, rarer, safer, multilingual, domain-specific.
- **Coverage.** Synthetic generation can fill the long tail (rare languages, edge cases, code paths) that naturally collected data misses.

The same machinery sits under this whole section. It trains LLMs (instruction data, reasoning traces, preference pairs), it trains diffusion models (synthetic image classification data, distilled samplers, preference pairs), and it is used by them. The two long reads in this section (Diffusion Models; Modern Breakthroughs in Generative AI) supply the generative-model background; this note follows the data.

## Deep reads

### Source 1: Self-Instruct (Wang et al., 2022)
**URL:** https://arxiv.org/abs/2212.10560

- Starts from **175 human-written seed tasks**, one instruction and one instance each.
- Each round samples **8 in-context tasks: 6 human, 2 previously generated**. The two generated ones push diversity; the human ones anchor style.
- The model is asked to classify the new instruction, then generate input-output instances for it (classification and non-classification get different templates).
- Filter rules: ROUGE-L with any existing instruction must be **< 0.7**; reject keywords such as image/picture/graph; reject too-long or too-short instructions; reject instances whose output merely repeats the input.
- Final corpus: **52,445 instructions** (11,584 classification, 40,861 non-classification) and **82,439 instances** (35,878 with empty input).
- GPT-3 fine-tuned on it beats base GPT-3 by **+33.1%** on Super-NaturalInstructions and comes close to InstructGPT-001; human eval leaves a 5% gap.
- [checked]

### Source 2: Unnatural Instructions (Honovich et al., 2022)
**URL:** https://arxiv.org/abs/2212.09689

- Even fewer seeds: **15 instructions** (3 examples × 5 seeds), with text-davinci-002 asked to write a fourth example.
- **68,478 examples collected, 64,000 used**, then paraphrase expansion to about **240,000** examples.
- Only about half the generated examples are correct, by the authors' own analysis, yet the noisy corpus still teaches: an 11B T5 trained on it beats T0++ and Tk-Instruct on SuperNI, BIG-bench Hard and LMentry.
- Lesson: noise is tolerable when it is diverse and structurally consistent; verification matters more as the corpus grows.
- [checked]

### Source 3: Alpaca (Stanford CRFM, 2023)
**URL:** https://crfm.stanford.edu/2023/03/13/alpaca.html

- 52K Self-Instruct-style demonstrations from text-davinci-003, used to fine-tune LLaMA-7B.
- The team reports the whole reproduction at **under $600**.
- It made instruction tuning a commodity: a small open model trained on teacher output behaved qualitatively like text-davinci-003.
- [checked]

### Source 4: Evol-Instruct / WizardLM (Xu et al., 2023)
**URL:** https://arxiv.org/abs/2304.12244

- Starts from the 52K Alpaca instructions, runs **four evolution epochs** with ChatGPT, ends at about **250K instructions**.
- Six operators: five **in-depth** (add constraints, deepen the question, concretize, add reasoning steps, complicate the input) and one **in-breadth** (mutate into a new instruction). An **elimination** step drops evolutions that failed, paraphrased the parent, or became trivial.
- WizardLM-7B was trained on a **70K subset**, chosen to match Vicuna's data volume; it beats Vicuna by 12.4% win rate on the Evol-Instruct test set and 3.8% on Vicuna's set.
- WizardCoder (2306.08568) applies the same operators to code instructions.
- [checked]

### Source 5: Orca and Orca 2 (Mukherjee et al., 2023; Mitra et al., 2023)
**URLs:** https://arxiv.org/abs/2306.02707 · https://arxiv.org/abs/2311.11045

- Orca-13B learns from **explanation traces**, step-by-step reasoning and complex instructions, using FLAN-v2 queries: about **5M ChatGPT responses followed by about 1M GPT-4 responses**, with system messages controlling how detailed the answer is.
- Zero-shot Big-Bench Hard: **Orca 49.7 vs ChatGPT 48.9 vs Vicuna-13B 23.3**; on AGIEval it beats Vicuna by 42%.
- Orca 2 goes further: teach the small model several reasoning strategies (step-by-step, recall-then-generate, direct) and let it choose per task, instead of forcing it to imitate one teacher style. It is evaluated on 15 benchmarks, ~100 tasks, 36K prompts, and matches models 5-10× larger on complex zero-shot tasks.
- [checked]

### Source 6: Magpie (Xu et al., 2024)
**URL:** https://arxiv.org/abs/2406.08464

- Seed-free synthesis: prompt an aligned model with only the chat template up to the user turn, and it writes the user query itself.
- Llama-3-Instruct produced **4M instructions**; **300K high-quality instances** were selected.
- Cost: **206 GPU hours** for the 8B "Air" set, **614** for the 70B "Pro" set, with no API access.
- The paper names the core problem: diversity tends to shrink as synthetic datasets grow.
- [checked]

### Source 7: Distilling the Knowledge in a Neural Network (Hinton et al., 2015)
**URL:** https://arxiv.org/abs/1503.02531

- Softmax with temperature: `q_i = exp(z_i / T) / Σ_j exp(z_j / T)`. Raising T softens the distribution and exposes the relative probabilities of wrong classes ("dark knowledge").
- The student is trained on the teacher's soft targets, optionally mixed with hard labels; the soft loss is weighted by **T²** because its gradients shrink by 1/T².
- Matching logits is the limit of distillation as T → ∞.
- [checked]

### Source 8: Sequence-Level Knowledge Distillation (Kim & Rush, 2016)
**URL:** https://arxiv.org/abs/1606.07947

- Instead of matching per-token distributions, train the student on **sequences generated by the teacher**. The student learns the teacher's output distribution, not just its local probabilities.
- The distilled NMT student runs **10× faster** and is **+4.2 BLEU (greedy) / +1.7 (beam)** over a baseline without distillation; it almost removes the need for beam search.
- [checked]

### Source 9: On-Policy Distillation / GKD (Agarwal et al., 2024)
**URL:** https://arxiv.org/abs/2306.13649

- The mismatch: teacher-written sequences are not what the student will see at inference, so early student mistakes compound.
- GKD trains on **student-generated sequences**, with the teacher scoring each token. λ mixes on-policy and off-policy data; β interpolates forward KL (mode-covering) and reverse KL (mode-seeking); SeqKD is the off-policy special case.
- With a T5-XL (~3B) teacher, on-policy distillation beats supervised KD and plain fine-tuning across student sizes.
- [checked]

### Source 10: MiniLLM (Gu et al., 2023)
**URL:** https://arxiv.org/abs/2306.08543

- Replaces forward KL with **reverse KL**, which is mode-seeking: the student concentrates on the teacher's high-probability modes instead of spreading mass over regions the small student cannot model well.
- Optimized on-policy with policy gradients, teacher-mixed sampling, length normalization and PPO-style clipping. ICLR 2024.
- [checked]

### Source 11: DistiLLM (Ko et al., 2024)
**URL:** https://arxiv.org/abs/2402.03898

- A skew-KL objective plus an adaptive off-policy scheme that uses student-generated outputs only where they help.
- Reports up to **4.3× speedup** over recent KD methods while matching or beating them on instruction-following.
- [checked]

### Source 12: Distilling Step-by-Step (Hsieh et al., 2023)
**URL:** https://arxiv.org/abs/2305.02301

- Distill **rationales**, not just answers: the small model learns to produce the reason as an extra supervision target.
- A 770M T5 trained this way beats a few-shot prompted **540B PaLM** using 80% of the data, while ordinary fine-tuning of the same T5 struggles with 100%.
- [checked]

### Source 13: DeepSeek-R1 distillation (DeepSeek-AI, 2025)
**URL:** https://arxiv.org/abs/2501.12948

- R1's post-training produced about **800K SFT samples**: 600K reasoning-related and 200K non-reasoning (writing, QA, translation, code repair).
- Six dense students were trained by plain SFT on those traces: Qwen2.5 at 1.5B, 7B, 14B, 32B and Llama at 8B, 70B. The paper is explicit that the distills use **only SFT, no RL**.
- Result: R1-Distill-Qwen-32B beats o1-mini on several math and reasoning benchmarks. For small models, distilling a strong teacher beats re-running RL from scratch.
- [checked]

### Source 14: Textbooks Are All You Need / phi-1 (Li et al., 2023)
**URL:** https://arxiv.org/abs/2306.11644

- A **1.3B**-parameter code model trained for **4 days on 8 A100s** on **7B tokens**: 6B tokens of "textbook quality" filtered web code plus **under 1B tokens of synthetic Python textbooks and exercises** written by GPT-3.5.
- Results: **HumanEval 50.6% pass@1, MBPP 55.5%**. The base model without finetuning reaches 29% HumanEval; the finetuning exercises are about 180M tokens.
- The claim is not "synthetic always wins" but "quality and pedagogy can substitute for size at this scale".
- [checked]

### Source 15: Textbooks Are All You Need II / phi-1.5 (Li et al., 2023)
**URL:** https://arxiv.org/abs/2309.05463

- **1.3B** parameters, **30B tokens**: phi-1's 7B plus roughly **20B new synthetic textbook-like tokens** aimed at common-sense reasoning and world knowledge.
- **20K topics** seed the generation; samples from web datasets are injected into prompts for diversity.
- Matches models about 10× larger trained on 10× more data on common-sense benchmarks.
- [checked]

### Source 16: Phi-2, Phi-3, Phi-4 (Microsoft, 2023-2024)
**URLs:** https://arxiv.org/abs/2312.11805 · https://arxiv.org/abs/2404.14219 · https://arxiv.org/abs/2412.08905

- Phi-2: **2.7B** parameters, **250B unique tokens** of GPT-3.5 synthetic NLP text plus GPT-4-filtered web data (Falcon RefinedWeb, SlimPajama), trained for **1.4T tokens** on 96 A100s for 14 days. MIT license.
- Phi-3: phi-3-mini is **3.8B** parameters trained on **3.3T tokens** of heavily filtered web plus synthetic data; the 7B and 14B models used 4.8T tokens. MMLU: 69 (mini), 75 (small), 78 (medium).
- Phi-4: **14B**, "centrally focused on data quality" and "strategically incorporates synthetic data throughout"; it substantially surpasses its GPT-4 teacher on STEM QA, which the authors argue goes beyond distillation.
- [checked]

### Source 17: TinyStories (Eldan & Li, 2023)
**URL:** https://arxiv.org/abs/2305.07759

- GPT-3.5/GPT-4 generated short stories restricted to vocabulary a 3-4 year old knows.
- Models with **under 10M parameters**, even a single transformer block, produce fluent multi-paragraph stories and show early reasoning.
- Proves the point in a clean domain: coherence is a property of the data distribution as much as the parameter count.
- [checked]

### Source 18: Cosmopedia (Hugging Face, 2024)
**URL:** https://huggingface.co/blog/cosmopedia

- An open attempt to reproduce phi-1.5's training data with Mixtral-8x7B-Instruct-v0.1.
- **30M files / 30M prompts / 25B tokens**, with **less than 1% duplicate content**; seed data combines curated educational sources (Stanford courses, Khan Academy, OpenStax, WikiHow) with web samples.
- Prompt curation took most of the effort: vary topic, audience and style (textbook, blog post, story, WikiHow article) before spending GPU time.
- Released with the pipeline, the dataset and a 1B model (cosmo-1b).
- [checked]

### Source 19: Nemotron-4 340B (NVIDIA, 2024)
**URL:** https://arxiv.org/abs/2406.11704

- **Over 98%** of the data used in alignment is synthetically generated, from a pipeline that does prompt synthesis, response/dialogue generation, quality filtering and preference ranking.
- Only about **20K human-annotated examples** were used in total: 10K for SFT and 10K (HelpSteer2) for the reward model and preference tuning.
- The reward model doubles as the quality filter and preference ranker for synthetic data.
- [checked]

### Source 20: The Llama 3 Herd of Models (Meta, 2024)
**URL:** https://arxiv.org/abs/2407.21783

- Post-training is SFT + rejection sampling + DPO, repeated for **six rounds**, with synthetic data sampled from the latest models each round.
- Rejection sampling draws **K = 10 to 30** outputs per prompt and keeps the reward model's best.
- Synthetic code data: about **1M coding dialogues** with generated unit tests executed in a container, plus error feedback and iterative self-correction; only dialogues that pass all checks enter SFT. About **20%** of solutions were initially wrong but self-corrected. Another ~1.2M dialogs came from backtranslation for explanation and documentation.
- A candid negative result: training the 405B model on its own generated data was not helpful without execution feedback.
- [checked]

### Source 21: The Curse of Recursion (Shumailov et al., 2023; Nature 2024)
**URLs:** https://arxiv.org/abs/2305.17493 · https://www.nature.com/articles/s41586-024-07566-y

- Training on model-generated data causes **model collapse**: the tails of the original distribution disappear first, then variance and concepts go. Demonstrated on Gaussian mixtures, VAEs and LLMs.
- Two stages: early collapse (tail loss, often invisible in aggregate metrics) and late collapse (little resemblance to the original distribution).
- Three error sources compound: functional approximation, sampling, and learning error. Even with near-ideal function approximation, collapse is described as inevitable in the paper's setting.
- [checked]

### Source 22: Is Model Collapse Inevitable? (Gerstgrasser et al., 2024)
**URL:** https://arxiv.org/abs/2404.01413

- If each generation **replaces** the previous data, collapse follows; if synthetic generations **accumulate** alongside the original real data, test error has a finite upper bound and collapse is avoided.
- Shown for language models, diffusion models on molecule conformations and VAEs on images, plus an analytic linear-model argument.
- Practical reading: keep and re-use the real corpus; treat synthetic data as an addition, not a replacement.
- [checked]

### Source 23: Strong Model Collapse (Dohmatob et al., 2024)
**URL:** https://arxiv.org/abs/2410.04840

- In a supervised regression/scaling-law setting, even a tiny fraction of synthetic data (as little as **1%**) can cause collapse: adding more real data stops helping.
- Larger models can amplify collapse below the interpolation threshold, though they may mitigate it above it. Model scale is not a fix by itself.
- [checked]

### Source 24: The Vendi Score (Friedman & Dieng, 2022)
**URL:** https://arxiv.org/abs/2210.02410

- Diversity = **exp(Shannon entropy of the eigenvalues of a similarity matrix)**. It is the "effective number of distinct elements" in a sample.
- No reference dataset is needed: plug in any similarity function (embedding cosine, n-gram overlap, classifier features).
- Found GANs that capture every labeled mode can still be less diverse than the real data; also applied to text decoding and molecule generation.
- [checked]

### Source 25: Texygen and Self-BLEU (Zhu et al., 2018)
**URL:** https://arxiv.org/abs/1802.01886

- Benchmark platform for text generation with diversity, quality and consistency metrics.
- **Self-BLEU**: for each generated sentence, compute BLEU against all the others; average it. Lower means more diverse (each sample is less explained by its siblings).
- Useful, cheap, and n-gram blind: it sees surface overlap, not meaning. Pair it with an embedding-based metric.
- [checked]

### Source 26: LIMA (Zhou et al., 2023)
**URL:** https://arxiv.org/abs/2305.11206

- A 65B LLaMA fine-tuned on **1,000 carefully curated prompts and responses**, no RL and no preference model.
- Human study: equivalent or preferred to GPT-4 in **43%** of cases, to Bard in **58%**, to DaVinci003 in **65%**.
- Supports the "surface alignment" view: pretraining stores the knowledge, and a small, clean, diverse set teaches the format.
- [checked]

### Source 27: s1 / s1K (Muennighoff et al., 2025)
**URL:** https://arxiv.org/abs/2501.19393

- Curated exactly **1,000 questions with reasoning traces**, selected on three criteria: **difficulty, diversity, quality** (each validated by ablation).
- "Budget forcing" controls test-time compute by cutting the thinking short or appending "Wait".
- Qwen2.5-32B-Instruct fine-tuned on s1K exceeds o1-preview on competition math by up to **27%**; AIME24 rises from 50% to 57% with budget forcing.
- [checked]

### Source 28: Self-Rewarding Language Models (Yuan et al., 2024)
**URL:** https://arxiv.org/abs/2401.10020

- The model is its own judge (LLM-as-a-Judge prompting), and its judgments create preference pairs for Iterative DPO.
- Llama 2 70B, three iterations; the final model beats Claude 2, Gemini Pro and GPT-4 0613 on AlpacaEval 2.0. Both instruction following and judging improve.
- [checked]

### Source 29: Constitutional AI (Bai et al., 2022)
**URL:** https://arxiv.org/abs/2212.08073

- Human oversight reduces to a list of principles. The model critiques and revises its own responses (supervised phase), then a model compares pairs and those AI preferences train a reward model (RL from AI Feedback, RLAIF).
- Produces a harmless but non-evasive assistant with far fewer human labels.
- [checked]

### Source 30: UltraChat (Ding et al., 2023)
**URL:** https://arxiv.org/abs/2305.14233

- **1.5M multi-turn dialogues** generated without human queries, covering a wide range of instructions and interactions; used to train UltraLLaMA, which beat Vicuna.
- Multi-turn synthesis is harder than single-turn: the model must stay coherent across turns and remember earlier constraints.
- [checked]

### Source 31: FLAN and Super-NaturalInstructions (Wei et al., 2021; Wang et al., 2022)
**URLs:** https://arxiv.org/abs/2109.01652 · https://arxiv.org/abs/2204.07705

- FLAN: instruction-tune a 137B model on 60+ NLP tasks phrased through natural-language templates; it beats zero-shot 175B GPT-3 on 20 of 25 unseen tasks.
- Super-NaturalInstructions: **1,616 tasks**, 76 task types, expert-written instructions; Tk-Instruct beats InstructGPT by over 9% despite being an order of magnitude smaller.
- These are the "real" instruction corpora the synthetic ones were measured against.
- [checked]

### Source 32: STaR and ReST-EM (Zelikman et al., 2022; Singh et al., 2023)
**URLs:** https://arxiv.org/abs/2203.14465 · https://arxiv.org/abs/2312.06585

- STaR: generate rationales, keep those that reach the correct answer, retry with a hint when wrong, fine-tune and repeat. It matches a 30× larger model on CommonsenseQA.
- ReST-EM: generate, filter with binary (verifiable) feedback, fine-tune, repeat. On MATH and APPS with PaLM-2 it scales with model size and beats fine-tuning on human data alone.
- This is the bridge from "imitate a teacher" to "improve yourself with a verifier".
- [checked]

### Source 33: Best Practices and Lessons Learned on Synthetic Data (Liu et al., 2024)
**URL:** https://arxiv.org/abs/2404.07503

- A survey of synthetic data for training and evaluation: reasoning, code, tool use, multilingual, alignment, factuality, safety.
- Names the risks: misuse, alignment ambiguity, bias amplification, and **decontamination** (synthetic paraphrases of benchmark items can slip past token-level checks). Recommends protected in-house benchmarks.
- Argues for factuality, fidelity and lack of bias as the three quality axes.
- [checked]

### Source 34: Instruction Tuning for Large Language Models: A Survey (Zhang et al., 2023)
**URL:** https://arxiv.org/abs/2308.10792

- Systematic review of SFT data construction (human, self-generated, distilled), training, and evaluation.
- Covers the pitfalls: data quality and quantity effects, format sensitivity, and criticism of instruction tuning as style learning.
- [checked]

### Source 35: Deduplicating Training Data Makes Language Models Better (Lee et al., 2021)
**URL:** https://arxiv.org/abs/2107.06499

- C4 contained a single 61-word English sentence repeated **over 60,000 times**; over 1% of unprompted model output was verbatim training text.
- Deduplication makes memorized text about **10×** rarer and reaches the same or better accuracy in fewer train steps.
- Over **4%** of standard validation sets overlapped training data before dedup: dedup is also a correctness fix for evaluation.
- [checked]

### Source 36: Scaling Data-Constrained Language Models (Muennighoff et al., 2023)
**URL:** https://arxiv.org/abs/2305.16264

- Up to **4 epochs** of repeated data is nearly as good as unique data at fixed compute; after that the value of additional compute decays to zero.
- Augmenting with code or relaxing filters helps in the data-constrained regime.
- [checked]

### Source 37: Is synthetic data from generative models ready for image recognition? (He et al., 2022)
**URL:** https://arxiv.org/abs/2210.07574

- Used GLIDE (text-to-image diffusion) to synthesize labeled images for recognition.
- Zero-shot: synthetic data improves top-1 by **4.31%** on average across 17 datasets, up to **17.86%** on EuroSAT.
- Few-shot gains are smaller; using real images as generation guidance closes the domain gap.
- Large-scale pretraining on synthetic data transfers well and can beat ImageNet pretraining, especially for ViT backbones and unsupervised pretraining; a larger label space adds diversity and helps further. Synthetic and real data work best together.
- [checked]

### Source 38: Consistency Models, Progressive Distillation, Diffusion-DPO (Song et al., 2023; Salimans & Ho, 2022; Wallace et al., 2023)
**URLs:** https://arxiv.org/abs/2303.01469 · https://arxiv.org/abs/2202.00512 · https://arxiv.org/abs/2311.12908

- Consistency models learn a direct noise→data map, trained either standalone or by distilling a diffusion model; one-step FID 3.55 on CIFAR-10.
- Progressive distillation halves the sampler steps each round: from as many as **8192 steps down to 4** without losing much perceptual quality (FID 3.0 on CIFAR-10 at 4 steps).
- Diffusion-DPO aligns SDXL on **851K** Pick-a-Pic preference pairs with a DPO-style objective; an AI-feedback variant performs comparably to human preferences.
- [checked]

### Source 39: Persona Hub (Chan et al., 2024)
**URL:** https://arxiv.org/abs/2406.20094

- **1 billion personas** (~13% of the world population) mined from web data, used as distributed carriers of knowledge.
- Conditioning generation on a persona is a cheap diversity dial: the same base model writes math problems, user prompts, knowledge text or tool specs from different perspectives.
- [checked]

### Source 40: The Curious Case of Neural Text Degeneration (Holtzman et al., 2019)
**URL:** https://arxiv.org/abs/1904.09751

- Likelihood-maximizing decoding (greedy/beam) produces bland, repetitive text; the distribution mismatch between human and machine text is visible in the tails.
- Nucleus sampling truncates the unreliable tail while keeping the diverse core. Decoding is a diversity knob, and it applies to synthetic data generation too.
- [checked]

## The core loop

Every recipe in the sources is one loop with four decisions:

```
seeds ──▶ generate ──▶ filter / verify ──▶ corpus ──▶ train ──▶ evaluate
  ▲                                                              │
  └──────────────────── next round (new seeds, new teacher) ◀────┘
```

1. **Seeds**: 15 (Unnatural) to 175 (Self-Instruct) human tasks, 52K Alpaca examples, zero seeds (Magpie), curated topics (phi, Cosmopedia), or personas (Persona Hub).
2. **Generation**: a teacher or the model itself; one instruction per call, or a full dialogue; sampled with temperature; optionally with reasoning traces, tools or execution.
3. **Filtering / verification**: heuristics, near-dedup, a judge/reward model, a unit test or solver, and decontamination against the eval set.
4. **Mixing and training**: how much synthetic vs real, what difficulty order, how many epochs, and which objective (SFT, KD, DPO, RLVR).

The next sections take the decisions one at a time.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="The self-instruct loop. 175 human seed tasks feed a generator, which writes instructions and instances. Filters keep only new, valid examples. The pool grows to about 52,000 instructions and 82,000 instances, trains the student, and the student feeds the next round.">
<defs><marker id="r427a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r427n" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One bootstrapping round</text>
<rect class="bxa" x="20" y="50" width="80" height="40" rx="5"/>
<text class="s" x="60" y="74" text-anchor="middle">seeds</text>
<text class="s m" x="60" y="106" text-anchor="middle">175 tasks</text>
<path class="la" d="M100,70 H118" marker-end="url(#r427a)"/>
<rect class="bx" x="120" y="50" width="100" height="40" rx="5"/>
<text class="s" x="170" y="74" text-anchor="middle">generator</text>
<text class="s m" x="170" y="106" text-anchor="middle">8-shot prompt</text>
<path class="la" d="M220,70 H238" marker-end="url(#r427a)"/>
<rect class="bxw" x="240" y="50" width="100" height="40" rx="5"/>
<text class="s" x="290" y="74" text-anchor="middle">filters</text>
<text class="s m" x="290" y="106" text-anchor="middle">dedup · judge</text>
<path class="la" d="M340,70 H358" marker-end="url(#r427a)"/>
<rect class="bxo" x="360" y="50" width="100" height="40" rx="5"/>
<text class="s" x="410" y="74" text-anchor="middle">pool</text>
<text class="s m" x="410" y="106" text-anchor="middle">52k / 82k</text>
<path class="ln" d="M410,90 V130 H290 V168" marker-end="url(#r427n)"/>
<rect class="bx" x="240" y="170" width="100" height="40" rx="5"/>
<text class="s" x="290" y="194" text-anchor="middle">student</text>
<text class="s m" x="290" y="226" text-anchor="middle">SFT on accepted data</text>
<path class="ln dash" d="M240,190 H170 V92" marker-end="url(#r427n)"/>
<text class="s m" x="120" y="150">next round</text>
<text class="s ok" x="20" y="250">+33.1% over GPT-3 on SuperNI, near InstructGPT-001</text>
</svg>
<figcaption>Seeds anchor style, generated examples add diversity, filters keep the pool clean, and the trained student can feed the next round.</figcaption>
</figure>

## Self-Instruct: bootstrapping from almost nothing

The algorithm is deliberately boring, which is why it spread:

```
pool = 175 human tasks
repeat:
  sample 8 tasks: 6 human + 2 generated
  new_instruction = LM(prompt, sample)
  if ROUGE-L(new_instruction, pool) >= 0.7: reject
  if new_instruction has banned keywords or bad length: reject
  kind = LM(classify(new_instruction))
  instances = LM(generate_instances(new_instruction, kind))
  pool += (new_instruction, valid_instances)
```

Three design details carry most of the weight:

- **Mixed demonstrations.** Sampling 6 human + 2 generated keeps the output anchored to the seed distribution while slowly expanding it. All-human prompts stagnate; all-generated prompts drift.
- **Similarity filtering, not just exact dedup.** ROUGE-L < 0.7 removes paraphrases of existing tasks. The paper's Figure 4 shows generated instructions are mostly far from the seeds, so the filter is catching self-similarity, not seed similarity.
- **Instance-level validation.** An instruction is only useful with valid instances: reject identical input/output, same input with a different output, and outputs that repeat the input.

The result was 52K instructions and 82K instances from 175 seeds, enough to move GPT-3 by +33 points on SuperNI. That is the core empirical claim of the whole field: the *format* of instruction following can be taught from a small seed plus a model that already knows the world.

Limits: the teacher's errors and style become the student's; the pool drifts toward the teacher's favorite topics (the paper inspects verb-noun diversity); and a single 0.7 threshold trades diversity against noise. Later work attacked each limit: Unnatural Instructions made noise explicit, Evol-Instruct controlled difficulty, Magpie removed seeds, Persona Hub conditioned on perspective.

## Evol-Instruct: controlled difficulty

Self-Instruct grows sideways. Evol-Instruct grows *up*: it rewrites each instruction into a harder one, then trains on the mix.

Five in-depth operators, one in-breadth operator:

| Operator | What it does | Failure it invites |
|---|---|---|
| add constraints | add a requirement or restriction | contradiction, impossible task |
| deepening | ask for the underlying mechanism, not the surface | vague essay answers |
| concretizing | turn a general concept into a specific case | over-narrow prompt |
| increase reasoning steps | require multi-step derivation | long but shallow answer |
| complicate input | make the input longer or messier | unreadable prompt |
| in-breadth (mutation) | write a new instruction on a related but rarer topic | topic drift |

After each round an **eliminator** rejects evolutions that are unanswerable, that merely paraphrase the parent, or that collapse into boilerplate. Four rounds turned 52K into 250K. Training on a 70K subset beat Vicuna at equal data volume.

Why in-breadth matters: five in-depth operators alone push every prompt toward a longer, more constrained version of the same few starting topics. That is topical collapse. The mutation operator is the diversity valve, and it is the direct ancestor of later "persona" and "domain" conditioning.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Evol-Instruct: 52,000 Alpaca instructions split into in-depth evolution (five operators: constraints, deepening, concretizing, more reasoning steps, complicating input) and in-breadth mutation (new topic). An eliminator drops failed evolutions. Four rounds produce about 250,000 instructions, and 70,000 are used for training.">
<defs><marker id="r427b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r427c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Evol-Instruct: 4 rounds</text>
<rect class="bxa" x="20" y="105" width="100" height="44" rx="5"/>
<text class="s" x="70" y="124" text-anchor="middle">52k Alpaca</text>
<text class="s m" x="70" y="141" text-anchor="middle">seed corpus</text>
<path class="la" d="M120,116 L166,72" marker-end="url(#r427b)"/>
<path class="la" d="M120,138 L166,182" marker-end="url(#r427b)"/>
<rect class="bx" x="168" y="36" width="150" height="60" rx="5"/>
<text class="s" x="243" y="58" text-anchor="middle">in-depth ×5</text>
<text class="s m" x="243" y="76" text-anchor="middle">constraints · deepen</text>
<text class="s m" x="243" y="90" text-anchor="middle">concretize · steps · input</text>
<rect class="bxo" x="168" y="168" width="150" height="56" rx="5"/>
<text class="s" x="243" y="190" text-anchor="middle">in-breadth ×1</text>
<text class="s m" x="243" y="210" text-anchor="middle">new, rarer topic</text>
<path class="lw" d="M318,66 L356,108" marker-end="url(#r427c)"/>
<path class="lw" d="M318,196 L356,154" marker-end="url(#r427c)"/>
<rect class="bxw" x="358" y="105" width="100" height="44" rx="5"/>
<text class="s" x="408" y="124" text-anchor="middle">eliminate</text>
<text class="s m" x="408" y="141" text-anchor="middle">failed · same</text>
<text class="s ok" x="20" y="244">52k → 250k instructions; 70k trained</text>
</svg>
<figcaption>In-depth makes instructions harder, in-breadth makes them different, and elimination keeps only real upgrades.</figcaption>
</figure>

## Distillation from teachers

Distillation is synthetic data with the teacher's probabilities attached. The family:

**Logit distillation** (Hinton). Teacher and student both produce a distribution over the vocabulary (or classes). At temperature T, minimize `KL(teacher_T || student_T)`, optionally plus hard-label cross-entropy. The soft target carries *dark knowledge*: `[cat .70, dog .20, wolf .08, fox .02]` says dog is closer to cat than fox is, which a one-hot label never says. Example: those probabilities at T=1 become approximately `[.37, .27, .21, .15]` at T=4 (computed from the same logits). Higher T spreads signal into the tail; the T² weight compensates for the gradient shrinkage.

**Sequence-level distillation** (Kim & Rush). The teacher generates whole sequences; the student does maximum likelihood on them. The student inherits the teacher's *search* behavior, not just its next-token distribution. 10× faster NMT student, +4.2 BLEU.

**On-policy distillation** (GKD, MiniLLM). The student generates, the teacher scores. This fixes exposure bias: the student learns to recover from its own prefixes. Forward KL covers all teacher modes (and can waste capacity on regions the student cannot represent); reverse KL concentrates on the modes (sharper, less calibrated). GKD interpolates the two and mixes on/off-policy data.

**Trace distillation** (Orca, Distilling step-by-step, R1). The teacher's *reasoning* is the target: explanation traces, rationales, long chains before the answer. This transfers process, not just answer. R1's 800K traces trained six dense students with SFT only, and the 32B student beat o1-mini on several math benchmarks.

**Self-distillation** (STaR, ReST-EM, Self-Rewarding, Constitutional AI). No external teacher: the model samples, a verifier or judge keeps the good ones, and the model trains on them. The "teacher" is the same model plus a selection mechanism. This is where synthetic data becomes a self-improvement loop, and where a bad verifier becomes a bad model.

Limits worth knowing:
- **Capacity gap**: a student much smaller than the teacher cannot represent the teacher's distribution; softer targets sometimes help, sometimes don't.
- **Teacher errors are amplified**: the student imitates confident mistakes.
- **Distribution narrowing**: mode-seeking objectives (reverse KL) plus repeated self-training shrink diversity; measure it (Vendi, Self-BLEU, distinct-n), don't just eyeball samples.
- **License and provenance**: distilling a commercial model's outputs is often restricted by terms of use (Alpaca's release said so explicitly).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Soft targets. A teacher's logits go through softmax at temperature T and train the student. At T=1 the example distribution is cat .70, dog .20, wolf .08, fox .02; at T=4 it flattens to about .37, .27, .21, .15. The ratios between classes are the dark knowledge.">
<defs><marker id="r427d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Soft targets carry more than the label</text>
<rect class="bxa" x="20" y="42" width="110" height="36" rx="5"/>
<text class="s" x="75" y="65" text-anchor="middle">teacher logits</text>
<path class="la" d="M130,60 H158" marker-end="url(#r427d)"/>
<rect class="bx" x="160" y="42" width="130" height="36" rx="5"/>
<text class="s" x="225" y="65" text-anchor="middle">softmax / T</text>
<path class="la" d="M290,60 H318" marker-end="url(#r427d)"/>
<rect class="bxo" x="320" y="42" width="120" height="36" rx="5"/>
<text class="s" x="380" y="65" text-anchor="middle">student</text>
<text class="s ac" x="20" y="106">T = 1</text>
<rect class="fa" x="20" y="116" width="210" height="18"/>
<rect class="fa" x="20" y="138" width="60" height="18"/>
<rect class="fa" x="20" y="160" width="24" height="18"/>
<rect class="fa" x="20" y="182" width="6" height="18"/>
<text class="s mono" x="238" y="130">cat .70</text>
<text class="s mono" x="238" y="152">dog .20</text>
<text class="s mono" x="238" y="174">wolf .08</text>
<text class="s mono" x="238" y="196">fox .02</text>
<text class="s ac" x="330" y="106">T = 4</text>
<text class="s mono" x="330" y="130">cat .37</text>
<text class="s mono" x="330" y="152">dog .27</text>
<text class="s mono" x="330" y="174">wolf .21</text>
<text class="s mono" x="330" y="196">fox .15</text>
<text class="s m" x="20" y="232">The ranking survives; the ratios are the lesson.</text>
<text class="s m" x="20" y="252">Higher T moves signal into the tail; weight the</text>
<text class="s m" x="20" y="272">soft loss by T² to keep gradients comparable.</text>
</svg>
<figcaption>Soft targets say dog is closer to cat than fox is; temperature controls how much of that shows.</figcaption>
</figure>

## Phi and textbook quality

The phi series is the strongest statement of the "quality over quantity" thesis, and the most useful stress test of it.

What "textbook quality" means concretely (from the phi-1/1.5 papers and Cosmopedia's reconstruction):
- **Self-contained explanations** that build a concept before using it, instead of web text that assumes context.
- **Exercises with worked solutions**, so the model sees both the question and the derivation.
- **Progressive difficulty** and a curriculum, not a random pile.
- **Diverse phrasing** of the same idea, generated from many topics (20K in phi-1.5) and styles.
- **Clean formatting** (code blocks, step-by-step math), which teaches structure as well as content.

The numbers: phi-1 (1.3B, 7B tokens, of which <1B synthetic) reached HumanEval 50.6 / MBPP 55.5. phi-1.5 (1.3B, 30B tokens, ~20B synthetic) matched 10× larger models on common sense. phi-2 (2.7B, 1.4T tokens over 250B unique) and phi-3 (3.8B, 3.3T) kept the recipe. phi-4 (14B) says it surpasses its GPT-4 teacher on STEM QA.

The critiques:
- **Provenance and contamination.** Benchmark overlap in web-derived data can inflate small-model scores. The synthetic survey's decontamination section is the general version of this worry. Small models are the most sensitive to it.
- **The "textbook" is teacher output.** The pedagogy is only as good as the teacher; phi-4's own report notes the move beyond distillation.
- **Benchmark overfitting.** Cosmopedia's authors quote critics who suspect the approach is overfitting benchmarks, and reply with an open pipeline so the claim can be tested.
- **What survives the critique**: filtering and pedagogical structure clearly help at small scale, and synthetic data is most defensible when it is *verified* (code that runs, math that checks) rather than merely fluent.

## The seed-to-corpus recipe

A practical recipe, assembled from the sources, with the choice points that matter:

1. **Fix the target and the eval first.** Decide what capability the corpus should add (instruction following, math, code, tool use, a language), and hold out a decontaminated eval set. Without this you cannot tell quality from memorization.
2. **Collect seeds.** 15-175 human tasks is enough for style; more seeds = less drift. For a domain, use existing prompts, docs, personas, or the model's own chat template (Magpie). Keep the seeds *diverse* and *correct*: every seed error is copied.
3. **Generate instructions.** Sample k-shot examples (e.g. 8: 6 human + 2 generated), ask for one new instruction, classify it, reject near-duplicates (ROUGE-L < 0.7 or embedding dedup), reject banned formats. For difficulty, apply evolution operators; for coverage, apply in-breadth mutation or persona conditioning.
4. **Generate responses.** Sample several candidates per instruction (Llama 3 used K = 10-30). Ask for reasoning traces when the task benefits. Use tools/execution when the answer is checkable.
5. **Filter and verify, strongest filter first.**
   - executable check (unit tests, compiler, solver) → keeps only correct answers;
   - reward model / LLM judge → ranks the rest;
   - heuristics → length, repetition, refusal, format;
   - dedup and decontamination → against itself and against every eval set.
6. **Mix with real data.** Start synthetic-heavy only where real data is scarce. Keep the real corpus: accumulation bounds collapse, replacement does not. Watch the real/synthetic ratio; as little as 1% synthetic can hurt in the worst scaling-law regime.
7. **Curriculum and epochs.** Easy-to-hard, or interleave. Up to ~4 epochs of repeated data is nearly free; beyond that, diminishing returns.
8. **Train, evaluate, inspect.** Compare on the target eval *and* on a diversity metric *and* on a "forgetting" eval (what got worse). Sample 50 outputs by hand; aggregate scores hide tail loss.
9. **Iterate with a rejection loop.** Feed the best model's verified outputs back as new seeds, not the raw outputs. Keep a frozen snapshot of each corpus version; synthetic corpora are datasets, so version and dedup them like code.
10. **Stop when the marginal example stops paying.** More data of the same shape is the most common waste in the pipeline.

Recipe cheat sheet:

| System | Seeds | Generator | Scale | Filter |
|---|---|---|---|---|
| Self-Instruct | 175 tasks | GPT-3 | 52K instr / 82K inst | ROUGE-L 0.7 + heuristics |
| Unnatural | 15 tasks | text-davinci-002 | 64K → 240K | structured format + heuristics |
| Alpaca | 175 tasks | text-davinci-003 | 52K | Self-Instruct filters |
| Evol-Instruct | 52K Alpaca | ChatGPT | 250K | elimination + evolution |
| Magpie | none | Llama-3-Instruct | 4M → 300K | quality/judge |
| Nemotron-4 | human prompts | 340B reward model | >98% synthetic | reward model ranking |
| phi-1 | web + topics | GPT-3.5 | 6B web + <1B synth | classifier + pedagogy |
| Llama 3 code | code corpus | Llama 3 + expert | ~1M dialogs | unit tests + execution |

## Diversity importance

Diversity is not decoration; it is what keeps a synthetic corpus from being a single example repeated. Four mechanisms:

1. **Coverage.** A corpus can only teach a task distribution it samples. Mode collapse (in a GAN or an LLM) produces high average quality on a narrow slice and fails on everything else. Vendi Score measures the effective number of distinct items; GANs that hit every labeled mode can still score lower than the real data.
2. **Tail preservation.** Model collapse starts at the tails. Aggregated metrics (accuracy, FID, average reward) can look flat or even improve while the tail disappears. This is why "early collapse is hard to notice" matters: measure minority slices and diversity, not just the mean.
3. **Robustness.** A model trained on one phrasing of a task learns the phrasing, not the task. Paraphrase, persona and style variation are cheap regularization (Cosmopedia varies audience and style; Evol-Instruct mutates topics; Persona Hub conditions on perspective).
4. **Self-improvement headroom.** A self-training loop can only improve on what its sampler can produce. Low temperature or a single teacher shrinks the candidate set; the verifier then has less to select from.

How to measure:
- **Self-BLEU** (lower = more diverse) for surface variety.
- **Vendi Score** = exp(entropy of similarity-matrix eigenvalues), the effective number of distinct samples, reference-free.
- **distinct-n**, type-token ratio, verb-noun coverage for lexical diversity.
- **Embedding-space coverage / recall** against real data for semantic diversity.
- **Slice metrics** (per language, topic, difficulty) for the tail.

How to keep it: sample with temperature/nucleus rather than greedy; mix teachers and personas; always keep the in-breadth operator; deduplicate near-duplicates but not *all* similarity (over-dedup removes the paraphrases that teach invariance); hold out real data; and re-measure after each round.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Model collapse over generations. Generation 0 has a broad distribution with long tails. Each generation trained on the previous output loses tail mass first and concentrates around the mode, until late collapse has almost no variance. Accumulating the original real data keeps error bounded.">
<defs><marker id="r427e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">What collapse does to a distribution</text>
<text class="s m" x="20" y="48">generation 0 (real)</text>
<rect class="fo" x="20" y="58" width="10" height="26"/><rect class="fo" x="42" y="58" width="10" height="26"/><rect class="fo" x="64" y="58" width="10" height="26"/><rect class="fo" x="86" y="58" width="10" height="26"/><rect class="fo" x="108" y="58" width="10" height="26"/><rect class="fo" x="130" y="58" width="10" height="26"/><rect class="fo" x="152" y="58" width="10" height="26"/><rect class="fo" x="174" y="58" width="10" height="26"/><rect class="fo" x="196" y="58" width="10" height="26"/><rect class="fo" x="218" y="58" width="10" height="26"/>
<text class="s m" x="20" y="108">generation 1</text>
<rect class="fa" x="20" y="118" width="10" height="26"/><rect class="fa" x="42" y="118" width="10" height="26"/><rect class="fa" x="64" y="118" width="10" height="26"/><rect class="fa" x="86" y="118" width="10" height="26"/><rect class="fa" x="108" y="118" width="10" height="26"/><rect class="fa" x="130" y="118" width="10" height="26"/><rect class="fa" x="152" y="118" width="10" height="26"/><rect class="fa" x="174" y="118" width="10" height="26"/>
<text class="s m" x="20" y="168">generation 2</text>
<rect class="fa" x="42" y="178" width="10" height="26"/><rect class="fa" x="64" y="178" width="10" height="26"/><rect class="fa" x="86" y="178" width="10" height="26"/><rect class="fa" x="108" y="178" width="10" height="26"/><rect class="fa" x="130" y="178" width="10" height="26"/>
<text class="s m" x="20" y="228">generation 3</text>
<rect class="fa" x="86" y="238" width="10" height="26"/><rect class="fa" x="108" y="238" width="10" height="26"/>
<text class="s wa" x="170" y="75">tail</text>
<path class="lw" d="M196,70 H236" marker-end="url(#r427e)"/>
<text class="s wa" x="170" y="135">tail goes first</text>
<path class="lw" d="M196,130 H236" marker-end="url(#r427e)"/>
<text class="s" x="300" y="160">Early collapse: tails vanish,</text>
<text class="s" x="300" y="180">average score can still rise.</text>
<text class="s ok" x="300" y="210">Keep the real data: error</text>
<text class="s ok" x="300" y="230">stays bounded.</text>
</svg>
<figcaption>Each generation copies the previous one's high-probability center and loses the tails; the average can look fine while the distribution shrinks.</figcaption>
</figure>

## Does the corpus actually help? Verification notes

Numbers in papers are easy to misread. When reproducing or checking a synthetic-data claim:

- **Compare at equal compute and equal real data**, not equal corpus size. A synthetic corpus can be 10× larger and still lose.
- **Check the eval for contamination.** Search for exact n-grams and near-duplicates between the synthetic corpus and the test set; paraphrased benchmark items are the known leak (Liu et al. survey).
- **Measure both capability and diversity.** A gain on a benchmark plus a drop in Vendi Score is a warning, not a win.
- **Ablate the filter.** Generate the same amount of data, keep half unfiltered, and compare. If the filter is not doing the work, the teacher is.
- **Report the seed, teacher, version and date.** Synthetic corpora are not reproducible from a paper alone, and model versions drift.
- **Inspect failures by hand.** Average reward hides refusals, repetition, and a single dominant style.

## The diffusion connection

The same ideas show up in generative vision, which is why this topic lives in this section:

- **Diffusion as a data engine.** GLIDE-generated images improved zero-shot classifiers by 4.31% on average across 17 datasets (17.86% on EuroSAT), helped in few-shot settings when real images guided generation, and even worked as pretraining data that beat ImageNet on transfer, especially for ViT backbones (He et al., 2210.07574). Synthetic images are data, with the same quality/diversity trade-off.
- **Distilling the sampler.** Progressive distillation turns a 8192-step sampler into 4 steps (Salimans & Ho, 2202.00512); consistency models learn a direct noise→data map (Song et al., 2303.01469); rectified flow "reflows" on model-generated pairs to straighten trajectories (Liu et al., 2022, covered in the Diffusion Models long read). The model generates the training pairs for its own next version: synthetic data again.
- **Preference data.** Diffusion-DPO trains on 851K human comparison pairs and an AI-feedback variant does comparably (Wallace et al., 2311.12908). RLHF-style alignment needs a lot of comparison data, and a model can generate much of it.
- **The caveats are the same.** Synthetic images inherit the generator's biases and its blind spots; FID/IS do not measure whether the synthetic set teaches the right invariances; and a pretrained real-data model is still the best starting point. Augment, don't replace.

## Numbers that matter

| Claim | Number | Source |
|---|---|---|
| Self-Instruct seeds | 175 tasks | 2212.10560 |
| Self-Instruct output | 52,445 instructions, 82,439 instances | 2212.10560 |
| Self-Instruct gain over GPT-3 | +33.1% SuperNI | 2212.10560 |
| Alpaca reproduction cost | < $600 | crfm.stanford.edu |
| Evol-Instruct | 52K → 250K, 4 rounds, 6 operators | 2304.12244 |
| Magpie | 4M generated → 300K kept; 206/614 GPU h | 2406.08464 |
| Nemotron-4 alignment | > 98% synthetic; ~20K human | 2406.11704 |
| phi-1 | 1.3B params, 7B tokens, HumanEval 50.6 | 2306.11644 |
| phi-1.5 | 1.3B params, 30B tokens (~20B synthetic) | 2309.05463 |
| phi-2 | 2.7B params, 250B unique / 1.4T trained | phi-2 model card |
| phi-3-mini | 3.8B params, 3.3T tokens | 2404.14219 |
| TinyStories | < 10M params, 1 block | 2305.07759 |
| Cosmopedia | 30M prompts, 25B tokens, < 1% dup | hf.co/blog/cosmopedia |
| LIMA | 1,000 examples; 43% vs GPT-4 | 2305.11206 |
| s1 | 1,000 examples; +27% vs o1-preview | 2501.19393 |
| R1 distills | 800K samples → 6 students | 2501.12948 |
| Repeated data | ~4 epochs ≈ unique | 2305.16264 |
| Synthetic fraction that can collapse | as little as 1% | 2410.04840 |

## Open problems

- **Attribution.** How much of a student's gain is the teacher's knowledge, how much is the data *format*, and how much is benchmark overlap? Clean ablations are rare.
- **Verifier quality.** Code and math have checkers; writing, medicine, law and social reasoning do not. Judge models are biased toward length, style and their own family. Better verifiers are the bottleneck for self-improvement.
- **Collapse under selective pressure.** Accumulating real data avoids collapse in the average case, but reinforcement/self-reward loops optimize a proxy and can still narrow the distribution. Measuring "diversity at fixed capability" is an open problem.
- **Provenance and consent.** Synthetic data generated from a teacher inherits the teacher's license and the teacher's training data. The legal and ethical questions do not go away because the text is generated.
- **Evaluation contamination.** Synthetic corpora paraphrase the benchmarks they were prompted with. Decontamination is a moving target.
- **The data wall, again.** If high-quality human text runs out, synthetic data must carry more of the load, and the burden shifts to verifiers and diversity control.

## Sources

Primary sources consulted (arXiv, official blogs and model cards):

- Self-Instruct: https://arxiv.org/abs/2212.10560
- Unnatural Instructions: https://arxiv.org/abs/2212.09689
- Alpaca: https://crfm.stanford.edu/2023/03/13/alpaca.html
- Evol-Instruct / WizardLM: https://arxiv.org/abs/2304.12244
- WizardCoder: https://arxiv.org/abs/2306.08568
- Orca: https://arxiv.org/abs/2306.02707
- Orca 2: https://arxiv.org/abs/2311.11045
- Magpie: https://arxiv.org/abs/2406.08464
- Hinton KD: https://arxiv.org/abs/1503.02531
- Sequence-level KD: https://arxiv.org/abs/1606.07947
- GKD: https://arxiv.org/abs/2306.13649
- MiniLLM: https://arxiv.org/abs/2306.08543
- DistiLLM: https://arxiv.org/abs/2402.03898
- Distilling step-by-step: https://arxiv.org/abs/2305.02301
- DeepSeek-R1: https://arxiv.org/abs/2501.12948
- phi-1: https://arxiv.org/abs/2306.11644
- phi-1.5: https://arxiv.org/abs/2309.05463
- phi-2: https://arxiv.org/abs/2312.11805
- phi-3: https://arxiv.org/abs/2404.14219
- phi-4: https://arxiv.org/abs/2412.08905
- TinyStories: https://arxiv.org/abs/2305.07759
- Cosmopedia: https://huggingface.co/blog/cosmopedia
- Nemotron-4 340B: https://arxiv.org/abs/2406.11704
- Llama 3: https://arxiv.org/abs/2407.21783
- Curse of Recursion: https://arxiv.org/abs/2305.17493
- Nature model collapse: https://www.nature.com/articles/s41586-024-07566-y
- Is Model Collapse Inevitable?: https://arxiv.org/abs/2404.01413
- Strong Model Collapse: https://arxiv.org/abs/2410.04840
- Vendi Score: https://arxiv.org/abs/2210.02410
- Texygen / Self-BLEU: https://arxiv.org/abs/1802.01886
- LIMA: https://arxiv.org/abs/2305.11206
- s1: https://arxiv.org/abs/2501.19393
- Self-Rewarding LMs: https://arxiv.org/abs/2401.10020
- Constitutional AI: https://arxiv.org/abs/2212.08073
- UltraChat: https://arxiv.org/abs/2305.14233
- FLAN: https://arxiv.org/abs/2109.01652
- Super-NaturalInstructions: https://arxiv.org/abs/2204.07705
- STaR: https://arxiv.org/abs/2203.14465
- ReST-EM: https://arxiv.org/abs/2312.06585
- Synthetic data survey: https://arxiv.org/abs/2404.07503
- Instruction tuning survey: https://arxiv.org/abs/2308.10792
- Deduplication: https://arxiv.org/abs/2107.06499
- Data-constrained scaling: https://arxiv.org/abs/2305.16264
- Synthetic image data: https://arxiv.org/abs/2210.07574
- Consistency models: https://arxiv.org/abs/2303.01469
- Progressive distillation: https://arxiv.org/abs/2202.00512
- Diffusion-DPO: https://arxiv.org/abs/2311.12908
- Persona Hub: https://arxiv.org/abs/2406.20094
- Nucleus sampling: https://arxiv.org/abs/1904.09751

---

<!-- Continue appending research findings as we go -->
