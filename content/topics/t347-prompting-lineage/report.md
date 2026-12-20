# 347 — Prompting lineage

**Part:** 09 Large Language Models
**Section:** Building With LLMs — Prompting, Structured Output, Context & RAG
**Status:** done
**Started:** 2026-12-20
**Method:** read the primary papers and vendor docs, confirm each claim in two sources, then write the lineage

## The one-line version

Prompting is programming the input of a frozen model: a prompt is a specification (role, task, constraints, context, examples, output contract) that selects one behavior out of many. The lineage is a series of fixes: zero-shot prompts were ambiguous, so few-shot examples and role tags were added; single answers were unreliable, so chain-of-thought and voting were composed; hand-tuning did not scale, so the model was put in charge of writing and optimizing its own prompts; and the prompt grew from a sentence into the whole token set, which is now called context engineering.

## The lineage at a glance

| Era | The move | Canonical sources |
| --- | --- | --- |
| 2018-19 | Prompt as task text; zero-shot transfer; top-k sampling | GPT-2, T5, Fan et al. 2018 |
| 2019-20 | Nucleus sampling; the "prompt" becomes a template with slots | Holtzman et al. 2019, GPT-3 (2020) |
| 2021 | Prompt templates as functions; instruction tuning; prompt-based learning survey | PromptSource, FLAN, T0, Liu et al. 2021 |
| 2022 | Chat roles; step-by-step reasoning; tools; prompt injection | InstructGPT, CoT, zero-shot CoT, self-consistency, ReAct, Willison 2022 |
| 2023 | Technique composition; automatic prompt optimization; long context | Tree of Thoughts, APE, DSPy, ProTeGi, Lost in the Middle |
| 2024 | Meta-prompting; instruction hierarchy; many-shot ICL; reflective optimizers | Suzgun & Kalai 2024, Wallace et al. 2024, Agarwal et al. 2024, MIPRO |
| 2025-26 | Context engineering; GEPA; context rot as a measured effect | Anthropic 2025, GEPA 2025, Chroma 2025 |

Each row is a repair of the row above it. The rest of these notes walks the repairs in order.

## 1. Prompt anatomy

A prompt is a token sequence, and a chat API is a list of role-tagged messages that a chat template serializes into that sequence. Everything else is convention. The model never sees a "JSON object with a system field"; it sees special tokens, then text, then more special tokens.

The useful anatomy, in the order a well-built prompt usually uses:

1. **Role / identity** - who the model is for this call: "You are a support classifier for a bookstore."
2. **Task** - the verb and the goal: "Label each customer message."
3. **Constraints** - what must not happen: one of three labels, no prose, never invent an order number.
4. **Context** - the material the answer must be grounded in: policy text, retrieved documents, tool output.
5. **Examples** - input/output pairs that pin the format and the boundary cases.
6. **Input** - the actual new case, clearly delimited.
7. **Output contract and cue** - the exact shape ("JSON with keys `label`, `reason`") and the text the model continues from ("Category:").

OpenAI's prompt guide orders a developer message as identity, instructions, examples, context, and notes that context is usually best near the end because it changes per request while the prefix stays cacheable. Anthropic's guidance adds the formatting half: use XML tags to mark where each piece begins and ends, and nest them when the content is hierarchical (`<documents><document index="1">…`). Both are saying the same thing: a prompt is a small document with sections, and the model's job is easier when the section boundaries are explicit.

<figure class="dg">
<svg viewBox="0 0 480 362" role="img" aria-label="Seven stacked prompt parts, role, task, constraints, context, examples, input and output cue, each labelled with what it controls.">
<text class="h" x="20" y="22">One prompt, seven parts</text>
<rect class="bxa" x="20" y="40" width="300" height="30" rx="4"/>
<text class="s" x="30" y="59">system: You are a support classifier.</text>
<text class="s m" x="336" y="59">who it is</text>
<rect class="bxa" x="20" y="80" width="300" height="30" rx="4"/>
<text class="s" x="30" y="99">Task: label the customer message.</text>
<text class="s m" x="336" y="99">what to do</text>
<rect class="bxw" x="20" y="120" width="300" height="30" rx="4"/>
<text class="s" x="30" y="139">One of 3 labels. No prose.</text>
<text class="s m" x="336" y="139">what not to do</text>
<rect class="bx" x="20" y="160" width="300" height="30" rx="4"/>
<text class="s" x="30" y="179">Context: refund policy text</text>
<text class="s m" x="336" y="179">facts it may use</text>
<rect class="bxo" x="20" y="200" width="300" height="30" rx="4"/>
<text class="s" x="30" y="219">Examples: Message -&gt; Label (3x)</text>
<text class="s m" x="336" y="219">a good example</text>
<rect class="bx" x="20" y="240" width="300" height="30" rx="4"/>
<text class="s" x="30" y="259">Input: the new customer message</text>
<text class="s m" x="336" y="259">the new case</text>
<rect class="bxo" x="20" y="280" width="300" height="30" rx="4"/>
<text class="s" x="30" y="299">Output cue: Category:</text>
<text class="s m" x="336" y="299">where to start</text>
<text class="s m" x="20" y="336">The chat template turns roles and text into one stream.</text>
<text class="s m" x="20" y="354">Nothing else reaches the model.</text>
</svg>
<figcaption>The seven parts of a working prompt; the right column is the job each part does.</figcaption>
</figure>

Two consequences follow from "it is all just tokens":

- **Delimiters are part of the prompt.** A markdown header, an XML tag, or a fence tells the model where data starts and stops. That is also why injection is possible: the model has no channel that is reserved for trusted instructions (section 3).
- **Order is a design choice.** Instructions early and data late is the common shape; it also matches prompt caching, which only helps a stable prefix. The middle of a long prompt is the weakest position (Liu et al. 2023, *Lost in the Middle*).

PromptSource made the template idea explicit: a prompt is a function from a dataset example to a natural-language input and target, with a templating language and an IDE for iterating on it (Bach et al. 2022).

## 2. Ambiguity reduction

The prompt does not add knowledge. It selects among behaviors the model already has. Ambiguity means many behaviors fit, and a constraint is an intersection: each one removes a family of outputs.

The evidence that this is the main effect is uncomfortable for prompt folklore:

- **Formatting alone moves scores.** Sclar et al. (2023) changed only meaning-preserving formatting in few-shot prompts (spacing, separators, casing) across open models and found performance swings that dwarf many "real" technique gains.
- **Order alone moves scores.** Lu et al. (2021) permuted the same few-shot examples and went from near state of the art to near random guessing on some tasks; a good order for one model does not transfer to another.
- **The model has priors about labels.** Zhao et al. (2021) traced few-shot instability to bias toward answers that are near the end of the prompt or common in pretraining, and calibrated it by asking the model the same question with a content-free input ("N/A").
- **The labels may matter less than the shape.** Min et al. (2022) replaced gold labels in demonstrations with random ones and performance barely moved on classification and multiple-choice tasks across 12 models. What the examples supplied was the label space, the input distribution and the format.

So ambiguity reduction is not "be polite" or "add magic words". It is deciding, before writing, what the answer must look like and what counts as a correct answer. The practical moves:

- **Fix the output contract**: exact format, field names, allowed values, length. If code consumes it, say "JSON only, no markdown fence".
- **Give the decision rule**, not just the goal: "if the message is angry and about an order, prefer COMPLAINT over ORDER_ISSUE".
- **Name the edge cases** you actually care about, or show one example on each side of a boundary.
- **State the audience and purpose**: "for a busy executive" changes summary length and tone more reliably than "be concise".
- **Say what not to do** when the failure is specific: do not quote the input, do not invent an order id, do not explain.
- **Ask for a plan when the task is multi-step**: the plan is cheaper to verify than the answer.

Two techniques are literally ambiguity reduction by another route. *Rephrase and Respond* (Deng et al. 2023) asks the model to rewrite and expand the question before answering; *Step-Back Prompting* (Zheng et al. 2023) asks for the principle behind the instance first, then applies it. Both give the model a second, less ambiguous view of the same request.

The failure mode on the other side is over-constraining: a prompt with twelve rules tuned on five examples is a decision tree that overfits its eval set. The test is always the held-out set, not the prompt's beauty.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A funnel: the prompt Summarize this at the top, constraints for audience, format and length crossing it, and one narrow output at the bottom.">
<text class="h" x="20" y="22">Ambiguity is the output space</text>
<rect class="bx" x="20" y="34" width="440" height="28" rx="4"/>
<text class="s mono" x="240" y="53" text-anchor="middle">Prompt: "Summarize this."</text>
<path class="bxa" d="M20,70 H460 L300,205 H180 Z"/>
<text class="s m" x="240" y="92" text-anchor="middle">many answers fit</text>
<path class="gr dash" d="M73,118 H407"/>
<text class="s" x="240" y="113" text-anchor="middle">+ audience: exec</text>
<path class="gr dash" d="M109,150 H371"/>
<text class="s" x="240" y="145" text-anchor="middle">+ format: 3 bullets</text>
<path class="gr dash" d="M144,182 H336"/>
<text class="s" x="240" y="177" text-anchor="middle">+ 12 words max</text>
<rect class="bxo" x="120" y="216" width="240" height="28" rx="4"/>
<text class="s" x="240" y="235" text-anchor="middle">the answer you wanted</text>
<text class="s m" x="20" y="270">Each constraint removes a family of answers.</text>
<text class="s m" x="20" y="290">Same weights; the prompt only restricts the choice.</text>
</svg>
<figcaption>Every added constraint cuts the set of valid outputs; the prompt is the intersection.</figcaption>
</figure>

## 3. System, User, and Assistant: the role hierarchy

A chat model is still a next-token predictor. The "roles" are a serialization convention with three (sometimes four) slots:

- **system** (OpenAI's newer Responses API calls it **developer**) - the application's rules: persona, capabilities, limits, output format.
- **user** - the end user's input, and any tool results or documents the app puts there.
- **assistant** - the model's own earlier output, replayed as conversation history. Some APIs let you prefill this turn to force a format.
- **tool / function** - results of a tool call, in APIs that support tool use.

Nothing about the roles changes the model's math. A chat template inserts special tokens around each message, then the whole thing is one sequence. Llama 3's template, for example, wraps each message in role header tokens. The hierarchy is a learned convention plus a training signal, not an architectural boundary.

Three facts do most of the work in practice:

1. **The API is stateless.** Every call resends the entire message list. "Memory" is the list you send; if the app forgets to include an earlier turn, the model has no memory of it. The system message must ride along on every call to keep applying.
2. **Priority is a training choice.** OpenAI's model spec and docs describe developer messages as prioritized ahead of user messages. Wallace et al. (2024) turned that into the *instruction hierarchy*: train the model to follow higher-priority instructions when they conflict, and to treat third-party text as data. Before that training, a model tends to give system and user text the same weight.
3. **The system prompt is not a security boundary.** It is text in the same context window as user text and retrieved documents. Creative input can override it, which is prompt injection (section 9). Least privilege and output validation are the defenses that do not depend on the model's obedience.

Role assignment has a real but modest effect. Anthropic's docs say a single role sentence focuses behavior and tone. The persona study by Zheng et al. (2023) tested 162 roles across four model families on objective tasks and found no significant improvement - the persona's value is tone and constraint framing, not hidden capability. Role-play prompting does help zero-shot reasoning in some benchmarks (Kong et al. 2023), but that may be because the role brings in a step-by-step format, which is the thing that actually helps.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two API calls: the second resends the first system, user and assistant messages plus a new user turn. Below, a priority ladder developer over user over assistant text.">
<defs><marker id="p347c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p347h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Stateless messages, one list</text>
<text class="s m" x="20" y="46">call 1</text>
<rect class="bxa" x="20" y="52" width="76" height="26" rx="3"/>
<text class="s" x="58" y="69" text-anchor="middle">system</text>
<rect class="bx" x="102" y="52" width="76" height="26" rx="3"/>
<text class="s" x="140" y="69" text-anchor="middle">user</text>
<path class="ln" d="M184,65 H236" marker-end="url(#p347c)"/>
<rect class="bx" x="238" y="52" width="50" height="26" rx="4"/>
<text class="s" x="263" y="69" text-anchor="middle">LLM</text>
<path class="ln" d="M292,65 H330" marker-end="url(#p347c)"/>
<rect class="bxo" x="332" y="52" width="76" height="26" rx="3"/>
<text class="s" x="370" y="69" text-anchor="middle">assistant</text>
<text class="s m" x="20" y="104">call 2</text>
<rect class="bxa" x="20" y="110" width="66" height="26" rx="3"/>
<text class="s" x="53" y="127" text-anchor="middle">system</text>
<rect class="bx" x="90" y="110" width="66" height="26" rx="3"/>
<text class="s" x="123" y="127" text-anchor="middle">user</text>
<rect class="bxo" x="160" y="110" width="72" height="26" rx="3"/>
<text class="s" x="196" y="127" text-anchor="middle">assistant</text>
<rect class="bx" x="236" y="110" width="66" height="26" rx="3"/>
<text class="s" x="269" y="127" text-anchor="middle">user</text>
<path class="ln" d="M306,123 H336" marker-end="url(#p347c)"/>
<rect class="bx" x="338" y="110" width="50" height="26" rx="4"/>
<text class="s" x="363" y="127" text-anchor="middle">LLM</text>
<rect class="bxo" x="396" y="110" width="64" height="26" rx="3"/>
<text class="s" x="428" y="127" text-anchor="middle">reply</text>
<path class="lo dash" d="M370,78 V96 H196 V108" marker-end="url(#p347h)"/>
<text class="s ok" x="376" y="93">re-sent</text>
<text class="h" x="20" y="172">Priority when instructions conflict</text>
<rect class="bxa" x="20" y="184" width="130" height="30" rx="3"/>
<text class="s" x="85" y="203" text-anchor="middle">developer</text>
<text class="s m" x="162" y="203">&gt;</text>
<rect class="bx" x="178" y="184" width="110" height="30" rx="3"/>
<text class="s" x="233" y="203" text-anchor="middle">user</text>
<text class="s m" x="300" y="203">&gt;</text>
<rect class="bxw dash" x="316" y="184" width="144" height="30" rx="3"/>
<text class="s" x="388" y="203" text-anchor="middle">assistant = data</text>
<text class="s m" x="20" y="246">The model sees one token stream; roles are markers in it.</text>
<text class="s m" x="20" y="266">The system prompt is a priority hint, not a security wall.</text>
<text class="s m" x="20" y="286">More turns = more tokens re-sent; caching helps the prefix.</text>
</svg>
<figcaption>The second call contains the first one; authority is a learned ranking, and model output is replayed as data.</figcaption>
</figure>

## 4. Zero-shot prompting

Zero-shot means the prompt contains no worked examples - just the instruction, the context and the output contract. GPT-2 showed that a pretrained model can do some tasks zero-shot when the task is phrased as text (Radford et al. 2019). GPT-3 then gave the field the vocabulary and the comparison: zero-shot, one-shot and few-shot, same model, no gradient updates (Brown et al. 2020).

Why it works at all: pretraining already contains millions of instruction-shaped sequences (questions with answers, code with comments, translations), so some tasks are only a matter of locating the right behavior. Instruction tuning (FLAN, T0) makes that explicit by training on thousands of tasks phrased as instructions; FLAN-137B beat zero-shot GPT-3-175B on 20 of 25 tasks it had not seen (Wei et al. 2022). That is the real story of zero-shot's rise: it improved because the *models* were trained to follow instructions, not because anyone found a magic phrasing.

The zero-shot limits are predictable from the ambiguity argument. Rare output formats, boundary-heavy classification, and tasks where the decision rule is not common on the web all fail without examples. Zero-shot chain-of-thought is the classic patch: Kojima et al. (2022) appended "Let's think step by step" and raised MultiArith from 17.7% to 78.7% and GSM8K from 10.4% to 40.7% with text-davinci-002.

## 5. Few-shot prompting and in-context learning

Few-shot prompting puts K input/output pairs in the prompt and asks the model to continue the pattern. No weights change. GPT-3 used K between roughly 10 and 100 depending on the task; its SuperGLUE figure shows K = 32 examples per task (Brown et al. 2020). The usual production range is smaller - three to five examples - because context is not free.

The mechanism is in-context learning (ICL). Three explanations, each capturing part of it:

- **Induction heads.** Olsson et al. (2022) found attention heads that implement "if [A][B] appeared before, then after [A] predict [B]". These heads form early in training and coincide with a sharp jump in ICL ability. They are the copying machinery that makes a repeated `Message: -> Label:` pattern continue.
- **Implicit Bayesian inference.** Xie et al. (2022) model the pretraining corpus as a mixture of latent concepts; ICL is the model inferring which concept the examples come from. Evidence: ICL improves when pretraining data has bursty topics and many rare classes (Chan et al. 2022).
- **Implicit gradient descent.** Von Oswald et al. (2022) show a linear self-attention layer can implement one step of gradient descent on a regression loss; trained transformers behave like a few steps of it.

They are not mutually exclusive, and none is the full story. The practical lesson is that examples work by showing a distribution and a format, not by teaching new knowledge.

What actually matters when you write a few-shot prompt:

- **Format consistency.** Every example must look exactly like the real input and the desired output. A stray blank line or a different arrow is a signal.
- **Coverage, not volume.** Include one example per class and at least one boundary case. Min et al. (2022) showed random labels barely hurt, which suggests the model is reading the label space and input distribution more than the labels - but that is not a license to use wrong labels, because the effect is task-dependent and disappears on harder tasks.
- **Order.** Models have recency bias; the last example is over-weighted (Lu et al. 2021; Zhao et al. 2021). Shuffle if the output seems stuck on the last class.
- **Balance.** Ten examples of one class and one of another is a prior you did not intend.
- **Calibration.** If the task has skewed labels, check the model's prior with a content-free input and adjust (Zhao et al. 2021).
- **Many-shot.** With long context, hundreds or thousands of examples help on many tasks (Agarwal et al. 2024), but the middle of a long prompt is the weakest position (Liu et al. 2023), and cost grows linearly.

Scale changes the story: small models mostly follow semantic priors from pretraining, while large models can override them when examples say otherwise (Pan et al. 2023). That is why "show, don't tell" works better on a big model than on a small one.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: four example rows Message to Label, the last one being the new input. Right: an induction circuit where a later A attends to an earlier B after A and copies it.">
<defs><marker id="p347d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p347e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Few-shot: continue the pattern</text>
<text class="s m" x="20" y="46">one prompt</text>
<text class="s mono" x="24" y="70">Message: torn cover</text>
<text class="s m" x="178" y="70">-&gt;</text>
<rect class="bx" x="200" y="54" width="96" height="22" rx="3"/>
<text class="s mono" x="248" y="69" text-anchor="middle">ORDER_ISSUE</text>
<text class="s mono" x="24" y="100">Message: worst ever</text>
<text class="s m" x="178" y="100">-&gt;</text>
<rect class="bx" x="200" y="84" width="96" height="22" rx="3"/>
<text class="s mono" x="248" y="99" text-anchor="middle">COMPLAINT</text>
<text class="s mono" x="24" y="130">Message: loved it</text>
<text class="s m" x="178" y="130">-&gt;</text>
<rect class="bx" x="200" y="114" width="96" height="22" rx="3"/>
<text class="s mono" x="248" y="129" text-anchor="middle">PRAISE</text>
<rect class="bxa" x="20" y="142" width="276" height="24" rx="3"/>
<text class="s mono" x="30" y="159">Message: return half-read?</text>
<text class="s mono" x="248" y="159" text-anchor="middle">-&gt; ?</text>
<path class="gr" d="M320,40 V170"/>
<text class="s m" x="336" y="60">inside the model</text>
<rect class="bx" x="336" y="70" width="24" height="22"/>
<text class="s mono" x="348" y="86" text-anchor="middle">A</text>
<rect class="bx" x="366" y="70" width="24" height="22"/>
<text class="s mono" x="378" y="86" text-anchor="middle">B</text>
<text class="s m" x="398" y="86">...</text>
<rect class="bxa" x="412" y="70" width="24" height="22"/>
<text class="s mono" x="424" y="86" text-anchor="middle">A</text>
<text class="s m" x="446" y="86">?</text>
<path class="la dash" d="M424,66 C400,38 380,38 378,66" marker-end="url(#p347d)"/>
<text class="s ac" x="400" y="34" text-anchor="middle">match</text>
<path class="lo" d="M390,94 C410,118 428,118 438,94" marker-end="url(#p347e)"/>
<text class="s ok" x="418" y="132" text-anchor="middle">copy</text>
<text class="s m" x="336" y="156">weights: unchanged</text>
<text class="s m" x="336" y="172">attention does it</text>
<text class="s" x="20" y="198">Examples teach labels, distribution and format.</text>
<text class="s" x="20" y="218">Labels matter less than the shape (Min et al. 2022).</text>
<text class="s" x="20" y="238">Order matters: the last example is over-weighted.</text>
<text class="s" x="20" y="258">Many examples help until context cost and the middle dip.</text>
<text class="s m" x="20" y="282">GPT-3 used K = 32 on SuperGLUE; 3-5 is the usual start.</text>
</svg>
<figcaption>The examples form a repeating shape that induction heads complete for the new input, with no weight update.</figcaption>
</figure>

## 6. Temperature and top-p sampling

Decoding is where the prompt leaves off and the distribution takes over. At each step the model produces a logit \(z_i\) for every vocabulary token. Softmax turns them into probabilities. Three knobs then decide which token is drawn:

- **Temperature** \(T\) divides the logits before the softmax: \(p_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}\). \(T \to 0\) approaches argmax (greedy); \(T = 1\) leaves the distribution as trained; \(T > 1\) flattens it, giving low-probability tokens more room; \(T < 1\) sharpens it.
- **Top-k** keeps the \(k\) highest-probability tokens, renormalizes, samples. Fixed budget.
- **Top-p (nucleus)** sorts by probability and keeps the smallest set whose cumulative probability is at least \(p\), then renormalizes and samples. The budget adapts: small when the model is confident, large when it is unsure.

Holtzman et al. (2019) is the paper that made this standard. They showed that maximizing likelihood produces bland, repetitive text (the model loops), while pure sampling wanders into the unreliable tail. Nucleus sampling with \(p = 0.95\) sat in between and scored best in their human evaluation. They also gave the argument against top-k: a fixed \(k\) is too large when the distribution is sharp and too small when it is flat.

Worked example. Suppose the next-token distribution at \(T = 1\) is

`p = [0.45, 0.25, 0.15, 0.08, 0.07]` for tokens `a b c d e`.

Cumulative: `0.45, 0.70, 0.85, 0.93, 1.00`. With top-p \(= 0.9\), the smallest set that reaches 0.9 is `a b c d` (0.93). Drop `e`, renormalize by 0.93: `[0.48, 0.27, 0.16, 0.09]`. Now sample. With \(T = 0.5\) the same logits would sharpen first, so `a` would dominate more; with \(T = 2\) they would flatten, so `d` and `e` would get a real chance. Top-p and temperature compose: temperature changes the shape, top-p changes the cut.

What this does *not* do: change what the model knows. It changes which of its possibilities you see. Greedy decoding is not "more correct" - it is the most likely continuation, which is often the most repetitive one. For extraction and classification, \(T = 0\) is the right default because you want the modal answer. For creative work, \(T \approx 0.7\) to \(1.0\) with \(p \approx 0.9\) to \(0.95\) is the usual range. For reliability on a hard task, keep the temperature up and sample \(n\) answers, then vote - that is self-consistency (section 7).

Other truncation rules worth knowing: **typical sampling** (Meister et al. 2022) keeps tokens whose surprisal is close to the distribution's entropy, which targets the "information-bearing" middle; **min-p** (Nguyen et al. 2024) keeps tokens with \(p \ge \text{min\_p} \times p_{\max}\), so the threshold scales with confidence; **contrastive decoding** (Li et al. 2023) subtracts a small model's distribution from a large one's to punish generic continuations. All of them are answers to the same question: which tail is safe to cut?

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four steps: probabilities, three temperature curves, a cumulative bar with a top-p cut after four of five tokens, and the renormalized values.">
<text class="h" x="20" y="22">From logits to one token</text>
<text class="s" x="20" y="44">1. softmax(z)</text>
<rect class="fa" x="40" y="60" width="22" height="50"/>
<rect class="fa" x="70" y="70" width="22" height="40"/>
<rect class="fa" x="100" y="80" width="22" height="30"/>
<rect class="fa" x="130" y="94" width="22" height="16"/>
<rect class="fa" x="160" y="96" width="22" height="14"/>
<path class="ln" d="M34,110 H188"/>
<text class="s mono m" x="51" y="124" text-anchor="middle">a</text>
<text class="s mono m" x="81" y="124" text-anchor="middle">b</text>
<text class="s mono m" x="111" y="124" text-anchor="middle">c</text>
<text class="s mono m" x="141" y="124" text-anchor="middle">d</text>
<text class="s mono m" x="171" y="124" text-anchor="middle">e</text>
<text class="s" x="250" y="44">2. divide by T</text>
<path class="ln" d="M270,110 H450"/>
<path class="la" d="M280,52 L320,86 L360,100 L400,105.5 L440,107"/>
<path class="lo" d="M280,65 L320,85 L360,95 L400,102 L440,103"/>
<path class="lw" d="M280,84 L320,88 L360,90 L400,93 L440,95"/>
<text class="s ac" x="280" y="128">T=0.5</text>
<text class="s ok" x="334" y="128">T=1</text>
<text class="s wa" x="386" y="128">T=2</text>
<path class="gr" d="M20,142 H460"/>
<text class="s" x="20" y="162">3. top-p = 0.9: smallest set with mass &gt;= 0.9</text>
<rect class="bxa" x="20" y="170" width="198" height="28"/>
<rect class="bxa" x="218" y="170" width="110" height="28"/>
<rect class="bxa" x="328" y="170" width="66" height="28"/>
<rect class="bxa" x="394" y="170" width="35" height="28"/>
<rect class="bxw dash" x="429" y="170" width="31" height="28"/>
<text class="s mono" x="119" y="189" text-anchor="middle">a</text>
<text class="s mono" x="273" y="189" text-anchor="middle">b</text>
<text class="s mono" x="361" y="189" text-anchor="middle">c</text>
<text class="s mono" x="411" y="189" text-anchor="middle">d</text>
<text class="s mono" x="444" y="189" text-anchor="middle">e</text>
<text class="s mono m" x="20" y="216">cumulative: 0.45 · 0.70 · 0.85 · 0.93 · 1.00</text>
<path class="lw dash" d="M416,150 V200"/>
<text class="s wa" x="412" y="164" text-anchor="end">p = 0.9</text>
<text class="s" x="20" y="246">4. renormalize the kept mass (sum = 0.93), then draw:</text>
<rect class="bxo" x="20" y="256" width="88" height="26" rx="3"/>
<text class="s mono" x="64" y="273" text-anchor="middle">a .48</text>
<rect class="bxo" x="114" y="256" width="88" height="26" rx="3"/>
<text class="s mono" x="158" y="273" text-anchor="middle">b .27</text>
<rect class="bxo" x="208" y="256" width="88" height="26" rx="3"/>
<text class="s mono" x="252" y="273" text-anchor="middle">c .16</text>
<rect class="bxo" x="302" y="256" width="88" height="26" rx="3"/>
<text class="s mono" x="346" y="273" text-anchor="middle">d .09</text>
<rect class="bx" x="404" y="256" width="56" height="26" rx="3"/>
<circle class="fa" cx="418" cy="265" r="2.5"/>
<circle class="fa" cx="432" cy="265" r="2.5"/>
<circle class="fa" cx="446" cy="265" r="2.5"/>
<circle class="fa" cx="425" cy="275" r="2.5"/>
<circle class="fa" cx="439" cy="275" r="2.5"/>
<text class="s m" x="432" y="294" text-anchor="middle">sample</text>
</svg>
<figcaption>Temperature reshapes the distribution, top-p cuts its tail, and the kept mass is renormalized before the draw.</figcaption>
</figure>

## 7. Technique composition

Once techniques are prompts, they compose like functions. The composed systems are more than the sum of the parts because each step changes the input distribution of the next.

- **Chain-of-thought** (Wei et al. 2022): ask for intermediate steps before the answer. The written steps become context the final answer can attend to. With 8 exemplars, PaLM-540B reached state of the art on GSM8K at the time.
- **Self-consistency** (Wang et al. 2022): sample several CoT paths with \(T > 0\), extract the final answers, take the majority. Wrong paths tend to disagree; the correct answer is the attractor. Cost is linear in the number of samples.
- **Universal self-consistency** (Chen et al. 2023): when the answer is free-form, let the model pick the most consistent candidate instead of exact-matching strings.
- **ReAct** (Yao et al. 2022): interleave Thought, Action (tool call), Observation. CoT plus the ability to fetch facts the prompt does not contain. The loop needs guardrails: max rounds, fallback when a tool fails, validation of the observation.
- **Least-to-most** (Zhou et al. 2022): decompose into subproblems, solve them in order, feed earlier answers forward. It generalizes to problems harder than the exemplars.
- **Program of Thoughts / PAL** (Chen et al. 2022; Gao et al. 2022): write the reasoning as code, let an interpreter do the arithmetic. Disentangles reasoning from computation.
- **Self-Refine** (Madaan et al. 2023): generate, critique, revise, repeat. **Reflexion** (Shinn et al. 2023): keep the critique in episodic memory across attempts. **Chain-of-Verification** (Dhuliawala et al. 2023): draft, plan verification questions, answer them independently, revise.
- **Self-Discover** (Zhou et al. 2024): the model selects and composes reasoning modules into a structure for the task.

The design question is not "which technique is best" but "which failure mode am I fixing". Simple lookup: one call. Multi-step arithmetic: CoT. One wrong path possible: self-consistency. Missing external facts: ReAct. Output too long to trust: verify in a second call. Each added step costs latency and tokens, so add the step only when the failure is measured on an eval set.

A good composed pipeline is also a good debugging story: every step has a narrow job and a checkable output. The bookstore support example in the long read composes classify -> extract -> respond -> validate, which is the same shape as most production LLM pipelines.

## 8. Meta-prompting

"Meta-prompting" names two different things that share a spirit:

1. **The model writes or improves the prompt.** The prompt becomes the object of optimization. APE (Zhou et al. 2022) has the model propose instruction candidates and selects the best by score. OPRO (Yang et al. 2023) treats the model as the optimizer over solutions. Promptbreeder (Fernando et al. 2023) evolves both task prompts and the mutation prompts that rewrite them. ProTeGi (Pryzant et al. 2023) derives a natural-language "gradient" from errors and edits the prompt against it, with beam search. TextGrad (Yuksekgonul et al. 2024) backpropagates textual feedback through a compound system. DSPy (Khattab et al. 2023) makes the pipeline declarative and compiles instructions and demonstrations; MIPRO (Opsahl-Ong et al. 2024) optimizes both jointly across modules. GEPA (Agrawal et al. 2025) evolves prompts by reflection, keeps a Pareto frontier of candidates, and merges complementary lessons.
2. **The prompt scaffolds the model into a conductor.** Meta-Prompting (Suzgun & Kalai 2024) gives one model a high-level instruction to decompose the task and hands each subtask to a separate "expert" instance of the same model with tailored instructions, then integrates and verifies the results. The other sense, from Zhang et al. (2024), is "think about the structure of the task, not the content": a meta-prompt is a schema or format skeleton, with recursive meta-prompting adding a proposer/validator/executor loop.

The first sense is the one that changed practice, because it turns prompt engineering into a search problem with a metric. The loop is always: task + eval set -> candidate prompt -> run and score -> reflect on the failures -> rewrite -> repeat, with the Pareto frontier keeping good candidates that are good at different things.

GEPA's numbers are a useful snapshot of where this line is in 2025: across six tasks it beats GRPO by 6% on average and up to 20%, with up to 35x fewer rollouts, and beats MIPROv2 by over 10% (for example +12% on AIME-2025). The claim is not that prompt search replaces reinforcement learning; it is that language feedback is a denser signal than a scalar reward when the task can be described.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A four-step loop: task and eval set, candidate prompt, run and score, reflect on failures, then rewrite back to the candidate.">
<defs><marker id="p347f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p347g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Meta-prompting: optimize the prompt</text>
<rect class="bxa" x="40" y="44" width="150" height="40" rx="4"/>
<text class="s" x="115" y="68" text-anchor="middle">task + eval set</text>
<rect class="bx" x="290" y="44" width="150" height="40" rx="4"/>
<text class="s" x="365" y="68" text-anchor="middle">candidate prompt</text>
<rect class="bx" x="290" y="180" width="150" height="40" rx="4"/>
<text class="s" x="365" y="204" text-anchor="middle">run model, score</text>
<rect class="bxo" x="40" y="180" width="170" height="40" rx="4"/>
<text class="s" x="125" y="204" text-anchor="middle">reflect: what failed?</text>
<path class="ln" d="M190,64 H286" marker-end="url(#p347f)"/>
<text class="s m" x="238" y="56" text-anchor="middle">draft</text>
<path class="ln" d="M365,84 V176" marker-end="url(#p347f)"/>
<text class="s m" x="372" y="134">score</text>
<path class="ln" d="M290,200 H214" marker-end="url(#p347f)"/>
<text class="s m" x="240" y="192" text-anchor="middle">diagnose</text>
<path class="lo" d="M115,180 V88" marker-end="url(#p347g)"/>
<text class="s ok" x="122" y="140">rewrite</text>
<text class="s m" x="240" y="140" text-anchor="middle">same model</text>
<text class="s m" x="240" y="156" text-anchor="middle">all four steps</text>
<text class="s" x="20" y="252">APE, Promptbreeder, TextGrad, DSPy/MIPRO, GEPA.</text>
<text class="s" x="20" y="272">Or: a conductor briefs expert copies (2401.12954).</text>
<text class="s m" x="20" y="292">GEPA: +6% avg, up to +20% vs GRPO, 35x fewer rollouts.</text>
</svg>
<figcaption>The optimization loop treats the prompt as a parameter and the eval score as the loss.</figcaption>
</figure>

## 9. Where the lineage goes next

The prompt did not stop being the interface; it got bigger. Three continuations matter for this part:

- **Context engineering (2025).** Instead of asking "what words should I write", design the whole token set: instructions, tool definitions, conversation history, retrieved documents, and what is left out. Anthropic's engineering blog defines it as curating "the set of tokens" for the next step, and warns that context is a finite resource with diminishing returns; the Chroma report (Hong et al. 2025) measures "context rot" - recall degrades as input grows, even on simple tasks - and Liu et al. (2023) showed the middle of a long context is the weakest position.
- **Structured output and tool calling.** The output contract moved from prose to a schema, then to constrained decoding, then to tool calls. That is topic 348.
- **Prompt injection.** The role hierarchy gave a priority convention, but instructions and data still share one channel. Willison (2022) named the attack after the Goodside exploit; Greshake et al. (2023) showed indirect injection through retrieved content. Defenses are layered and none is complete: instruction hierarchy training (Wallace et al. 2024), structured queries (Chen et al. 2024), capability-based designs like CaMeL (Debenedetti et al. 2025), preference-optimized models (SecAlign), and least privilege. OWASP still lists prompt injection as LLM01.

And the gate on all of it is **evaluation**: a prompt change is a code change. Keep an eval set, version the prompt, run the old and new prompt on the same inputs, and look at the failures - not at the one example that prompted the change. LLM-as-judge helps for open-ended output, but it has position, verbosity and self-enhancement biases (Zheng et al. 2023), so calibrate it against human labels.

## The single fact

**A prompt is a specification, not a conversation: the model's behavior is selected by the tokens you send (role, task, constraints, context, examples, output contract), and every advance in the prompting lineage - roles, few-shot examples, chain-of-thought, voting, tools, meta-prompting, context engineering - is a way to make that specification less ambiguous or to search its space automatically, while the model's weights stay fixed.**

## What is still missing

- Why in-context learning emerges, and which of the three explanations (induction heads, Bayesian inference, gradient descent) is primary. The mechanisms are not settled.
- Whether automatically optimized prompts generalize beyond the eval set they were scored on, or just overfit it more efficiently than humans.
- A reliable way to evaluate open-ended generation without a human in the loop.
- How context engineering changes once models manage their own context (reasoning models, agents with memory).
- The prompt-injection problem has no complete defense; the current best practice is architectural, not textual.

## Next targets

- Topic 348: Structured output and tool calling lineage - the output half of the same interface.
- Topic 349: Managing the context window - the budget side of context engineering.
- Topic 360: Prompt-level reasoning lineage - CoT, self-consistency and search, in depth.

## Sources

Primary sources read for these notes (all fetched and checked):

- Brown et al., *Language Models are Few-Shot Learners* (GPT-3) - https://arxiv.org/abs/2005.14165
- Liu et al., *Pre-train, Prompt, and Predict* - https://arxiv.org/abs/2107.13586
- Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in LLMs* - https://arxiv.org/abs/2201.11903
- Kojima et al., *Large Language Models are Zero-Shot Reasoners* - https://arxiv.org/abs/2205.11916
- Wang et al., *Self-Consistency Improves Chain of Thought Reasoning* - https://arxiv.org/abs/2203.11171
- Yao et al., *Tree of Thoughts* - https://arxiv.org/abs/2305.10601
- Yao et al., *ReAct: Synergizing Reasoning and Acting* - https://arxiv.org/abs/2210.03629
- Min et al., *Rethinking the Role of Demonstrations* - https://arxiv.org/abs/2202.12837
- Olsson et al., *In-context Learning and Induction Heads* - https://arxiv.org/abs/2209.11895
- von Oswald et al., *Transformers learn in-context by gradient descent* - https://arxiv.org/abs/2212.07677
- Xie et al., *An Explanation of In-context Learning as Implicit Bayesian Inference* - https://arxiv.org/abs/2111.02080
- Chan et al., *Data Distributional Properties Drive Emergent ICL* - https://arxiv.org/abs/2205.05055
- Lu et al., *Fantastically Ordered Prompts* - https://arxiv.org/abs/2104.08786
- Zhao et al., *Calibrate Before Use* - https://arxiv.org/abs/2102.09690
- Sclar et al., *Quantifying LM Sensitivity to Spurious Features in Prompt Design* - https://arxiv.org/abs/2310.11324
- Agarwal et al., *Many-Shot In-Context Learning* - https://arxiv.org/abs/2404.11018
- Pan et al., *Larger language models do in-context learning differently* - https://arxiv.org/abs/2303.03846
- Liu et al., *Lost in the Middle* - https://arxiv.org/abs/2307.03172
- Holtzman et al., *The Curious Case of Neural Text Degeneration* - https://arxiv.org/abs/1904.09751
- Fan et al., *Hierarchical Neural Story Generation* (top-k) - https://arxiv.org/abs/1805.04833
- Meister et al., *Locally Typical Sampling* - https://arxiv.org/abs/2202.00666
- Nguyen et al., *Min-p Sampling* - https://arxiv.org/abs/2407.01082
- Li et al., *Contrastive Decoding* - https://arxiv.org/abs/2210.15097
- Zhou et al., *Large Language Models Are Human-Level Prompt Engineers* (APE) - https://arxiv.org/abs/2211.01910
- Fernando et al., *Promptbreeder* - https://arxiv.org/abs/2309.16797
- Yang et al., *Large Language Models as Optimizers* (OPRO) - https://arxiv.org/abs/2309.03409
- Pryzant et al., *Automatic Prompt Optimization with Gradient Descent and Beam Search* - https://arxiv.org/abs/2305.03495
- Khattab et al., *DSPy* - https://arxiv.org/abs/2310.03714
- Opsahl-Ong et al., *Optimizing Instructions and Demonstrations for Multi-Stage LM Programs* (MIPRO) - https://arxiv.org/abs/2406.11695
- Yuksekgonul et al., *TextGrad* - https://arxiv.org/abs/2406.07496
- Agrawal et al., *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning* - https://arxiv.org/abs/2507.19457
- Suzgun & Kalai, *Meta-Prompting* - https://arxiv.org/abs/2401.12954
- Zhang et al., *Meta Prompting for AI Systems* - https://arxiv.org/abs/2311.11482
- Wei et al., *Finetuned Language Models Are Zero-Shot Learners* (FLAN) - https://arxiv.org/abs/2109.01652
- Sanh et al., *Multitask Prompted Training Enables Zero-Shot Task Generalization* (T0) - https://arxiv.org/abs/2110.08207
- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT) - https://arxiv.org/abs/2203.02155
- Zheng et al., *When "A Helpful Assistant" Is Not Really Helpful* - https://arxiv.org/abs/2311.10054
- Kong et al., *Better Zero-Shot Reasoning with Role-Play Prompting* - https://arxiv.org/abs/2308.07702
- Deng et al., *Rephrase and Respond* - https://arxiv.org/abs/2311.04205
- Zheng et al., *Take a Step Back* - https://arxiv.org/abs/2310.06117
- Zhou et al., *Least-to-Most Prompting* - https://arxiv.org/abs/2205.10625
- Chen et al., *Program of Thoughts* - https://arxiv.org/abs/2211.12588
- Gao et al., *PAL: Program-aided Language Models* - https://arxiv.org/abs/2211.10435
- Madaan et al., *Self-Refine* - https://arxiv.org/abs/2303.17651
- Shinn et al., *Reflexion* - https://arxiv.org/abs/2303.11366
- Dhuliawala et al., *Chain-of-Verification* - https://arxiv.org/abs/2309.11495
- Zhou et al., *Self-Discover* - https://arxiv.org/abs/2402.03620
- Wallace et al., *The Instruction Hierarchy* - https://arxiv.org/abs/2404.13208
- Greshake et al., *Not what you've signed up for* (indirect prompt injection) - https://arxiv.org/abs/2302.12173
- Perez & Ribeiro, *Ignore Previous Prompt* - https://arxiv.org/abs/2211.09527
- Chen et al., *StruQ: Defending Against Prompt Injection with Structured Queries* - https://arxiv.org/abs/2402.06363
- Debenedetti et al., *Defeating Prompt Injections by Design* (CaMeL) - https://arxiv.org/abs/2503.18813
- Willison, *Prompt injection attacks against GPT-3* - https://simonwillison.net/2022/Sep/12/prompt-injection/
- Hong et al., *Context Rot: How Increasing Input Tokens Impacts LLM Performance* (Chroma) - https://research.trychroma.com/context-rot
- Anthropic, *Effective context engineering for AI agents* - https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- OpenAI, *Prompt engineering* guide - https://platform.openai.com/docs/guides/prompt-engineering
- Anthropic, *Prompting best practices* - https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/system-prompts
- Hugging Face, *How to generate text* - https://huggingface.co/blog/how-to-generate
- Hugging Face, *Generation strategies* - https://huggingface.co/docs/transformers/generation_strategies
- Bach et al., *PromptSource* - https://arxiv.org/abs/2202.01279
- Zhou et al., *The Prompt Report* - https://arxiv.org/abs/2406.06608
