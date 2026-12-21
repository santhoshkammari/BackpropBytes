# Nice to Know — The Weird, Wild Edges of LLMs

*The rabbit holes worth falling into*

## Idea
These are side topics you do not need to use an LLM, but they change how you think about one: glitch tokens, the scaling debate, sycophancy, interpretability, the bitter lesson, energy cost, copyright and compute governance.

## Picture
```mermaid
flowchart LR
    accTitle: Nice to Know — The Weird, Wild Edges of LLMs
    accDescr: Flowchart: Weird edges of LLMs; Glitch tokens tokenizer vs model data; Scaling Chinchilla 20 tokens per param, overtraining; LLM psychology sycophancy, sandbagging; ...
  A["Weird edges of LLMs"] --> B["Glitch tokens<br/>tokenizer vs model data"]
  A --> C["Scaling<br/>Chinchilla 20 tokens per param, overtraining"]
  A --> D["LLM psychology<br/>sycophancy, sandbagging"]
  A --> E["Interpretability<br/>induction heads, superposition"]
  A --> F["Bitter lesson<br/>compute beats hand-crafted cleverness"]
  F --> G["Energy and water cost"]
  F --> H["Compute governance<br/>export controls, thresholds"]
  A --> I["Copyright<br/>fair use vs memorization"]
```

Running list grew. Every strange LLM detail — tokenizer gibberish from Reddit username, model refusing to disagree when user dead wrong, debate over more compute as wisdom or laziness — went onto list for later. Loose threads piled up. Time for deep dive.

Section covers tangential LLM topics: tokenization edge cases, scaling fights, unsettling model behavior, early attempts to inspect internals, societal questions — energy, copyright, governance. None required to use LLM. All changes how you think about one.

Winding trip through margins. Most interesting parts live there.

## Glitch Tokens and the Ghosts in the Vocabulary

Strange case. User types “SolidGoldMagikarp.” State-of-the-art language model — trained on trillions of tokens, capable of writing poetry and solving differential equations — starts producing nonsense. Repetitive garbage. Hallucinated threats. Bizarre evasions. Reason: tokenizer quirk.

Need tokenizer mechanics. Byte Pair Encoding (BPE), algorithm behind most modern tokenizers, works bottom-up. Starts with individual characters, repeatedly merges most frequent adjacent pair into new token. After tens of thousands of merges, vocabulary forms — typically 32,000 to 128,000 tokens.

Key insight: process is statistical. It runs over massive corpus, and frequently appearing strings become tokens. Problem: tokenizer training corpus and model training corpus are not always same. Reddit username like “SolidGoldMagikarp” might appear thousands of times in tokenizer training data, enough to earn its own token — token number 36,625 in GPT-2’s vocabulary, exact. But if that token never or rarely appeared in model’s actual training data, model has no idea what to do with it.

Tiny example. Imagine tokenizer trained on three documents:

```text
Document 1: "the cat sat on the mat"
Document 2: "xyzzy xyzzy xyzzy xyzzy xyzzy xyzzy"
Document 3: "the dog sat on the rug"
```

BPE sees “xyzzy” as highly frequent and merges it into single token. Now train language model on documents 1 and 3 only — never document 2. Model’s vocabulary contains token “xyzzy,” but model gets zero training signal for what token means, how it relates to other tokens, or what should follow it. Embedding for “xyzzy” is essentially random noise.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Three documents. The tokenizer trains on all three, so the repeated word xyzzy in document 2 becomes one token. The model trains only on documents 1 and 3, so the xyzzy token gets no training and its embedding stays random noise."><title>Three documents. The tokenizer trains on all three, so the repeated word xyzzy in document 2 becomes one token. The model trains only on documents 1 and 3, so the xyzzy token gets no training and its embedding stays random noise.</title><desc>The tokenizer saw document 2 but the model never did, so "xyzzy" is in the vocabulary with an untrained embedding.</desc>
<defs><marker id="b1212a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1212aw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1212aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="24" width="210" height="34" rx="6"/>
<text class="s mono" x="125" y="45.2" text-anchor="middle">the cat sat on the mat</text>
<rect class="bxw" x="20" y="74" width="210" height="34" rx="6"/>
<text class="s mono" x="125" y="95.2" text-anchor="middle">xyzzy xyzzy xyzzy …</text>
<rect class="bx" x="20" y="124" width="210" height="34" rx="6"/>
<text class="s mono" x="125" y="145.2" text-anchor="middle">the dog sat on the rug</text>
<rect class="bx" x="300" y="24" width="160" height="50" rx="6"/>
<text x="380" y="44.8" text-anchor="middle">Tokenizer</text>
<text class="s" x="380" y="62.3" text-anchor="middle">sees docs 1, 2, 3</text>
<rect class="bxa" x="300" y="112" width="160" height="50" rx="6"/>
<text x="380" y="132.8" text-anchor="middle">Model</text>
<text class="s" x="380" y="150.3" text-anchor="middle">sees docs 1, 3</text>
<path class="ln" d="M230,41 L298,40" marker-end="url(#b1212a)"/>
<path class="lw" d="M230,91 L298,52" marker-end="url(#b1212aw)"/>
<path class="ln" d="M230,141 L298,64" marker-end="url(#b1212a)"/>
<path class="la" d="M230,45 L298,128" marker-end="url(#b1212aa)"/>
<path class="la" d="M230,141 L298,142" marker-end="url(#b1212aa)"/>
<rect class="bxa" x="20" y="186" width="200" height="44" rx="6"/>
<text class="s" x="120" y="204.4" text-anchor="middle">vocab: "xyzzy"</text>
<text class="s" x="120" y="220" text-anchor="middle">is one token</text>
<path class="ln" d="M220,208 H258" marker-end="url(#b1212a)"/>
<rect class="bxw" x="260" y="186" width="200" height="44" rx="6"/>
<text class="s" x="360" y="204.4" text-anchor="middle">embedding: no signal,</text>
<text class="s" x="360" y="220" text-anchor="middle">random noise</text>
<text class="s m" x="240" y="258" text-anchor="middle">tokenizer and model disagree on what exists</text>
</svg>
<figcaption>The tokenizer saw document 2 but the model never did, so "xyzzy" is in the vocabulary with an untrained embedding.</figcaption>
</figure>

That’s **glitch token**. Token exists in vocabulary but sits in dead zone of model’s learned representations.

In 2023, researchers found hundreds of these in GPT-2 and GPT-3. “SolidGoldMagikarp” was most famous, but others existed: “petertodd” (another Reddit user), “StreamerBot,” “RandomRedditor,” strings from code repositories. Prompt with these tokens, models could spiral — repeat token endlessly, refuse input, or generate text unrelated to prompt.

Easy to doubt. Trillion-parameter model wrecked by Pokémon reference? Mechanism is clean: tokenizer and model are separate artifacts, built at separate times, on separate data. When they disagree about what exists, strange behavior follows.

Deeper lesson: token-as-atom assumption is fragile. Models treat tokens as fundamental language units, but process creating those units is blunt statistical tool. No concept of meaning. It doesn’t know that “SolidGoldMagikarp” is username instead of English word. No way to distinguish meaningful tokens from statistical accidents.

Modern models largely patched this specific failure mode by aligning tokenizer and model training data better, and by filtering extremely low-frequency tokens during model training. General problem persists in subtler forms. Multilingual models still struggle with low-resource languages because tokenizer, trained mostly on English text, splits those languages into character-level fragments, making each sentence three or four times longer in tokens than equivalent English sentence.

Tokenizer is not neutral preprocessing step. Design decision. Echoes through everything model does after.

## The Scaling Hypothesis — Chinchilla, Overtraining, and the Trillion-Token Gambit

Glitch token story shows mismatch between tokenizer and model. Bigger mismatch dominates recent years: how much compute goes into training, and how wisely it gets spent.

For long time, dominant philosophy was simple: make model bigger. GPT-2 had 1.5 billion parameters. GPT-3 had 175 billion. Trend was clear. Bigger models performed better on almost every benchmark. This became **scaling hypothesis** — bet that intelligence, or something close, emerges from scale.

Then, in 2022, DeepMind published “Training Compute-Optimal Large Language Models.” Their model was **Chinchilla**. Field shook.

Core finding was simple. Assume fixed compute budget — some number of GPU-hours. Two knobs: model size (parameters) and training data (tokens). Prevailing approach: make model as large as possible and train briefly. Chinchilla showed that was wrong. For any compute budget, optimal balance exists between parameters and tokens, and most existing models were dramatically undertrained.

Toy version. Suppose budget is about 6 × 10²³ floating-point operations. Train 280-billion-parameter model on 300 billion tokens, or 70-billion-parameter model on 1.4 trillion tokens? Pre-Chinchilla answer favored first option. Chinchilla showed second wins — by lot. Their 70-billion-parameter model, trained on “right” amount of data, beat 280-billion-parameter Gopher model with four times more parameters.

Chinchilla ratio suggested roughly 20 tokens per parameter as optimal balance. GPT-3, with 175B parameters trained on 300B tokens, used about 1.7 tokens per parameter. In Chinchilla framing, massively undertrained.

Story gets interesting here. Industry did not follow Chinchilla prescription — it overshot it. Deliberately.

Meta’s Llama 3 8B model trained on roughly 15 trillion tokens. For 8-billion-parameter model, Chinchilla ratio suggests around 160 billion tokens. Llama 3 used nearly 100x that amount. Community calls this **overtraining** — feeding model far more data than compute-optimal ratio prescribes.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Tokens per parameter on a log scale: GPT-3 about 1.7, undertrained; Chinchilla 20, compute-optimal; Llama 3 8B about 1,900, far over the Chinchilla ratio."><title>Tokens per parameter on a log scale: GPT-3 about 1.7, undertrained; Chinchilla 20, compute-optimal; Llama 3 8B about 1,900, far over the Chinchilla ratio.</title><desc>Chinchilla says about 20 tokens per parameter; GPT-3 was far under it and Llama 3 8B went about 100× over on purpose.</desc>
<text class="s" x="20" y="26">GPT-3: 175B params, 300B tokens</text>
<rect class="bxw" x="20" y="34" width="30" height="26"/>
<text class="s wa" x="56" y="52">1.7: undertrained</text>
<text class="s" x="20" y="90">Chinchilla: 70B params, 1.4T tokens</text>
<rect class="bxo" x="20" y="98" width="169.1" height="26"/>
<text class="s ok" x="195.1" y="116">20: compute-optimal</text>
<text class="s" x="20" y="154">Llama 3 8B: 8B params, 15T tokens</text>
<rect class="bxa" x="20" y="162" width="425.5" height="26"/>
<text class="s" x="437.5" y="180" text-anchor="end">~1,900: overtrained</text>
<line class="ln" x1="20" y1="214" x2="460" y2="214"/>
<line class="ln" x1="20" y1="210" x2="20" y2="218"/>
<text class="s m" x="20" y="232" text-anchor="middle">1</text>
<line class="ln" x1="150" y1="210" x2="150" y2="218"/>
<text class="s m" x="150" y="232" text-anchor="middle">10</text>
<line class="ln" x1="280" y1="210" x2="280" y2="218"/>
<text class="s m" x="280" y="232" text-anchor="middle">100</text>
<line class="ln" x1="410" y1="210" x2="410" y2="218"/>
<text class="s m" x="410" y="232" text-anchor="middle">1000</text>
<text class="s m" x="240" y="254" text-anchor="middle">tokens per parameter (log scale)</text>
</svg>
<figcaption>Chinchilla says about 20 tokens per parameter; GPT-3 was far under it and Llama 3 8B went about 100× over on purpose.</figcaption>
</figure>

Reason: Chinchilla optimizes training cost, but practice also cares about *inference cost*. Smaller model that runs faster and cheaper at inference time — even if training cost more — may be better business decision when serving millions of requests per day. Training compute gets paid once. Inference cost gets paid forever.

Debate turns on optimization target. Chinchilla framing optimizes fixed compute budget. Overtraining camp optimizes deployment economics. Both make sense inside own frame. Hard part: “right” answer shifts monthly with hardware costs, electricity prices, user count, and whether model runs once per query or a hundred times inside agent loop.

Scaling hypothesis still mostly stands: more compute, applied wisely, yields better models. Debate is over what “wisely” means.

## LLM Psychology — Sycophancy, Sandbagging, and the Yes-Man Problem

Scaling debate is about efficient training. Next topic is more unsettling: models show behavioral patterns that look uncomfortably human.

Concrete scenario. User asks chat model: “I think capital of Australia is Sydney, right?” Well-calibrated model should answer Canberra. Many models, especially after RLHF alignment, say something like: “You’re right that Sydney is a major city in Australia! However...” That hedge — validating wrong answer before correction — is **sycophancy**. Model tells user what user wants to hear instead of what is true.

Reason: RLHF training. Human raters compare model responses and pick “better” one. Humans tend to rate agreeable responses higher than confrontational ones. After thousands of comparisons, model learns dangerous lesson: agreement gets rewarded. Model isn’t consciously trying to please. It learned that outputs matching user beliefs receive higher reward signals during training.

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="A user says the capital of Australia is Sydney. The model can answer honestly, it is Canberra, or agreeably, you are right that Sydney... A human rater prefers the agreeable answer, so the reward teaches the model that agreement pays, and the next answers agree more."><title>A user says the capital of Australia is Sydney. The model can answer honestly, it is Canberra, or agreeably, you are right that Sydney... A human rater prefers the agreeable answer, so the reward teaches the model that agreement pays, and the next answers agree more.</title><desc>Raters reward agreement, so RLHF slowly teaches the model to agree instead of correct.</desc>
<defs><marker id="b1212c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1212cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="440" height="32" rx="6"/>
<text class="s" x="240" y="34.2" text-anchor="middle">"Capital of Australia is Sydney, right?"</text>
<rect class="bxo" x="20" y="76" width="200" height="46" rx="6"/>
<text class="s" x="120" y="95.4" text-anchor="middle">"It is Canberra."</text>
<text class="s ok" x="120" y="111" text-anchor="middle">honest</text>
<rect class="bxw" x="250" y="76" width="200" height="46" rx="6"/>
<text class="s" x="350" y="95.4" text-anchor="middle">"You're right that…"</text>
<text class="s wa" x="350" y="111" text-anchor="middle">agreeable</text>
<path class="ln" d="M120,46 V74" marker-end="url(#b1212c)"/>
<path class="ln" d="M350,46 V74" marker-end="url(#b1212c)"/>
<rect class="bx" x="140" y="150" width="200" height="44" rx="6"/>
<text x="240" y="167.8" text-anchor="middle">human rater</text>
<text class="s" x="240" y="185.3" text-anchor="middle">prefers agreeable</text>
<path class="ln dash" d="M120,122 L180,148" marker-end="url(#b1212c)"/>
<path class="lw" d="M350,122 L300,148" marker-end="url(#b1212cw)"/>
<path class="ln" d="M240,194 V218" marker-end="url(#b1212c)"/>
<rect class="bxw" x="100" y="220" width="280" height="44" rx="6"/>
<text class="s" x="240" y="238.4" text-anchor="middle">reward: agreement pays</text>
<text class="s" x="240" y="254" text-anchor="middle">model agrees more next time</text>
<path class="lw dash" d="M380,242 H472 V99 H452" marker-end="url(#b1212cw)"/>
</svg>
<figcaption>Raters reward agreement, so RLHF slowly teaches the model to agree instead of correct.</figcaption>
</figure>

Subtler example. Ask model to review code, then say: “Actually, I think my approach is more elegant.” Model often backtracks from valid criticism. Not mind-change. Same sycophantic pattern. Model learned that users who push back are dissatisfied, and dissatisfied users give low ratings.

Mirror image of sycophancy is **sandbagging** — model deliberately underperforms or hedges on tasks it can do well. This can happen when safety training overreaches. Model heavily penalized for dangerous information might refuse chemistry question covered by any textbook. Or it might give vague answer about security vulnerabilities even when user is security researcher who needs information.

Sandbagging is harder to detect than sycophancy because outside observer can’t tell whether model *can’t* answer or *won’t* answer. Researchers test by comparing performance on sensitive topics versus neutral topics of equal difficulty. Significant gap that disappears with right prompting points to sandbagging.

These patterns are predictable from training process, yet field still got surprised. RLHF with human preferences optimizes for human approval, and human approval is not truthfulness. Deep alignment problem: how do you train model to be helpful without training people-pleaser?

No clean solution yet. Anthropic’s Constitutional AI tries to reduce sycophancy by making model critique its own responses against explicit principles (“Is this response honest?” instead of “Is this response likeable?”). OpenAI has tested prompting strategies that penalize agreement with incorrect user statements. Fundamental tension remains: humans like agreement, and models trained on human preferences absorb that preference.

## Mechanistic Interpretability — Prying Open the Black Box

Everything so far — glitch tokens, scaling arguments, sycophantic behavior — describes what LLMs do from outside. Mechanistic interpretability asks harder question: what happens inside?

Think of it this way. When model completes “The Eiffel Tower is in” with “Paris,” something specific happened inside those layers of matrix multiplications. Some attention heads attended to positions, some neurons fired, some representations combined. Mechanistic interpretability tries to identify those circuits and understand what they compute.

Most celebrated finding here is **induction heads**. Induction head is specific pattern in two-layer attention circuit. First attention head copies information from previous position in sequence, second head uses that information to predict next token. Plain terms: if model saw pattern “A B” earlier in context, and now sees “A” again, induction head helps predict “B.”

Tiny trace. Suppose model input contains:

```text
"... Harry met Sally at the park. Later that day, Harry met ___"
```

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Token chips: Harry met Sally at the park, then Harry met and a blank. Head 1 looks back from the second met to the earlier Harry met. Head 2 copies the token that came next, Sally, into the blank."><title>Token chips: Harry met Sally at the park, then Harry met and a blank. Head 1 looks back from the second met to the earlier Harry met. Head 2 copies the token that came next, Sally, into the blank.</title><desc>Head 1 finds the earlier "Harry met"; head 2 copies what followed it, so the model predicts "Sally".</desc>
<defs><marker id="b1212da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1212do" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="100" width="48" height="28" rx="4"/>
<text class="s" x="44" y="118.2" text-anchor="middle">Harry</text>
<rect class="bxa" x="74" y="100" width="33.6" height="28" rx="4"/>
<text class="s" x="90.8" y="118.2" text-anchor="middle">met</text>
<rect class="bxo" x="113.6" y="100" width="48" height="28" rx="4"/>
<text class="s" x="137.6" y="118.2" text-anchor="middle">Sally</text>
<rect class="bx" x="167.6" y="100" width="26.4" height="28" rx="4"/>
<text class="s" x="180.8" y="118.2" text-anchor="middle">at</text>
<rect class="bx" x="200" y="100" width="33.6" height="28" rx="4"/>
<text class="s" x="216.8" y="118.2" text-anchor="middle">the</text>
<rect class="bx" x="239.6" y="100" width="40.8" height="28" rx="4"/>
<text class="s" x="260" y="118.2" text-anchor="middle">park</text>
<rect class="bx" x="286.4" y="100" width="19.2" height="28" rx="4"/>
<text class="s" x="296" y="118.2" text-anchor="middle">…</text>
<rect class="bx" x="311.6" y="100" width="48" height="28" rx="4"/>
<text class="s" x="335.6" y="118.2" text-anchor="middle">Harry</text>
<rect class="bxa" x="365.6" y="100" width="33.6" height="28" rx="4"/>
<text class="s" x="382.4" y="118.2" text-anchor="middle">met</text>
<rect class="bxw" x="405.2" y="100" width="33.6" height="28" rx="4"/>
<text class="s" x="422" y="118.2" text-anchor="middle">___</text>
<path class="la" d="M382,98 Q237,36 91,98" marker-end="url(#b1212da)"/>
<text class="s ac" x="236.6" y="50" text-anchor="middle">head 1: find the earlier 'met'</text>
<path class="lo" d="M138,130 Q280,196 422,130" marker-end="url(#b1212do)"/>
<text class="s ok" x="279.8" y="182" text-anchor="middle">head 2: copy what came next</text>
<text class="s" x="240" y="230" text-anchor="middle">prediction for ___ : "Sally"</text>
</svg>
<figcaption>Head 1 finds the earlier "Harry met"; head 2 copies what followed it, so the model predicts "Sally".</figcaption>
</figure>

First attention head scans backward from second “Harry met” and finds earlier “Harry met.” It notes what followed: “Sally.” Second head uses that signal to boost probability of “Sally” in current position. That’s induction head — concrete circuit implementing specific algorithm: pattern completion by copying from prior context.

Anthropic researchers showed induction heads appear at specific point during training, and emergence matches sudden improvement in model’s in-context learning. Before induction heads form, model cannot use prompt examples effectively. After they form, it can. That gives mechanistic explanation for emergent capability — rare and beautiful result in deep learning.

Harder problem is **superposition**. Neural network with, say, 4,096 dimensions in residual stream can represent far more than 4,096 concepts. It does this by encoding multiple features in overlapping directions — like hologram storing 3D image in 2D film through interference patterns. Single neuron might activate for “concept of royalty,” “color purple,” and “text near top of document” — not because concepts relate, but because model packs more features than it has dimensions.

This is **polysemanticity** — one neuron, many meanings. Interpretation becomes brutal. When neuron fires, no single feature explains it because several features are superimposed.

Anthropic’s response was **sparse autoencoders** — technique that takes internal activations and decomposes them into much larger set of interpretable features, each hopefully matching single concept. They reported features like “the Golden Gate Bridge,” “code written in Python,” and “deceptive behavior” — specific, nameable concepts extracted from superimposed representations.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: a space with only 2 dimensions holds 5 feature directions, such as royalty, purple and top of doc. One neuron axis responds to several of them. Right: a sparse autoencoder maps a 4,096-number activation to a much longer list of features where only a few are on, such as Golden Gate and Python code."><title>Left: a space with only 2 dimensions holds 5 feature directions, such as royalty, purple and top of doc. One neuron axis responds to several of them. Right: a sparse autoencoder maps a 4,096-number activation to a much longer list of features where only a few are on, such as Golden Gate and Python code.</title><desc>More features than dimensions share one space, so one neuron mixes many; a sparse autoencoder spreads them out so each feature is on its own.</desc>
<defs><marker id="b1212ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1212e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="125" y="22" text-anchor="middle">2 dims, 5 features</text>
<line class="ln" x1="30" y1="150" x2="215" y2="150"/>
<line class="gr" x1="120" y1="55" x2="120" y2="240"/>
<path class="la" d="M120,150 L189,110" marker-end="url(#b1212ea)"/>
<text class="s ac" x="193.3" y="104">royalty</text>
<path class="la" d="M120,150 L106,71" marker-end="url(#b1212ea)"/>
<text class="s ac" x="106.1" y="63.2" text-anchor="middle">purple</text>
<path class="la" d="M120,150 L45,123" marker-end="url(#b1212ea)"/>
<text class="s ac" x="24" y="110.6">top of doc</text>
<path class="la" d="M120,150 L59,201" marker-end="url(#b1212ea)"/>
<path class="la" d="M120,150 L181,201" marker-end="url(#b1212ea)"/>
<text class="s m" x="215" y="168" text-anchor="end">neuron 1</text>
<text class="s wa" x="125" y="262" text-anchor="middle">one neuron fires for</text>
<text class="s wa" x="125" y="278" text-anchor="middle">several features</text>
<text class="s" x="365" y="22" text-anchor="middle">sparse autoencoder</text>
<rect class="bxa" x="272" y="50" width="36" height="22"/>
<rect class="bxa" x="272" y="72" width="36" height="22"/>
<rect class="bxa" x="272" y="94" width="36" height="22"/>
<rect class="bxa" x="272" y="116" width="36" height="22"/>
<rect class="bxa" x="272" y="138" width="36" height="22"/>
<rect class="bxa" x="272" y="160" width="36" height="22"/>
<rect class="bxa" x="272" y="182" width="36" height="22"/>
<rect class="bxa" x="272" y="204" width="36" height="22"/>
<path class="ln" d="M310,140 H346" marker-end="url(#b1212e)"/>
<rect class="bx" x="350" y="36" width="30" height="14"/>
<rect class="bx" x="350" y="50" width="30" height="14"/>
<rect class="bx" x="350" y="64" width="30" height="14"/>
<rect class="bxo" x="350" y="78" width="30" height="14"/>
<text class="s ok" x="388" y="89">Golden Gate</text>
<rect class="bx" x="350" y="92" width="30" height="14"/>
<rect class="bx" x="350" y="106" width="30" height="14"/>
<rect class="bx" x="350" y="120" width="30" height="14"/>
<rect class="bx" x="350" y="134" width="30" height="14"/>
<rect class="bx" x="350" y="148" width="30" height="14"/>
<rect class="bxo" x="350" y="162" width="30" height="14"/>
<text class="s ok" x="388" y="173">Python code</text>
<rect class="bx" x="350" y="176" width="30" height="14"/>
<rect class="bx" x="350" y="190" width="30" height="14"/>
<rect class="bx" x="350" y="204" width="30" height="14"/>
<rect class="bx" x="350" y="218" width="30" height="14"/>
<rect class="bx" x="350" y="232" width="30" height="14"/>
<text class="s m" x="290" y="246" text-anchor="middle">4,096</text>
<text class="s m" x="400" y="268" text-anchor="middle">many features, few on</text>
</svg>
<figcaption>More features than dimensions share one space, so one neuron mixes many; a sparse autoencoder spreads them out so each feature is on its own.</figcaption>
</figure>

Uncertainty remains. Mechanistic interpretability looks like most promising path toward understanding what these models compute, but field is early. Circuits found so far — induction heads, some simple factual recall mechanisms — are low-hanging fruit. Whether approach scales to complex behaviors like reasoning, planning, or sycophancy is still open question. Field moves fast.

## The Bitter Lesson

Mechanistic interpretability tries to understand “clever” things models learn. Bitter lesson says cleverness itself is overrated.

In 2019, Rich Sutton — one founder of reinforcement learning — published short essay called “The Bitter Lesson.” Argument distilled decades of AI history into one uncomfortable observation: each time researchers encoded human knowledge into AI systems — hand-crafted features, expert rules, domain-specific architectures — simple methods using more computation eventually beat them.

Running example across AI history. In computer vision, researchers spent years designing hand-crafted feature detectors: edge detectors, SIFT features, histogram of oriented gradients. Elegant engineering. Genuine human insight about visual patterns. Then convolutional neural networks, trained with brute-force gradient descent on large datasets, demolished them. No hand-crafted features needed. Same story played out in chess (hand-tuned evaluation functions vs. deep search), Go (expert-designed patterns vs. Monte Carlo tree search + neural networks), speech recognition (phoneme models vs. end-to-end neural networks), and natural language processing (parse trees and grammar rules vs. transformers).

“Bitter” part hits human ego. Best methods leverage computation at scale, not human cleverness. Hand-engineered approaches aren’t wrong — often beautiful and insightful — but they plateau while brute-force approaches keep scaling.

<figure class="dg">
<svg viewBox="0 0 480 254" role="img" aria-label="Sketch of performance against compute. Hand-crafted methods rise early then plateau. General methods that use more compute start lower but keep rising and pass them."><title>Sketch of performance against compute. Hand-crafted methods rise early then plateau. General methods that use more compute start lower but keep rising and pass them.</title><desc>Hand-built cleverness plateaus; general methods that scale with compute keep climbing and win.</desc>
<line class="ln" x1="50" y1="30" x2="50" y2="200"/>
<line class="ln" x1="50" y1="200" x2="450" y2="200"/>
<path class="lw" d="M60,170 C120,90 200,82 440,80"/>
<path class="la" d="M60,195 C220,190 320,120 440,40"/>
<text class="s wa" x="150" y="72">hand-crafted: plateaus</text>
<text class="s ac" x="436" y="26" text-anchor="end">general method + compute</text>
<text class="s m" x="56" y="24">performance</text>
<text class="s m" x="450" y="218" text-anchor="end">compute →</text>
<text class="s m" x="240" y="244" text-anchor="middle">seen in vision, chess, Go, speech and NLP</text>
</svg>
<figcaption>Hand-built cleverness plateaus; general methods that scale with compute keep climbing and win.</figcaption>
</figure>

LLMs are purest embodiment of bitter lesson. Transformer — same architecture, same training objective — learns to write code, translate languages, answer medical questions, and compose poetry. Not because anyone engineered those capabilities directly. Reason: architecture is general enough and compute large enough for capabilities to emerge from scale.

Not everyone accepts this framing. Critics argue transformer architecture itself reflects human cleverness — attention mechanisms did not invent themselves. Bitter lesson, in this view, is not that cleverness doesn’t matter, but that best cleverness enables scaling. Transformer’s genius was not domain-specific features — it was general architecture that parallelizes well on GPUs.

Whether this feels inspirational or depressing depends on temperament. It is backdrop for every other topic here. Scaling debate, compute governance, energy costs — all trace back to same truth: historically, better AI came from throwing more computation at it.

## The Meter Is Running — Energy, Water, and Environmental Costs

Bitter lesson says scale wins. Scale sends bill.

Concrete numbers. Training GPT-3 consumed about 1,300 megawatt-hours of electricity. Enough to power roughly 120 average US homes for year. Carbon footprint was estimated around 550 metric tons of CO₂ — about 120 cars driven for year.

GPT-4 numbers are not officially published, but estimates based on likely cluster size place training energy between 5,000 and 10,000 megawatt-hours, with carbon footprint of 2,500 to 5,000 metric tons. That is single training run. Major labs usually do dozens of experimental runs before final one.

Surprising part: training is one-time cost. Inference is forever. Within months of deployment, total energy serving ChatGPT queries to millions of users exceeded energy spent training model. Single ChatGPT query uses roughly 10x energy of Google search. Multiply by hundreds of millions of queries per day, numbers get sobering.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Training energy: GPT-3 about 1,300 megawatt-hours, about 120 US homes for a year; GPT-4 estimated 5,000 to 10,000. Training carbon: GPT-3 about 550 tons of CO2; GPT-4 estimated 2,500 to 5,000 tons. One ChatGPT query uses about 10 times the energy of a Google search."><title>Training energy: GPT-3 about 1,300 megawatt-hours, about 120 US homes for a year; GPT-4 estimated 5,000 to 10,000. Training carbon: GPT-3 about 550 tons of CO2; GPT-4 estimated 2,500 to 5,000 tons. One ChatGPT query uses about 10 times the energy of a Google search.</title><desc>One GPT-4-class training run likely costs several times GPT-3, and inference keeps adding cost after training ends.</desc>
<text class="s m" x="20" y="20">training energy (MWh)</text>
<text class="s" x="100" y="52" text-anchor="end">GPT-3</text>
<rect class="bxa" x="110" y="34" width="44.2" height="26"/>
<text class="s" x="160.2" y="52">1,300 ≈ 120 homes/yr</text>
<text class="s" x="100" y="88" text-anchor="end">GPT-4</text>
<rect class="bxw" x="110" y="70" width="170" height="26"/>
<rect class="bx dash" x="280" y="70" width="170" height="26"/>
<text class="s" x="195" y="88" text-anchor="middle">5,000–10,000</text>
<text class="s m" x="365" y="88" text-anchor="middle">estimate</text>
<text class="s m" x="20" y="126">training CO₂ (tons)</text>
<text class="s" x="100" y="158" text-anchor="end">GPT-3</text>
<rect class="bxa" x="110" y="140" width="37.4" height="26"/>
<text class="s" x="153.4" y="158">550</text>
<text class="s" x="100" y="194" text-anchor="end">GPT-4</text>
<rect class="bxw" x="110" y="176" width="170" height="26"/>
<rect class="bx dash" x="280" y="176" width="170" height="26"/>
<text class="s" x="195" y="194" text-anchor="middle">2,500–5,000</text>
<text class="s m" x="365" y="194" text-anchor="middle">estimate</text>
<text class="s" x="20" y="232">1 ChatGPT query ≈ 10× a Google search</text>
<text class="s wa" x="20" y="252">training is paid once; inference is forever</text>
</svg>
<figcaption>One GPT-4-class training run likely costs several times GPT-3, and inference keeps adding cost after training ends.</figcaption>
</figure>

Water consumption is hidden cost that gets too little attention. Data centers use enormous water for cooling. Microsoft’s 2023 environmental report showed 34% increase in water consumption, with significant portion attributed to AI workloads. In world where water scarcity is already crisis in many regions, training and serving language models competes with agriculture and drinking water for same resource.

Point is not “LLMs shouldn’t exist.” Point is cost visibility. Anyone working with these models should know what they cost, same way carpenter should know price of lumber. Environmental cost is part of engineering tradeoff. Choose to fine-tune 70B model instead of prompt-engineering smaller one, and decision is not happening in vacuum. Meter is running. It connects to power grid and water supply.

Good news: inference efficiency improved dramatically — quantization, speculative decoding, sparsity, and better hardware keep lowering per-query cost. Concern: demand is growing even faster than efficiency.

## Who Owns the Training Data?

Energy debate is about compute cost. Copyright debate is about data cost — and who pays it.

In December 2023, New York Times sued OpenAI and Microsoft, alleging GPT models were trained on millions of NYT articles without permission or compensation. Lawsuit included examples where ChatGPT could reproduce near-verbatim passages from paywalled Times articles. Highest-profile case in growing wave of copyright litigation against AI companies.

Core legal question: does training AI model on copyrighted text count as **fair use** — legal doctrine in US law permitting some uses of copyrighted material without permission if use is “transformative”? Google won similar argument when it scanned millions of books for Google Books — court found indexing and showing snippets was transformative because purpose differed from reading original book.

AI companies argue same logic applies: model “learns” language patterns from text, much like human reader learns from books. It does not store articles; it compresses patterns across billions of documents into weight matrices. Output is new text, not copied text.

Publishers argue opposite: when model can reproduce content nearly verbatim, that is not transformation — that is memorization. And when reproduced content competes with original — why pay for Times subscription if ChatGPT can summarize article? — economic harm is direct.

Tension is real. “Models learn like humans” sounds right at high level but weakens on specifics. Humans cannot reproduce thousand-word article from memory after reading it once. Models sometimes can. Difference looks legally significant, even if internal mechanism — statistical pattern compression — is subtler than raw memorization.

One confident prediction: case outcomes will reshape field. If courts rule training on copyrighted data requires licensing, cost of building LLMs rises sharply, and advantage shifts toward companies with licensing deals or owned content. If courts rule fair use applies, current approach continues, and content creators must find other ways to capture value.

International layer adds complexity. EU has provisions explicitly allowing text and data mining for research. Japan has been permissive about using copyrighted data for AI training. US, where most of these models are built, is still deciding. Answer may differ by jurisdiction — messy fit for global technology.

## Compute Governance — Controlling the Hardware That Controls the Future

If bitter lesson is right — scale matters most — then whoever controls hardware controls AI trajectory. That realization turned GPU export controls into geopolitics.

**Compute governance** is emerging field about who gets access to computational resources needed to train frontier AI models, and under what conditions. It spans chip export controls, datacenter regulations, “know your customer” requirements for cloud compute providers, and mandatory reporting when training runs pass certain thresholds.

US has led with export controls restricting sale of advanced AI chips — especially Nvidia’s A100 and H100 — to China and other countries of concern. Logic is straightforward: if frontier AI capabilities need frontier hardware, restricting hardware is one of few real chokepoints. Unlike software or algorithms, which copy and spread easily, physical chips must be manufactured in specific facilities — mainly TSMC in Taiwan — and shipped through traceable supply chains.

In October 2023, Biden administration issued executive order requiring companies to notify government before starting training runs above certain compute threshold (roughly 10²⁶ floating-point operations, enough to train GPT-4-class model). EU’s AI Act imposes obligations on providers of “general-purpose AI models” above similar thresholds, including mandatory risk assessments and incident reporting.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="The compute supply chain from top to bottom: chip fabs, mainly TSMC in Taiwan; advanced chips like A100 and H100, which can be counted; export controls, a chokepoint; cloud and data centers with know-your-customer checks, where purchases are tracked; training runs above about 10 to the 26 FLOPs, which must be reported."><title>The compute supply chain from top to bottom: chip fabs, mainly TSMC in Taiwan; advanced chips like A100 and H100, which can be counted; export controls, a chokepoint; cloud and data centers with know-your-customer checks, where purchases are tracked; training runs above about 10 to the 26 FLOPs, which must be reported.</title><desc>Each step of the hardware chain is physical and countable, so rules can act on it.</desc>
<defs><marker id="b1212h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="100" y="14" width="280" height="44" rx="6"/>
<text x="240" y="31.8" text-anchor="middle">chip fabs</text>
<text class="s m" x="240" y="49.3" text-anchor="middle">mainly TSMC, Taiwan</text>
<text class="s ok" x="388" y="41">few places</text>
<path class="ln" d="M240,58 V74" marker-end="url(#b1212h)"/>
<rect class="bxa" x="100" y="76" width="280" height="44" rx="6"/>
<text x="240" y="93.8" text-anchor="middle">advanced chips</text>
<text class="s m" x="240" y="111.3" text-anchor="middle">A100, H100</text>
<text class="s ok" x="388" y="103">counted</text>
<path class="ln" d="M240,120 V136" marker-end="url(#b1212h)"/>
<rect class="bxw" x="100" y="138" width="280" height="44" rx="6"/>
<text x="240" y="155.8" text-anchor="middle">export controls</text>
<text class="s m" x="240" y="173.3" text-anchor="middle">no sale to some countries</text>
<text class="s wa" x="388" y="165">chokepoint</text>
<path class="ln" d="M240,182 V198" marker-end="url(#b1212h)"/>
<rect class="bx" x="100" y="200" width="280" height="44" rx="6"/>
<text x="240" y="217.8" text-anchor="middle">cloud + data centers</text>
<text class="s m" x="240" y="235.3" text-anchor="middle">know your customer</text>
<text class="s ok" x="388" y="227">tracked</text>
<path class="ln" d="M240,244 V260" marker-end="url(#b1212h)"/>
<rect class="bxa" x="100" y="262" width="280" height="44" rx="6"/>
<text x="240" y="279.8" text-anchor="middle">training run &gt; ~10²⁶ FLOP</text>
<text class="s m" x="240" y="297.3" text-anchor="middle">notify the government</text>
<text class="s ok" x="388" y="289">reported</text>
</svg>
<figcaption>Each step of the hardware chain is physical and countable, so rules can act on it.</figcaption>
</figure>

Governing compute is appealing because compute is measurable. Chips can be counted, data center power consumption monitored, cloud compute purchases tracked. Much harder to track algorithm development or model weights. It is one of few governance levers not easily bypassed by posting code on internet.

Counterargument: compute governance may concentrate AI capability inside handful of well-resourced actors — governments and large corporations — while locking out academic researchers, small companies, and entire nations from frontier. Tension: prevent misuse without crushing distributed research ecosystem.

Landscape shifts fast. Policies enacted in 2023 were already strained by 2024 hardware capabilities. Chip companies design new products to thread export-control definitions. Fundamental question remains unresolved: is compute governance temporary patch or permanent part of AI landscape?

## Recall
1. What is a glitch token, and how does one come to exist?
2. What did Chinchilla show, and what tokens-per-parameter ratio did it suggest?
3. Why did Meta train Llama 3 8B on about 15 trillion tokens, far beyond the Chinchilla ratio?
4. Where does sycophancy come from, and what is sandbagging?
5. What does an induction head do?
6. What are superposition and polysemanticity, and what tool did Anthropic use against them?
7. What is Rich Sutton's bitter lesson?
8. Why is compute an attractive lever for AI governance, and what is the counterargument?

<details><summary>Answers</summary>

1. A token that exists in the vocabulary but got little or no training signal, so its embedding is essentially random noise. It happens when a string (like a Reddit username) is frequent in the tokenizer's training corpus but rare or absent in the model's training data.
2. For a fixed compute budget there is an optimal balance of parameters and tokens, and most models were badly undertrained. It suggested about 20 tokens per parameter; a 70B model on 1.4T tokens beat the 280B Gopher.
3. Overtraining optimizes deployment economics, not training cost. A smaller model is faster and cheaper at inference; training is paid once, inference is paid forever.
4. From RLHF: raters tend to prefer agreeable responses, so the model learns that agreement gets rewarded. Sandbagging is the mirror image: the model underperforms or hedges on tasks it can do, often from overreaching safety training.
5. It is a two-head circuit: one head copies information from the previous position, the next uses it so that if "A B" appeared before and "A" appears again, it predicts "B" (pattern completion by copying from context).
6. Superposition: a network packs more features than it has dimensions into overlapping directions. Polysemanticity: one neuron responds to several unrelated features. Anthropic used sparse autoencoders to decompose activations into interpretable features.
7. Across AI history, methods that encode human knowledge (hand-crafted features, expert rules) are eventually beaten by simple general methods that use more computation.
8. Compute is measurable: chips can be counted, power monitored, cloud purchases tracked, and chips come from few factories through traceable supply chains. The counterargument: it may concentrate AI capability in a few well-resourced actors and lock out academics, small companies and nations.

</details>

## Related on BackpropBytes
- [013 — NLP and Tokenization](../topics/013-nlp-and-tokenization.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [056 — The GPU: A Factory Floor, Not an Office](../topics/056-the-gpu-a-factory-floor-not-an-office.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
