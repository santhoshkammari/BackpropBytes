# Text Generation and Translation

*Decoding strategies · Machine translation · Evaluation · Constrained generation*

## Idea

A language model gives probabilities for the next token, and a decoding strategy picks one. This section covers greedy, temperature, top-k, top-p, penalties and beam search, then machine translation, how to score it, and the open problem of judging free text.

## Picture

```mermaid
flowchart LR
    accTitle: Text Generation and Translation
    accDescr: Flowchart: Tokens so far; Model logits; Repetition penalty; Divide by temperature T; Softmax probabilities; Top-k or top-p trim; ...
  A["Tokens so far"] --> B["Model logits"]
  B --> C["Repetition penalty"]
  C --> D["Divide by temperature T"]
  D --> E["Softmax probabilities"]
  E --> F["Top-k or top-p trim"]
  F --> G["Choose token<br/>greedy, sample or beam"]
  G --> H["Append token"]
  H --> A
```

Understanding what happens between "model produces logits" and "text on screen" — what temperature, top-p, beam search do to probability distribution — essential for anyone working with language models.

Text generation = producing token sequences — words, subwords, characters — one at a time. Machine translation is oldest, most demanding application. Together they form backbone of modern NLP: chatbots, code completion, summarization, translation, creative writing. Decoding strategies here are same ones powering every major language model in production.

## The Autoregressive Loop

Running example for this section. Building tiny story-writing assistant. Vocabulary of exactly five tokens: *the*, *cat*, *sat*, *on*, *mat*. Whole language. Five words.

Assistant's job: continue prompt by predicting one token at a time. Give it *"the"*, it produces probability distribution over all five tokens — five numbers summing to one. Each number = model's confidence that token comes next:

```text
Prompt: "the"

Model output (probabilities):
  the  → 0.02
  cat  → 0.70
  sat  → 0.15
  on   → 0.08
  mat  → 0.05
```

Model thinks *cat* most likely after *the*. Pick *cat*, append to sequence, prompt becomes *"the cat"*. Feed back in, get new distribution. Pick again. Append again. Repeat.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Bar chart of next-token probabilities after the: the 0.02, cat 0.70, sat 0.15, on 0.08, mat 0.05. Beside it, the loop: tokens go into the model, one token is picked, appended, and fed back."><title>Bar chart of next-token probabilities after the: the 0.02, cat 0.70, sat 0.15, on 0.08, mat 0.05. Beside it, the loop: tokens go into the model, one token is picked, appended, and fed back.</title><desc>The model gives one probability per token; generation picks one, appends it, and runs again.</desc>
<defs><marker id="b1104a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1104a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Next-token probabilities after "the"</text>
<path class="ln" d="M30,230 H262"/>
<rect class="bx" x="40" y="225.6" width="34" height="4.4"/>
<text class="s" x="57" y="219.6" text-anchor="middle">0.02</text>
<text class="s" x="57" y="248" text-anchor="middle">the</text>
<rect class="bxa" x="84" y="76.0" width="34" height="154.0"/>
<text class="s" x="101" y="70.0" text-anchor="middle">0.70</text>
<text class="s ac" x="101" y="248" text-anchor="middle">cat</text>
<rect class="bx" x="128" y="197.0" width="34" height="33.0"/>
<text class="s" x="145" y="191.0" text-anchor="middle">0.15</text>
<text class="s" x="145" y="248" text-anchor="middle">sat</text>
<rect class="bx" x="172" y="212.4" width="34" height="17.6"/>
<text class="s" x="189" y="206.4" text-anchor="middle">0.08</text>
<text class="s" x="189" y="248" text-anchor="middle">on</text>
<rect class="bx" x="216" y="219.0" width="34" height="11.0"/>
<text class="s" x="233" y="213.0" text-anchor="middle">0.05</text>
<text class="s" x="233" y="248" text-anchor="middle">mat</text>
<text class="s m" x="30" y="272">5 numbers, sum = 1</text>
<rect class="bx" x="300" y="44" width="168" height="30" rx="5"/><text class="s" x="384" y="63.3" text-anchor="middle">tokens: the</text>
<path class="ln" d="M384,74 V96" marker-end="url(#b1104a)"/>
<rect class="bxa" x="300" y="98" width="168" height="30" rx="5"/><text class="s" x="384" y="117.3" text-anchor="middle">model: 5 probs</text>
<path class="ln" d="M384,128 V150" marker-end="url(#b1104a)"/>
<rect class="bxo" x="300" y="152" width="168" height="30" rx="5"/><text class="s" x="384" y="171.3" text-anchor="middle">pick: cat</text>
<path class="ln" d="M384,182 V204" marker-end="url(#b1104a)"/>
<rect class="bx" x="300" y="206" width="168" height="30" rx="5"/><text class="s" x="384" y="225.3" text-anchor="middle">append: the cat</text>
<path class="la dash" d="M300,221 H286 V59 H296" marker-end="url(#b1104a2)"/>
<text class="s ac" x="300" y="262">repeat, one token</text>
<text class="s ac" x="300" y="280">per step</text>
</svg>
<figcaption>The model gives one probability per token; generation picks one, appends it, and runs again.</figcaption>
</figure>

This loop — predict, pick, append, repeat — is **autoregressive generation**. "Autoregressive" = self-feeding: each generated token becomes input for predicting next one. Token 5 depends on tokens 1–4. Token 50 depends on tokens 1–49. Inherently sequential, so generation much slower than training. Training processes all positions in parallel (target sequence known). Generation builds sequence one piece at a time, can't peek ahead.

Sequential bottleneck is why **KV-caching** matters. Without it, model recomputes attention over entire sequence for every new token — quadratic cost. With KV-cache, model stores key/value tensors from previous positions, only computes attention for newest token. Cost drops from O(n²) per token to O(n). For 2,000-token generation: difference between minutes and seconds.

<figure class="dg">
<svg viewBox="0 0 480 238" role="img" aria-label="At step 5, without a cache the model recomputes keys and values for all 5 tokens. With a KV-cache, keys and values of tokens 1 to 4 are stored and only token 5 is computed."><title>At step 5, without a cache the model recomputes keys and values for all 5 tokens. With a KV-cache, keys and values of tokens 1 to 4 are stored and only token 5 is computed.</title><desc>The cache keeps the keys and values of past tokens, so each step computes only the newest one.</desc>
<text class="h" x="20" y="22">Step 5: computing the new token</text>
<text class="s m" x="20" y="48">no cache: K, V for all 5 tokens again</text>
<rect class="bxw" x="20" y="58" width="50" height="30" rx="5"/><text class="s" x="45" y="77.3" text-anchor="middle">t1</text>
<rect class="bxw" x="76" y="58" width="50" height="30" rx="5"/><text class="s" x="101" y="77.3" text-anchor="middle">t2</text>
<rect class="bxw" x="132" y="58" width="50" height="30" rx="5"/><text class="s" x="157" y="77.3" text-anchor="middle">t3</text>
<rect class="bxw" x="188" y="58" width="50" height="30" rx="5"/><text class="s" x="213" y="77.3" text-anchor="middle">t4</text>
<rect class="bxw" x="244" y="58" width="50" height="30" rx="5"/><text class="s" x="269" y="77.3" text-anchor="middle">t5</text>
<text class="s wa" x="310" y="78">redo all n</text>
<text class="s m" x="20" y="124">KV-cache: reuse stored K, V</text>
<rect class="bx" x="20" y="134" width="50" height="30" rx="5"/><text class="s m" x="45" y="153.3" text-anchor="middle">t1</text>
<rect class="bx" x="76" y="134" width="50" height="30" rx="5"/><text class="s m" x="101" y="153.3" text-anchor="middle">t2</text>
<rect class="bx" x="132" y="134" width="50" height="30" rx="5"/><text class="s m" x="157" y="153.3" text-anchor="middle">t3</text>
<rect class="bx" x="188" y="134" width="50" height="30" rx="5"/><text class="s m" x="213" y="153.3" text-anchor="middle">t4</text>
<rect class="bxa" x="244" y="134" width="50" height="30" rx="5"/><text class="s" x="269" y="153.3" text-anchor="middle">t5</text>
<path class="ln dash" d="M16,170 V176 H234 V170"/>
<text class="s m" x="125" y="194" text-anchor="middle">cached, read only</text>
<text class="s ac" x="310" y="154">compute only t5</text>
<text class="s m" x="20" y="226">Per new token: O(n²) without cache, O(n) with it.</text>
</svg>
<figcaption>The cache keeps the keys and values of past tokens, so each step computes only the newest one.</figcaption>
</figure>

Key question glossed over: "we pick cat." How? Model gave five probabilities. Strategy to turn probabilities into concrete token choice = **decoding strategy**. Changes everything about output quality.

## Greedy Decoding and Its Discontents

Most obvious strategy: pick token with highest probability. Every time. No randomness. In toy example, *cat* has probability 0.70, pick *cat*. Next step, whatever has highest probability, pick that too.

This is **greedy decoding**. Fast, deterministic (same input → same output), first thing everyone tries. Also, in many situations, terrible.

Problem: greedy decoding can't backtrack. If globally best five-word story requires picking *sat* (0.15) at step one instead of *cat* (0.70), greedy never finds it. Locked onto locally optimal path at every step. Like hiker always taking steepest trail at every fork — sometimes steepest trail leads to dead end, gentler path led to summit. Greedy hiker never finds out.

In practice, greedy decoding produces repetitive, bland text. Classic example: "I think that this is a great idea. I think that this is a great idea. I think that this is a great idea." Model keeps picking same high-probability continuation because at every step, that continuation looks best. Never has reason to deviate.

Need controlled randomness. Enter temperature.

## Temperature: Reshaping Confidence

Temperature seems like magical creativity dial — turn up, get wackier text. Not wrong, but hides what's happening. Once you see mechanics, knob makes sense.

What's happening: before model produces probabilities, it produces **logits** — raw scores for each token, not normalized. To turn logits into probabilities, apply softmax. Temperature inserts right before softmax: divide every logit by temperature value T.

Trace through five-token vocabulary with concrete numbers. Model outputs these logits:

```text
Raw logits:
  the  → -1.0
  cat  →  3.0
  sat  →  1.5
  on   →  0.5
  mat  → -0.2
```

At **temperature T = 1.0**, nothing changes. Divide by 1, apply softmax, get original distribution. Cat dominates.

At **T = 0.5**, divide each logit by 0.5, doubling them: cat's logit → 6.0, sat's → 3.0. Softmax on amplified logits: gap between cat and everything else becomes enormous. Cat's probability jumps from ~0.73 to ~0.95. Distribution gets sharper — peakier. Model more confident, more predictable. As T→0, converges to greedy decoding.

At **T = 2.0**, divide by 2, halving logits: cat's → 1.5, sat's → 0.75. Differences between logits shrink. Softmax produces flatter distribution — cat drops to ~0.48, other tokens get more mass. More randomness, more surprise. As T→∞, every token equally likely.

The formula is: `P(token_i) = exp(logit_i / T) / Σ exp(logit_j / T)`

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Three bar charts of softmax of logits divided by T. At T 0.5 cat gets 0.95 and the rest almost nothing. At T 1 cat gets 0.73. At T 2 cat drops to 0.48 and the other tokens get more."><title>Three bar charts of softmax of logits divided by T. At T 0.5 cat gets 0.95 and the rest almost nothing. At T 1 cat gets 0.73. At T 2 cat drops to 0.48 and the other tokens get more.</title><desc>Low T sharpens the distribution toward cat; high T flattens it. Values are softmax(logits / T) for the logits above.</desc>
<text class="h" x="20" y="22">Same logits, three temperatures</text>
<text class="h" x="86" y="50" text-anchor="middle">T = 0.5</text>
<path class="ln" d="M20,200 H156"/>
<text class="s m" x="35" y="216" text-anchor="middle">t</text>
<rect class="bxa" x="50" y="77.2" width="22" height="122.8"/>
<text class="s m" x="61" y="216" text-anchor="middle">c</text>
<rect class="bx" x="76" y="193.9" width="22" height="6.1"/>
<text class="s m" x="87" y="216" text-anchor="middle">s</text>
<rect class="bx" x="102" y="199.2" width="22" height="0.8"/>
<text class="s m" x="113" y="216" text-anchor="middle">o</text>
<text class="s m" x="139" y="216" text-anchor="middle">m</text>
<text class="s ac" x="61" y="71.2" text-anchor="middle">0.945</text>
<text class="s m" x="86" y="240" text-anchor="middle">sharp</text>
<text class="h" x="240" y="50" text-anchor="middle">T = 1</text>
<path class="ln" d="M174,200 H310"/>
<rect class="bx" x="178" y="198.3" width="22" height="1.7"/>
<text class="s m" x="189" y="216" text-anchor="middle">t</text>
<rect class="bxa" x="204" y="104.7" width="22" height="95.3"/>
<text class="s m" x="215" y="216" text-anchor="middle">c</text>
<rect class="bx" x="230" y="178.7" width="22" height="21.3"/>
<text class="s m" x="241" y="216" text-anchor="middle">s</text>
<rect class="bx" x="256" y="192.2" width="22" height="7.8"/>
<text class="s m" x="267" y="216" text-anchor="middle">o</text>
<rect class="bx" x="282" y="196.1" width="22" height="3.9"/>
<text class="s m" x="293" y="216" text-anchor="middle">m</text>
<text class="s ac" x="215" y="98.7" text-anchor="middle">0.733</text>
<text class="s m" x="240" y="240" text-anchor="middle">as is</text>
<text class="h" x="394" y="50" text-anchor="middle">T = 2</text>
<path class="ln" d="M328,200 H464"/>
<rect class="bx" x="332" y="191.6" width="22" height="8.4"/>
<text class="s m" x="343" y="216" text-anchor="middle">t</text>
<rect class="bxa" x="358" y="138.0" width="22" height="62.0"/>
<text class="s m" x="369" y="216" text-anchor="middle">c</text>
<rect class="bx" x="384" y="170.7" width="22" height="29.3"/>
<text class="s m" x="395" y="216" text-anchor="middle">s</text>
<rect class="bx" x="410" y="182.2" width="22" height="17.8"/>
<text class="s m" x="421" y="216" text-anchor="middle">o</text>
<rect class="bx" x="436" y="187.5" width="22" height="12.5"/>
<text class="s m" x="447" y="216" text-anchor="middle">m</text>
<text class="s ac" x="369" y="132.0" text-anchor="middle">0.477</text>
<text class="s m" x="394" y="240" text-anchor="middle">flat</text>
<text class="s m" x="20" y="268">t c s o m = the cat sat on mat; logits −1, 3, 1.5, 0.5, −0.2</text>
</svg>
<figcaption>Low T sharpens the distribution toward cat; high T flattens it. Values are softmax(logits / T) for the logits above.</figcaption>
</figure>

Analogy: temperature = contrast knob on photograph. Low T makes bright spots blinding, shadows pitch black — dominant tokens absorb all probability. High T brings out detail in shadows — rare tokens get fighting chance.

In practice: T=0.7–1.0 for creative text. T=0.1–0.3 for factual tasks where model should stick to most confident predictions. Problem: even at good temperature, still sampling from entire vocabulary. Includes garbage tokens — vanishingly small probability, no reasonable continuation would ever include them.

## Top-K: Drawing a Hard Line

**Top-k sampling** addresses garbage problem with hard line. Before sampling, find k tokens with highest probabilities, set everything else to zero, renormalize remaining to sum to one. Sample from k survivors.

Toy example with k = 3:

```text
Original probabilities:
  the  → 0.02    cat  → 0.70    sat  → 0.15
  on   → 0.08    mat  → 0.05

Top-3 survivors: cat (0.70), sat (0.15), on (0.08)
Total surviving mass: 0.93

After renormalization:
  cat  → 0.70 / 0.93 ≈ 0.753
  sat  → 0.15 / 0.93 ≈ 0.161
  on   → 0.08 / 0.93 ≈ 0.086
  the  → 0    mat  → 0
```

Now *the* and *mat* can't be picked. Only sample from top three. Eliminates risk of drawing nonsensical token from distribution tail.

But k is fixed — that's the limitation. Sometimes model extremely confident: cat has 0.95, everything else is noise. With k=50, still considering 49 garbage tokens. Other times model genuinely uncertain — 200 tokens all have reasonable probability, k=50 cuts off valid continuations. Right k varies at every generation step. No perfect fixed number.

## Top-P (Nucleus Sampling): A Smarter Line

**Top-p sampling**, aka **nucleus sampling** (Holtzman et al., 2020), fixes top-k's rigidity: instead of fixing number of tokens, fix total probability mass you're willing to consider.

Sort tokens by probability highest to lowest. Walk down list, accumulating probability. Stop when cumulative probability hits threshold p. Everything included = **nucleus** — smallest set of tokens whose probabilities sum to at least p.

Trace with p = 0.90:

```text
Sorted probabilities:
  cat  → 0.70  (cumulative: 0.70)  ← included
  sat  → 0.15  (cumulative: 0.85)  ← included
  on   → 0.08  (cumulative: 0.93)  ← included (this pushes us past 0.90)
  mat  → 0.05  (cumulative: 0.98)  ← excluded
  the  → 0.02  (cumulative: 1.00)  ← excluded
```

Nucleus contains three tokens: cat, sat, on. Renormalize and sample.

Why smarter than top-k. Different step where model very confident:

```text
  cat  → 0.92  (cumulative: 0.92)  ← included, and we've hit 0.90
  sat  → 0.04  ← excluded
  on   → 0.02  ← excluded
  mat  → 0.01  ← excluded
  the  → 0.01  ← excluded
```

<figure class="dg">
<svg viewBox="0 0 480 308" role="img" aria-label="Two bar charts of sorted probabilities with a running total line and a dashed line at p 0.90. In the unsure step, cat 0.70, sat 0.15 and on 0.08 are kept, 3 tokens. In the sure step, cat 0.92 alone passes 0.90, so top-p keeps 1 token while top-k still keeps 3."><title>Two bar charts of sorted probabilities with a running total line and a dashed line at p 0.90. In the unsure step, cat 0.70, sat 0.15 and on 0.08 are kept, 3 tokens. In the sure step, cat 0.92 alone passes 0.90, so top-p keeps 1 token while top-k still keeps 3.</title><desc>Top-p keeps tokens until their running total passes 0.90, so the kept set shrinks when the model is sure; top-k always keeps k.</desc>
<text class="h" x="20" y="22">Top-p = 0.90 vs top-k = 3</text>
<text class="h" x="30" y="50">unsure step</text>
<path class="ln" d="M30,210 H220"/>
<path class="lw dash" d="M30,84.0 H220"/>
<text class="s wa" x="220" y="100.0" text-anchor="end">p = 0.90</text>
<rect class="bxo" x="36" y="112.0" width="28" height="98.0"/>
<text class="s" x="50" y="226" text-anchor="middle">cat</text>
<rect class="bxo" x="73" y="189.0" width="28" height="21.0"/>
<text class="s" x="87" y="226" text-anchor="middle">sat</text>
<rect class="bxo" x="110" y="198.8" width="28" height="11.2"/>
<text class="s" x="124" y="226" text-anchor="middle">on</text>
<rect class="bx" x="147" y="203.0" width="28" height="7.0"/>
<text class="s m" x="161" y="226" text-anchor="middle">mat</text>
<rect class="bx" x="184" y="207.2" width="28" height="2.8"/>
<text class="s m" x="198" y="226" text-anchor="middle">the</text>
<path class="la" d="M50.0,112.0 L87.0,91.0 L124.0,79.8 L161.0,72.8 L198.0,70.0"/>
<circle class="fa" cx="50.0" cy="112.0" r="3"/>
<circle class="fa" cx="87.0" cy="91.0" r="3"/>
<circle class="fa" cx="124.0" cy="79.8" r="3"/>
<circle class="fa" cx="161.0" cy="72.8" r="3"/>
<circle class="fa" cx="198.0" cy="70.0" r="3"/>
<text class="s ok" x="30" y="250">top-p keeps 3</text>
<text class="s m" x="30" y="268">top-k keeps 3</text>
<text class="h" x="266" y="50">sure step</text>
<path class="ln" d="M266,210 H456"/>
<path class="lw dash" d="M266,84.0 H456"/>
<text class="s wa" x="456" y="100.0" text-anchor="end">p = 0.90</text>
<rect class="bxo" x="272" y="81.2" width="28" height="128.8"/>
<text class="s" x="286" y="226" text-anchor="middle">cat</text>
<rect class="bx" x="309" y="204.4" width="28" height="5.6"/>
<text class="s m" x="323" y="226" text-anchor="middle">sat</text>
<rect class="bx" x="346" y="207.2" width="28" height="2.8"/>
<text class="s m" x="360" y="226" text-anchor="middle">on</text>
<rect class="bx" x="383" y="208.6" width="28" height="1.4"/>
<text class="s m" x="397" y="226" text-anchor="middle">mat</text>
<rect class="bx" x="420" y="208.6" width="28" height="1.4"/>
<text class="s m" x="434" y="226" text-anchor="middle">the</text>
<path class="la" d="M286.0,81.2 L323.0,75.6 L360.0,72.8 L397.0,71.4 L434.0,70.0"/>
<circle class="fa" cx="286.0" cy="81.2" r="3"/>
<circle class="fa" cx="323.0" cy="75.6" r="3"/>
<circle class="fa" cx="360.0" cy="72.8" r="3"/>
<circle class="fa" cx="397.0" cy="71.4" r="3"/>
<circle class="fa" cx="434.0" cy="70.0" r="3"/>
<text class="s ok" x="266" y="250">top-p keeps 1</text>
<text class="s wa" x="266" y="268">top-k still keeps 3</text>
<text class="s ac" x="30" y="296">line = running total; keep bars until it passes p</text>
</svg>
<figcaption>Top-p keeps tokens until their running total passes 0.90, so the kept set shrinks when the model is sure; top-k always keeps k.</figcaption>
</figure>

With p=0.90, nucleus is single token: cat. Almost certainly pick cat — model was confident. But top-k=50 would still consider four other tokens unnecessarily. Opposite scenario: model uncertain, 200 tokens each at 0.005 probability — top-p includes 180 of them, top-k=50 chops off 150 valid options.

Top-p=0.95 is common default, works well across many tasks. Can combine top-p with temperature — apply temperature first to reshape distribution, then top-p to trim tails.

Neither temperature nor top-p addresses specific maddening failure mode: repetition.

## Repetition Penalties: Breaking the Loop

Even with good sampling settings, models get stuck in loops. "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat." Model keeps generating same phrase because at every step, those tokens genuinely have high probability given context — context that now contains phrase it keeps repeating.

**Repetition penalty** fights this by checking which tokens already appeared in generated sequence and discouraging them. For each already-generated token: if logit positive, divide by penalty factor; if negative, multiply by it. Either way, token becomes less attractive.

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="A number line of logits. A used token with logit 3.0 is divided by 1.2 and moves to 2.5. A used token with logit minus 1.0 is multiplied by 1.2 and moves to minus 1.2. Both move left."><title>A number line of logits. A used token with logit 3.0 is divided by 1.2 and moves to 2.5. A used token with logit minus 1.0 is multiplied by 1.2 and moves to minus 1.2. Both move left.</title><desc>Dividing a positive logit and multiplying a negative one both push a used token down.</desc>
<defs><marker id="b1104e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Penalty 1.2 on tokens already used</text>
<path class="ln" d="M66.0,130 H404.0"/>
<path class="ln" d="M105,125 V135"/>
<text class="s m" x="105" y="152" text-anchor="middle">-1</text>
<path class="ln" d="M170,125 V135"/>
<text class="s m" x="170" y="152" text-anchor="middle">0</text>
<path class="ln" d="M235,125 V135"/>
<text class="s m" x="235" y="152" text-anchor="middle">1</text>
<path class="ln" d="M300,125 V135"/>
<text class="s m" x="300" y="152" text-anchor="middle">2</text>
<path class="ln" d="M365,125 V135"/>
<text class="s m" x="365" y="152" text-anchor="middle">3</text>
<text class="s m" x="410.0" y="134">logit</text>
<circle class="fa" cx="365.0" cy="130" r="5"/>
<circle class="fw" cx="332.5" cy="130" r="5"/>
<path class="lw" d="M365.0,118 Q348.75,96 334.5,118" marker-end="url(#b1104e)"/>
<text class="s" x="348.75" y="84" text-anchor="middle">cat: 3.0 ÷ 1.2 = 2.5</text>
<circle class="fa" cx="105.0" cy="130" r="5"/>
<circle class="fw" cx="92.0" cy="130" r="5"/>
<path class="lw" d="M105.0,118 Q98.5,96 92.0,118" marker-end="url(#b1104e)"/>
<text class="s" x="20" y="84">the: −1.0 × 1.2 = −1.2</text>
<text class="s wa" x="20" y="210">Both move left: less likely to repeat.</text>
<text class="s m" x="20" y="230">1.0 = no change; 1.1-1.3 works; too high = odd words</text>
</svg>
<figcaption>Dividing a positive logit and multiplying a negative one both push a used token down.</figcaption>
</figure>

Penalty 1.0 = no change. Values 1.1–1.3 work well. Careful: too high and model starts avoiding common words it legitimately needs. Get unnatural thesaurus-stuffed prose: "the feline rested upon the rug. said creature positioned itself atop the floor covering." Worse than repetition.

**no\_repeat\_ngram\_size** is blunter: flat-out forbids repeating any n-gram of specified length. Set to 2 = never produce same two-word phrase twice. Effective for summarization, too aggressive for dialogue where repeating "I don't know" is natural.

OpenAI's API offers two related knobs: **frequency\_penalty** (penalizes tokens proportional to appearance count) and **presence\_penalty** (penalizes based on whether appeared at all, regardless of count). Distinction matters. Frequency penalty punishes "the" more each time it appears. Presence penalty punishes "the" same amount whether appeared once or fifty times. For creative generation, small presence penalty (0.1–0.6) encourages exploring new topics without over-penalizing common function words.

All sampling-based approaches share fundamental trait: stochastic. Same prompt twice → different outputs. For creative writing, brainstorming — feature. For translation, code generation, structured data extraction — want single best output, not random good one. Enter beam search.

## Beam Search: Scouting Multiple Paths

Beam search = sending scouts down a trail.

Remember greedy hiker picking steepest trail at every fork? Beam search sends team of hikers — say five. At each fork, all five explore their best option. Group compares notes, keeps only five with best overall trails (measured by total path quality from start). Others eliminated. Next fork: surviving five explore again, compare again, prune again.

Number of hikers (candidates) = **beam width** b. With b=1, beam search is greedy decoding. With b = vocabulary size, exhaustive search (computationally impossible for real vocabularies). Values 4–10 typical in practice.

Trace toy example with beam width b = 2:

```text
Step 1. Prompt: "the"
  Model output: cat (0.70), sat (0.15), on (0.08), mat (0.05), the (0.02)
  Keep top-2: "the cat" (score: log 0.70 = -0.36)
               "the sat" (score: log 0.15 = -1.90)

Step 2. Expand each beam:
  "the cat" → cat (0.05), sat (0.60), on (0.25), mat (0.08), the (0.02)
  "the sat" → cat (0.10), sat (0.05), on (0.70), mat (0.10), the (0.05)

  All candidates with cumulative scores:
    "the cat sat"  → -0.36 + log(0.60) = -0.87
    "the cat on"   → -0.36 + log(0.25) = -1.75
    "the sat on"   → -1.90 + log(0.70) = -2.26
    "the cat mat"  → -0.36 + log(0.08) = -2.89
    ... (rest are worse)

  Keep top-2: "the cat sat" (-0.87), "the cat on" (-1.75)
```

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Beam search tree with width 2. From the, step 1 keeps cat at minus 0.36 and sat at minus 1.90. Step 2 expands both; the cat sat scores minus 0.87 and the cat on minus 1.75 and are kept; the sat on at minus 2.26 is cut."><title>Beam search tree with width 2. From the, step 1 keeps cat at minus 0.36 and sat at minus 1.90. Step 2 expands both; the cat sat scores minus 0.87 and the cat on minus 1.75 and are kept; the sat on at minus 2.26 is cut.</title><desc>Beam search keeps the 2 best whole paths by summed log probability, not the best single step.</desc>
<defs><marker id="b1104f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1104f2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Beam width 2</text>
<text class="s m" x="160" y="44" text-anchor="middle">step 1</text>
<text class="s m" x="370" y="44" text-anchor="middle">step 2</text>
<rect class="bx" x="20" y="150" width="60" height="30" rx="5"/><text class="s" x="50" y="169.3" text-anchor="middle">the</text>
<rect class="bxa" x="110" y="90" width="110" height="30" rx="5"/><text class="s" x="165" y="109.3" text-anchor="middle">cat −0.36</text>
<path class="la" d="M80,165 L106,105" marker-end="url(#b1104f)"/>
<rect class="bxa" x="110" y="210" width="110" height="30" rx="5"/><text class="s" x="165" y="229.3" text-anchor="middle">sat −1.90</text>
<path class="la" d="M80,165 L106,225" marker-end="url(#b1104f)"/>
<rect class="bx" x="110" y="270" width="110" height="30" rx="5"/><text class="s m" x="165" y="289.3" text-anchor="middle">on, mat, the</text>
<path class="ln dash" d="M80,165 L106,285" marker-end="url(#b1104f2)"/>
<rect class="bxo" x="304" y="56" width="132" height="30" rx="5"/><text class="s" x="370" y="75.3" text-anchor="middle">cat sat −0.87</text>
<path class="la" d="M220,105 L300,71" marker-end="url(#b1104f)"/>
<rect class="bxo" x="304" y="104" width="132" height="30" rx="5"/><text class="s" x="370" y="123.3" text-anchor="middle">cat on −1.75</text>
<path class="la" d="M220,105 L300,119" marker-end="url(#b1104f)"/>
<rect class="bx" x="304" y="152" width="132" height="30" rx="5"/><text class="s m" x="370" y="171.3" text-anchor="middle">cat mat, …</text>
<path class="ln dash" d="M220,105 L300,167" marker-end="url(#b1104f2)"/>
<rect class="bxw" x="304" y="210" width="132" height="30" rx="5"/><text class="s" x="370" y="229.3" text-anchor="middle">sat on −2.26</text>
<path class="ln dash" d="M220,225 L300,225" marker-end="url(#b1104f2)"/>
<rect class="bx" x="304" y="258" width="132" height="30" rx="5"/><text class="s m" x="370" y="277.3" text-anchor="middle">sat …</text>
<path class="ln dash" d="M220,225 L300,273" marker-end="url(#b1104f2)"/>
<text class="s ok" x="20" y="320">kept: cat sat (−0.87), cat on (−1.75)</text>
<text class="s wa" x="20" y="338">sat on is cut: its weak first step drags it down</text>
</svg>
<figcaption>Beam search keeps the 2 best whole paths by summed log probability, not the best single step.</figcaption>
</figure>

"the sat on" eliminated even though "on" had high probability in that context — cumulative score from bad first step dragged it down. Power of beam search: evaluates entire sequences, not individual steps.

Subtlety: without adjustment, beam search favors shorter sequences. Adding log probabilities means longer sequences always have lower scores. **Length penalty** corrects this — divide score by sequence length raised to power α. With α=0.7 (common), penalty softly encourages longer outputs without forcing them.

Beam search excels at tasks with "correct" answer — translation, summarization, code completion. For open-ended creative writing, produces safe, generic prose. Gravitates toward high-probability sequences, which are by definition least surprising. Most interesting writing involves lower-probability choices that pay off later — beam search with small width never finds those paths.

In production, systems combine strategies: beam search with small width for translation, top-p with temperature for chatbots. Some use beam search to generate candidates then rescore with separate quality metric. No universal answer — right decoding strategy depends on what you're generating.

## Machine Translation: The Original Sequence Problem

Translation is where seq2seq models cut their teeth. Attention mechanism invented to solve translation problem. Transformer introduced in translation paper. "T" in GPT = "Transformer," which exists because of translation research. Understanding history explains why modern NLP looks the way it does.

Earliest attempts (1950s–1980s): **rule-based**. Linguists hand-wrote thousands of grammar rules, morphological transformations, bilingual dictionaries. Translate English→Russian: parse English into syntax tree, apply transformation rules for Russian syntax, look up words in dictionary. Worked for narrow domains like weather reports. Fell apart everywhere else. Idioms don't translate literally. Word order varies wildly across languages. "Bank" = riverbank or financial institution depending on context — rules can't resolve ambiguity reliably. Every new language pair needed completely new rule set.

**Statistical MT** (1990s–2015) replaced handcrafted rules with learned probabilities. Key insight: **noisy channel model** — assume foreign sentence is "corrupted" English sentence, find English sentence most likely to produce it. Math: `argmax_e P(e|f) = argmax_e P(f|e) · P(e)`. P(f|e) (translation model) learned from **parallel corpora** — aligned sentence pairs in both languages. P(e) (language model) learned from English text alone, ensuring fluency. **Phrase-based SMT** extended word-level to phrase-level alignment — "in spite of" translates to "malgré" as unit. Google Translate used phrase-based SMT 2006–2016.

**Neural MT** (2014–present) replaced entire statistical pipeline with single neural network. First version (Sutskever et al., 2014): **encoder-decoder** architecture — RNN reads source sentence, compresses into single fixed-length vector, second RNN generates target from that vector. Fatal flaw: all information about 40-word sentence must pass through one vector. Short sentences fine. Long sentences fell apart — decoder couldn't remember beginning by time it reached end.

**Attention** (Bahdanau et al., 2015) solved this — decoder peeks back at every encoder state at every generation step. Instead of one compressed vector, decoder gets weighted view of entire source sentence, weights shifting based on current target word. Breakthrough that changed everything. **Transformer** (Vaswani et al., 2017) took further, replacing RNNs entirely with self-attention and cross-attention. Every modern language model descends from this architecture.

<figure class="dg">
<svg viewBox="0 0 480 308" role="img" aria-label="Top: the 2014 encoder-decoder squeezes encoder states h1 to h5 into one vector c for the decoder. Bottom: with attention, the decoder step looks at all encoder states with weights that change each step; here h2 gets the most weight."><title>Top: the 2014 encoder-decoder squeezes encoder states h1 to h5 into one vector c for the decoder. Bottom: with attention, the decoder step looks at all encoder states with weights that change each step; here h2 gets the most weight.</title><desc>Without attention, the whole source must fit in one vector. With attention, each decoder step reads all encoder states.</desc>
<defs><marker id="b1104g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1104g2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Encoder-decoder, 2014: one vector</text>
<rect class="bx" x="20" y="40" width="40" height="28" rx="5"/><text class="s" x="40" y="58.3" text-anchor="middle">h1</text>
<rect class="bx" x="66" y="40" width="40" height="28" rx="5"/><text class="s" x="86" y="58.3" text-anchor="middle">h2</text>
<rect class="bx" x="112" y="40" width="40" height="28" rx="5"/><text class="s" x="132" y="58.3" text-anchor="middle">h3</text>
<rect class="bx" x="158" y="40" width="40" height="28" rx="5"/><text class="s" x="178" y="58.3" text-anchor="middle">h4</text>
<rect class="bx" x="204" y="40" width="40" height="28" rx="5"/><text class="s" x="224" y="58.3" text-anchor="middle">h5</text>
<path class="lw" d="M240,54 H262" marker-end="url(#b1104g)"/>
<rect class="bxw" x="264" y="40" width="40" height="28" rx="5"/><text class="s" x="284" y="58.3" text-anchor="middle">c</text>
<path class="lw" d="M304,54 H326" marker-end="url(#b1104g)"/>
<rect class="bx" x="328" y="40" width="140" height="28" rx="5"/><text class="s" x="398" y="58.3" text-anchor="middle">decoder</text>
<text class="s wa" x="20" y="94">a 40-word sentence must fit in c</text>
<line class="gr" x1="20" y1="110" x2="460" y2="110"/>
<text class="h" x="20" y="134">Attention, 2015: look at every hᵢ</text>
<rect class="bx" x="20" y="150" width="40" height="28" rx="5"/><text class="s" x="40" y="168.3" text-anchor="middle">h1</text>
<rect class="bxa" x="66" y="150" width="40" height="28" rx="5"/><text class="s" x="86" y="168.3" text-anchor="middle">h2</text>
<rect class="bx" x="112" y="150" width="40" height="28" rx="5"/><text class="s" x="132" y="168.3" text-anchor="middle">h3</text>
<rect class="bx" x="158" y="150" width="40" height="28" rx="5"/><text class="s" x="178" y="168.3" text-anchor="middle">h4</text>
<rect class="bx" x="204" y="150" width="40" height="28" rx="5"/><text class="s" x="224" y="168.3" text-anchor="middle">h5</text>
<rect class="bxa" x="160" y="240" width="160" height="30" rx="5"/><text class="s" x="240" y="259.3" text-anchor="middle">decoder step t</text>
<path class="ln dash" d="M40,178 L200,236"/>
<path class="la" d="M86,178 L220,236" marker-end="url(#b1104g2)"/>
<path class="ln dash" d="M132,178 L240,236"/>
<path class="ln dash" d="M178,178 L260,236"/>
<path class="ln dash" d="M224,178 L280,236"/>
<text class="s ac" x="330" y="198">weights change</text>
<text class="s ac" x="330" y="216">at every step</text>
<text class="s m" x="20" y="296">Transformer, 2017: attention only, no RNN</text>
</svg>
<figcaption>Without attention, the whole source must fit in one vector. With attention, each decoder step reads all encoder states.</figcaption>
</figure>

## Parallel Corpora and the Training Data

**Parallel corpus** = dataset of sentence pairs: same meaning in two languages. European Parliament proceedings (Europarl), United Nations parallel corpus, web-crawled datasets like ParaCrawl — millions of pairs. Fuel for training translation models.

Catch: high-quality parallel data scarce for most language pairs. Abundant English↔French data (EU translating parliamentary proceedings for decades). English↔Yoruba? English↔Quechua? Almost nothing. **Data scarcity for low-resource languages** = central challenge in translation, drives architectural decisions in modern multilingual models.

**Back-translation**: train target→source model, translate monolingual target-language text back to source, use synthetic pairs as additional training data. Translations imperfect, but model still learns useful patterns. Introduced by Sennrich et al. (2016), remains most effective way to overcome data scarcity.

## Measuring Translation: BLEU, METEOR, chrF, COMET

BLEU score of 0.32 feels unanchored without context. Here's how to interpret.

**BLEU** (Bilingual Evaluation Understudy) — oldest, most widely reported automatic metric for translation quality. Measures **n-gram precision**: what fraction of n-grams in machine translation also appear in human reference?

Compute by hand. Model translates French sentence, produces: *"The cat is sitting on the mat."* Reference: *"The cat sat on the mat."*

```text
Machine output:  The cat is sitting on the mat .
Reference:       The cat sat on the mat .

1-gram matches: The ✓, cat ✓, is ✗, sitting ✗, on ✓, the ✓, mat ✓, . ✓
  → 6 out of 8 = 0.75

2-gram matches: "The cat" ✓, "cat is" ✗, "is sitting" ✗, "sitting on" ✗,
                "on the" ✓, "the mat" ✓, "mat ." ✓
  → 4 out of 7 = 0.57

3-gram matches: "The cat is" ✗, "cat is sitting" ✗, "is sitting on" ✗,
                "sitting on the" ✗, "on the mat" ✓, "the mat ." ✓
  → 2 out of 6 = 0.33

4-gram matches: "The cat is sitting" ✗, "cat is sitting on" ✗,
                "is sitting on the" ✗, "sitting on the mat" ✗,
                "on the mat ." ✓
  → 1 out of 5 = 0.20
```

<figure class="dg">
<svg viewBox="0 0 480 258" role="img" aria-label="Horizontal bars of n-gram precision: 1-gram 6 of 8 is 0.75, 2-gram 4 of 7 is 0.57, 3-gram 2 of 6 is 0.33, 4-gram 1 of 5 is 0.20. Their geometric mean is 0.41; the brevity penalty is 1, so BLEU is about 0.41."><title>Horizontal bars of n-gram precision: 1-gram 6 of 8 is 0.75, 2-gram 4 of 7 is 0.57, 3-gram 2 of 6 is 0.33, 4-gram 1 of 5 is 0.20. Their geometric mean is 0.41; the brevity penalty is 1, so BLEU is about 0.41.</title><desc>Precision falls as n grows; BLEU is the geometric mean of the four, here about 0.41.</desc>
<text class="h" x="20" y="22">BLEU for the cat example</text>
<text class="s" x="20" y="57">1-gram</text>
<rect class="bxa" x="110" y="40" width="225.0" height="24"/>
<text class="s" x="400" y="57">6/8 = 0.75</text>
<text class="s" x="20" y="93">2-gram</text>
<rect class="bxa" x="110" y="76" width="171.4" height="24"/>
<text class="s" x="400" y="93">4/7 = 0.57</text>
<text class="s" x="20" y="129">3-gram</text>
<rect class="bxa" x="110" y="112" width="100.0" height="24"/>
<text class="s" x="400" y="129">2/6 = 0.33</text>
<text class="s" x="20" y="165">4-gram</text>
<rect class="bxa" x="110" y="148" width="60.0" height="24"/>
<text class="s" x="400" y="165">1/5 = 0.20</text>
<path class="lo dash" d="M233.3,34 V186"/>
<text class="s ok" x="239.3" y="202">geo mean 0.41</text>
<path class="ln" d="M110,34 V184"/>
<text class="s m" x="20" y="226">brevity penalty = 1 (output 8 tokens ≥ reference 7)</text>
<text class="s ok" x="20" y="246">BLEU ≈ 0.41</text>
</svg>
<figcaption>Precision falls as n grows; BLEU is the geometric mean of the four, here about 0.41.</figcaption>
</figure>

BLEU takes geometric mean of 1-gram through 4-gram precisions, multiplies by **brevity penalty** (punishes too-short translations — could cheat by outputting single high-confidence word). Final score: ~0.41 here. Decent for single sentence.

BLEU ranges 0–1 (often reported 0–100). BLEU 30+ = generally understandable. 50+ = high quality. Human translators score 60–80 against other humans — not 100, because many valid ways to translate any sentence, no two translators make same choices.

BLEU's virtue: fast, cheap, reproducible. Flaw: only captures surface-level word overlap. Two equally good translations using different vocabulary score poorly against each other. "The automobile halted" and "The car stopped" share almost no n-grams but mean same thing.

**METEOR** (Metric for Evaluation of Translation with Explicit ORdering) addresses this — incorporates synonyms, stems, paraphrases. Aligns words using exact matches first, then stems ("running" matches "ran"), then synonyms (WordNet). Computes both precision and recall (BLEU only uses precision), applies penalty for word-order differences. Correlates better with human judgments than BLEU, especially sentence-level.

**chrF** (character n-gram F-score) — different approach: works at character level instead of word level. Computes F-score over character n-grams. Handles morphologically rich languages far better than BLEU. In German, Finnish, Turkish — single word takes dozens of inflected forms. "Translated" and "translating" share zero word-level n-grams but many character n-grams ("translat", "ranslati", "anslatin"...). chrF captures that overlap. Also works for languages without clear word boundaries (Chinese) where tokenization itself is contentious.

**COMET** (Crosslingual Optimized Metric for Evaluation of Translation) — newest generation: learned metric. Feeds source sentence, machine translation, reference into multilingual neural encoder, predicts quality score. Trained on human quality judgments, captures meaning — paraphrases score well without word overlap. Correlates significantly better with human evaluation than BLEU, chrF, METEOR. Cost: needs GPU, black box.

Recommendation: report BLEU for comparability with literature (lingua franca of MT evaluation). Add chrF for morphologically rich target languages. Use COMET for most accurate automatic quality assessment. For high-stakes: include human evaluation — no automatic metric perfectly proxies whether translation communicates right meaning.

## Multilingual Models: One Model, Many Languages

Early neural MT required separate model per language pair. English→French: one model. English→German: another. French→German: third. With 100 languages = 9,900 separate models. Unsustainable.

Breakthrough: languages share deep structure. Agent-action-object exists across almost every human language, even when surface word order differs. Model learning English→French picks up patterns — mapping verb tenses, handling articles, adjective placement — that transfer to English→Spanish because French and Spanish share Latin roots and similar grammar.

**mBART** (multilingual BART) extended this — pretrained single encoder-decoder transformer with **denoising objective** across 25 languages: corrupt text in any language, reconstruct it. Forced model to learn internal structure of each language. Fine-tuning for translation then needed far fewer parallel pairs — model already understood each language. Target-language tag (special token like `<2fr>`) told decoder which language to generate.

**NLLB** (No Language Left Behind), Meta 2022, scaled to 200+ languages — including low-resource languages previous systems ignored. Uses **sparse mixture-of-experts**: different expert sub-networks activate for different language families. Adding Zulu doesn't degrade French — they use different experts. For many low-resource pairs, NLLB improved BLEU by 44%+ vs previous SOTA. Not incremental — paradigm shift for communities whose languages were invisible to translation technology.

Surprising capability: **zero-shot translation** — translating between language pair model never explicitly trained on. Model learned English↔French and English↔German, can it do French→German directly? Often yes. Shared internal representation acts as universal meaning space — **interlingua** — bridging languages without explicit bridge data. Quality typically lower than trained directions. Model sometimes produces **off-target translation**: output in wrong language, usually defaulting to English (dominated training data).

Why zero-shot translation works remains somewhat mysterious. Conventional explanation — "model learns shared meaning space" — feels right but vague. Working at all without single French-German pair is remarkable. Failing by slipping into English reminds us: pattern matchers, not understanding machines.

## Constrained Generation and Structured Output

So far, generation treated as open-ended: give model prompt, let it produce whatever tokens, shape output with temperature and sampling. But many real applications need output following specific structure — valid JSON, particular schema, SQL queries, function calls. Model needs guardrails.

**Constrained decoding** enforces structure at token level. Each generation step, before sampling, check which tokens valid according to grammar — formal specification of allowed sequences. Generating JSON and produced `{"name": "`: only valid next tokens are string-value characters. Closing brace syntactically invalid here, probability set to zero. Model forced to follow grammar.

Libraries like **Outlines** and **Microsoft Guidance** implement this by compiling grammar (CFG, regex, or JSON schema) into finite state machine. Each step, FSM says which tokens valid, only those get nonzero probability. Output guaranteed valid — not "usually valid" or "valid if you ask nicely in prompt," but mathematically guaranteed.

Different philosophy from prompt engineering ("Please return valid JSON" and hope for best). Constrained decoding doesn't hope — enforces. OpenAI's function calling and structured outputs use similar ideas under hood — model output constrained to match specified schema.

Tradeoff: speed. Maintaining grammar state and masking invalid tokens each step adds overhead. For complex grammars, significant. Subtler cost: constraining model can force awkward phrasings or suboptimal token sequences it wouldn't choose freely. Model might "know" better way to express something, but grammar won't allow it.

## Watermarking Generated Text

As language models produce more text we read, natural question: can we tell if text was written by model or human? **Watermarking** embeds detectable but invisible signal in generated text, enabling identification of machine-generated content after the fact.

Most influential scheme (Kirchenbauer et al., 2023) works at generation time. Core idea: each step, PRNG (seeded by previous token + secret key) splits vocabulary into two sets: **green list** and **red list** (~50/50). Before sampling, add small bonus to logits of all green-list tokens, making them slightly more likely to be chosen.

Any single token looks natural — bias small enough that no individual word seems suspicious. But over hundreds of tokens, statistical signal accumulates. Detector knowing secret key reconstructs green/red split for each position, counts how many tokens landed in green lists, compares to expected rate. Watermarked text shows statistically significant overrepresentation of green-list tokens. Unwatermarked text won't.

Elegant idea. Robustness: minor edits (typos, few word changes) don't destroy watermark — signal distributed across hundreds of tokens. Heavy paraphrasing or running through separate model can break it. Length requirement (~200+ tokens for reliable detection) means doesn't work for short outputs. Only works if generator embeds watermark — can't retroactively watermark text generated without it.

## The Unsolved Problem: Evaluating Open-Ended Generation

For translation: BLEU, chrF, COMET — imperfect but useful. For open-ended generation — stories, dialogue, essays, brainstorming — almost nothing works well automatically. Genuinely hard unsolved problem in NLP. Anyone claiming good solution is overselling.

Fundamental challenge: no reference to compare against. Ask model "write short story about lonely astronaut" — infinitely many good stories possible. What counts as "good"? Fluency? Coherence? Creativity? Emotional resonance? Factual accuracy? Different dimensions, often conflicting — most creative response may sacrifice coherence, most coherent may be boring.

**Perplexity** measures how surprised model is by text — exponentiated average negative log-likelihood per token. Lower = model found text more predictable. Useful for comparing language models on same test set, but tells nothing about whether generated text is good. Low perplexity model can still produce repetitive, dull output. Creative, surprising text might have high perplexity precisely because it's interesting.

**MAUVE** (Pillutla et al., 2021) — distributional approach: measures how similar distribution of generated text is to human-written text in neural embedding space. Model outputs in same region as human writing → high MAUVE. Captures both quality and diversity — model producing one great sentence repeatedly scores low on diversity; diverse garbage scores low on quality. Correlates better with human judgments than perplexity for open-ended generation.

**Distinct-n** measures diversity: unique n-grams as fraction of total n-grams. Repetitive model → low distinct-1, distinct-2 scores. **Self-BLEU** measures diversity by computing BLEU between pairs of generated outputs — similar outputs → high self-BLEU (bad).

All proxies. Honest assessment: for open-ended generation, **human evaluation** remains gold standard. Multiple evaluators rate text on fluency, coherence, informativeness, engagement. Use Likert scales or pairwise comparisons (A vs B). Expensive, slow, noisy — evaluators disagree, same evaluator rates differently on different days. But closest to ground truth for whether generated text is good.

Evaluation problem forces confronting what "good text" means. No formula for it. Might never have one. Might be okay — something irreducibly human about judging language quality that no metric has captured yet.

## Recall

1. Why is generation slower than training, and what does a KV-cache do?
2. What happens to the distribution at T = 0.5 and at T = 2.0?
3. Why is top-p smarter than top-k?
4. Why does beam search need a length penalty?
5. How do BLEU and COMET differ?

<details><summary>Answers</summary>

1. Generation is autoregressive: each token depends on all previous ones, so it runs one step at a time. The KV-cache stores key and value tensors of past positions, so only the newest token's attention is computed; cost per token drops from O(n²) to O(n).
2. T = 0.5 doubles the logits, so the distribution gets sharper (cat goes from about 0.73 to about 0.95). T = 2.0 halves them, so it gets flatter (cat drops to about 0.48).
3. Top-k always keeps a fixed number of tokens. Top-p keeps the smallest set whose probabilities sum to at least p, so the nucleus is one token when the model is confident and many tokens when it is unsure.
4. Adding log probabilities makes longer sequences score lower, so beam search favors short outputs. Dividing the score by length raised to α (about 0.7) corrects this.
5. BLEU measures n-gram precision against a reference, with a brevity penalty: fast, cheap, but surface-level. COMET is a learned neural metric that reads source, translation and reference, captures meaning, and correlates better with humans, but needs a GPU.

</details>

## Related on BackpropBytes

- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [050 — The Log-Sum-Exp Trick](../topics/050-the-log-sum-exp-trick.html)
- [vLLM V1 Engine and Model Runner V2 — Deep-Dive Report](../topics/vllm-understand.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
