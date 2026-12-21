# Emerging Patterns — The Frontier Is Shifting Under Our Feet

## Idea
The LLM field is moving fast. This section follows a health assistant, MediPal, through the newest patterns: multimodal models, world models, synthetic data, distillation, small and on-device models, federated and continual learning, model merging, and the open-source ecosystem.

## Picture
```mermaid
flowchart TD
    accTitle: Emerging Patterns — The Frontier Is Shifting Under Our Feet
    accDescr: Flowchart: MediPal needs; See, hear, read multimodal models; More training data synthetic data, model collapse risk; Teacher to student distillation, dark knowledge; Small models ...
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

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="Modular multimodal: photo through a vision encoder gives 256 vectors, audio through a Whisper encoder gives 80, both go through projection layers; text gives 5 tokens. They join into one sequence of 341 tokens by d_model for the language model. Unified: photo, audio and text go into one model trained on all of them together."><title>Modular multimodal: photo through a vision encoder gives 256 vectors, audio through a Whisper encoder gives 80, both go through projection layers; text gives 5 tokens. They join into one sequence of 341 tokens by d_model for the language model. Unified: photo, audio and text go into one model trained on all of them together.</title><desc>Modular glues separately trained parts with projections; unified learns all three inputs together from the start. Both give 341 tokens.</desc>
<defs><marker id="b1211a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Modular (duct-tape)</text>
<rect class="bx" x="20" y="38" width="64" height="40" rx="6"/>
<text class="s" x="52" y="62.2" text-anchor="middle">photo</text>
<path class="ln" d="M84,58 H98" marker-end="url(#b1211a)"/>
<rect class="bx" x="100" y="38" width="110" height="40" rx="6"/>
<text class="s" x="155" y="54.4" text-anchor="middle">vision enc</text>
<text class="s m" x="155" y="70" text-anchor="middle">256 vec</text>
<path class="ln" d="M210,58 H224" marker-end="url(#b1211a)"/>
<rect class="bxw" x="226" y="38" width="70" height="40" rx="6"/>
<text class="s" x="261" y="62.2" text-anchor="middle">proj</text>
<path class="ln" d="M296,58 H318" marker-end="url(#b1211a)"/>
<rect class="bx" x="20" y="86" width="64" height="40" rx="6"/>
<text class="s" x="52" y="110.2" text-anchor="middle">audio</text>
<path class="ln" d="M84,106 H98" marker-end="url(#b1211a)"/>
<rect class="bx" x="100" y="86" width="110" height="40" rx="6"/>
<text class="s" x="155" y="102.4" text-anchor="middle">whisper enc</text>
<text class="s m" x="155" y="118" text-anchor="middle">80 vec</text>
<path class="ln" d="M210,106 H224" marker-end="url(#b1211a)"/>
<rect class="bxw" x="226" y="86" width="70" height="40" rx="6"/>
<text class="s" x="261" y="110.2" text-anchor="middle">proj</text>
<path class="ln" d="M296,106 H318" marker-end="url(#b1211a)"/>
<rect class="bx" x="20" y="134" width="64" height="40" rx="6"/>
<text class="s" x="52" y="158.2" text-anchor="middle">text</text>
<path class="ln" d="M84,154 H98" marker-end="url(#b1211a)"/>
<rect class="bx" x="100" y="134" width="110" height="40" rx="6"/>
<text class="s" x="155" y="150.4" text-anchor="middle">tokenizer</text>
<text class="s m" x="155" y="166" text-anchor="middle">5 tok</text>
<path class="ln" d="M210,154 H318" marker-end="url(#b1211a)"/>
<rect class="bxa" x="320" y="38" width="150" height="136" rx="6"/>
<text class="s" x="395" y="77.2" text-anchor="middle">one sequence</text>
<text class="s" x="395" y="99.2" text-anchor="middle">256 + 80 + 5</text>
<text class="s" x="395" y="121.2" text-anchor="middle">= 341 tokens</text>
<text class="s mono" x="395" y="143.2" text-anchor="middle">(341, d_model)</text>
<path class="ln" d="M395,174 V188" marker-end="url(#b1211a)"/>
<rect class="bx" x="320" y="190" width="150" height="34" rx="6"/>
<text class="s" x="395" y="211.2" text-anchor="middle">language model</text>
<text class="s wa" x="20" y="200">parts trained apart:</text>
<text class="s wa" x="20" y="218">nuance leaks at the seams</text>
<line class="gr" x1="20" y1="242" x2="460" y2="242"/>
<text class="h" x="20" y="266">Unified (Gemini-style)</text>
<rect class="bx" x="20" y="280" width="62" height="30" rx="6"/>
<text class="s" x="51" y="299.2" text-anchor="middle">photo</text>
<rect class="bx" x="88" y="280" width="62" height="30" rx="6"/>
<text class="s" x="119" y="299.2" text-anchor="middle">audio</text>
<rect class="bx" x="156" y="280" width="62" height="30" rx="6"/>
<text class="s" x="187" y="299.2" text-anchor="middle">text</text>
<path class="ln" d="M222,295 H248" marker-end="url(#b1211a)"/>
<rect class="bxo" x="250" y="274" width="220" height="44" rx="6"/>
<text class="s" x="360" y="292.4" text-anchor="middle">one model, 341 tokens</text>
<text class="s" x="360" y="308" text-anchor="middle">all learned together</text>
<text class="s ok" x="20" y="340">attention mixes modalities at every layer</text>
</svg>
<figcaption>Modular glues separately trained parts with projections; unified learns all three inputs together from the start. Both give 341 tokens.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Top: a video model looks at frames 1 to 3 and predicts every pixel of frame 4. Bottom, JEPA: an encoder turns frames 1 to 3 into 512-dimensional vectors z1 to z3, a predictor outputs a guess for z4, and training makes it close to the encoding of the real frame 4."><title>Top: a video model looks at frames 1 to 3 and predicts every pixel of frame 4. Bottom, JEPA: an encoder turns frames 1 to 3 into 512-dimensional vectors z1 to z3, a predictor outputs a guess for z4, and training makes it close to the encoding of the real frame 4.</title><desc>Pixel prediction must guess millions of pixels; JEPA only predicts a 512-number summary of the next frame.</desc>
<defs><marker id="b1211b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1211bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Predict pixels</text>
<rect class="bx" x="20" y="40" width="40" height="30" rx="3"/>
<text class="s" x="40" y="59.2" text-anchor="middle">f1</text>
<rect class="bx" x="64" y="40" width="40" height="30" rx="3"/>
<text class="s" x="84" y="59.2" text-anchor="middle">f2</text>
<rect class="bx" x="108" y="40" width="40" height="30" rx="3"/>
<text class="s" x="128" y="59.2" text-anchor="middle">f3</text>
<path class="ln" d="M148,55 H168" marker-end="url(#b1211b)"/>
<rect class="bx" x="170" y="40" width="84" height="30" rx="6"/>
<text class="s" x="212" y="59.2" text-anchor="middle">model</text>
<path class="ln" d="M254,55 H278" marker-end="url(#b1211b)"/>
<rect class="bxw" x="280" y="30" width="20" height="17"/>
<rect class="bxw" x="300" y="30" width="20" height="17"/>
<rect class="bxw" x="320" y="30" width="20" height="17"/>
<rect class="bxw" x="340" y="30" width="20" height="17"/>
<rect class="bxw" x="360" y="30" width="20" height="17"/>
<rect class="bxw" x="380" y="30" width="20" height="17"/>
<rect class="bxw" x="400" y="30" width="20" height="17"/>
<rect class="bxw" x="420" y="30" width="20" height="17"/>
<rect class="bxw" x="440" y="30" width="20" height="17"/>
<rect class="bxw" x="280" y="47" width="20" height="17"/>
<rect class="bxw" x="300" y="47" width="20" height="17"/>
<rect class="bxw" x="320" y="47" width="20" height="17"/>
<rect class="bxw" x="340" y="47" width="20" height="17"/>
<rect class="bxw" x="360" y="47" width="20" height="17"/>
<rect class="bxw" x="380" y="47" width="20" height="17"/>
<rect class="bxw" x="400" y="47" width="20" height="17"/>
<rect class="bxw" x="420" y="47" width="20" height="17"/>
<rect class="bxw" x="440" y="47" width="20" height="17"/>
<rect class="bxw" x="280" y="64" width="20" height="17"/>
<rect class="bxw" x="300" y="64" width="20" height="17"/>
<rect class="bxw" x="320" y="64" width="20" height="17"/>
<rect class="bxw" x="340" y="64" width="20" height="17"/>
<rect class="bxw" x="360" y="64" width="20" height="17"/>
<rect class="bxw" x="380" y="64" width="20" height="17"/>
<rect class="bxw" x="400" y="64" width="20" height="17"/>
<rect class="bxw" x="420" y="64" width="20" height="17"/>
<rect class="bxw" x="440" y="64" width="20" height="17"/>
<text class="s wa" x="370" y="104" text-anchor="middle">every pixel of f4</text>
<text class="s m" x="370" y="120" text-anchor="middle">mostly background</text>
<line class="gr" x1="20" y1="134" x2="460" y2="134"/>
<text class="h" x="20" y="156">JEPA: predict a summary</text>
<rect class="bx" x="20" y="170" width="40" height="30" rx="3"/>
<text class="s" x="40" y="189.2" text-anchor="middle">f1</text>
<rect class="bx" x="64" y="170" width="40" height="30" rx="3"/>
<text class="s" x="84" y="189.2" text-anchor="middle">f2</text>
<rect class="bx" x="108" y="170" width="40" height="30" rx="3"/>
<text class="s" x="128" y="189.2" text-anchor="middle">f3</text>
<path class="ln" d="M148,185 H168" marker-end="url(#b1211b)"/>
<rect class="bx" x="170" y="170" width="84" height="30" rx="6"/>
<text class="s" x="212" y="189.2" text-anchor="middle">encoder</text>
<path class="ln" d="M254,185 H274" marker-end="url(#b1211b)"/>
<rect class="bxa" x="276" y="170" width="184" height="30" rx="6"/>
<text class="s" x="368" y="189.2" text-anchor="middle">z1 z2 z3: 512-d each</text>
<path class="ln" d="M321,200 V218" marker-end="url(#b1211b)"/>
<rect class="bx" x="276" y="220" width="90" height="30" rx="6"/>
<text class="s" x="321" y="239.2" text-anchor="middle">predictor</text>
<path class="ln" d="M366,235 H384" marker-end="url(#b1211b)"/>
<rect class="bxa" x="386" y="220" width="74" height="30" rx="6"/>
<text class="s" x="423" y="239.2" text-anchor="middle">ẑ4</text>
<rect class="bx" x="20" y="280" width="40" height="30" rx="3"/>
<text class="s" x="40" y="299.2" text-anchor="middle">f4</text>
<path class="ln" d="M60,295 H168" marker-end="url(#b1211b)"/>
<rect class="bx" x="170" y="280" width="84" height="30" rx="6"/>
<text class="s" x="212" y="299.2" text-anchor="middle">encoder</text>
<path class="ln" d="M254,295 H384" marker-end="url(#b1211b)"/>
<rect class="bxo" x="386" y="280" width="74" height="30" rx="6"/>
<text class="s" x="423" y="299.2" text-anchor="middle">z4</text>
<path class="lo" d="M423,278 V254" marker-end="url(#b1211bo)"/>
<text class="s ok" x="412" y="270" text-anchor="end">make close</text>
</svg>
<figcaption>Pixel prediction must guess millions of pixels; JEPA only predicts a 512-number summary of the next frame.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three bell curves over the same axis. Generation 0, real data, is wide. Generation 2 is narrower and taller. Generation 4 is a thin spike. The rare cases in the tails disappear."><title>Three bell curves over the same axis. Generation 0, real data, is wide. Generation 2 is narrower and taller. Generation 4 is a thin spike. The rare cases in the tails disappear.</title><desc>Each generation trained on the last one's output gets narrower: the rare cases in the tails vanish.</desc>
<line class="ln" x1="20" y1="190" x2="460" y2="190"/>
<path class="lo" d="M30.0,189.5 L34.2,189.4 L38.4,189.3 L42.6,189.2 L46.8,189.0 L51.0,188.9 L55.2,188.7 L59.4,188.5 L63.6,188.2 L67.8,187.9 L72.0,187.6 L76.2,187.2 L80.4,186.8 L84.6,186.3 L88.8,185.8 L93.0,185.3 L97.2,184.6 L101.4,183.9 L105.6,183.2 L109.8,182.4 L114.0,181.5 L118.2,180.5 L122.4,179.5 L126.6,178.4 L130.8,177.3 L135.0,176.0 L139.2,174.8 L143.4,173.4 L147.6,172.0 L151.8,170.6 L156.0,169.1 L160.2,167.5 L164.4,166.0 L168.6,164.4 L172.8,162.9 L177.0,161.3 L181.2,159.8 L185.4,158.3 L189.6,156.8 L193.8,155.4 L198.0,154.1 L202.2,152.8 L206.4,151.7 L210.6,150.6 L214.8,149.7 L219.0,148.9 L223.2,148.2 L227.4,147.7 L231.6,147.3 L235.8,147.1 L240.0,147.0 L244.2,147.1 L248.4,147.3 L252.6,147.7 L256.8,148.2 L261.0,148.9 L265.2,149.7 L269.4,150.6 L273.6,151.7 L277.8,152.8 L282.0,154.1 L286.2,155.4 L290.4,156.8 L294.6,158.3 L298.8,159.8 L303.0,161.3 L307.2,162.9 L311.4,164.4 L315.6,166.0 L319.8,167.5 L324.0,169.1 L328.2,170.6 L332.4,172.0 L336.6,173.4 L340.8,174.8 L345.0,176.0 L349.2,177.3 L353.4,178.4 L357.6,179.5 L361.8,180.5 L366.0,181.5 L370.2,182.4 L374.4,183.2 L378.6,183.9 L382.8,184.6 L387.0,185.3 L391.2,185.8 L395.4,186.3 L399.6,186.8 L403.8,187.2 L408.0,187.6 L412.2,187.9 L416.4,188.2 L420.6,188.5 L424.8,188.7 L429.0,188.9 L433.2,189.0 L437.4,189.2 L441.6,189.3 L445.8,189.4 L450.0,189.5"/>
<path class="la" d="M30.0,190.0 L34.2,190.0 L38.4,190.0 L42.6,190.0 L46.8,190.0 L51.0,190.0 L55.2,190.0 L59.4,190.0 L63.6,190.0 L67.8,190.0 L72.0,190.0 L76.2,190.0 L80.4,190.0 L84.6,190.0 L88.8,189.9 L93.0,189.9 L97.2,189.9 L101.4,189.8 L105.6,189.7 L109.8,189.6 L114.0,189.5 L118.2,189.3 L122.4,189.0 L126.6,188.7 L130.8,188.2 L135.0,187.6 L139.2,186.9 L143.4,185.9 L147.6,184.8 L151.8,183.4 L156.0,181.7 L160.2,179.7 L164.4,177.4 L168.6,174.8 L172.8,171.7 L177.0,168.3 L181.2,164.5 L185.4,160.5 L189.6,156.1 L193.8,151.5 L198.0,146.8 L202.2,142.0 L206.4,137.3 L210.6,132.8 L214.8,128.5 L219.0,124.7 L223.2,121.3 L227.4,118.6 L231.6,116.6 L235.8,115.4 L240.0,115.0 L244.2,115.4 L248.4,116.6 L252.6,118.6 L256.8,121.3 L261.0,124.7 L265.2,128.5 L269.4,132.8 L273.6,137.3 L277.8,142.0 L282.0,146.8 L286.2,151.5 L290.4,156.1 L294.6,160.5 L298.8,164.5 L303.0,168.3 L307.2,171.7 L311.4,174.8 L315.6,177.4 L319.8,179.7 L324.0,181.7 L328.2,183.4 L332.4,184.8 L336.6,185.9 L340.8,186.9 L345.0,187.6 L349.2,188.2 L353.4,188.7 L357.6,189.0 L361.8,189.3 L366.0,189.5 L370.2,189.6 L374.4,189.7 L378.6,189.8 L382.8,189.9 L387.0,189.9 L391.2,189.9 L395.4,190.0 L399.6,190.0 L403.8,190.0 L408.0,190.0 L412.2,190.0 L416.4,190.0 L420.6,190.0 L424.8,190.0 L429.0,190.0 L433.2,190.0 L437.4,190.0 L441.6,190.0 L445.8,190.0 L450.0,190.0"/>
<path class="lw" d="M30.0,190.0 L34.2,190.0 L38.4,190.0 L42.6,190.0 L46.8,190.0 L51.0,190.0 L55.2,190.0 L59.4,190.0 L63.6,190.0 L67.8,190.0 L72.0,190.0 L76.2,190.0 L80.4,190.0 L84.6,190.0 L88.8,190.0 L93.0,190.0 L97.2,190.0 L101.4,190.0 L105.6,190.0 L109.8,190.0 L114.0,190.0 L118.2,190.0 L122.4,190.0 L126.6,190.0 L130.8,190.0 L135.0,190.0 L139.2,190.0 L143.4,190.0 L147.6,190.0 L151.8,190.0 L156.0,190.0 L160.2,189.9 L164.4,189.9 L168.6,189.7 L172.8,189.5 L177.0,188.9 L181.2,188.0 L185.4,186.4 L189.6,183.7 L193.8,179.6 L198.0,173.5 L202.2,164.9 L206.4,153.4 L210.6,139.1 L214.8,122.2 L219.0,103.6 L223.2,84.6 L227.4,67.0 L231.6,52.7 L235.8,43.3 L240.0,40.0 L244.2,43.3 L248.4,52.7 L252.6,67.0 L256.8,84.6 L261.0,103.6 L265.2,122.2 L269.4,139.1 L273.6,153.4 L277.8,164.9 L282.0,173.5 L286.2,179.6 L290.4,183.7 L294.6,186.4 L298.8,188.0 L303.0,188.9 L307.2,189.5 L311.4,189.7 L315.6,189.9 L319.8,189.9 L324.0,190.0 L328.2,190.0 L332.4,190.0 L336.6,190.0 L340.8,190.0 L345.0,190.0 L349.2,190.0 L353.4,190.0 L357.6,190.0 L361.8,190.0 L366.0,190.0 L370.2,190.0 L374.4,190.0 L378.6,190.0 L382.8,190.0 L387.0,190.0 L391.2,190.0 L395.4,190.0 L399.6,190.0 L403.8,190.0 L408.0,190.0 L412.2,190.0 L416.4,190.0 L420.6,190.0 L424.8,190.0 L429.0,190.0 L433.2,190.0 L437.4,190.0 L441.6,190.0 L445.8,190.0 L450.0,190.0"/>
<text class="s wa" x="256" y="46">gen 4: bland, same</text>
<text class="s ac" x="286" y="116">gen 2</text>
<text class="s ok" x="322" y="150">gen 0: real data</text>
<text class="s wa" x="30" y="208">tails</text>
<text class="s wa" x="450" y="208" text-anchor="end">tails</text>
<text class="s m" x="20" y="236">each round trains on the last model's output</text>
</svg>
<figcaption>Each generation trained on the last one's output gets narrower: the rare cases in the tails vanish.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Three small bar charts for the next token. Hard label: fever 1.0 and nothing else. Teacher at temperature 1: fever 0.62, temp 0.20, heat 0.05. Teacher at temperature 2: the same order but flatter. The loss is 0.7 times KL to the teacher plus 0.3 times cross-entropy on the hard label."><title>Three small bar charts for the next token. Hard label: fever 1.0 and nothing else. Teacher at temperature 1: fever 0.62, temp 0.20, heat 0.05. Teacher at temperature 2: the same order but flatter. The loss is 0.7 times KL to the teacher plus 0.3 times cross-entropy on the hard label.</title><desc>A hard label says only "fever"; the teacher's soft bars also show the alternatives, and a higher temperature makes them easier to see.</desc>
<text class="s m" x="20" y="20">teacher 70B → student 3B learns the soft bars</text>
<text class="s" x="90" y="46" text-anchor="middle">hard label</text>
<line class="ln" x1="20" y1="180" x2="160" y2="180"/>
<rect class="bx" x="26" y="70" width="36" height="110"/>
<text class="s" x="44" y="64" text-anchor="middle">1.0</text>
<text class="s m" x="44" y="198" text-anchor="middle">fever</text>
<text class="s" x="88" y="174" text-anchor="middle">0</text>
<text class="s m" x="88" y="198" text-anchor="middle">temp.</text>
<text class="s" x="132" y="174" text-anchor="middle">0</text>
<text class="s m" x="132" y="198" text-anchor="middle">heat</text>
<text class="s" x="240" y="46" text-anchor="middle">teacher, T=1</text>
<line class="ln" x1="170" y1="180" x2="310" y2="180"/>
<rect class="bxa" x="176" y="111.8" width="36" height="68.2"/>
<text class="s" x="194" y="105.8" text-anchor="middle">0.62</text>
<text class="s m" x="194" y="198" text-anchor="middle">fever</text>
<rect class="bxa" x="220" y="158" width="36" height="22"/>
<text class="s" x="238" y="152" text-anchor="middle">0.20</text>
<text class="s m" x="238" y="198" text-anchor="middle">temp.</text>
<rect class="bxa" x="264" y="174.5" width="36" height="5.5"/>
<text class="s" x="282" y="168.5" text-anchor="middle">0.05</text>
<text class="s m" x="282" y="198" text-anchor="middle">heat</text>
<text class="s" x="390" y="46" text-anchor="middle">teacher, T=2</text>
<line class="ln" x1="320" y1="180" x2="460" y2="180"/>
<rect class="bxo" x="326" y="130.5" width="36" height="49.5"/>
<text class="s m" x="344" y="198" text-anchor="middle">fever</text>
<rect class="bxo" x="370" y="147" width="36" height="33"/>
<text class="s m" x="388" y="198" text-anchor="middle">temp.</text>
<rect class="bxo" x="414" y="161.3" width="36" height="18.7"/>
<text class="s m" x="432" y="198" text-anchor="middle">heat</text>
<text class="s ok" x="390" y="62" text-anchor="middle">flatter</text>
<text class="s mono" x="20" y="236">loss = 0.7 × KL(teacher ‖ student) + 0.3 × CE(hard)</text>
<text class="s ac" x="20" y="262">dark knowledge = the shape of the soft bars</text>
</svg>
<figcaption>A hard label says only "fever"; the teacher's soft bars also show the alternatives, and a higher temperature makes them easier to see.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Bars for a 3 billion parameter model: FP32 needs 12 GB, FP16 6 GB, INT4 1.5 GB. A dashed line marks the 8 GB of a typical phone; only INT4 fits with room to spare. Below, the hybrid design: the phone model handles fast common tasks and escalates hard cases to a 70B cloud model."><title>Bars for a 3 billion parameter model: FP32 needs 12 GB, FP16 6 GB, INT4 1.5 GB. A dashed line marks the 8 GB of a typical phone; only INT4 fits with room to spare. Below, the hybrid design: the phone model handles fast common tasks and escalates hard cases to a 70B cloud model.</title><desc>Only the 4-bit model fits a phone with room left; hard cases go to the cloud model.</desc>
<defs><marker id="b1211ew" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="70" y="50" text-anchor="end">FP32</text>
<rect class="bxw" x="80" y="30" width="360" height="28"/>
<text class="s" x="432" y="49" text-anchor="end">12 GB</text>
<text class="s" x="70" y="92" text-anchor="end">FP16</text>
<rect class="bxw" x="80" y="72" width="180" height="28"/>
<text class="s" x="252" y="91" text-anchor="end">6 GB</text>
<text class="s" x="70" y="134" text-anchor="end">INT4</text>
<rect class="bxo" x="80" y="114" width="45" height="28"/>
<text class="s" x="131" y="133">1.5 GB</text>
<path class="ln dash" d="M320,22 V150"/>
<text class="s m" x="326" y="102">phone: 8 GB</text>
<text class="s ok" x="20" y="172">INT4 leaves ~5 GB for OS, apps, KV cache</text>
<rect class="bxo" x="20" y="196" width="180" height="50" rx="6"/>
<text class="s" x="110" y="217.4" text-anchor="middle">on phone: 3B INT4</text>
<text class="s m" x="110" y="233" text-anchor="middle">fast, private</text>
<path class="lw" d="M200,221 H278" marker-end="url(#b1211ew)"/>
<text class="s wa" x="239" y="212" text-anchor="middle">escalate</text>
<rect class="bxa" x="280" y="196" width="180" height="50" rx="6"/>
<text class="s" x="370" y="217.4" text-anchor="middle">cloud: 70B</text>
<text class="s m" x="370" y="233" text-anchor="middle">hard cases</text>
</svg>
<figcaption>Only the 4-bit model fits a phone with room left; hard cases go to the cloud model.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="One federated round: hospitals A, B and C each fine-tune on their own patient data and send only the weight change Delta W up to the server. The server computes W plus one third of the three deltas and sends the new weights back. Raw patient data never leaves a hospital."><title>One federated round: hospitals A, B and C each fine-tune on their own patient data and send only the weight change Delta W up to the server. The server computes W plus one third of the three deltas and sends the new weights back. Raw patient data never leaves a hospital.</title><desc>Only weight changes travel up and new weights travel down; the patient data stays inside each hospital.</desc>
<defs><marker id="b1211fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1211f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="440" height="56" rx="6"/>
<text x="240" y="43.8" text-anchor="middle">server: FedAvg</text>
<text class="s mono" x="240" y="61.3" text-anchor="middle">W_new = W + (1/3)(ΔW_A + ΔW_B + ΔW_C)</text>
<path class="la" d="M60,168 V78" marker-end="url(#b1211fa)"/>
<text class="s ac" x="66" y="120">ΔW_A</text>
<path class="ln dash" d="M110,76 V166" marker-end="url(#b1211f)"/>
<text class="s m" x="116" y="140">new W</text>
<rect class="bx" x="20" y="170" width="130" height="44" rx="6"/>
<text x="85" y="187.8" text-anchor="middle">Hospital A</text>
<text class="s" x="85" y="205.3" text-anchor="middle">fine-tune → W_A</text>
<path class="ln" d="M85,214 V230"/>
<rect class="bxw" x="20" y="230" width="130" height="28" rx="6"/>
<text class="s" x="85" y="248.2" text-anchor="middle">patient data</text>
<path class="la" d="M215,168 V78" marker-end="url(#b1211fa)"/>
<text class="s ac" x="221" y="120">ΔW_B</text>
<path class="ln dash" d="M265,76 V166" marker-end="url(#b1211f)"/>
<text class="s m" x="271" y="140">new W</text>
<rect class="bx" x="175" y="170" width="130" height="44" rx="6"/>
<text x="240" y="187.8" text-anchor="middle">Hospital B</text>
<text class="s" x="240" y="205.3" text-anchor="middle">fine-tune → W_B</text>
<path class="ln" d="M240,214 V230"/>
<rect class="bxw" x="175" y="230" width="130" height="28" rx="6"/>
<text class="s" x="240" y="248.2" text-anchor="middle">patient data</text>
<path class="la" d="M370,168 V78" marker-end="url(#b1211fa)"/>
<text class="s ac" x="376" y="120">ΔW_C</text>
<path class="ln dash" d="M420,76 V166" marker-end="url(#b1211f)"/>
<text class="s m" x="426" y="140">new W</text>
<rect class="bx" x="330" y="170" width="130" height="44" rx="6"/>
<text x="395" y="187.8" text-anchor="middle">Hospital C</text>
<text class="s" x="395" y="205.3" text-anchor="middle">fine-tune → W_C</text>
<path class="ln" d="M395,214 V230"/>
<rect class="bxw" x="330" y="230" width="130" height="28" rx="6"/>
<text class="s" x="395" y="248.2" text-anchor="middle">patient data</text>
<text class="s wa" x="240" y="284" text-anchor="middle">raw patient data never leaves the hospital</text>
</svg>
<figcaption>Only weight changes travel up and new weights travel down; the patient data stays inside each hospital.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Two loss landscapes. Left, same base: two fine-tuned models sit on the floor of one wide valley, and their average is also low. Right, different bases: the models sit in two valleys with a hill between them, and their average lands on the hill with high loss."><title>Two loss landscapes. Left, same base: two fine-tuned models sit on the floor of one wide valley, and their average is also low. Right, different bases: the models sit in two valleys with a hill between them, and their average lands on the hill with high loss.</title><desc>Models from the same base share a valley, so their average stays good; models from different bases average onto a hill.</desc>
<path class="ln" d="M20,40 C60,200 190,200 230,40"/>
<path class="ln" d="M250,40 C270,210 320,210 355,100 C390,210 440,210 460,40"/>
<circle class="fa" cx="95" cy="153" r="6"/>
<text class="s ac" x="94.7" y="141.1" text-anchor="middle">A</text>
<circle class="fa" cx="155" cy="153" r="6"/>
<text class="s ac" x="155.3" y="141.1" text-anchor="middle">B</text>
<circle class="fo" cx="125" cy="160" r="5"/>
<circle class="fa" cx="291" cy="172" r="6"/>
<text class="s ac" x="291.1" y="159.7" text-anchor="middle">A</text>
<circle class="fa" cx="419" cy="172" r="6"/>
<text class="s ac" x="418.9" y="159.7" text-anchor="middle">B</text>
<circle class="fw" cx="355" cy="100" r="6"/>
<text class="s wa" x="355" y="88" text-anchor="middle">avg</text>
<text class="h" x="125" y="24" text-anchor="middle">same base</text>
<text class="h" x="355" y="24" text-anchor="middle">different bases</text>
<text class="s ok" x="125" y="200" text-anchor="middle">average stays low</text>
<text class="s wa" x="355" y="200" text-anchor="middle">average on a hill</text>
<text class="s m" x="240" y="228" text-anchor="middle">height = loss; dots = fine-tuned models</text>
</svg>
<figcaption>Models from the same base share a valley, so their average stays good; models from different bases average onto a hill.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Number line from 0.3 to 0.7 for one weight. Base is 0.50, dermatology pushed it to 0.65 (task vector +0.15), cardiology to 0.38 (task vector minus 0.12). The naive average is 0.515 and the pushes cancel. TIES trims, elects the plus sign, drops minus 0.12 and merges to 0.65."><title>Number line from 0.3 to 0.7 for one weight. Base is 0.50, dermatology pushed it to 0.65 (task vector +0.15), cardiology to 0.38 (task vector minus 0.12). The naive average is 0.515 and the pushes cancel. TIES trims, elects the plus sign, drops minus 0.12 and merges to 0.65.</title><desc>Plain averaging lands at 0.515 and loses both changes; TIES keeps the sign-consistent push and ends at 0.65.</desc>
<defs><marker id="b1211ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1211gw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="ln" x1="40" y1="70" x2="440" y2="70"/>
<line class="ln" x1="40" y1="66" x2="40" y2="74"/>
<text class="s m" x="40" y="90" text-anchor="middle">0.3</text>
<line class="ln" x1="140" y1="66" x2="140" y2="74"/>
<text class="s m" x="140" y="90" text-anchor="middle">0.4</text>
<line class="ln" x1="240" y1="66" x2="240" y2="74"/>
<text class="s m" x="240" y="90" text-anchor="middle">0.5</text>
<line class="ln" x1="340" y1="66" x2="340" y2="74"/>
<text class="s m" x="340" y="90" text-anchor="middle">0.6</text>
<line class="ln" x1="440" y1="66" x2="440" y2="74"/>
<text class="s m" x="440" y="90" text-anchor="middle">0.7</text>
<circle class="fw" cx="120" cy="70" r="6"/>
<text class="s wa" x="120" y="52" text-anchor="middle">cardio 0.38</text>
<circle class="fm" cx="240" cy="70" r="6"/>
<text class="s" x="240" y="52" text-anchor="middle">base 0.50</text>
<circle class="fa" cx="390" cy="70" r="6"/>
<text class="s ac" x="390" y="52" text-anchor="middle">derm 0.65</text>
<path class="la" d="M240,112 H388" marker-end="url(#b1211ga)"/>
<text class="s ac" x="315" y="106" text-anchor="middle">+0.15</text>
<path class="lw" d="M240,112 H122" marker-end="url(#b1211gw)"/>
<text class="s wa" x="180" y="106" text-anchor="middle">−0.12</text>
<path class="gr dash" d="M255,74 V140"/>
<path class="gr dash" d="M390,74 V176"/>
<text class="s" x="20" y="150">naive avg</text>
<circle class="fw" cx="255" cy="146" r="6"/>
<text class="s wa" x="270" y="150">0.515: pushes cancel</text>
<text class="s" x="20" y="186">TIES</text>
<circle class="fo" cx="390" cy="182" r="6"/>
<text class="s ok" x="378" y="186" text-anchor="end">0.65: derm kept</text>
<text class="s m" x="20" y="222">1 trim: both |Δ| &gt; 0.10, both stay</text>
<text class="s m" x="20" y="240">2 elect sign: + wins, drop −0.12</text>
<text class="s m" x="20" y="258">3 merge: 0.50 + 0.15 = 0.65</text>
</svg>
<figcaption>Plain averaging lands at 0.515 and loses both changes; TIES keeps the sign-consistent push and ends at 0.65.</figcaption>
</figure>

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
