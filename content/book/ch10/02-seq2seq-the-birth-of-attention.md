# Seq2Seq & the Birth of Attention

*The bottleneck problem · Bahdanau · Luong · Dynamic context*

## Idea
Seq2seq uses two RNNs: an encoder reads the input and a decoder writes the output. Squeezing the whole input into one vector loses information, so attention lets the decoder look back at every input position at each step.

## Picture
```mermaid
flowchart LR
    accTitle: Seq2Seq & the Birth of Attention
    accDescr: Flowchart: Spanish tokens; Encoder RNN; One final context vector; Vanilla decoder; Hidden state at every position; Decoder state = query; ...
  A["Spanish tokens"] --> B["Encoder RNN"]
  B --> C["One final context vector"]
  C -->|"bottleneck"| D["Vanilla decoder"]
  B --> E["Hidden state at every position"]
  F["Decoder state = query"] --> G["Score, softmax, weighted sum"]
  E -->|"keys and values"| G
  G --> H["New context vector every step"]
  H --> I["Decoder predicts next English word"]
```

Attention = single most important idea between basic RNNs and Transformer. Started as fix for one specific bottleneck. Understand bottleneck + fix → Transformer design feels inevitable, not magical.

**Sequence-to-sequence** (seq2seq) introduced 2014 by Sutskever, Vinyals, Le + parallel work by Cho et al. Workhorse for machine translation, summarization, chatbots — any task where input and output are variable-length sequences. **Attention mechanism** (Bahdanau, Cho, Bengio, 2015) fixed most crippling flaw of original design, planted seed that grew into Transformer.

## A Tiny Translation Problem

Building model that translates short Spanish cooking instructions into English. Starting absurdly small — vocabulary of seven Spanish words and seven English words — so we can trace every moving part by hand.

Training data — three sentences:

```text
"corta las cebollas"   →  "chop the onions"
"mezcla las especias"  →  "mix the spices"
"cocina las cebollas"  →  "cook the onions"
```

Both sides are sequences, don't have to be same length. Spanish sentence might be three words; English translation might be four. Can't do this with single RNN mapping one input token to one output token per step. Need two stages: one that *reads* Spanish, one that *writes* English.

Two-stage setup = heart of everything in this section. Let's build it.

## Two RNNs Stitched Together

Idea (published independently by Sutskever et al. and Cho et al., 2014): take two RNNs, connect through single vector.

First RNN = **encoder**. Reads Spanish input one token at a time — "corta," "las," "cebollas" — updating hidden state after each. Hidden state = encoder's running summary of everything seen so far. After last token, final hidden state captures meaning of entire input sentence. This final vector = **context vector**.

Second RNN = **decoder**. Receives context vector as starting state, generates English output one token at a time. Predicts "chop," feeds "chop" back as input, predicts "the," feeds "the" back, predicts "onions," emits end-of-sequence token.

That's it. Two RNNs, one vector between them. Architecture called **encoder-decoder** or **seq2seq** (sequence-to-sequence).

```python
import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

    def forward(self, src):
        embedded = self.embedding(src)
        # all_states: hidden state at every position (we'll need these later)
        # (hidden, cell): the final states — our "context vector"
        all_states, (hidden, cell) = self.rnn(embedded)
        return all_states, hidden, cell

class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, token, hidden, cell):
        embedded = self.embedding(token)
        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden, cell
```

Encoder reads "corta las cebollas," compresses into vector. Decoder takes vector, produces "chop the onions" one word at a time.

Trace through: encoder processes "corta" → hidden state holds representation of "corta." After "las" → state blends in "las." After "cebollas" → final hidden state (vector of 256 numbers) supposed to represent "chop the onions." Decoder starts from that vector, predicts next English word at each step.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Seq2seq: the encoder reads corta, las, cebollas; its final state of 256 numbers is the context vector; the decoder starts from it and writes chop, the, onions, end token, feeding each word back in."><title>Seq2seq: the encoder reads corta, las, cebollas; its final state of 256 numbers is the context vector; the decoder starts from it and writes chop, the, onions, end token, feeding each word back in.</title><desc>The encoder squeezes the whole Spanish input into one context vector; the decoder starts from it and writes English one word at a time.</desc>
<defs><marker id="b1002aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1002ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1002ac" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="82">encoder</text>
<text class="s" x="130" y="30" text-anchor="middle">corta</text>
<text class="s" x="230" y="30" text-anchor="middle">las</text>
<text class="s" x="330" y="30" text-anchor="middle">cebollas</text>
<path class="ln" d="M130,36 V58" marker-end="url(#b1002aa)"/>
<path class="ln" d="M230,36 V58" marker-end="url(#b1002aa)"/>
<path class="ln" d="M330,36 V58" marker-end="url(#b1002aa)"/>
<rect class="bxa" x="95" y="60" width="70" height="34" rx="5"/><text x="130" y="82" text-anchor="middle">RNN</text>
<rect class="bxa" x="195" y="60" width="70" height="34" rx="5"/><text x="230" y="82" text-anchor="middle">RNN</text>
<rect class="bxa" x="295" y="60" width="70" height="34" rx="5"/><text x="330" y="82" text-anchor="middle">RNN</text>
<path class="la" d="M165,77 H193" marker-end="url(#b1002ab)"/>
<path class="la" d="M265,77 H293" marker-end="url(#b1002ab)"/>
<path class="lw" d="M365,77 H378" marker-end="url(#b1002ac)"/>
<rect class="bxw" x="380" y="60" width="90" height="34" rx="5"/><text x="425" y="82" text-anchor="middle">context</text>
<text class="s wa" x="425" y="44" text-anchor="middle">256 numbers</text>
<path class="lw" d="M425,94 V136 H60 V187 H94" marker-end="url(#b1002ac)"/>
<text class="s m" x="240" y="128" text-anchor="middle">only this vector reaches the decoder</text>
<text class="s m" x="20" y="226">decoder</text>
<rect class="bx" x="96" y="170" width="64" height="34" rx="5"/><text x="128" y="192" text-anchor="middle">RNN</text>
<rect class="bx" x="186" y="170" width="64" height="34" rx="5"/><text x="218" y="192" text-anchor="middle">RNN</text>
<rect class="bx" x="276" y="170" width="64" height="34" rx="5"/><text x="308" y="192" text-anchor="middle">RNN</text>
<rect class="bx" x="366" y="170" width="64" height="34" rx="5"/><text x="398" y="192" text-anchor="middle">RNN</text>
<path class="ln" d="M160,187 H184" marker-end="url(#b1002aa)"/>
<path class="ln" d="M250,187 H274" marker-end="url(#b1002aa)"/>
<path class="ln" d="M340,187 H364" marker-end="url(#b1002aa)"/>
<path class="ln" d="M128,204 V226" marker-end="url(#b1002aa)"/>
<path class="ln" d="M218,204 V226" marker-end="url(#b1002aa)"/>
<path class="ln" d="M308,204 V226" marker-end="url(#b1002aa)"/>
<path class="ln" d="M398,204 V226" marker-end="url(#b1002aa)"/>
<text class="ok" x="128" y="242" text-anchor="middle">chop</text>
<text class="ok" x="218" y="242" text-anchor="middle">the</text>
<text class="ok" x="308" y="242" text-anchor="middle">onions</text>
<text class="ok" x="398" y="242" text-anchor="middle">&lt;EOS&gt;</text>
<path class="ln dash" d="M152,236 L190,207" marker-end="url(#b1002aa)"/>
<path class="ln dash" d="M236,236 L280,207" marker-end="url(#b1002aa)"/>
<path class="ln dash" d="M336,236 L370,207" marker-end="url(#b1002aa)"/>
<text class="s m" x="240" y="276" text-anchor="middle">each output word is fed back as the next input</text>
</svg>
<figcaption>The encoder squeezes the whole Spanish input into one context vector; the decoder starts from it and writes English one word at a time.</figcaption>
</figure>

Elegant. Deeply flawed.

## The Sticky-Note Bottleneck

Flaw: context vector is fixed-size. Maybe 256 dimensions. Maybe 1024. Doesn't matter — it's *fixed*.

For three-word cooking instructions, fine. 256 dims enough to represent "chop the onions." But 50-word recipe paragraph? All 50 words, relationships, which ingredients match which verbs, step order — crammed into same 256-dim vector. 200-word recipe? Same vector size.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Inputs of 3, 50 and 200 words, drawn to scale, all go into the same fixed context vector of 256 numbers."><title>Inputs of 3, 50 and 200 words, drawn to scale, all go into the same fixed context vector of 256 numbers.</title><desc>The context vector never grows: a 3-word line fits, but a 200-word recipe must squeeze into the same 256 numbers.</desc>
<defs><marker id="b1002ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1002bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Any length in, same 256 out</text>
<text class="s" x="20" y="60">3 words</text>
<rect class="bxo" x="100" y="46" width="4" height="22"/>
<text class="s" x="20" y="110">50 words</text>
<rect class="bx" x="100" y="96" width="60" height="22"/>
<text class="s" x="20" y="160">200 words</text>
<rect class="bxw" x="100" y="146" width="240" height="22"/>
<path class="ln" d="M110,57 L376,92" marker-end="url(#b1002ba)"/>
<path class="ln" d="M166,107 L376,105" marker-end="url(#b1002ba)"/>
<path class="lw" d="M346,157 L376,118" marker-end="url(#b1002bb)"/>
<rect class="bxa" x="378" y="80" width="90" height="50" rx="6"/>
<text x="423" y="102" text-anchor="middle">context</text>
<text class="s" x="423" y="120" text-anchor="middle">256 nums</text>
<text class="s ok" x="423" y="150" text-anchor="middle">fits: 3 words</text>
<text class="s m" x="240" y="200" text-anchor="middle">bar length = number of words</text>
<text class="s wa" x="240" y="222" text-anchor="middle">200 words in the same box: detail is lost</text>
</svg>
<figcaption>The context vector never grows: a 3-word line fits, but a 200-word recipe must squeeze into the same 256 numbers.</figcaption>
</figure>

When BLEU scores tanked on long sentences, easy to assume data problem — not enough long training examples. Problem is structural: one vector fundamentally not enough to represent variable-length sequence.

Analogy: someone reads full page of cooking instructions in Spanish, you recite English version. Only thing you carry = one sticky note of fixed size. Short instructions? Scribble key words, fine. Full page? Quantities, timing, specific technique for julienning vs. dicing — gone.

What you *want*: keep original Spanish text on table, glance back at relevant line while translating each part. Not all at once — just the line that matters for whatever word you're currently producing.

That's attention. But first — how we train decoder, because training has its own plot twist.

## Training the Decoder: Teacher Forcing

During inference, decoder feeds own previous prediction as input to next step. Predicts "chop" at step 1, "chop" goes into step 2. Sounds reasonable until you think about training.

Early in training, predictions are garbage. Model predicts "onions" instead of "chop." Step 2 receives "onions" as context, has to predict "the" from that — can't. Step 2 prediction garbage too. Step 3 receives that garbage. Errors cascade like dominoes. Training agonizingly slow.

Fix = **teacher forcing**. During training, ignore model's own predictions. Feed correct previous token (ground truth) at every step. Model always sees "chop" before predicting "the," always sees "the" before predicting "onions," regardless of own predictions. Like teacher correcting each step before student moves on. Convergence dramatically faster.

But teacher forcing creates subtle problem. Training = decoder always sees perfect previous tokens. Inference = sees own imperfect predictions. Model practiced translating in world where it never makes mistakes, then dropped into world where it makes mistakes constantly. This train/inference mismatch = **exposure bias**. Especially damaging for long outputs where single early error derails entire sequence.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Training with teacher forcing feeds the true words SOS, chop, the into each step even when step 1 guessed wrong. At inference the wrong guess onions is fed back and the next steps go wrong too."><title>Training with teacher forcing feeds the true words SOS, chop, the into each step even when step 1 guessed wrong. At inference the wrong guess onions is fed back and the next steps go wrong too.</title><desc>Teacher forcing always hands the decoder the right previous word; at inference one early mistake is fed back and spreads.</desc>
<defs><marker id="b1002ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1002cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1002cc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Training: feed the true word</text>
<text class="s wa" x="110" y="46" text-anchor="middle">onions ✗</text>
<text class="s ok" x="240" y="46" text-anchor="middle">the ✓</text>
<text class="s ok" x="370" y="46" text-anchor="middle">onions ✓</text>
<rect class="bx" x="70" y="54" width="80" height="34" rx="5"/><text x="110" y="76" text-anchor="middle">step 1</text>
<rect class="bx" x="200" y="54" width="80" height="34" rx="5"/><text x="240" y="76" text-anchor="middle">step 2</text>
<rect class="bx" x="330" y="54" width="80" height="34" rx="5"/><text x="370" y="76" text-anchor="middle">step 3</text>
<path class="ln" d="M110,108 V90" marker-end="url(#b1002ca)"/>
<path class="lo" d="M240,108 V90" marker-end="url(#b1002cc)"/>
<path class="lo" d="M370,108 V90" marker-end="url(#b1002cc)"/>
<text class="s" x="110" y="122" text-anchor="middle">&lt;SOS&gt;</text>
<text class="s ok" x="240" y="122" text-anchor="middle">chop</text>
<text class="s ok" x="370" y="122" text-anchor="middle">the</text>
<text class="s m" x="240" y="140" text-anchor="middle">inputs come from the true sentence</text>
<line class="gr" x1="20" y1="154" x2="460" y2="154"/>
<text class="h" x="20" y="178">Inference: feed its own guess</text>
<text class="s wa" x="110" y="202" text-anchor="middle">onions ✗</text>
<text class="s wa" x="240" y="202" text-anchor="middle">wrong ✗</text>
<text class="s wa" x="370" y="202" text-anchor="middle">wrong ✗</text>
<rect class="bx" x="70" y="210" width="80" height="34" rx="5"/><text x="110" y="232" text-anchor="middle">step 1</text>
<rect class="bx" x="200" y="210" width="80" height="34" rx="5"/><text x="240" y="232" text-anchor="middle">step 2</text>
<rect class="bx" x="330" y="210" width="80" height="34" rx="5"/><text x="370" y="232" text-anchor="middle">step 3</text>
<path class="ln" d="M110,264 V246" marker-end="url(#b1002ca)"/>
<path class="lw" d="M240,264 V246" marker-end="url(#b1002cb)"/>
<path class="lw" d="M370,264 V246" marker-end="url(#b1002cb)"/>
<text class="s" x="110" y="278" text-anchor="middle">&lt;SOS&gt;</text>
<text class="s wa" x="240" y="278" text-anchor="middle">onions</text>
<text class="s wa" x="370" y="278" text-anchor="middle">wrong</text>
<path class="lw dash" d="M142,198 H175 V274 H212" marker-end="url(#b1002cb)"/>
<path class="lw dash" d="M269,198 H305 V274 H348" marker-end="url(#b1002cb)"/>
<text class="s wa" x="240" y="302" text-anchor="middle">train and inference differ: exposure bias</text>
</svg>
<figcaption>Teacher forcing always hands the decoder the right previous word; at inference one early mistake is fed back and spreads.</figcaption>
</figure>

**Scheduled sampling** (Bengio et al., 2015) starts with 100% teacher forcing — all ground truth. As training progresses, gradually *increases* probability of feeding model's own predictions back in. By end of training, model practiced recovering from own errors. In code — coin flip at each step:

```python
import random

def train_decoder_step(decoder, encoder_hidden, target_seq,
                       teacher_forcing_ratio=0.5):
    hidden, cell = encoder_hidden
    input_token = target_seq[:, 0:1]   # start with <SOS> token
    outputs = []

    for t in range(1, target_seq.size(1)):
        prediction, hidden, cell = decoder(input_token, hidden, cell)
        outputs.append(prediction)
        # coin flip: ground truth or own prediction?
        if random.random() < teacher_forcing_ratio:
            input_token = target_seq[:, t:t+1]
        else:
            input_token = prediction.argmax(dim=-1, keepdim=True)

    return torch.stack(outputs, dim=1)
```

Ratio follows schedule — 1.0 at start (pure teacher forcing), decaying toward 0.5 or lower as model improves. Exact schedule tuned by experiment.

## Choosing Words at Inference: Beam Search and Friends

At inference, decoder produces probability distribution over entire vocabulary each step. Needs strategy for choosing which token to emit. Same trained model produces wildly different outputs depending on decoding strategy.

Most obvious: **greedy decoding** — each step pick highest-probability token. Fast but short-sighted. Word that looks best now might lead to dead end two steps later. Model 60% sure next word is "cook," 40% sure it's "prepare." Greedy picks "cook." But "prepare the spiced mixture" might be much better translation — model never explores that path.

**Beam search** keeps multiple candidates alive. Key parameter = **beam width** (*k*). Trace with k=2 on cooking example, starting from &lt;SOS> token.

Step 1: model predicts first word probabilities. "chop" = 0.6, "cook" = 0.3. Keep both — two beams. Step 2: expand each beam to all possible next words. "chop the" = 0.6 × 0.8 = 0.48, "chop a" = 0.6 × 0.1 = 0.06, "cook the" = 0.3 × 0.7 = 0.21. Three candidates total, keep top 2: "chop the" (0.48), "cook the" (0.21). Continue expanding + pruning until both beams produce end token. Highest cumulative score wins.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Beam search with width 2: SOS branches to chop 0.6 and cook 0.3. Chop the scores 0.48, chop a 0.06, cook the 0.21. The two best, chop the and cook the, are kept; chop a is pruned."><title>Beam search with width 2: SOS branches to chop 0.6 and cook 0.3. Chop the scores 0.48, chop a 0.06, cook the 0.21. The two best, chop the and cook the, are kept; chop a is pruned.</title><desc>With beam width 2, both first words stay alive; after step 2 only "chop the" (0.48) and "cook the" (0.21) survive.</desc>
<defs><marker id="b1002da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1002db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="108" width="64" height="34" rx="5"/><text x="52" y="130" text-anchor="middle">&lt;SOS&gt;</text>
<rect class="bxa" x="130" y="54" width="100" height="34" rx="5"/><text x="180" y="76" text-anchor="middle">chop 0.6</text>
<rect class="bxa" x="130" y="164" width="100" height="34" rx="5"/><text x="180" y="186" text-anchor="middle">cook 0.3</text>
<path class="ln" d="M84,118 L128,75" marker-end="url(#b1002da)"/>
<path class="ln" d="M84,132 L128,178" marker-end="url(#b1002da)"/>
<rect class="bxo" x="290" y="20" width="176" height="34" rx="5"/><text class="s" x="378" y="42" text-anchor="middle">the: 0.6×0.8 = 0.48</text>
<rect class="bx dash" x="290" y="86" width="176" height="34" rx="5"/><text class="s m" x="378" y="108" text-anchor="middle">a: 0.6×0.1 = 0.06 ✗</text>
<rect class="bxo" x="290" y="164" width="176" height="34" rx="5"/><text class="s" x="378" y="186" text-anchor="middle">the: 0.3×0.7 = 0.21</text>
<path class="lo" d="M230,66 L288,40" marker-end="url(#b1002db)"/>
<path class="ln dash" d="M230,76 L288,100" marker-end="url(#b1002da)"/>
<path class="lo" d="M230,181 H288" marker-end="url(#b1002db)"/>
<text class="s m" x="378" y="220" text-anchor="middle">… other next words</text>
<text class="s" x="180" y="24" text-anchor="middle">step 1</text>
<text class="s" x="378" y="14" text-anchor="middle">step 2</text>
<text class="s ok" x="20" y="248">keep the k = 2 best paths, drop the rest</text>
</svg>
<figcaption>With beam width 2, both first words stay alive; after step 2 only "chop the" (0.48) and "cook the" (0.21) survive.</figcaption>
</figure>

Beam search dominates when single "right" answer exists (translation). Beam width 4–10 typical. Wider beams = better translations but proportionally more compute, tend to produce repetitive "safe" text.

For diversity (story generation, dialogue, creative writing) — sampling wins. **Top-k sampling**: pick randomly from k most likely tokens. **Nucleus sampling** (top-p): pick from smallest set whose cumulative probability exceeds threshold p (typically 0.9–0.95). Adapts candidate set dynamically — confident predictions → narrow set, uncertain → wider pool. **Temperature**: sharpens/flattens distribution before sampling. Low (0.2–0.5) = more confident. High (1.0+) = more adventurous.

All decoding strategies work with any seq2seq model — with or without attention. They handle what happens *after* model produces probabilities. But probability quality depends on architecture, and vanilla seq2seq has that sticky-note bottleneck.

## Letting the Decoder Peek: Bahdanau Attention

2015: Dzmitry Bahdanau, Kyunghyun Cho, Yoshua Bengio published "Neural Machine Translation by Jointly Learning to Align and Translate." Modest title. Seismic impact.

Idea: instead of forcing decoder to work from one sticky note, let it look at full stack of encoder notes — one per input position — and decide which notes matter *right now*.

Trace with cooking example. Encoder reads "corta las cebollas," produces hidden state at each position: h₁ for "corta," h₂ for "las," h₃ for "cebollas." Original paper uses **bidirectional** encoder — reads left-to-right and right-to-left, concatenates two hidden states per position — so each hᵢ captures context from both directions. Three vectors sitting there, waiting to be consulted.

Decoder about to predict first English word. Current hidden state = s₀ (initialized from encoder). Question: which of three encoder states should it attend to?

Scoring formula looks like three random operations stitched together. But logic is clear. Want single number (score) saying "how relevant is encoder state hᵢ to what decoder is doing right now?" Bahdanau's solution — run both vectors through small neural network:

`eₜᵢ = vᵀ tanh(W₁ sₜ₋₁ + W₂ hᵢ)`

Unpacking: W₁ projects decoder state into shared space. W₂ projects encoder state into same space. Add together — hence **additive attention**. tanh squashes sum into [-1, 1]. v (learned vector) collapses result into single scalar score. Three operations, each with clear job: project, combine, score.

Compute score for every encoder position → list of scores: e₁, e₂, e₃ for three-word input. Normalize into probability distribution via softmax:

`αₜᵢ= exp(eₜᵢ) / (exp(eₜ₁) + exp(eₜ₂) + exp(eₜ₃))`

These α values = **attention weights**. Sum to 1. Tell us: "when generating current output token, pay this fraction of attention to each input position."

When generating "chop," weights might be α₁=0.85 ("corta"), α₂=0.05 ("las"), α₃=0.10 ("cebollas"). Model mostly looking at "corta" (verb) to produce English verb "chop." Makes intuitive sense.

Final step: weighted sum of encoder hidden states.

`cₜ= α₁ h₁ + α₂ h₂ + α₃ h₃`

This cₜ = **context vector for this specific decoder step**. Key insight: it's *different* at every step. When decoder predicts "the," recomputes new scores, gets new weights (maybe more spread — "las" maps to "the"), produces new context vector. When predicting "onions," attention shifts to "cebollas." Each output token gets own custom view of input.

Sticky note gone. Decoder has full Spanish text on table, glances at relevant line for each word.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.W1 = nn.Linear(decoder_dim, attention_dim, bias=False)
        self.W2 = nn.Linear(encoder_dim, attention_dim, bias=False)
        self.v = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, decoder_state, encoder_outputs):
        # decoder_state:   (batch, decoder_dim)
        # encoder_outputs: (batch, src_len, encoder_dim)

        query = self.W1(decoder_state).unsqueeze(1)   # (batch, 1, attn_dim)
        keys = self.W2(encoder_outputs)               # (batch, src_len, attn_dim)

        # additive scoring: project, combine, score
        scores = self.v(torch.tanh(query + keys))     # (batch, src_len, 1)
        scores = scores.squeeze(-1)                   # (batch, src_len)

        weights = F.softmax(scores, dim=-1)           # (batch, src_len)

        # weighted sum of encoder states
        context = torch.bmm(
            weights.unsqueeze(1), encoder_outputs
        ).squeeze(1)                                  # (batch, enc_dim)

        return context, weights
```

<figure class="dg">
<svg viewBox="0 0 480 370" role="img" aria-label="Bahdanau attention: decoder state s t-1 goes through W1, encoder states h1 to h3 go through W2, they are added, passed through tanh and v to give one score per position, softmax gives weights 0.85, 0.05, 0.10, and the weighted sum of the encoder states is the context vector c t."><title>Bahdanau attention: decoder state s t-1 goes through W1, encoder states h1 to h3 go through W2, they are added, passed through tanh and v to give one score per position, softmax gives weights 0.85, 0.05, 0.10, and the weighted sum of the encoder states is the context vector c t.</title><desc>Score every encoder state against the decoder state, turn the scores into weights with softmax, and blend the states into a fresh context vector.</desc>
<defs><marker id="b1002ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1002eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1002ec" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="90" y="30" text-anchor="middle">decoder</text>
<text class="s m" x="275" y="30" text-anchor="middle">corta</text>
<text class="s m" x="335" y="30" text-anchor="middle">las</text>
<text class="s m" x="395" y="30" text-anchor="middle">cebollas</text>
<rect class="bxa" x="40" y="40" width="100" height="34" rx="5"/><text x="90" y="62" text-anchor="middle">sₜ₋₁</text>
<rect class="bx" x="250" y="40" width="50" height="34" rx="5"/><text x="275" y="62" text-anchor="middle">h₁</text>
<rect class="bx" x="310" y="40" width="50" height="34" rx="5"/><text x="335" y="62" text-anchor="middle">h₂</text>
<rect class="bx" x="370" y="40" width="50" height="34" rx="5"/><text x="395" y="62" text-anchor="middle">h₃</text>
<path class="la" d="M90,74 V106" marker-end="url(#b1002eb)"/>
<path class="ln" d="M275,74 V90 H395 V74 M335,90 V106" marker-end="url(#b1002ea)"/>
<rect class="bxa" x="50" y="108" width="80" height="32" rx="5"/><text x="90" y="129" text-anchor="middle">× W₁</text>
<rect class="bx" x="295" y="108" width="80" height="32" rx="5"/><text x="335" y="129" text-anchor="middle">× W₂</text>
<text class="mono s m" x="90" y="158" text-anchor="middle">(batch,1,attn)</text>
<text class="mono s m" x="335" y="158" text-anchor="middle">(batch,src_len,attn)</text>
<path class="la" d="M90,164 V190 H199" marker-end="url(#b1002eb)"/>
<path class="ln" d="M335,164 V190 H231" marker-end="url(#b1002ea)"/>
<circle class="bxa" cx="215" cy="190" r="14"/><text x="215" y="195" text-anchor="middle">+</text>
<path class="la" d="M215,204 V218" marker-end="url(#b1002eb)"/>
<rect class="bxa" x="170" y="220" width="90" height="30" rx="5"/><text x="215" y="240" text-anchor="middle">tanh, v</text>
<text class="mono s m" x="215" y="266" text-anchor="middle">(batch,src_len)</text>
<path class="la" d="M260,235 H288" marker-end="url(#b1002eb)"/>
<rect class="bxa" x="290" y="220" width="90" height="30" rx="5"/><text x="335" y="240" text-anchor="middle">softmax</text>
<text class="s ac" x="20" y="240">1 score</text>
<text class="s ac" x="470" y="240" text-anchor="end">2 norm</text>
<path class="la" d="M335,250 V264" marker-end="url(#b1002eb)"/>
<line class="ln" x1="290" y1="332" x2="390" y2="332"/>
<rect class="bxa" x="294" y="289.5" width="22" height="42.5"/>
<rect class="bxa" x="329" y="329.5" width="22" height="2.5"/>
<rect class="bxa" x="364" y="327" width="22" height="5"/>
<text class="s" x="305" y="350" text-anchor="middle">0.85</text>
<text class="s" x="340" y="350" text-anchor="middle">0.05</text>
<text class="s" x="375" y="350" text-anchor="middle">0.10</text>
<text class="s m" x="340" y="282" text-anchor="middle">α for "chop"</text>
<path class="lo" d="M288,312 H190" marker-end="url(#b1002ec)"/>
<text class="s m" x="236" y="304" text-anchor="middle">Σ αᵢ hᵢ</text>
<rect class="bxo" x="40" y="294" width="148" height="36" rx="5"/><text x="114" y="317" text-anchor="middle">cₜ context</text>
<text class="s ok" x="20" y="358">3 weighted sum</text>
</svg>
<figcaption>Score every encoder state against the decoder state, turn the scores into weights with softmax, and blend the states into a fresh context vector.</figcaption>
</figure>

Important detail: Bahdanau computes attention *before* decoder RNN step. Decoder state used for scoring = sₜ₋₁ (previous step). Resulting context vector concatenated with current input embedding, fed into decoder RNN to produce sₜ. This ordering means attention influences decoder's hidden state, not other way around.

Limitation: small neural network inside scoring function has learnable parameters (W₁, W₂, v) — flexible but slow. Every decoder step requires forward pass through mini-network for every encoder position. 100-token input + 50-token output = 5,000 forward passes per sentence. People tolerated this a year, but suspected leaner way existed.

## A Faster Way to Score: Luong Attention

Later 2015: Minh-Thang Luong, Hieu Pham, Christopher Manning published "Effective Approaches to Attention-based Neural Machine Translation." Question: do we need neural network for relevance scores, or can something cheaper work?

Most popular variant replaces Bahdanau's mini-network with plain **dot product**:

`eₜᵢ = sₜᵀ hᵢ`

That's it. Multiply decoder state and encoder state element-wise, sum products. No learned parameters — dot product is free. Called **multiplicative attention** (scores from multiplying vectors, vs. Bahdanau's additive combination).

Concrete example. Decoder step 2: sₜ = [0.3, -0.5, 0.8, 0.1], encoder state for "cebollas" h₃ = [0.2, -0.4, 0.9, 0.0]. Dot product = (0.3×0.2) + (-0.5×-0.4) + (0.8×0.9) + (0.1×0.0) = 0.06 + 0.20 + 0.72 + 0.0 = 0.98. High score — decoder considers "cebollas" highly relevant. Compare h₂ for "las" scoring 0.15. After softmax, "cebollas" gets most attention weight. Same pattern: score, normalize, weighted sum.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Dot product of decoder state 0.3, -0.5, 0.8, 0.1 with h3 0.2, -0.4, 0.9, 0.0: products 0.06, 0.20, 0.72, 0.0 sum to 0.98. h2 for las scores only 0.15."><title>Dot product of decoder state 0.3, -0.5, 0.8, 0.1 with h3 0.2, -0.4, 0.9, 0.0: products 0.06, 0.20, 0.72, 0.0 sum to 0.98. h2 for las scores only 0.15.</title><desc>The dot product multiplies matching entries and adds them: 0.98 for "cebollas" beats 0.15 for "las", so softmax favours "cebollas".</desc>
<defs><marker id="b1002fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1002fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Luong dot score: sₜ · h₃</text>
<text x="20" y="57">sₜ</text>
<rect class="bxa" x="90" y="36" width="60" height="30"/><text class="mono" x="120" y="56" text-anchor="middle">0.3</text>
<rect class="bxa" x="154" y="36" width="60" height="30"/><text class="mono" x="184" y="56" text-anchor="middle">-0.5</text>
<rect class="bxa" x="218" y="36" width="60" height="30"/><text class="mono" x="248" y="56" text-anchor="middle">0.8</text>
<rect class="bxa" x="282" y="36" width="60" height="30"/><text class="mono" x="312" y="56" text-anchor="middle">0.1</text>
<text x="20" y="97">h₃</text>
<rect class="bx" x="90" y="76" width="60" height="30"/><text class="mono" x="120" y="96" text-anchor="middle">0.2</text>
<rect class="bx" x="154" y="76" width="60" height="30"/><text class="mono" x="184" y="96" text-anchor="middle">-0.4</text>
<rect class="bx" x="218" y="76" width="60" height="30"/><text class="mono" x="248" y="96" text-anchor="middle">0.9</text>
<rect class="bx" x="282" y="76" width="60" height="30"/><text class="mono" x="312" y="96" text-anchor="middle">0.0</text>
<text class="s m" x="20" y="145">multiply</text>
<rect class="bx" x="90" y="126" width="60" height="30"/><text class="mono" x="120" y="146" text-anchor="middle">0.06</text>
<rect class="bx" x="154" y="126" width="60" height="30"/><text class="mono" x="184" y="146" text-anchor="middle">0.20</text>
<rect class="bxo" x="218" y="126" width="60" height="30"/><text class="mono" x="248" y="146" text-anchor="middle">0.72</text>
<rect class="bx" x="282" y="126" width="60" height="30"/><text class="mono" x="312" y="146" text-anchor="middle">0.0</text>
<path class="ln" d="M120,108 V124 M184,108 V124 M248,108 V124 M312,108 V124"/>
<path class="lo" d="M342,141 H370" marker-end="url(#b1002fb)"/>
<rect class="bxo" x="372" y="126" width="94" height="30" rx="5"/><text x="419" y="146" text-anchor="middle">Σ = 0.98</text>
<text class="s" x="20" y="198">h₃ cebollas</text><rect class="bxa" x="110" y="186" width="196" height="16"/><text class="s" x="314" y="199">0.98</text>
<text class="s" x="20" y="226">h₂ las</text><rect class="bx" x="110" y="214" width="30" height="16"/><text class="s" x="148" y="227">0.15</text>
<text class="s m" x="466" y="226" text-anchor="end">no weights to learn</text>
</svg>
<figcaption>The dot product multiplies matching entries and adds them: 0.98 for "cebollas" beats 0.15 for "las", so softmax favours "cebollas".</figcaption>
</figure>

Luong proposed three scoring variants:

**Dot** variant (sₜᵀ hᵢ): zero extra parameters, fast + memory-efficient. Catch: requires encoder and decoder hidden dims to match — can't dot-product different-sized vectors.

**General** variant (sₜᵀ W hᵢ): learnable weight matrix W between vectors. Allows different dimensions, adds one knob — expressiveness without full Bahdanau overhead.

**Concat** variant (vᵀ tanh(W[sₜ; hᵢ])): concatenates states, runs through same architecture as Bahdanau. Equivalent expressiveness, included for completeness.

Second structural difference (easy to miss): Bahdanau computes attention *before* RNN step using previous state sₜ₋₁. Luong computes *after* RNN step using current state sₜ. Luong decoder: run RNN → get sₜ → attend over encoder → combine context with sₜ → predict. Both orderings work. Luong approach slightly more common in modern implementations because dot product scoring integrates cleanly with RNN output.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Bahdanau order: previous state, attend, RNN, new state, predict. Luong order: previous state, RNN, new state, attend, predict."><title>Bahdanau order: previous state, attend, RNN, new state, predict. Luong order: previous state, RNN, new state, attend, predict.</title><desc>Bahdanau attends before the RNN step using sₜ₋₁; Luong runs the RNN first and attends with the fresh state sₜ.</desc>
<defs><marker id="b1002ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Bahdanau: attend, then RNN</text>
<rect class="bx" x="20" y="36" width="70" height="34" rx="5"/><text x="55" y="58" text-anchor="middle">sₜ₋₁</text>
<path class="ln" d="M90,53 H110" marker-end="url(#b1002ga)"/>
<rect class="bxa" x="112" y="36" width="70" height="34" rx="5"/><text x="147" y="58" text-anchor="middle">attend</text>
<path class="ln" d="M182,53 H202" marker-end="url(#b1002ga)"/>
<rect class="bx" x="204" y="36" width="70" height="34" rx="5"/><text x="239" y="58" text-anchor="middle">RNN</text>
<path class="ln" d="M274,53 H294" marker-end="url(#b1002ga)"/>
<rect class="bx" x="296" y="36" width="70" height="34" rx="5"/><text x="331" y="58" text-anchor="middle">sₜ</text>
<path class="ln" d="M366,53 H386" marker-end="url(#b1002ga)"/>
<rect class="bxo" x="388" y="36" width="70" height="34" rx="5"/><text x="423" y="58" text-anchor="middle">predict</text>
<text class="s ac" x="193" y="90" text-anchor="middle">cₜ</text>
<text class="s m" x="20" y="112">scores with the old state sₜ₋₁</text>
<line class="gr" x1="20" y1="128" x2="460" y2="128"/>
<text class="h" x="20" y="152">Luong: RNN, then attend</text>
<rect class="bx" x="20" y="166" width="70" height="34" rx="5"/><text x="55" y="188" text-anchor="middle">sₜ₋₁</text>
<path class="ln" d="M90,183 H110" marker-end="url(#b1002ga)"/>
<rect class="bx" x="112" y="166" width="70" height="34" rx="5"/><text x="147" y="188" text-anchor="middle">RNN</text>
<path class="ln" d="M182,183 H202" marker-end="url(#b1002ga)"/>
<rect class="bx" x="204" y="166" width="70" height="34" rx="5"/><text x="239" y="188" text-anchor="middle">sₜ</text>
<path class="ln" d="M274,183 H294" marker-end="url(#b1002ga)"/>
<rect class="bxa" x="296" y="166" width="70" height="34" rx="5"/><text x="331" y="188" text-anchor="middle">attend</text>
<path class="ln" d="M366,183 H386" marker-end="url(#b1002ga)"/>
<rect class="bxo" x="388" y="166" width="70" height="34" rx="5"/><text x="423" y="188" text-anchor="middle">predict</text>
<text class="s ac" x="377" y="220" text-anchor="middle">cₜ</text>
<text class="s m" x="20" y="220">scores with the new state sₜ</text>
</svg>
<figcaption>Bahdanau attends before the RNN step using sₜ₋₁; Luong runs the RNN first and attends with the fresh state sₜ.</figcaption>
</figure>

```python
class LuongDotAttention(nn.Module):
    """Simplest Luong variant: dot-product scoring."""
    def forward(self, decoder_output, encoder_outputs):
        # decoder_output:  (batch, hidden_dim)
        # encoder_outputs: (batch, src_len, hidden_dim)

        scores = torch.bmm(
            encoder_outputs,
            decoder_output.unsqueeze(2)
        ).squeeze(2)                        # (batch, src_len)
        weights = F.softmax(scores, dim=-1)
        context = torch.bmm(
            weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)                        # (batch, hidden_dim)

        return context, weights
```

Dot product scoring = direct ancestor of Transformer. Vaswani et al. (2017) took Luong's dot product, added one tweak: dividing by √d\_k (square root of key dimension) to prevent scores growing too large in high dimensions. Lineage is direct.

Getting ahead. Step back — name the pattern both Bahdanau and Luong share.

## The Three-Step Pattern You'll See Everywhere

Every attention mechanism — Bahdanau, Luong, self-attention, cross-attention, multi-head — does exactly three things:

First: compute **score** between **query** and each **key**. Query = what you're matching. Keys = candidates you're searching. Score = "how relevant is this key to this query?" Bahdanau uses neural network. Luong uses dot product. Transformer uses scaled dot product. Different mechanisms, same purpose.

Second: **normalize** scores into weights summing to 1 via softmax. Raw scores → probability distribution. "85% interested in position 1, 5% in position 2, 10% in position 3."

Third: compute **weighted sum** of **values** using those weights. In Bahdanau/Luong, values = encoder hidden states (same as keys). In Transformer, values get own separate learned projection — more flexibility.

Score. Normalize. Aggregate. Query, key, value. That's entire machinery. Interviewer asks "what is attention?" — that's the answer. Everything else = details about where Q, K, V come from and how score is computed.

In attention built so far: **query** comes from decoder ("what should I focus on?"), **keys** and **values** from encoder ("here's what I have"). Query and key/value from different sequences = **cross-attention**. In Transformer, queries, keys, values can all come from *same* sequence.

Mathematical structure = soft hash table lookup — query finds most relevant keys, returns blend of associated values. No one fully certain why this pattern generalizes so powerfully across domains — language, vision, audio, protein structure. It works. Beautifully.

## Reading the Alignment Map

Beautiful side effect of attention: weights form matrix you can visualize.

Every decoder output token produces attention weights — one per input position. Stack all weight vectors into rows → 2D grid. Columns = input (Spanish) positions. Rows = output (English) positions. Cell intensity = how much decoder focused on that input word when generating that output word.

For "corta las cebollas" → "chop the onions," alignment matrix looks like:

```python
import numpy as np

# Rows = English output tokens, Columns = Spanish input tokens
#                 corta   las    cebollas
alignment = np.array([
    [0.88,  0.04,  0.08],    # "chop"   — focuses on "corta" (the verb)
    [0.06,  0.82,  0.12],    # "the"    — focuses on "las" (the article)
    [0.03,  0.07,  0.90],    # "onions" — focuses on "cebollas" (the noun)
])
```

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Alignment map for corta las cebollas to chop the onions: weights 0.88, 0.82 and 0.90 lie on the diagonal. Two small grids show bad patterns: all cells equal means the model gave up, one bright column means it is stuck repeating."><title>Alignment map for corta las cebollas to chop the onions: weights 0.88, 0.82 and 0.90 lie on the diagonal. Two small grids show bad patterns: all cells equal means the model gave up, one bright column means it is stuck repeating.</title><desc>Each row shows where the decoder looked for one English word; a sharp diagonal is healthy, flat rows or one bright column signal trouble.</desc>
<text class="h" x="20" y="22">Alignment map</text>
<text class="s" x="145" y="40" text-anchor="middle">corta</text>
<text class="s" x="215" y="40" text-anchor="middle">las</text>
<text class="s" x="285" y="40" text-anchor="middle">cebollas</text>
<text class="s" x="102" y="76" text-anchor="end">chop</text>
<rect class="fa" x="110" y="50" width="70" height="44" opacity="0.52"/>
<rect class="gr" x="110" y="50" width="70" height="44"/>
<text class="mono" x="145" y="77" text-anchor="middle">0.88</text>
<rect class="fa" x="180" y="50" width="70" height="44" opacity="0.10"/>
<rect class="gr" x="180" y="50" width="70" height="44"/>
<text class="mono m" x="215" y="77" text-anchor="middle">0.04</text>
<rect class="fa" x="250" y="50" width="70" height="44" opacity="0.12"/>
<rect class="gr" x="250" y="50" width="70" height="44"/>
<text class="mono m" x="285" y="77" text-anchor="middle">0.08</text>
<text class="s" x="102" y="120" text-anchor="end">the</text>
<rect class="fa" x="110" y="94" width="70" height="44" opacity="0.11"/>
<rect class="gr" x="110" y="94" width="70" height="44"/>
<text class="mono m" x="145" y="121" text-anchor="middle">0.06</text>
<rect class="fa" x="180" y="94" width="70" height="44" opacity="0.49"/>
<rect class="gr" x="180" y="94" width="70" height="44"/>
<text class="mono" x="215" y="121" text-anchor="middle">0.82</text>
<rect class="fa" x="250" y="94" width="70" height="44" opacity="0.14"/>
<rect class="gr" x="250" y="94" width="70" height="44"/>
<text class="mono m" x="285" y="121" text-anchor="middle">0.12</text>
<text class="s" x="102" y="164" text-anchor="end">onions</text>
<rect class="fa" x="110" y="138" width="70" height="44" opacity="0.10"/>
<rect class="gr" x="110" y="138" width="70" height="44"/>
<text class="mono m" x="145" y="165" text-anchor="middle">0.03</text>
<rect class="fa" x="180" y="138" width="70" height="44" opacity="0.12"/>
<rect class="gr" x="180" y="138" width="70" height="44"/>
<text class="mono m" x="215" y="165" text-anchor="middle">0.07</text>
<rect class="fa" x="250" y="138" width="70" height="44" opacity="0.53"/>
<rect class="gr" x="250" y="138" width="70" height="44"/>
<text class="mono" x="285" y="165" text-anchor="middle">0.90</text>
<text class="s m" x="215" y="202" text-anchor="middle">columns: Spanish, rows: English</text>
<text class="s ok" x="215" y="222" text-anchor="middle">sharp diagonal: alignment learned</text>
<rect class="fa" x="384" y="50" width="22" height="22" opacity="0.25"/>
<rect class="gr" x="384" y="50" width="22" height="22"/>
<rect class="fa" x="406" y="50" width="22" height="22" opacity="0.25"/>
<rect class="gr" x="406" y="50" width="22" height="22"/>
<rect class="fa" x="428" y="50" width="22" height="22" opacity="0.25"/>
<rect class="gr" x="428" y="50" width="22" height="22"/>
<rect class="fa" x="384" y="72" width="22" height="22" opacity="0.25"/>
<rect class="gr" x="384" y="72" width="22" height="22"/>
<rect class="fa" x="406" y="72" width="22" height="22" opacity="0.25"/>
<rect class="gr" x="406" y="72" width="22" height="22"/>
<rect class="fa" x="428" y="72" width="22" height="22" opacity="0.25"/>
<rect class="gr" x="428" y="72" width="22" height="22"/>
<rect class="fa" x="384" y="94" width="22" height="22" opacity="0.25"/>
<rect class="gr" x="384" y="94" width="22" height="22"/>
<rect class="fa" x="406" y="94" width="22" height="22" opacity="0.25"/>
<rect class="gr" x="406" y="94" width="22" height="22"/>
<rect class="fa" x="428" y="94" width="22" height="22" opacity="0.25"/>
<rect class="gr" x="428" y="94" width="22" height="22"/>
<text class="s wa" x="417" y="134" text-anchor="middle">uniform:</text>
<text class="s wa" x="417" y="150" text-anchor="middle">gave up</text>
<rect class="fa" x="384" y="170" width="22" height="22" opacity="0.06"/>
<rect class="gr" x="384" y="170" width="22" height="22"/>
<rect class="fa" x="406" y="170" width="22" height="22" opacity="0.50"/>
<rect class="gr" x="406" y="170" width="22" height="22"/>
<rect class="fa" x="428" y="170" width="22" height="22" opacity="0.06"/>
<rect class="gr" x="428" y="170" width="22" height="22"/>
<rect class="fa" x="384" y="192" width="22" height="22" opacity="0.06"/>
<rect class="gr" x="384" y="192" width="22" height="22"/>
<rect class="fa" x="406" y="192" width="22" height="22" opacity="0.50"/>
<rect class="gr" x="406" y="192" width="22" height="22"/>
<rect class="fa" x="428" y="192" width="22" height="22" opacity="0.06"/>
<rect class="gr" x="428" y="192" width="22" height="22"/>
<rect class="fa" x="384" y="214" width="22" height="22" opacity="0.06"/>
<rect class="gr" x="384" y="214" width="22" height="22"/>
<rect class="fa" x="406" y="214" width="22" height="22" opacity="0.50"/>
<rect class="gr" x="406" y="214" width="22" height="22"/>
<rect class="fa" x="428" y="214" width="22" height="22" opacity="0.06"/>
<rect class="gr" x="428" y="214" width="22" height="22"/>
<text class="s wa" x="417" y="254" text-anchor="middle">one column:</text>
<text class="s wa" x="417" y="270" text-anchor="middle">repeat loop</text>
<line class="gr" x1="356" y1="40" x2="356" y2="290"/>
</svg>
<figcaption>Each row shows where the decoder looked for one English word; a sharp diagonal is healthy, flat rows or one bright column signal trouble.</figcaption>
</figure>

Pattern nearly diagonal — "chop" aligns with "corta," "the" with "las," "onions" with "cebollas." Spanish/English share similar word order here, so alignment is tidy. For different word orders (English → Japanese, verb moves to end) — alignment shifts and crosses. Adjective-noun flips. SOV rearrangements. All visible in matrix.

Not decorative — genuine debugging tool. Model failing on long sentences? Plot attention. Weights collapsing toward uniform (equal attention everywhere) = model gave up on aligning. Decoder fixating on one position for many output steps = stuck in repetition loop, generating same word because it can't look away from one source token.

Quick heuristic: sharp attention (most weight on one or two source positions per output step) = model learned meaningful alignment. Fuzzy, spread-out attention = it hasn't.

## The Full Picture: Seq2Seq with Attention

Wiring everything together. Complete architecture: encoder storing hidden state at every input position, Bahdanau attention computing fresh context vector each decoder step, decoder using both context and own state to predict each output token.

```python
class Seq2SeqWithAttention(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, embed_dim,
                 hidden_dim, attn_dim):
        super().__init__()
        self.encoder = Encoder(src_vocab, embed_dim, hidden_dim)
        self.attention = BahdanauAttention(
            hidden_dim, hidden_dim, attn_dim
        )
        self.dec_embedding = nn.Embedding(tgt_vocab, embed_dim)
        self.dec_rnn = nn.LSTMCell(embed_dim + hidden_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim * 2, tgt_vocab)

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size, tgt_len = tgt.size()
        enc_outputs, hidden, cell = self.encoder(src)
        h = hidden.squeeze(0)
        c = cell.squeeze(0)

        outputs = []
        input_token = tgt[:, 0]

        for t in range(1, tgt_len):
            embedded = self.dec_embedding(input_token)

            # attention: decoder asks "what should I look at?"
            context, _ = self.attention(h, enc_outputs)
            # feed both the embedded token and context into decoder
            rnn_input = torch.cat([embedded, context], dim=1)
            h, c = self.dec_rnn(rnn_input, (h, c))

            # predict from decoder state + context
            prediction = self.output_proj(
                torch.cat([h, context], dim=1)
            )
            outputs.append(prediction)

            # teacher forcing decision
            if random.random() < teacher_forcing_ratio:
                input_token = tgt[:, t]
            else:
                input_token = prediction.argmax(dim=-1)

        return torch.stack(outputs, dim=1)
```

Difference from vanilla seq2seq concentrated in one line: attention call inside loop. Instead of starting from one compressed vector and hoping, decoder consults full encoder states every step. Difference between memorizing recipe and cooking with recipe open on counter.

On WMT translation benchmarks, this improved BLEU scores dramatically — especially for sentences longer than 20 tokens, exactly where vanilla seq2seq collapsed. Bottleneck gone.

## From Cross-Attention to Self-Attention

What attention gave us: decoder no longer relies on compressed sticky note. Has direct access to encoder's full memory through dynamic, learned lookup. Recipe stays open on counter.

Question that unlocks next revolution: what if we applied this same lookup not between two separate sequences, but within single sequence?

So far: query from decoder, keys/values from encoder. Two different sequences. But nothing about score-normalize-aggregate *requires* that. Query, keys, values can all come from same sequence.

Consider: "The chef seasoned the steak before it was served." What does "it" refer to? Human knows "it" = "steak," not "chef." Let every word attend to every other word in same sentence → representation of "it" incorporates info from "steak" regardless of distance. No recurrence needed. No hidden state threading info step by step. Direct connection.

That's **self-attention**. Each position attends to all positions, including itself. Query, key, value all from same sequence. Scoring — dot product, softmax, weighted sum — exactly same machinery built in this section.

2017: Vaswani et al. published "Attention Is All You Need," built **Transformer** entirely on self-attention, discarding recurrence. Timeline: Sutskever (2014) → encoder-decoder framework. Bahdanau (2015) → eliminated bottleneck with cross-attention. Luong (2015) → simplified scoring to dot product. Vaswani (2017) → "what if attention is all we need?" Each step consequence of one before it.

Building Transformer from scratch in next section. But hardest part — understanding what attention *does* and why it works — that's behind us.

## Recall
1. What is the sticky-note bottleneck in vanilla seq2seq?
2. What is exposure bias, and how does scheduled sampling reduce it?
3. How do Bahdanau and Luong attention score relevance?
4. What three steps does every attention mechanism do?
5. What does the alignment map tell you when debugging?

<details><summary>Answers</summary>

1. The encoder squeezes the whole input into one fixed-size context vector. Short sentences fit, but long ones lose information, so BLEU drops on long sentences.
2. With teacher forcing the decoder always sees correct previous tokens in training but its own mistakes at inference. Scheduled sampling slowly raises the chance of feeding the model's own predictions back during training.
3. Bahdanau uses a small network vᵀ tanh(W₁ sₜ₋₁ + W₂ hᵢ) (additive) before the RNN step. Luong's popular variant uses a plain dot product sₜᵀ hᵢ (multiplicative, no extra parameters) after the RNN step.
4. Score the query against each key, normalize the scores with softmax, and take the weighted sum of the values.
5. Sharp, near-diagonal weights mean the model learned alignment. Near-uniform weights mean it gave up; fixation on one source position signals a repetition loop.

</details>

## Related on BackpropBytes
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [08 NLP & Applications](../parts/08-nlp-applications.html)
