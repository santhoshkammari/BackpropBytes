# 306 — Approach lineage

**Part:** 08 NLP & Applications > Text Classification
**Status:** done
**Started:** 2026-12-22
**Method:** primary papers and docs first, each number cross-checked against a second source; a claim that could not be confirmed was dropped or softened.

## The one-sentence version

Text classification has had one interface for thirty years, text in and a label out, and four different middles: sparse counts with a linear model, a task-trained neural network, a pretrained encoder with a small head, and a prompted LLM that is not trained at all.

| Era | Middle | Who supplies the representation | Typical label regime |
|---|---|---|---|
| 1990s–2010s | TF-IDF counts + linear model | the engineer, by hand | hundreds to thousands of labels per class |
| 2014–2017 | CNN or BiLSTM trained on the task | the network, from scratch | hundreds to thousands |
| 2018–2024 | pretrained transformer encoder + head | pretraining, then a light fine-tune | tens to thousands |
| 2019–2022 | NLI or sentence-embedding adaptation | a general pretrained model, no task training | zero to a few dozen |
| 2023– | the LLM itself, prompted | none | zero, at a price per token |

The useful way to read the lineage is not "newer is better". It is **where the decision boundary comes from** and **what you have to pay to move it**.

## 1. TF-IDF and linear models

This is the era that made text classification a field, and it is still the first baseline every serious project should run.

**The features.** A document becomes a sparse vector over the vocabulary, one weight per term. Term frequency is the local signal; inverse document frequency is the global one. The tf-idf weight is their product:

```
tf-idf(t, d) = tf(t, d) * idf(t),      idf(t) = log(N / df(t))
```

The idf is Spärck Jones's "term specificity" (1972): a term that occurs in almost every document says almost nothing about which document you are looking at, and when `df(t) = N` the idf is exactly zero. Common variants use log-scaled tf, `1 + log f`, or the augmented form `0.5 + 0.5 * f / max f`, and smooth the idf to `log((1 + N) / (1 + df)) + 1` (scikit-learn's default). The vector is usually L2-normalized so document length stops mattering (scikit-learn, "Text feature extraction"; Wikipedia, "tf–idf", both agree on the formula and the variants).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="One document's term counts become TF-IDF weights: the term the appears in every document so its idf is zero and it gets weight zero, while great is rare and keeps a large weight. The weighted vector then goes into a linear model that outputs a label.">
<defs><marker id="r306a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One document: "the food was great"</text>
<text class="s m" x="20" y="52">counts in the document</text>
<rect class="bx" x="20" y="60" width="190" height="128" rx="5"/>
<text class="s m" x="34" y="82">term</text>
<text class="s m" x="120" y="82">tf</text>
<text class="s m" x="160" y="82">df</text>
<line class="gr" x1="30" y1="90" x2="200" y2="90"/>
<text class="mono s" x="34" y="110">the</text><text class="mono s" x="120" y="110">5</text><text class="mono s" x="160" y="110">1000</text>
<text class="mono s" x="34" y="136">food</text><text class="mono s" x="120" y="136">1</text><text class="mono s" x="160" y="136">100</text>
<text class="mono s" x="34" y="162">great</text><text class="mono s" x="120" y="162">2</text><text class="mono s" x="160" y="162">100</text>
<text class="s m" x="20" y="208">N = 1000 documents</text>
<path class="la" d="M214,124 H252" marker-end="url(#r306a)"/>
<text class="s ac" x="233" y="116" text-anchor="middle">x idf</text>
<text class="s m" x="270" y="52">tf-idf weights</text>
<rect class="bxa" x="270" y="60" width="190" height="128" rx="5"/>
<text class="s m" x="284" y="82">term</text>
<text class="s m" x="370" y="82">idf</text>
<text class="s m" x="414" y="82">weight</text>
<line class="gr" x1="280" y1="90" x2="450" y2="90"/>
<text class="mono s" x="284" y="110">the</text><text class="mono s" x="370" y="110">0.00</text><text class="mono s" x="414" y="110">0.00</text>
<text class="mono s" x="284" y="136">food</text><text class="mono s" x="370" y="136">2.30</text><text class="mono s" x="414" y="136">2.30</text>
<text class="mono s" x="284" y="162">great</text><text class="mono s" x="370" y="162">2.30</text><text class="mono s" x="414" y="162">3.89</text>
<text class="s wa" x="270" y="206">"the" is in every document:</text>
<text class="s wa" x="270" y="222">idf = 0</text>
<path class="la" d="M365,222 V246" marker-end="url(#r306a)"/>
<rect class="bxo" x="120" y="248" width="240" height="32" rx="5"/>
<text x="240" y="269" text-anchor="middle">linear model w · x + b</text>
<text class="s m" x="240" y="296" text-anchor="middle">argmax over classes → positive</text>
</svg>
<figcaption>IDF deletes the words every document shares, so the classifier only sees terms that can separate documents.</figcaption>
</figure>

**The model.** On top of the sparse vector, almost any linear classifier works: multinomial naive Bayes, logistic regression, or a linear SVM. Joachims (1998) made the SVM case: text has more than 10,000 features and few examples per class, SVMs maximize the margin so they are robust to that overfitting risk, and they beat the then-best tree and k-NN learners on Reuters-21578 (for example the `acq` category at about 92 F1). The pattern "sparse features + linear model" is hard to kill because training is seconds, inference is a dot product, and the weights per class are inspectable.

**The modern descendant.** fastText (Joulin et al., 2016) keeps the linear model but adds word bigrams and a small hidden layer: it is "often on par with deep learning classifiers in terms of accuracy" and trains on more than a billion words in under ten minutes on a multicore CPU, classifying half a million sentences among 312K classes in under a minute (arXiv:1607.01759). That speed is why it survived the neural wave in production systems.

**What it cannot do.** It has no word order beyond n-grams, no notion of composition, and no transfer: every task needs its own labeled data.

## 2. CNNs for text

The first neural wave kept the classifier simple but learned the features. Kim (2014) is the canonical text CNN:

- A sentence is a matrix `n × d` of word vectors (300-d word2vec trained on 100B Google News words).
- A filter of width `h` slides over `h` consecutive words and produces one feature per window; ReLU follows.
- Max-over-time pooling keeps the single strongest activation of each filter, so a filter is a learned n-gram detector and the pooled vector is its "did this pattern appear anywhere" answer.
- Multiple widths (3, 4, 5) with 100 feature maps each, dropout 0.5, an L2 constraint of 3, Adadelta, batch 50. A multichannel variant keeps one static embedding matrix and fine-tunes a second copy.
- Results: SST-2 88.1 with multichannel, SST-1 47.4, MR 81.1, TREC 92.2, on 7 sentence-level tasks (Kim 2014, EMNLP; arXiv:1408.5882).

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A five-word sentence as a 5 by 4 embedding matrix. A 3-word filter slides down it and produces a feature map with 3 values, one per window. Max pooling keeps the largest value, 0.9. Many filter widths and maps are stacked, then a softmax gives the label.">
<defs><marker id="r306b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One filter of width h = 3</text>
<text class="s m" x="118" y="42" text-anchor="middle">embedding d = 4</text>
<text class="s m" x="52" y="60" text-anchor="end">the</text>
<text class="s m" x="52" y="84" text-anchor="end">food</text>
<text class="s m" x="52" y="108" text-anchor="end">was</text>
<text class="s m" x="52" y="132" text-anchor="end">great</text>
<text class="s m" x="52" y="156" text-anchor="end">!</text>
<rect class="bx" x="64" y="44" width="108" height="120"/>
<line class="gr" x1="64" y1="68" x2="172" y2="68"/>
<line class="gr" x1="64" y1="92" x2="172" y2="92"/>
<line class="gr" x1="64" y1="116" x2="172" y2="116"/>
<line class="gr" x1="64" y1="140" x2="172" y2="140"/>
<line class="gr" x1="91" y1="44" x2="91" y2="164"/>
<line class="gr" x1="118" y1="44" x2="118" y2="164"/>
<line class="gr" x1="145" y1="44" x2="145" y2="164"/>
<rect class="la" x="64" y="68" width="108" height="72" rx="2"/>
<text class="s ac" x="118" y="184" text-anchor="middle">window of 3 words</text>
<path class="ln" d="M176,104 H196" marker-end="url(#r306b)"/>
<text class="s m" x="242" y="42" text-anchor="middle">feature map</text>
<rect class="bxa" x="200" y="44" width="84" height="24"/><text class="mono s" x="242" y="60" text-anchor="middle">0.2</text>
<rect class="bxa" x="200" y="68" width="84" height="24"/><text class="mono s" x="242" y="84" text-anchor="middle">0.9</text>
<rect class="bxa" x="200" y="92" width="84" height="24"/><text class="mono s" x="242" y="108" text-anchor="middle">0.4</text>
<text class="s m" x="242" y="136" text-anchor="middle">n - h + 1 = 3</text>
<path class="ln" d="M288,80 H330" marker-end="url(#r306b)"/>
<rect class="bxo" x="334" y="64" width="120" height="32" rx="5"/>
<text x="394" y="85" text-anchor="middle">max = 0.9</text>
<text class="s m" x="334" y="116">pool over time</text>
<line class="gr" x1="20" y1="200" x2="460" y2="200"/>
<text class="s" x="20" y="224">3 widths (3, 4, 5) x 100 maps = 300 features</text>
<text class="s" x="20" y="248">ReLU, dropout 0.5, softmax over classes</text>
<text class="s ac" x="20" y="272">SST-2 88.1 with multichannel word vectors</text>
<text class="s m" x="20" y="296">a filter is a learned n-gram detector</text>
</svg>
<figcaption>Convolution finds n-gram patterns, max pooling keeps the strongest match of each, and a softmax turns the pooled vector into a label.</figcaption>
</figure>

**Why it mattered.** It was the first strong neural baseline that needed no hand-built features, and it trained in minutes on one GPU. **Why it faded.** A CNN's receptive field is a few words wide, and pooling throws away where a pattern occurred. For sentiment that is fine; for tasks where order and long context decide, it is not.

## 3. BiLSTM sequence models

Recurrence attacks the ordering problem directly. An LSTM (Hochreiter & Schmidhuber, 1997) carries a cell state through time with input, forget and output gates, so it can keep information across a long span. A bidirectional LSTM runs one LSTM left-to-right and another right-to-left, then concatenates the two hidden states at each position:

```
h_t = [ forward_h_t ; backward_h_t ]
```

Every token now sees its whole sentence on both sides. For **tagging** (NER, POS) the hidden states go into a CRF, which enforces a valid tag sequence. Lample et al. (2016) combined BiLSTM, character-level word embeddings and a CRF and reached 90.94 F1 on English CoNLL-2003, beating the hand-engineered feature systems of the time (NAACL 2016; arXiv:1603.01360).

For **classification** the sequence is pooled (last state, max, or mean) and fed to a linear head. The bigger step was ELMo (Peters et al., 2018): pretrain a two-layer bidirectional language model, then use its internal states as contextual word features in any downstream model. The embeddings are a function of the whole sentence, so "bank" in "river bank" and "bank loan" differ, and feeding the deep internals to the task model helped six NLP problems without changing the task architecture (arXiv:1802.05365). That is the direct ancestor of BERT: the bidirectional stack is pretrained once and reused.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Four tokens fed into two LSTM chains. The forward chain runs left to right, the backward chain right to left. At each position the two hidden states are concatenated, and the concatenated vector goes to a classification head.">
<defs><marker id="r306c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Bidirectional context per token</text>
<text class="s m" x="20" y="52">backward</text>
<rect class="bx" x="40" y="62" width="58" height="30"/><text class="s" x="69" y="82" text-anchor="middle">LSTM</text>
<rect class="bx" x="120" y="62" width="58" height="30"/><text class="s" x="149" y="82" text-anchor="middle">LSTM</text>
<rect class="bx" x="200" y="62" width="58" height="30"/><text class="s" x="229" y="82" text-anchor="middle">LSTM</text>
<rect class="bx" x="280" y="62" width="58" height="30"/><text class="s" x="309" y="82" text-anchor="middle">LSTM</text>
<path class="ln" d="M278,77 H262" marker-end="url(#r306c)"/>
<path class="ln" d="M198,77 H182" marker-end="url(#r306c)"/>
<path class="ln" d="M118,77 H102" marker-end="url(#r306c)"/>
<text class="s m" x="20" y="132">forward</text>
<rect class="bxa" x="40" y="142" width="58" height="30"/><text class="s" x="69" y="162" text-anchor="middle">LSTM</text>
<rect class="bxa" x="120" y="142" width="58" height="30"/><text class="s" x="149" y="162" text-anchor="middle">LSTM</text>
<rect class="bxa" x="200" y="142" width="58" height="30"/><text class="s" x="229" y="162" text-anchor="middle">LSTM</text>
<rect class="bxa" x="280" y="142" width="58" height="30"/><text class="s" x="309" y="162" text-anchor="middle">LSTM</text>
<path class="la" d="M98,157 H116" marker-end="url(#r306c)"/>
<path class="la" d="M178,157 H196" marker-end="url(#r306c)"/>
<path class="la" d="M258,157 H276" marker-end="url(#r306c)"/>
<text class="s mono" x="40" y="200">x1</text><text class="s mono" x="120" y="200">x2</text><text class="s mono" x="200" y="200">x3</text><text class="s mono" x="280" y="200">x4</text>
<line class="gr" x1="69" y1="194" x2="69" y2="176"/>
<line class="gr" x1="149" y1="194" x2="149" y2="176"/>
<line class="gr" x1="229" y1="194" x2="229" y2="176"/>
<line class="gr" x1="309" y1="194" x2="309" y2="176"/>
<rect class="bxo" x="360" y="82" width="100" height="60" rx="5"/>
<text class="s" x="410" y="104" text-anchor="middle">concat</text>
<text class="mono s" x="410" y="124" text-anchor="middle">[h; h]</text>
<path class="lo" d="M338,96 L358,100" marker-end="url(#r306c)"/>
<path class="lo" d="M338,156 L358,124" marker-end="url(#r306c)"/>
<path class="la" d="M410,142 V170" marker-end="url(#r306c)"/>
<rect class="bxa" x="320" y="172" width="150" height="30" rx="5"/>
<text class="s" x="395" y="192" text-anchor="middle">classifier head</text>
<text class="s m" x="20" y="236">each token sees the whole sentence on both sides</text>
<text class="s m" x="20" y="258">BiLSTM-CRF + chars: 90.94 F1 on CoNLL-2003 NER (2016)</text>
</svg>
<figcaption>The two directions meet at every token; the concatenated state is what the task head sees.</figcaption>
</figure>

**Why it mattered.** It handled variable length and order, and it could share a pretrained embedding layer. **Why it faded.** Recurrence is sequential, so it is slow on GPU, and the gradient still has to travel step by step. Attention removed both limits.

## 4. BERT-based classification

BERT (Devlin et al., 2018) made the pretrained encoder the default. The model is a transformer encoder trained on masked language modeling and next-sentence prediction over unlabeled text. For classification, the final hidden state of the special `[CLS]` token is the aggregate sequence representation, and one linear layer on top of it is the whole task head:

```
[CLS] the food was great [SEP]  ->  BERT  ->  C  (768-d)  ->  W C + b  ->  logits
```

Fine-tuning updates every parameter, which is why BERT needs only "one additional output layer" per task (BERT paper, arXiv:1810.04805). BERT-base is 12 layers, hidden 768, 12 heads, 110M parameters; BERT-large is 24 layers, hidden 1024, 16 heads, 340M. On GLUE it reached 80.5, a 7.7-point absolute jump over the previous state of the art.

The practical recipe was studied by Sun et al. (2019), "How to Fine-Tune BERT for Text Classification?": longer text is cut to 512 tokens for the target task (or handled as head+tail), the learning rate matters a lot, and further pretraining on in-domain text helps. Their recipe set state of the art on eight classification datasets (arXiv:1905.05583). RoBERTa (more data, dynamic masking, no NSP) and DeBERTa (disentangled attention) then raised the ceiling without changing the "encoder + head" shape.

**Why it mattered.** One pretrained checkpoint, one small head, strong accuracy with thousands (not millions) of labels. It made "fine-tune an encoder" the default for a decade of applied NLP.

## 5. ModernBERT (2024)

ModernBERT is the 2024 refresh of the encoder line by Answer.AI and LightOn (Warner et al., arXiv:2412.13663). It keeps the BERT job (bidirectional encoder, fine-tune a head) but replaces the parts that had aged:

- **Long context:** native 8192 tokens instead of 512, trained on 2 trillion tokens. Base is 22 layers and 149M parameters; large is 28 layers and 395M.
- **RoPE** instead of learned absolute position embeddings, with theta raised to 160,000 during the long-context phase.
- **Alternating attention:** every third layer is global; the rest use a 128-token sliding window. That is what makes 8k affordable.
- **Efficiency plumbing:** FlashAttention 2/3, unpadding (concatenate the batch into one sequence, worth 10–20% over other unpadding implementations), GeGLU.
- **Training schedule:** 1.7T tokens at 1024 length, then 300B tokens at 8192 to extend the context.

The speed claims need care, because the comparison baseline changes the answer:

| Setting | ModernBERT vs baseline |
|---|---|
| 8192-token inference | almost 2x faster than previous models (paper) |
| Against DeBERTa, mixed-length inputs | 2x faster, up to 4x (Hugging Face blog) |
| Long context against NomicBERT / GTE-en-MLM | nearly 3x faster (Hugging Face blog) |
| Fixed 512-token inputs | slower than original BERT and RoBERTa (paper's throughput table: BERT 180.4 vs ModernBERT 148.1 thousand tokens/s) |

So "2–4x faster" is true for the long and mixed-length regime that made DeBERTa-style encoders expensive; it is not a blanket claim against BERT at 512 tokens. Quality-wise, the HF blog reports it is the first base-size model to beat DeBERTaV3 on GLUE while using less than a fifth of its memory.

**Drop-in:** it keeps the encoder interface (`AutoModel` with a sequence-output `last_hidden_state`), so a classifier head trained against BERT ports to ModernBERT by swapping the backbone. The paper's own framing is a Pareto improvement for retrieval and classification at production scale.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Two attention patterns over sixteen tokens. In a global layer every token can attend to every other token. In a local layer a token only attends to neighbours inside a 128-token sliding window. Alternating the two keeps the cost of an 8192-token input low.">
<defs><marker id="r306d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Alternating attention keeps 8k affordable</text>
<rect class="bx" x="40" y="64" width="24" height="20"/><rect class="bx" x="64" y="64" width="24" height="20"/><rect class="bx" x="88" y="64" width="24" height="20"/><rect class="bx" x="112" y="64" width="24" height="20"/><rect class="bx" x="136" y="64" width="24" height="20"/><rect class="bx" x="160" y="64" width="24" height="20"/><rect class="bx" x="184" y="64" width="24" height="20"/><rect class="bx" x="208" y="64" width="24" height="20"/><rect class="bx" x="232" y="64" width="24" height="20"/><rect class="bx" x="256" y="64" width="24" height="20"/><rect class="bx" x="280" y="64" width="24" height="20"/><rect class="bx" x="304" y="64" width="24" height="20"/><rect class="bx" x="328" y="64" width="24" height="20"/><rect class="bx" x="352" y="64" width="24" height="20"/><rect class="bx" x="376" y="64" width="24" height="20"/><rect class="bx" x="400" y="64" width="24" height="20"/>
<path class="la" d="M52,60 V36 H412 V60" marker-end="url(#r306d)"/>
<text class="s m" x="20" y="108">global layer (every 3rd): every token sees every token</text>
<text class="s m" x="20" y="136">local layer (sliding window = 128)</text>
<rect class="bx" x="40" y="148" width="24" height="20"/><rect class="bx" x="64" y="148" width="24" height="20"/><rect class="bx" x="88" y="148" width="24" height="20"/><rect class="bx" x="112" y="148" width="24" height="20"/><rect class="bxa" x="136" y="148" width="24" height="20"/><rect class="bxa" x="160" y="148" width="24" height="20"/><rect class="bxa" x="184" y="148" width="24" height="20"/><rect class="bxa" x="208" y="148" width="24" height="20"/><rect class="bxa" x="232" y="148" width="24" height="20"/><rect class="bx" x="256" y="148" width="24" height="20"/><rect class="bx" x="280" y="148" width="24" height="20"/><rect class="bx" x="304" y="148" width="24" height="20"/><rect class="bx" x="328" y="148" width="24" height="20"/><rect class="bx" x="352" y="148" width="24" height="20"/><rect class="bx" x="376" y="148" width="24" height="20"/><rect class="bx" x="400" y="148" width="24" height="20"/>
<rect class="la" x="136" y="148" width="120" height="20" rx="2"/>
<path class="la" d="M196,172 V190 H148" marker-end="url(#r306d)"/>
<path class="la" d="M196,172 V190 H244" marker-end="url(#r306d)"/>
<text class="s ac" x="196" y="210" text-anchor="middle">only neighbours</text>
<line class="gr" x1="20" y1="228" x2="460" y2="228"/>
<text class="s" x="20" y="252">RoPE + FlashAttention + unpadding</text>
<text class="s" x="20" y="274">8192 tokens, 149M / 395M params, 2T training tokens</text>
<text class="s m" x="20" y="296">2x DeBERTa, up to 4x on mixed lengths</text>
</svg>
<figcaption>Most layers look only at a local window; every third layer lets information cross the whole 8k sequence.</figcaption>
</figure>

## 6. Zero-shot via NLI

The first "no labels at all" method did not train a classifier. It borrowed an entailment model. Yin et al. (2019) turned each label into a hypothesis and the text into a premise: if the text entails "the text is about sports", then `sports` is a plausible label. Formally, for label `y`:

```
score(y) = P(entailment | premise = text, hypothesis = template(y))
label = argmax_y score(y)
```

The Hugging Face zero-shot pipeline does exactly this: it pairs the text with `"This example is {label}."` for every candidate label, runs an NLI model, and takes the entailment logit as the label score (transformers `zero_shot_classification.py`; default model family BART-MNLI). Yin et al. benchmarked the formulation across topic, emotion and situation labels and argued it unifies aspects that had been evaluated separately (EMNLP 2019; arXiv:1909.00161).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="One text is paired with three hypotheses, one per candidate label. An NLI model scores each pair for entailment: food 0.91, service 0.06, price 0.03. The highest score wins. No task training data is used.">
<defs><marker id="r306e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Labels become hypotheses</text>
<rect class="bxa" x="20" y="38" width="220" height="34" rx="5"/>
<text class="s" x="130" y="59" text-anchor="middle">text: the food was great</text>
<text class="s m" x="20" y="96">one pair per candidate label</text>
<rect class="bx" x="20" y="108" width="220" height="28"/><text class="s" x="30" y="127">This example is food.</text>
<rect class="bx" x="20" y="152" width="220" height="28"/><text class="s" x="30" y="171">This example is service.</text>
<rect class="bx" x="20" y="196" width="220" height="28"/><text class="s" x="30" y="215">This example is price.</text>
<path class="ln" d="M130,72 V104" marker-end="url(#r306e)"/>
<path class="ln" d="M130,72 V148" marker-end="url(#r306e)"/>
<path class="ln" d="M130,72 V192" marker-end="url(#r306e)"/>
<rect class="bx" x="270" y="108" width="72" height="28"/><text class="s" x="306" y="127" text-anchor="middle">NLI</text>
<rect class="bx" x="270" y="152" width="72" height="28"/><text class="s" x="306" y="171" text-anchor="middle">NLI</text>
<rect class="bx" x="270" y="196" width="72" height="28"/><text class="s" x="306" y="215" text-anchor="middle">NLI</text>
<path class="ln" d="M244,122 H266" marker-end="url(#r306e)"/>
<path class="ln" d="M244,166 H266" marker-end="url(#r306e)"/>
<path class="ln" d="M244,210 H266" marker-end="url(#r306e)"/>
<rect class="bxo" x="364" y="108" width="96" height="28"/><text class="mono s" x="412" y="127" text-anchor="middle">0.91</text>
<rect class="bx" x="364" y="152" width="96" height="28"/><text class="mono s" x="412" y="171" text-anchor="middle">0.06</text>
<rect class="bx" x="364" y="196" width="96" height="28"/><text class="mono s" x="412" y="215" text-anchor="middle">0.03</text>
<path class="ln" d="M346,122 H360" marker-end="url(#r306e)"/>
<path class="ln" d="M346,166 H360" marker-end="url(#r306e)"/>
<path class="ln" d="M346,210 H360" marker-end="url(#r306e)"/>
<text class="s m" x="364" y="96">P(entailment)</text>
<line class="gr" x1="20" y1="242" x2="460" y2="242"/>
<text class="s" x="20" y="266">no task data; one forward pass per label</text>
<text class="s m" x="20" y="288">label wording is the prompt, so it matters</text>
</svg>
<figcaption>Each candidate label is a yes/no entailment question; the label with the highest entailment probability wins.</figcaption>
</figure>

**Why it mattered.** Zero labels, arbitrary label sets, one model. **Where it breaks.** The label string is the whole interface: synonyms, vague names, or 100 near-identical labels make the entailment scores unreliable, and it costs one forward pass per label.

## 7. Few-shot with SetFit

If you have a handful of labels per class, SetFit (Tunstall et al., 2022) is the cheap adaptation. Two stages:

1. **Contrastive fine-tuning.** From the few labeled examples, build positive pairs (same class) and negative pairs (different class), and fine-tune a Sentence Transformer with a Siamese contrastive loss.
2. **Head training.** Encode every example once with the tuned encoder, then train a simple classifier (logistic regression) on those embeddings.

There are no prompts and no verbalizers, the two things that made PET-style few-shot learning fragile and model-hungry. The paper reports that SetFit is comparable to PEFT and PET while being an order of magnitude faster to train (arXiv:2209.11055).

Concrete numbers, all from the paper and the Hugging Face blog:

- 8 labeled examples per class on Customer Reviews: competitive with fine-tuning RoBERTa-large on the full 3k-example training set.
- RAFT leaderboard: SetFit-RoBERTa 71.3 (355M parameters) vs GPT-3 62.7 (175B), PET 69.6 (235M), T-Few 75.8 (11B), and human baseline 73.5.
- Training on 8 examples: about 30 seconds on one V100, about $0.025.
- FastFit (2024) is the many-class successor: on its 50–150-class benchmark it averages 88.6 accuracy at 5 shots, where Llama-2-70B-chat scores 59.0 and Mistral-7B 59.6 (arXiv:2404.12365).

**Where it fits.** A few labels per class, a CPU or one small GPU, and a need for a small fast model. It does not help when you truly have zero labels, and the contrastive stage can be unstable with very few pairs.

## 8. Prompted LLM classification (2023–)

GPT-3 (Brown et al., 2020) showed that a decoder can do tasks from instructions and a few demonstrations, with no gradient updates. From 2023, instruction-tuned chat models made that a normal engineering option: put the task, the label set and optional examples in the prompt, constrain the output to the labels, parse.

**The real strengths.** No training data at all; label definitions can be long and nuanced; changing the label set is a prompt edit; the model can explain or handle odd inputs. On easy, high-signal tasks it is competitive: on IMDB, GPT-4o few-shot scores 96.16 macro-F1 against RoBERTa's 94.84 (arXiv:2602.06370).

**The real weaknesses.** Cost, latency, and fine-grained accuracy.

- On 50–150-class sets, prompted LLMs trail fine-tuned encoders by a lot: 76.7 for Flan-XXL and 59.0 for Llama-2-70B-chat against 88.6 for FastFit. That is roughly 10 points for the strongest LLM and 25–30 for mid-size ones (arXiv:2404.12365).
- On SST-2, GPT-4o zero-shot scores 87.00 against BERT's 94.42 (about 7 points), and on 4-class AG News 87.93 against 94.43. On 14-class DBpedia, 96.12 against 99.40 (arXiv:2602.06370).
- Cost: on SST-2 the best encoder's p50 latency is 234–622 ms, and at scale the encoder is about two orders of magnitude cheaper than an LLM API. The same study lists GPT-4o at $2.50/$10 per million input/output tokens and Claude Sonnet 4.5 at $3/$15.
- A broad comparative review reaches the same conclusion: decoder-only models "appear to lag behind fine-tuned language models when sufficient training data is available", and how much data is needed to flip that is task-dependent (Scherp et al., arXiv:2204.03954).

So the honest summary is not "LLMs replaced classifiers". It is: **LLMs win when labels are zero, the task is easy or needs world knowledge, and volume is low; fine-tuned encoders win when labels exist, the label set is fine-grained, and volume is high.** The 10–25 point gap is a range across models and label sets, not a law.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two accuracy panels. On the 50 to 150 class few-shot benchmark, FastFit scores 88.6, Flan-XXL 76.7 and Llama-2-70B 59.0. On binary IMDB sentiment, RoBERTa scores 94.8 and GPT-4o few-shot 96.2. Fine-tuned encoders win clearly on many fine-grained labels; the LLM edges ahead on the easy binary task.">
<text class="h" x="20" y="20">Accuracy, same axis (0–100)</text>
<text class="s m" x="20" y="44">50–150 classes, 5-shot</text>
<text class="s" x="116" y="66" text-anchor="end">FastFit</text>
<rect class="bxo" x="124" y="52" width="266" height="18"/>
<text class="mono s" x="398" y="66">88.6</text>
<text class="s" x="116" y="90" text-anchor="end">Flan-XXL</text>
<rect class="bxa" x="124" y="76" width="230" height="18"/>
<text class="mono s" x="362" y="90">76.7</text>
<text class="s" x="116" y="114" text-anchor="end">Llama-2-70B</text>
<rect class="bxa" x="124" y="100" width="177" height="18"/>
<text class="mono s" x="309" y="114">59.0</text>
<text class="s m" x="20" y="152">IMDB, binary sentiment</text>
<text class="s" x="116" y="174" text-anchor="end">RoBERTa</text>
<rect class="bxo" x="124" y="160" width="284" height="18"/>
<text class="mono s" x="416" y="174">94.8</text>
<text class="s" x="116" y="198" text-anchor="end">GPT-4o FS</text>
<rect class="bxa" x="124" y="184" width="289" height="18"/>
<text class="mono s" x="421" y="198">96.2</text>
<line class="gr" x1="124" y1="36" x2="124" y2="220"/>
<line class="gr" x1="274" y1="36" x2="274" y2="220"/>
<line class="gr" x1="424" y1="36" x2="424" y2="220"/>
<text class="s m" x="124" y="238" text-anchor="middle">0</text>
<text class="s m" x="274" y="238" text-anchor="middle">50</text>
<text class="s m" x="424" y="238" text-anchor="middle">100</text>
<text class="s m" x="20" y="264">green = fine-tuned encoder, blue = prompted LLM</text>
</svg>
<figcaption>The gap depends on the label set: double digits on many fine-grained classes, near zero or reversed on easy binary sentiment.</figcaption>
</figure>

## 9. What actually changed

1. **Features moved from people to networks.** TF-IDF was designed; n-grams were designed; then the network learned them.
2. **The pretraining moved from the task to the corpus.** BERT stopped training the language understanding from scratch for every task.
3. **The head shrank.** From a full classifier to a linear layer on `[CLS]` to a prompt.
4. **The cost curve inverted.** Linear models are nearly free, encoders are cheap, LLMs are metered per token.

A practical decision table:

| You have | First try | Because |
|---|---|---|
| any data at all | TF-IDF + linear | minutes to train, hard to beat, gives a floor |
| 0 labels, clear label names | zero-shot NLI | no training, one pass per label |
| 0 labels, labels need world knowledge | prompted LLM | can read long label definitions |
| 8–64 per class | SetFit | 30 seconds on a V100, beats GPT-3 on RAFT |
| 100s–1000s per class, high volume | fine-tune ModernBERT | 8k context, cheap batched inference |
| low volume, messy label definitions | prompted LLM | no training, easy to change |

## 10. Sources

- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, arXiv:1810.04805.
- Kim, *Convolutional Neural Networks for Sentence Classification*, EMNLP 2014, arXiv:1408.5882 / https://aclanthology.org/D14-1181/.
- Lample et al., *Neural Architectures for Named Entity Recognition*, NAACL 2016, https://aclanthology.org/N16-1030/.
- Peters et al., *Deep contextualized word representations* (ELMo), arXiv:1802.05365.
- Joachims, *Text Categorization with Support Vector Machines: Learning with Many Relevant Features*, ECML 1998, https://www.cs.cornell.edu/people/tj/publications/joachims_98a.pdf.
- Joulin et al., *Bag of Tricks for Efficient Text Classification* (fastText), arXiv:1607.01759.
- Salton & Buckley, *Term-weighting approaches in automatic text retrieval*, Information Processing & Management 24(5), 1988; Spärck Jones, *A Statistical Interpretation of Term Specificity and Its Application in Retrieval*, Journal of Documentation, 1972.
- scikit-learn, *Text feature extraction*, https://scikit-learn.org/stable/modules/feature_extraction.html.
- Yin et al., *Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach*, EMNLP 2019, arXiv:1909.00161.
- Tunstall et al., *Efficient Few-Shot Learning Without Prompts* (SetFit), arXiv:2209.11055; Hugging Face blog, https://huggingface.co/blog/setfit.
- Warner et al., *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder...* (ModernBERT), arXiv:2412.13663; Hugging Face blog, https://huggingface.co/blog/modernbert.
- Sun et al., *How to Fine-Tune BERT for Text Classification?*, arXiv:1905.05583.
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3), arXiv:2005.14165.
- *Cost-Aware Model Selection for Text Classification: Multi-Objective Trade-offs Between Fine-Tuned Encoders and LLM Prompting in Production*, arXiv:2602.06370.
- *When LLMs are Unfit Use FastFit: Fast and Effective Text Classification with Many Classes*, arXiv:2404.12365.
- Scherp et al., *Are We Really Making Much Progress in Text Classification? A Comparative Review*, arXiv:2204.03954.
- Hugging Face Transformers, zero-shot classification pipeline source, `src/transformers/pipelines/zero_shot_classification.py`.
