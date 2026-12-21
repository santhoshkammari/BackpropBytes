# Summarization: pruning vs. rewriting

Summarization takes one or more documents and returns a shorter text that keeps what matters.
There are two ways to make it shorter:

- **Pruning (extractive):** pick units that already exist in the source (sentences, spans) and drop the rest.
- **Rewriting (abstractive):** generate new text, which may copy source words, paraphrase them, compress them, or fuse several sentences into one.

Almost every design choice in a summarizer follows from which side of that line it sits on, and so does every failure mode.

## 1. What the task is

Given a document `D = d1 ... dn` (or a set of documents), produce a summary `S` with `|S| << |D|` that is:

- **Salient** - it covers the important information, not just the first thing said.
- **Faithful** - every claim in `S` is supported by `D` (also called factual consistency).
- **Coherent and fluent** - it reads as one text, not a bag of sentences.

The compression ratio `|D| / |S|` varies a lot by setting: news highlights are roughly 10 to 20 times shorter than the article, while "extreme" summarization (XSum) is closer to 20 times shorter with a one-sentence output. Two other axes matter:

- **Single-document vs. multi-document** - the latter must merge overlapping and sometimes contradictory sources.
- **Generic vs. query-focused** - the latter summarizes for a particular question, which changes what "salient" means.

Any summarizer makes two decisions, whether or not it names them: **content selection** (which facts or units to keep) and **surface realization** (copy them, reorder them, or rewrite them). Extractive systems only do the first; abstractive systems do both, and the second is where hallucination enters.

## 2. Extractive summarization: pruning

An extractive system scores source units and returns the top ones, usually in their original order.

**The baseline is strong.** Lead-3, the first three sentences, is a real competitive baseline on CNN/DailyMail because news articles put the main point up front. Any extractive model that does not clearly beat it is not doing much.

**Classical scoring.** Early systems score sentences independently:

- TF-IDF or word overlap with the document centroid.
- Position, length, and title similarity as features.
- **TextRank** (Mihalcea and Tarau, 2004): build a graph whose nodes are sentences and whose edges are content-overlap similarities, run PageRank with damping factor 0.85, and take the top-ranked sentences. It is unsupervised and language-agnostic.
- **LexRank** (Erkan and Radev, 2004): the same idea with cosine similarity, a threshold to sparsify the graph, and eigenvector centrality via power iteration. Sentences that are similar to many other sentences get high centrality.
- **MMR** (maximal marginal relevance) adds a redundancy penalty: each new sentence must be relevant to the document but dissimilar to what was already picked.

**Neural extractive.** Encode sentences with a hierarchical RNN or a Transformer, then classify each sentence as included or not, using labels from an oracle that greedily selects sentences to maximize ROUGE. SummaRuNNer (Nallapati et al., 2017) is a two-level RNN over words and sentences. BERTSum (Liu and Lapata, 2019) replaces the encoder with BERT and adds an inter-sentence Transformer so sentences can see each other before classification. Pointer-generator networks are a hybrid: they can copy source tokens but also generate, so they sit between the two families.

**Why pruning is attractive:**

- If the output is copied verbatim, it cannot invent facts. Faithfulness is nearly free.
- Fast and cheap: scoring sentences is far cheaper than generating tokens.
- Easy to attribute every sentence to a source span.
- Works in low-resource domains because the model only has to rank.

**Why it breaks:**

- **Redundancy** - news repeats itself, and independent scoring picks the same point three times.
- **Incoherence** - adjacent selected sentences may not connect; pronouns point at dropped sentences.
- **Low compression** - the unit is a whole sentence, so the summary cannot be much shorter than the selected sentences.
- **No paraphrase or fusion** - it cannot merge "The board rejected the offer" and "The price was too low" into one sentence.
- **It fails when references are rewritten.** XSum's references are single abstractive sentences. Even perfect sentence selection has a low ROUGE ceiling there because the reference shares little exact wording with any one source sentence.

The oracle ceiling is the honest way to see this: measure the best possible extractive summary under your metric. If the ceiling is low, the problem is the pruning, not the ranker.

## 3. Abstractive summarization: rewriting

Abstractive systems generate the summary token by token. The lineage is:

1. **Seq2seq with attention** (RNN encoder-decoder). The encoder reads the document, the decoder attends over it and emits words.
2. **Pointer-generator with coverage** (See et al., 2017). A copy mechanism lets the decoder copy source tokens (useful for names and numbers), and a coverage vector tracks what has been attended so the model stops repeating itself.
3. **Pretrained encoder-decoders:**
   - **T5** treats every task as text-to-text and is pretrained with span corruption.
   - **BART** is a denoising autoencoder: corrupt the document with an arbitrary noising function (masking, deletion, infilling, sentence shuffling) and learn to reconstruct it.
   - **PEGASUS** is built for summarization. It removes whole important sentences from the input and generates them together as one output sequence (gap-sentence generation, GSG). The paper reports state of the art on all 12 downstream summarization datasets it tested and strong low-resource results (6 datasets with only 1000 examples).
4. **Instruction-tuned LLMs and long-context models.** Today a general model with a good prompt, or a chunked pipeline around it, is the default production choice.

Numbers make the trade-off concrete. CNN/DailyMail and XSum, ROUGE-1/2/L:

| System | CNN/DM | XSum |
|---|---|---|
| Pointer-generator + coverage | 39.53 / 17.28 / 36.38 | 28.10 / 8.02 / 21.72 |
| BART | 44.16 / 21.28 / 40.90 | 45.14 / 22.27 / 37.25 |
| PEGASUS | 44.17 / 21.47 / 41.11 | 47.21 / 24.56 / 39.25 |

Read the XSum column: the copy-heavy model drops to 28 ROUGE-1 while BART and PEGASUS reach 45 and 47. On CNN/DM, where highlights are often lifted from the article, the gap is only about 4.6 points. **The more the reference rewrites, the more rewriting wins.**

Abstractive failure modes:

- **Hallucination** - content that is not in the source (Section 8).
- **Omission** - dropping the one number that mattered.
- **Repetition** - loops, especially with beam search; coverage and truncation tricks help.
- **Length and style drift** - models copy the length distribution of their training references.
- **Unstable decoding** - sampling changes the summary, which makes evaluation noisy.

## 4. Long document handling

Self-attention is quadratic in sequence length: `O(n^2)` time and memory. Three families of fixes:

- **Sparse attention.** Longformer (Beltagy et al., 2020) combines a sliding-window local attention, dilated windows, and global attention on a few chosen tokens, so cost grows linearly with `n`. BigBird (Zaheer et al., 2020) mixes window, random, and global attention, also linear, and shows the sparse pattern keeps the theoretical properties of full attention (universal approximation, Turing completeness). LED pairs a Longformer encoder with a decoder so one pass can read about 16k tokens.
- **Hierarchical or chunked encoding.** Encode chunks, then summarize the summaries (Section 5).
- **Retrieval over the document.** Select the relevant passages first and summarize only them.

One warning matters more than the architecture: **fitting in the context is not the same as using it.** "Lost in the Middle" (Liu et al., 2023) shows that accuracy is highest when the evidence is at the beginning or the end of the context and drops when it is in the middle, even for models built for long context. A long-context summarizer can silently ignore the middle third of a report. Chunking with explicit section boundaries, or a retrieval step, often beats simply stuffing more tokens in.

## 5. Chunking strategies

When the document does not fit (or fits but is used badly), you split it and combine the pieces.

| Strategy | How it works | Strength | Weakness |
|---|---|---|---|
| **Stuff** | Put every chunk in one prompt | Best global view; no information loss between calls | Overflows or degrades on long input; cost grows with the square of length |
| **Map-reduce** | Summarize each chunk independently, then summarize the summaries | Parallel, cheap, scales to any length | Loses cross-chunk context and global structure; repeats points; the reduce step sees only summaries |
| **Refine** | Summarize chunk 1, then feed that summary plus chunk 2, and so on | Carries context forward; good for narrative | Sequential and slow; drifts or forgets early chunks; later chunks dominate |
| **Hierarchical (recursive)** | Map-reduce over a tree, log passes | Good compromise for very long inputs | More calls; errors compound at each level |

Practical rules:

- Overlap chunks by 10 to 20 percent so a sentence split across the boundary survives.
- Keep headings with their section, and tell the map step which section it is in.
- Deduplicate in the reduce step; ask for a fixed set of fields (who, what, numbers, decisions).
- Keep source spans (chunk id, offsets) for every generated sentence so the final text can be attributed and checked.
- Prefer refine when order and argument structure matter (legal, narrative); map-reduce when the document is a set of independent items (reports, tickets, transcripts).

## 6. Evaluation methods

**ROUGE** (Lin, 2004) is still the default. It measures overlap with one or more references:

- `ROUGE-N`: n-gram recall, matching n-grams divided by reference n-grams.
- `ROUGE-L`: longest common subsequence, turned into precision, recall, and F.
- `ROUGE-W`: weighted LCS, rewarding consecutive matches.
- `ROUGE-S` / `ROUGE-SU`: skip-bigram (and skip-bigram plus unigram) overlap.

Scores are between 0 and 1 and are usually reported as percentages. ROUGE is cheap and reproducible, but it only sees surface overlap: it rewards copying, punishes valid paraphrase, and says nothing about whether the summary is true. A summary can score high by copying a wrong sentence.

**Embedding metrics.** BERTScore (Zhang et al., 2020) matches tokens by cosine similarity of contextual embeddings instead of exact string match, then reports precision, recall, and F1. It correlates better with human judgement, especially for paraphrase, but a fluent, wrong summary can still score well.

**Consistency metrics.** Entailment-based checks ask whether the summary is entailed by the document. SummaC (Laban et al., 2022) splits the document into sentences, scores summary-document sentence pairs with an NLI model, and aggregates. SummaCConv reaches 74.4 percent balanced accuracy on six inconsistency datasets, about 5 points over prior work. This is the family that catches hallucination, which ROUGE cannot.

**LLM judges.** G-Eval (Liu et al., 2023) prompts a strong model with a definition and chain-of-thought steps, then scores with probability-weighted tokens. It correlates better with humans than earlier automatic metrics, but it costs money, is nondeterministic, and has known biases (position, verbosity, self-preference).

**Human evaluation** remains the gold standard: fluency, coherence, relevance, and consistency/faithfulness, often on a 1-5 scale (the SummEval dimensions) or by pairwise comparison. It is expensive, slow, and has low inter-annotator agreement, which is why papers report it alongside ROUGE.

The practical rule: pick the metric that matches the question. ROUGE for "did it cover the reference", BERTScore for "is it semantically close", entailment for "is it supported", and humans for "is it actually good".

## 7. End-to-end implementation

A production summarizer is a pipeline, not a model call:

1. **Parse and clean.** PDF or HTML to text, keeping headings, lists, and tables. Tables are usually the part that gets lost, and they often hold the numbers.
2. **Segment.** Split into sections, then chunks of about 2k to 4k tokens with overlap. Count tokens with the real tokenizer.
3. **Map.** Summarize each chunk with a prompt that states the audience, the length target, and what must be kept (decisions, numbers, names, dates). Ask for bullet points, not prose, to make the reduce step easier.
4. **Reduce.** Merge the partial summaries, deduplicate, and compress to the target length. Keep the source chunk id next to each bullet.
5. **Verify.** For each summary sentence, check entailment against its source chunk (SummaC-style) and flag unsupported sentences. Drop or mark them; never silently keep them.
6. **Evaluate.** ROUGE or BERTScore against a small reference set as a regression test, an LLM judge for quality, and a human spot-check on a sample.
7. **Serve.** Cache by document hash, stream the reduce step, log the prompt version, and keep the source spans for attribution.

A minimal core:

```python
def summarize(doc, ask, budget=3000, depth=0):
    chunks = split(doc, budget)                  # overlap ~15%
    if len(chunks) == 1 or depth > 4:
        return ask(doc, "Summarize. Keep numbers, names, decisions.")
    parts = [ask(c, "Summarize this part as bullets.") for c in chunks]  # map
    return summarize("\n".join(parts), ask, budget, depth + 1)           # reduce
```

The recursion is the whole idea: map in parallel, reduce until it fits. The verification step (5) is what separates a demo from something you can send to a manager.

## 8. Remaining challenges

- **Faithfulness.** Abstractive models hallucinate. Maynez et al. (2020) distinguish **intrinsic** hallucination (the summary misrepresents the source) from **extrinsic** (the summary adds information not in the source, which may still be true). In their human study only 26.9 percent of the best model's (BERT S2S) summaries were judged faithful, and even the best system had extrinsic hallucination in the majority of cases. Pretraining helps, but does not solve it.
- **Evaluation.** No automatic metric agrees with humans across datasets and systems. The Re-evaluating Evaluation paper (Fabbri et al., 2021) shows conclusions from older datasets do not transfer to modern systems, yet ROUGE remains the standard after 20 years.
- **Long context.** Quadratic cost is partly solved by sparse attention, but effective use of the middle of a long context is not (Lost in the Middle). Nominal context length is a marketing number; measure accuracy by position.
- **Salience is subjective.** One reference is one of many valid summaries. Coverage and compression trade off, and different readers want different things.
- **Domain shift.** Legal, medical, and financial documents are long, full of entities and numbers, and high-stakes. A model tuned on news can be confidently wrong there.
- **Multi-document summarization.** Sources repeat, disagree, and update each other; the system must merge and attribute, not just concatenate.
- **Cost and privacy.** Summarizing a whole corpus is expensive, and the documents are often confidential; chunking sends many calls, and every call is a place where data can leak.
- **Bias.** A summarizer decides whose words survive. Extractive methods tend to keep the loudest, most repeated sentences; abstractive methods can smooth away minority views.

## References

- Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries.
- Mihalcea, R. and Tarau, P. (2004). TextRank: Bringing Order into Texts.
- Erkan, G. and Radev, D. (2004). LexRank: Graph-based Lexical Centrality as Salience in Text Summarization.
- Nallapati, R. et al. (2016). Abstractive Text Summarization using Sequence-to-sequence RNNs and Beyond (CNN/DailyMail).
- See, A., Liu, P. and Manning, C. (2017). Get To The Point: Summarization with Pointer-Generator Networks.
- Narayan, S. et al. (2018). Don't Give Me the Details, Just the Summary! (XSum).
- Lewis, M. et al. (2019). BART: Denoising Sequence-to-Sequence Pre-training.
- Zhang, J. et al. (2019). PEGASUS: Pre-training with Extracted Gap-sentences.
- Raffel, C. et al. (2020). Exploring the Limits of Transfer Learning with T5.
- Beltagy, I., Peters, M. and Cohan, A. (2020). Longformer: The Long-Document Transformer.
- Zaheer, M. et al. (2020). Big Bird: Transformers for Longer Sequences.
- Maynez, J., Narayan, S., Bohnet, B. and McDonald, R. (2020). On Faithfulness and Factuality in Abstractive Summarization.
- Zhang, T. et al. (2020). BERTScore: Evaluating Text Generation with BERT.
- Fabbri, A. et al. (2021). SummEval: Re-evaluating Summarization Evaluation.
- Huang, L. et al. (2021). Efficient Attentions for Long Document Summarization (GovReport).
- Laban, P. et al. (2022). SummaC: Re-Visiting NLI-based Models for Inconsistency Detection.
- Liu, Y. et al. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment.
- Liu, N. F. et al. (2023). Lost in the Middle: How Language Models Use Long Contexts.
