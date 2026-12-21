# Chapter 11: Natural Language Processing

This chapter takes text from raw strings to working language systems.
It covers the classic text pipeline, embeddings and tokenizers, the main NLP tasks, text generation and translation, and the edges of the field.
After it, you can look at a language problem, pick the task shape and the model, and explain how text becomes tensors and tensors become text.

```mermaid
flowchart LR
    accTitle: Chapter 11: Natural Language Processing
    accDescr: Flowchart: 1. Text Pipeline; 2. Embeddings and Tokenization; 3. The NLP Task Landscape; 4. Text Generation and Translation; 5. Nice to Know; Normalize, tokenize, stem; ...
  S1["1. Text Pipeline"] --> S2["2. Embeddings and Tokenization"]
  S2 --> S3["3. The NLP Task Landscape"]
  S3 --> S4["4. Text Generation and Translation"]
  S4 --> S5["5. Nice to Know"]
  S1 --- K1a["Normalize, tokenize, stem"]
  S1 --- K1b["Bag of Words and TF-IDF"]
  S2 --- K2a["Word2Vec, GloVe, FastText"]
  S2 --- K2b["Contextual embeddings"]
  S2 --- K2c["BPE, WordPiece, Unigram"]
  S3 --- K3a["Sorting, coloring, rewriting"]
  S3 --- K3b["NER, NLI, QA, summarization"]
  S3 --- K3c["GLUE, SuperGLUE, SQuAD"]
  S4 --- K4a["Temperature, top-p, beam search"]
  S4 --- K4b["Machine translation and BLEU"]
  S5 --- K5a["Multilingual and multimodal"]
  S5 --- K5b["Chain-of-thought and tool use"]
```

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="Chapter map. Raw text goes to section 1, the pipeline that makes sparse count vectors, and section 2, embeddings that make dense vectors of shape T by d. Both feed section 3, the task landscape: sort, color or rewrite. Rewrite leads to section 4, generation and translation, which outputs text. Section 5 adds images, audio, page layout and many languages on the input side and reasoning, rules and tools on the output side."><title>Chapter map. Raw text goes to section 1, the pipeline that makes sparse count vectors, and section 2, embeddings that make dense vectors of shape T by d. Both feed section 3, the task landscape: sort, color or rewrite. Rewrite leads to section 4, generation and translation, which outputs text. Section 5 adds images, audio, page layout and many languages on the input side and reasoning, rules and tools on the output side.</title><desc>Sections 1 and 2 turn text into vectors, section 3 maps vectors to task outputs, section 4 turns vectors back into text, and section 5 extends both ends.</desc>
<defs><marker id="b1100a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1100a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1100a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="105" y="14" width="140" height="30" rx="5"/><text x="175" y="34" text-anchor="middle">raw text</text>
<path class="la" d="M150,44 L104,70" marker-end="url(#b1100a)"/>
<path class="la" d="M200,44 L246,70" marker-end="url(#b1100a)"/>
<rect class="bxa" x="20" y="72" width="150" height="70" rx="6"/>
<text class="h" x="30" y="94">1 Pipeline</text>
<text class="s" x="30" y="114">clean + count</text>
<text class="s m" x="30" y="132">sparse BoW, TF-IDF</text>
<rect class="bxa" x="180" y="72" width="150" height="70" rx="6"/>
<text class="h" x="190" y="94">2 Embeddings</text>
<text class="s" x="190" y="114">tokens → dense</text>
<text class="s m" x="190" y="132">vectors (T, d)</text>
<path class="la" d="M95,142 L150,166" marker-end="url(#b1100a)"/>
<path class="la" d="M255,142 L200,166" marker-end="url(#b1100a)"/>
<rect class="bxa" x="20" y="168" width="310" height="84" rx="6"/>
<text class="h" x="30" y="190">3 Task landscape</text>
<rect class="bxo" x="30" y="200" width="90" height="42" rx="4"/>
<text class="s" x="75" y="217" text-anchor="middle">sort</text>
<text class="s m" x="75" y="234" text-anchor="middle">one label</text>
<rect class="bxo" x="130" y="200" width="90" height="42" rx="4"/>
<text class="s" x="175" y="217" text-anchor="middle">color</text>
<text class="s m" x="175" y="234" text-anchor="middle">per token</text>
<rect class="bx" x="230" y="200" width="90" height="42" rx="4"/>
<text class="s" x="275" y="217" text-anchor="middle">rewrite</text>
<text class="s m" x="275" y="234" text-anchor="middle">new text</text>
<path class="la" d="M275,242 V272" marker-end="url(#b1100a)"/>
<rect class="bxa" x="20" y="274" width="310" height="62" rx="6"/>
<text class="h" x="30" y="296">4 Generation, translation</text>
<text class="s m" x="30" y="318">pick next token: T, top-p, beam</text>
<path class="lo" d="M175,336 V356" marker-end="url(#b1100a3)"/>
<rect class="bxo" x="105" y="358" width="140" height="30" rx="5"/><text x="175" y="378" text-anchor="middle">text out</text>
<rect class="bx dash" x="350" y="72" width="120" height="264" rx="6"/>
<text class="h" x="360" y="94">5 Edges</text>
<text class="s m" x="360" y="120">images,</text>
<text class="s m" x="360" y="140">audio, page</text>
<text class="s m" x="360" y="160">layout in</text>
<text class="s m" x="360" y="200">many</text>
<text class="s m" x="360" y="220">languages</text>
<text class="s m" x="360" y="260">CoT, rules,</text>
<text class="s m" x="360" y="280">tools out</text>
<path class="ln dash" d="M350,110 H334" marker-end="url(#b1100a2)"/>
<path class="ln dash" d="M350,305 H334" marker-end="url(#b1100a2)"/>
</svg>
<figcaption>Sections 1 and 2 turn text into vectors, section 3 maps vectors to task outputs, section 4 turns vectors back into text, and section 5 extends both ends.</figcaption>
</figure>
