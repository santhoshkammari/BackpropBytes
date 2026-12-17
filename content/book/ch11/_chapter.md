# Chapter 11: Natural Language Processing

This chapter takes text from raw strings to working language systems.
It covers the classic text pipeline, embeddings and tokenizers, the main NLP tasks, text generation and translation, and the edges of the field.
After it, you can look at a language problem, pick the task shape and the model, and explain how text becomes tensors and tensors become text.

```mermaid
flowchart LR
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
