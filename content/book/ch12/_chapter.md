# Chapter 12: Large Language Models

How large language models are trained, built, prompted, made to reason, grounded with retrieval, aligned, made efficient, served, turned into agents and evaluated.
After this chapter you can read a new model paper, design a RAG or agent system, and plan how to serve, test and make safe an LLM product.

```mermaid
flowchart TD
  S1["1. LLM Training<br/>data cleaning, BPE, next-token loss, scaling laws"] --> S2["2. LLM Families and Architecture<br/>decoder-only, RoPE, GQA, MoE"]
  S2 --> S3["3. Prompt Engineering<br/>few-shot, CoT, structured output, injection"]
  S3 --> S4["4. Reasoning and Inference-Time Scaling<br/>self-consistency, thinking tokens, PRM"]
  S4 --> S5["5. RAG and Semantic Search<br/>chunking, hybrid search, reranking"]
  S5 --> S6["6. Alignment and Safety<br/>RLHF, DPO, red teaming, safety stack"]
  S6 --> S7["7. Efficient LLMs<br/>quantization, PEFT"]
  S7 --> S8["8. LLM Production<br/>serving and inference"]
  S8 --> S9["9. Agentic AI<br/>tools, planning, loops"]
  S9 --> S10["10. LLM Evaluation<br/>benchmarks, judges"]
  S10 --> S11["11. Emerging Patterns<br/>the shifting frontier"]
  S11 --> S12["12. Nice to Know<br/>weird, wild edges of LLMs"]
```
