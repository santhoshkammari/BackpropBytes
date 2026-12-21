# Chapter 12: Large Language Models

How large language models are trained, built, prompted, made to reason, grounded with retrieval, aligned, made efficient, served, turned into agents and evaluated.
After this chapter you can read a new model paper, design a RAG or agent system, and plan how to serve, test and make safe an LLM product.

```mermaid
flowchart TD
    accTitle: Chapter 12: Large Language Models
    accDescr: Flowchart: 1. LLM Training data cleaning, BPE, next-token loss, scaling laws; 2. LLM Families and Architecture decoder-only, RoPE, GQA, MoE; 3. Prompt Engineering few-shot, CoT, ...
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

<figure class="dg">
<svg viewBox="0 0 480 452" role="img" aria-label="Map of chapter 12 in five stages, top to bottom: build the model (1 Training, 2 Architecture), use it well (3 Prompting, 4 Reasoning, 5 RAG), make it safe, cheap and fast (6 Alignment, 7 Efficient, 8 Serving), build systems (9 Agents, 10 Evaluation), look ahead (11 Emerging, 12 Nice to know). Dashed links: 1 to 11, 3 to 9, 2 to 8."><title>Map of chapter 12 in five stages, top to bottom: build the model (1 Training, 2 Architecture), use it well (3 Prompting, 4 Reasoning, 5 RAG), make it safe, cheap and fast (6 Alignment, 7 Efficient, 8 Serving), build systems (9 Agents, 10 Evaluation), look ahead (11 Emerging, 12 Nice to know). Dashed links: 1 to 11, 3 to 9, 2 to 8.</title><desc>The twelve sections in five stages; dashed links mark later sections that build on earlier ones (data for small models, prompts for agents, architecture for serving).</desc>
<defs><marker id="b1200aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1200a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="gr dash" x="26" y="10" width="428" height="72" rx="4"/>
<text class="s m" x="34" y="26">build the model</text>
<rect class="bxa" x="34" y="34" width="200" height="42" rx="6"/>
<text x="134" y="50.8" text-anchor="middle">1 Training</text>
<text class="s m" x="134" y="68.3" text-anchor="middle">data, BPE, scaling laws</text>
<rect class="bxa" x="246" y="34" width="200" height="42" rx="6"/>
<text x="346" y="50.8" text-anchor="middle">2 Architecture</text>
<text class="s m" x="346" y="68.3" text-anchor="middle">RoPE, GQA, MoE</text>
<path class="la" d="M240,82 V98" marker-end="url(#b1200aa)"/>
<rect class="gr dash" x="26" y="100" width="428" height="72" rx="4"/>
<text class="s m" x="34" y="116">use it well</text>
<rect class="bx" x="34" y="124" width="132" height="42" rx="6"/>
<text x="100" y="140.8" text-anchor="middle">3 Prompting</text>
<text class="s m" x="100" y="158.3" text-anchor="middle">few-shot, CoT</text>
<rect class="bx" x="174" y="124" width="132" height="42" rx="6"/>
<text x="240" y="140.8" text-anchor="middle">4 Reasoning</text>
<text class="s m" x="240" y="158.3" text-anchor="middle">thinking tokens</text>
<rect class="bx" x="314" y="124" width="132" height="42" rx="6"/>
<text x="380" y="140.8" text-anchor="middle">5 RAG</text>
<text class="s m" x="380" y="158.3" text-anchor="middle">hybrid search</text>
<path class="la" d="M240,172 V188" marker-end="url(#b1200aa)"/>
<rect class="gr dash" x="26" y="190" width="428" height="72" rx="4"/>
<text class="s m" x="34" y="206">make it safe, cheap, fast</text>
<rect class="bx" x="34" y="214" width="132" height="42" rx="6"/>
<text x="100" y="230.8" text-anchor="middle">6 Alignment</text>
<text class="s m" x="100" y="248.3" text-anchor="middle">RLHF, DPO</text>
<rect class="bx" x="174" y="214" width="132" height="42" rx="6"/>
<text x="240" y="230.8" text-anchor="middle">7 Efficient</text>
<text class="s m" x="240" y="248.3" text-anchor="middle">quantize, PEFT</text>
<rect class="bx" x="314" y="214" width="132" height="42" rx="6"/>
<text x="380" y="230.8" text-anchor="middle">8 Serving</text>
<text class="s m" x="380" y="248.3" text-anchor="middle">inference</text>
<path class="la" d="M240,262 V278" marker-end="url(#b1200aa)"/>
<rect class="gr dash" x="26" y="280" width="428" height="72" rx="4"/>
<text class="s m" x="34" y="296">build systems</text>
<rect class="bxa" x="34" y="304" width="200" height="42" rx="6"/>
<text x="134" y="320.8" text-anchor="middle">9 Agents</text>
<text class="s m" x="134" y="338.3" text-anchor="middle">tools, ReAct, memory</text>
<rect class="bxa" x="246" y="304" width="200" height="42" rx="6"/>
<text x="346" y="320.8" text-anchor="middle">10 Evaluation</text>
<text class="s m" x="346" y="338.3" text-anchor="middle">benchmarks, judges</text>
<path class="la" d="M240,352 V368" marker-end="url(#b1200aa)"/>
<rect class="gr dash" x="26" y="370" width="428" height="72" rx="4"/>
<text class="s m" x="34" y="386">look ahead</text>
<rect class="bx" x="34" y="394" width="200" height="42" rx="6"/>
<text x="134" y="410.8" text-anchor="middle">11 Emerging</text>
<text class="s m" x="134" y="428.3" text-anchor="middle">multimodal, small models</text>
<rect class="bx" x="246" y="394" width="200" height="42" rx="6"/>
<text x="346" y="410.8" text-anchor="middle">12 Nice to know</text>
<text class="s m" x="346" y="428.3" text-anchor="middle">weird edges</text>
<path class="ln dash" d="M34,55 H8 V415 H32" marker-end="url(#b1200a)"/>
<path class="ln dash" d="M34,145 H17 V325 H32" marker-end="url(#b1200a)"/>
<path class="ln dash" d="M446,55 H468 V235 H448" marker-end="url(#b1200a)"/>
</svg>
<figcaption>The twelve sections in five stages; dashed links mark later sections that build on earlier ones (data for small models, prompts for agents, architecture for serving).</figcaption>
</figure>
