# 503 — Small language models on CPU and edge

**Part:** 09 Large Language Models · Inference & Serving
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A small language model (SLM) is a decoder-only transformer of roughly 100M to 5B parameters, small enough to run on a laptop CPU, a phone, or a single-board computer. The 2024 SLM survey (arXiv 2409.15790) counts 70 open models in that band. The band moves: 1B was small in 2022 and is mid-size now. What defines the topic is not a parameter count but the deployment target: one user, no datacenter GPU, a fixed memory budget, and a battery.

That target changes which number matters. On a GPU server the binding constraint is usually compute and batch throughput. On a phone it is memory bandwidth and energy: every generated token requires reading the model, and the model shares DRAM with the operating system, the camera buffer and everything else.

## The memory wall: decode is bandwidth-bound

Training and prefill are matrix-matrix work: many tokens at once, big matrices, high arithmetic intensity, compute-bound. Decode is matrix-vector work: one token at a time, and every weight is touched to produce a handful of FLOPs. For each parameter a token costs one multiply and one add, so about 2 FLOPs per weight, while reading 4 bits (0.5 byte) at 4-bit precision. That is roughly 4 FLOPs per byte read. Training and prefill run at hundreds of FLOPs per byte. The two-orders-of-magnitude gap is what "memory-bound" means, and it is why measured token rate tracks memory bandwidth across machines far more closely than it tracks peak FLOPs.

The ceiling follows directly:

```
tokens/s  ≤  memory bandwidth ÷ bytes read per token  ≈  bandwidth ÷ model size
```

A 3B model at 4 bits is about 1.5 GB. At 50 GB/s that is 50 ÷ 1.5 ≈ 33 tokens/s as an absolute ceiling. Real code lands lower: the KV cache is read too, kernels are not perfectly bandwidth-saturating, and sampling costs something. Quantization helps twice here: it cuts the bytes read per token, and a small enough model may fit in cache instead of DRAM.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Decode reads every weight once per token. A 3B model at 4 bits is 1.5 GB, so at 50 GB/s the ceiling is about 33 tokens per second. The KV cache is 0.54 GB at 4K tokens and 4.3 GB at 32K tokens, bigger than the weights.">
<defs><marker id="r503d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One token = one full read of the weights</text>
<rect class="bxa" x="20" y="40" width="130" height="46" rx="5"/>
<text class="s mono" x="85" y="60" text-anchor="middle">3B × 4 bit</text>
<text class="s mono" x="85" y="76" text-anchor="middle">= 1.5 GB</text>
<path class="ln" d="M150,63 H186" marker-end="url(#r503d1)"/>
<rect class="bx" x="186" y="40" width="124" height="46" rx="5"/>
<text class="s mono" x="248" y="60" text-anchor="middle">50 GB/s</text>
<text class="s" x="248" y="76" text-anchor="middle">CPU memory</text>
<path class="ln" d="M310,63 H346" marker-end="url(#r503d1)"/>
<rect class="bxo" x="346" y="40" width="114" height="46" rx="5"/>
<text class="s mono" x="403" y="60" text-anchor="middle">≈ 33</text>
<text class="s" x="403" y="76" text-anchor="middle">tokens/s max</text>
<text class="s m" x="20" y="108">The ceiling: bandwidth ÷ bytes read per token.</text>
<text class="s m" x="20" y="126">Real speed is lower: KV cache, kernels, sampling.</text>
<text class="h" x="20" y="156">KV cache is the second bill</text>
<text class="s m" x="20" y="174">32 layers · 8 KV heads · head_dim 128 · fp16</text>
<text class="s mono" x="20" y="200">4K</text>
<rect class="bxa" x="58" y="184" width="48" height="24"/>
<text class="s mono" x="114" y="201">0.54 GB</text>
<text class="s mono" x="20" y="236">32K</text>
<rect class="bxw" x="58" y="220" width="380" height="24"/>
<text class="s mono" x="68" y="237">4.3 GB</text>
<text class="s m" x="20" y="266">8× context → 8× cache, now larger than the 1.5 GB of weights.</text>
</svg>
<figcaption>Weights are read once per token; the KV cache is read too and grows with context until it dwarfs the model.</figcaption>
</figure>

The KV cache is the second bill. Each new token appends a key and a value for every layer, for every KV head:

```
bytes = 2 × layers × kv_heads × head_dim × tokens × bytes_per_element
```

For 32 layers, 8 KV heads, head_dim 128 and fp16, that is 2 × 32 × 8 × 128 × 2 = 131,072 bytes per token: 0.54 GB at 4K tokens, 4.3 GB at 32K. The cache grows linearly with context while the weights stay fixed, so at long context the cache is bigger than the model. On a phone that is the difference between an app that survives and one the OS kills. Hence grouped-query attention (fewer KV heads than query heads, so the cache shrinks by the ratio), KV quantization, sliding windows, and prompt caching are not optional on device.

Batching hides the memory wall on a server: 32 requests share one read of the weights. On a phone there is exactly one user, so there is nothing to share and the wall is fully exposed. That single fact explains most of the difference between serving and edge engineering.

## Getting small: three levers

### Distillation

Train a small student to imitate a larger teacher: match the teacher's soft distribution (KL divergence at a temperature), usually mixed with hard-label cross-entropy. The soft targets carry "dark knowledge" — relative probabilities over wrong classes that hard labels throw away. Gemma 2's 2B and 9B models were trained this way from the 27B model. DistilBERT kept 97% of BERT's benchmark score with 40% fewer parameters. Distillation does not shrink a model by itself; it makes a smaller architecture reach a quality it would not reach alone.

### Pruning

Remove weights, heads, channels or whole layers. Unstructured pruning (individual weights) produces sparse tensors that dense CPU kernels cannot exploit: the file is smaller but the matmul is the same speed. Structured pruning removes whole dimensions, so the tensors actually shrink and every runtime gets faster. On edge hardware, prefer structured. The usual recipe is prune → heal (short fine-tune) → repeat, then quantize.

### Quantization

Fewer bits per weight. int8 is close to lossless for most models and is what ONNX Runtime's dynamic and static quantization produce (QDQ or QOperator format). 4-bit is where the size wins get real:

- llama.cpp's k-quants pack weights into super-blocks of 256 with per-sub-block scales. Q4_K_M keeps most tensors at 4 bits and a few sensitive ones at 6. A Llama-3.1-8B Q4_K_M file is 4.58 GiB, about 4.89 bits per weight. An importance matrix (imatrix), computed from calibration text, reduces the KL divergence at the same size.
- ONNX Runtime's 4-bit `MatMulNBits` supports round-to-nearest, GPTQ, HQQ and AWQ, and runs on the CPU, XNNPACK, CoreML, QNN and WebGPU execution providers.
- Outlier-aware methods (AWQ, HQQ) matter because a few activation channels carry most of the error; protecting them buys quality at the same average bit width.

Always measure after quantizing: perplexity, KL divergence against the fp16 model, and the actual task eval. A model can look fine on perplexity and fall apart on JSON or arithmetic.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Three levers: distillation improves quality per parameter, pruning removes parameters, quantization reduces bits per parameter. For a 3B model the fp16 file is 6 GB, int8 is 3 GB and 4-bit is 1.5 GB.">
<text class="h" x="20" y="22">Three levers, three different savings</text>
<rect class="bxa" x="20" y="38" width="132" height="62" rx="5"/>
<text class="h" x="86" y="60" text-anchor="middle">Distillation</text>
<text class="s" x="86" y="78" text-anchor="middle">student copies teacher</text>
<text class="s ac" x="86" y="94" text-anchor="middle">quality per param</text>
<rect class="bxa" x="174" y="38" width="132" height="62" rx="5"/>
<text class="h" x="240" y="60" text-anchor="middle">Pruning</text>
<text class="s" x="240" y="78" text-anchor="middle">drop heads, channels</text>
<text class="s ac" x="240" y="94" text-anchor="middle">fewer params</text>
<rect class="bxa" x="328" y="38" width="132" height="62" rx="5"/>
<text class="h" x="394" y="60" text-anchor="middle">Quantization</text>
<text class="s" x="394" y="78" text-anchor="middle">fewer bits per weight</text>
<text class="s ac" x="394" y="94" text-anchor="middle">fewer bytes</text>
<text class="s m" x="20" y="132">3B model, file size</text>
<text class="s mono" x="20" y="162">fp16</text>
<rect class="bx" x="90" y="146" width="320" height="22"/>
<text class="s mono" x="98" y="162">6.0 GB</text>
<text class="s mono" x="20" y="200">int8</text>
<rect class="bx" x="90" y="184" width="160" height="22"/>
<text class="s mono" x="98" y="200">3.0 GB</text>
<text class="s mono" x="20" y="238">int4</text>
<rect class="bxo" x="90" y="222" width="80" height="22"/>
<text class="s ok" x="178" y="238">1.5 GB</text>
<text class="s m" x="20" y="264">KV cache is compressed separately.</text>
</svg>
<figcaption>Distillation raises quality per parameter, pruning removes parameters, quantization removes bits: the file-size bars are all the same 3B model.</figcaption>
</figure>

## Runtimes and formats

The runtime decides which hardware path the model actually takes. The five to know:

**llama.cpp / GGUF.** C/C++ on the ggml tensor library. GGUF is a single file holding metadata, tokenizer and tensors, designed for `mmap`, so the OS pages in only what is read and several processes can share the same pages. Backends: CPU (ARM NEON, AVX), Metal, CUDA, Vulkan. It ships `llama-server` with an OpenAI-compatible API and GBNF grammars for constrained output.

**ONNX Runtime.** A graph runtime with execution providers: CPU, XNNPACK, CoreML, NNAPI, QNN (Qualcomm), WebGPU, WebNN. Export once to ONNX, pick the provider per device. ORT GenAI adds KV-cache management, sampling and structured output for tool calling.

**MLX.** Apple's array framework for Apple silicon. Unified memory means the CPU and GPU see the same buffers, so there is no copy to "the GPU". Lazy evaluation builds a graph and materializes only what is needed. `mlx-lm` adds 4-bit quantization, LoRA and full fine-tuning, rotating KV cache, prompt caching and a prefill step size.

**MLC-LLM.** A compiler approach: the model graph is compiled through TVM/TensorIR to the target (Metal, Vulkan, WebGPU, CUDA, CPU). `MLCEngine` serves it on iOS, Android and in the browser via WebGPU/WASM. The cost is a build step per model and platform; the payoff is one source tree for every target.

**ExecuTorch.** PyTorch's on-device runtime: export to a `.pte` program, then run it with a backend (XNNPACK, CoreML, Qualcomm, MediaTek, ARM Cortex-M). This is the path when the target is a phone or a microcontroller and the team already lives in PyTorch. It ships tool calling and a local OpenAI-compatible server.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Five runtimes: llama.cpp loads GGUF on CPU, Metal or CUDA; ONNX Runtime loads ONNX with an execution provider on CPU, mobile or web; MLX loads safetensors on Apple silicon; MLC-LLM loads a compiled library on iOS, Android or WebGPU; ExecuTorch loads a .pte on phones and microcontrollers.">
<text class="s m" x="22" y="26">runtime</text>
<text class="s m" x="176" y="26">loads</text>
<text class="s m" x="318" y="26">runs on</text>
<rect class="bx" x="14" y="38" width="452" height="34" rx="4"/>
<text class="s mono" x="22" y="60">llama.cpp</text>
<text class="s mono" x="176" y="60">GGUF</text>
<text class="s" x="318" y="60">CPU · Metal · CUDA</text>
<rect class="bx" x="14" y="78" width="452" height="34" rx="4"/>
<text class="s mono" x="22" y="100">ONNX Runtime</text>
<text class="s mono" x="176" y="100">ONNX + EP</text>
<text class="s" x="318" y="100">CPU · mobile · web</text>
<rect class="bx" x="14" y="118" width="452" height="34" rx="4"/>
<text class="s mono" x="22" y="140">MLX</text>
<text class="s mono" x="176" y="140">safetensors</text>
<text class="s" x="318" y="140">Apple silicon</text>
<rect class="bx" x="14" y="158" width="452" height="34" rx="4"/>
<text class="s mono" x="22" y="180">MLC-LLM</text>
<text class="s mono" x="176" y="180">compiled lib</text>
<text class="s" x="318" y="180">iOS · Android · WebGPU</text>
<rect class="bx" x="14" y="198" width="452" height="34" rx="4"/>
<text class="s mono" x="22" y="220">ExecuTorch</text>
<text class="s mono" x="176" y="220">.pte</text>
<text class="s" x="318" y="220">phone · MCU</text>
</svg>
<figcaption>Same model, different container: the runtime and its execution provider decide what hardware the kernels actually use.</figcaption>
</figure>

How to pick: laptop or Linux box with a GGUF-friendly model, llama.cpp. iPhone, MLX or CoreML through ORT. Android, ORT with NNAPI/QNN or MLC. Microcontroller, ExecuTorch. Browser, MLC/WebLLM or ORT WebGPU.

## Making small models useful: tool calling and structured output

A 1B model cannot hold the world in its weights, but it can call a function that does. Tool calling turns the model into a router: read the request, choose a function, fill its arguments. This is where small models earn their place, and where they fail in a specific, measurable way.

Two skills hide inside "tool calling":

1. **Schema validity** — the output parses as JSON and matches the function schema.
2. **Executable accuracy** — the chosen function and arguments actually produce the right result when run.

Constrained decoding (grammar masks, GBNF, JSON schema) makes the first nearly free: at each sampling step, mask every token that would break the grammar. But the grammar is applied at sampling time and the model never sees it. It can be forced into a valid shape while its distribution is being distorted by the mask.

The 2026 numbers are sobering:

- A study of the "constraint tax" (arXiv 2605.26128) on Qwen2.5-0.5B/1.5B and SmolLM2-1.7B found that hard schema constraints raised schema validity from 61.5% to 100% but cut answer accuracy from 19.7% to 11.0%.
- A chain-of-thought budget study (arXiv 2604.02155) on Qwen2.5-1.5B with BFCL v3 Multiple: 44.0% direct, 64.0% with a 32-token budget, 25.0% at 256 tokens. Short reasoning helps small models; long reasoning hurts.
- ToolLoop (arXiv 2609.09072) fine-tuned a 4B model on about 11K synthetic tool-use examples and reached 86.40% on BFCL non-reasoning.

BFCL (Berkeley Function Calling Leaderboard) is the reference benchmark: about 2,000 question–function–answer pairs across simple, multiple, parallel and parallel-multiple calls, plus relevance detection (sometimes the right move is no call). It scores AST matching of the call and executable matching of the result; V3 added multi-turn.

Practical rules for small models with tools:

- Give it 1–3 tools, not 30. Every schema costs prompt tokens and attention.
- Use enums and required fields; make the invalid space small.
- Validate, execute, and feed the error back once; bound retries.
- Measure executable accuracy, not just JSON validity.
- If the task needs multi-hop reasoning, escalate to a bigger model or split the task.

## What they are bad at

Multi-step reasoning, long context, open-ended knowledge, precise arithmetic, and orchestrating many tools. The honest architecture is a router: a small model handles the common case locally, and escalates to a server model when confidence is low or the task is hard. That keeps privacy and cost where they matter and quality where it matters.

## Measuring on device

Four numbers decide whether an SLM is shippable, and benchmark scores are not among them:

- **TTFT** (time to first token): dominated by prefill, so it scales with prompt length. A 2K-token system prompt on a phone CPU can cost seconds.
- **TPOT / decode rate** (tokens/s after the first): dominated by bandwidth, as above.
- **Peak memory**: weights + KV cache + activations + the app. The OS kills you above a threshold, so this is a hard gate, not a score.
- **Energy per token**: battery and thermal throttling. Sustained speed is lower than burst speed, and a phone in a case is not a desktop.

Measure with the real prompt lengths, the real quantization, and the real device. A laptop with an M-series chip is not a phone.

## Sources

- Lu et al., *Small Language Models: Survey, Measurements, and Insights* — https://arxiv.org/abs/2409.15790
- *Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone* — https://arxiv.org/abs/2404.14219
- *SmolLM2: When Smol Goes Big* — https://arxiv.org/abs/2502.02737
- *Gemma 2: Improving Open Language Models at a Practical Size* — https://arxiv.org/abs/2408.00118
- GGUF specification — https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- llama.cpp quantization README — https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize
- llama.cpp GBNF grammars guide — https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md
- ONNX Runtime quantization docs — https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- ONNX Runtime GenAI docs — https://onnxruntime.ai/docs/genai/
- MLX docs and mlx-lm README — https://ml-explore.github.io/mlx/build/html/index.html , https://github.com/ml-explore/mlx-lm
- MLC-LLM README and docs — https://github.com/mlc-ai/mlc-llm , https://llm.mlc.ai/docs/
- ExecuTorch README and docs — https://github.com/pytorch/executorch
- Berkeley Function Calling Leaderboard (Gorilla blog 8) — https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html
- *The Constraint Tax* (2026) — https://arxiv.org/abs/2605.26128
- *Chain-of-thought budget study* (2026) — https://arxiv.org/abs/2604.02155
- *ToolLoop* (2026) — https://arxiv.org/abs/2609.09072
