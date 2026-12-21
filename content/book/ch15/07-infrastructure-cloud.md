# Infrastructure & Cloud

## Idea
Hardware and cloud choices decide how fast and how cheap a model runs. This section explains GPU memory, compute and bandwidth, the VRAM math, multi-GPU strategies, cloud platforms and cost choices.

## Picture
```mermaid
flowchart TD
    accTitle: Infrastructure & Cloud
    accDescr: Flowchart: Model size and precision; VRAM estimate inference vs training; Fits on one GPU?; Pick GPU T4, L4, A100, H100; Multi-GPU DDP, FSDP, tensor, pipeline; Where to run ...
  A["Model size and precision"] --> B["VRAM estimate<br/>inference vs training"]
  B --> C["Fits on one GPU?"]
  C -->|"yes"| D["Pick GPU<br/>T4, L4, A100, H100"]
  C -->|"no"| E["Multi-GPU<br/>DDP, FSDP, tensor, pipeline"]
  D --> F["Where to run<br/>SageMaker, Vertex AI, Azure ML"]
  E --> F
  F --> G["Cost<br/>spot, reserved, on-prem, serverless"]
  G --> H["Cluster<br/>managed, Kubernetes, Ray"]
```

Ignored ML infrastructure too long. GPU types, cloud pricing tiers, cluster orchestration came up, head nodded, follow-up feared. Model felt like job. Metal felt like somebody else's problem.

Then four A100 GPUs ran through long weekend. Bill hit $2,300 for fine-tuning job finished Friday afternoon. Pain got sharp. Time to learn what sits underneath.

ML infrastructure = hardware, cloud services, orchestration tools that turn `model.fit()` into real run. Goal: fast enough, cheap enough, reliable enough. GPUs took over deep learning around 2012. Cloud ML platforms showed up around 2017–2018. LLM boom in 2022–2023 sped everything up. Good setup vs bad setup can mean 10× cost gap for same work.

## Why Hardware Matters at All

Section uses one running example. Build **PetSnap** — mobile app that identifies dog breeds from photos. ResNet-50 works on laptop. Accuracy good. Latency fine. Team gets excited.

Then question lands: "Can we serve this to 10,000 users?" Everything changes.

Laptop GPU has 8 GB memory. Model needs 100 milliseconds per image. At 10,000 requests per hour, need faster GPU or many GPUs in parallel. If team wants larger vision-language model, model may not fit in 8 GB at all.

Core tension: model is science. Hardware is physics. Elegant architecture still must live on silicon with fixed memory, fixed arithmetic units, fixed data flow rate. Ignore physical limits, notebook success turns into production failure.

Think kitchen. Training model = cooking meal. GPU = stove. Stove size limits how many pots run at once. Burner heat sets how fast pots boil. Counter space — VRAM — limits how many ingredients stay out. Best chef still fails if kitchen too small for recipe.

## The GPU as a Kitchen: VRAM, Compute, and Bandwidth

GPU has three numbers that matter for ML. Learn what each number does and which one bottlenecks first. That intuition pays off fast.

**VRAM** (Video RAM, also called GPU memory) = counter space. Model weights, input data, intermediate activations, gradients all must fit at same time. If model plus working data exceeds VRAM, job crashes. No graceful fallback. Out-of-memory error. Training run dies.

For PetSnap ResNet-50, model weights in FP32 (32-bit floating point, 4 bytes per parameter) take about 25 million parameters × 4 bytes = 100 MB. Tiny. An 8 GB GPU handles that easily. But 7-billion parameter LLM in FP16 (2 bytes per parameter) needs 14 GB for weights alone. Add gradients, optimizer states, activations during training, and total reaches 80–100 GB. No single consumer GPU fits that.

**Compute** (measured in TFLOPS — trillions of floating-point operations per second) = burner heat. More TFLOPS means more matrix multiplications per second. Result: faster training, faster inference. Modern GPUs hit top TFLOPS with **Tensor Cores**, circuits built for matrix multiply-accumulate operations that dominate deep learning.

**Memory bandwidth** = speed from fridge to counter. Measured in GB/s. It controls how fast data moves between VRAM and compute units. Easy mistake: assume TFLOPS is everything. For LLM inference, model spends most time *reading* weights from memory, not doing arithmetic. Bottleneck becomes bandwidth, not compute. Name: **memory-bandwidth-bound**. Result: two GPUs with similar TFLOPS can have very different inference speeds if bandwidth differs.

Punchline: training is usually compute-bound. Need maximum TFLOPS to chew through billions of tokens. Inference, especially for large language models, is usually bandwidth-bound. Need fast memory reads to stream weights into compute units. Pick hardware without knowing bottleneck, team pays H100 prices for work cheaper GPU could do at same speed.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Inside a GPU: VRAM holds weights, activations and gradients; memory bandwidth carries them to the compute units measured in TFLOPS. Training usually waits on compute. LLM inference usually waits on bandwidth."><title>Inside a GPU: VRAM holds weights, activations and gradients; memory bandwidth carries them to the compute units measured in TFLOPS. Training usually waits on compute. LLM inference usually waits on bandwidth.</title><desc>Training is usually limited by compute; LLM inference is usually limited by how fast weights stream out of memory.</desc>
<defs><marker id="b1507a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Three GPU numbers</text>
<rect class="bx" x="16" y="40" width="150" height="122" rx="6"/>
<text class="h" x="28" y="64">VRAM (GB)</text>
<text class="s" x="28" y="90">weights</text>
<text class="s" x="28" y="112">activations</text>
<text class="s" x="28" y="134">gradients</text>
<rect class="bxa" x="166" y="86" width="130" height="30"/>
<text class="s ac" x="231" y="106" text-anchor="middle">bandwidth GB/s</text>
<rect class="bx" x="296" y="40" width="168" height="122" rx="6"/>
<text class="h" x="308" y="64">compute</text>
<text class="s" x="308" y="90">TFLOPS</text>
<text class="s" x="308" y="112">Tensor Cores:</text>
<text class="s" x="308" y="134">matrix multiply</text>
<path class="lw" d="M231,196 V120" marker-end="url(#b1507a)"/>
<text class="s wa" x="231" y="214" text-anchor="middle">LLM inference</text>
<text class="s wa" x="231" y="230" text-anchor="middle">waits here</text>
<path class="lw" d="M380,196 V166" marker-end="url(#b1507a)"/>
<text class="s wa" x="380" y="214" text-anchor="middle">training</text>
<text class="s wa" x="380" y="230" text-anchor="middle">waits here</text>
</svg>
<figcaption>Training is usually limited by compute; LLM inference is usually limited by how fast weights stream out of memory.</figcaption>
</figure>

## The GPU Landscape: T4 Through H100 and Beyond

Make this concrete. These are GPUs you actually see in cloud ML today, ordered from cheapest to most expensive. PetSnap example stays with us.

**NVIDIA T4** = budget workhorse. Specs: 16 GB VRAM, about 65 TFLOPS at FP16, about $0.50–1.00 per hour in cloud. Built on Turing architecture from 2018. For PetSnap ResNet-50 inference, T4 is enough. Model fits easily. Compute handles hundreds of predictions per second. Weak spot: models above about 3 billion parameters and serious training jobs.

**NVIDIA L4** = T4 successor, built on Ada Lovelace architecture (2023). Specs: 24 GB VRAM, about 121 FP16 TFLOPS, fourth-generation Tensor Cores, about $0.80–1.20 per hour. For PetSnap with 3–7B vision-language model using INT8 quantization, L4 is sweet spot. Good inference GPU for most production workloads without massive models.

**NVIDIA A100** changed ML infrastructure in 2020. Specs: 80 GB HBM2e memory, 312 TF32 TFLOPS, 2,039 GB/s memory bandwidth, about $3–5 per hour in cloud. It became training workhorse. For PetSnap, A100 is overkill for inference. For fine-tuning 7B language model on pet breed descriptions, one A100 can handle QLoRA. Two A100s can handle full fine-tuning up to about 13B parameters.

**NVIDIA H100** (Hopper architecture, 2022) = current frontier. Same 80 GB VRAM as A100, but 1.6× memory bandwidth (3,350 GB/s via HBM3), nearly 3× compute (989 TF32 TFLOPS), native FP8 support. Cloud pricing runs about $8–12 per hour. Benchmarks show H100 training same task 3–4× faster than A100. Finish sooner, and cost per training run can end up *lower* despite higher hourly rate. Math works.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="VRAM bars: T4 16 GB at 0.50 to 1 dollar per hour, L4 24 GB at 0.80 to 1.20, A100 80 GB at 3 to 5, H100 80 GB at 8 to 12. H100 has 3,350 GB/s bandwidth against 2,039 for A100."><title>VRAM bars: T4 16 GB at 0.50 to 1 dollar per hour, L4 24 GB at 0.80 to 1.20, A100 80 GB at 3 to 5, H100 80 GB at 8 to 12. H100 has 3,350 GB/s bandwidth against 2,039 for A100.</title><desc>Memory size jumps from 16–24 GB on the inference cards to 80 GB on the training cards, and the price per hour jumps with it.</desc>
<text class="h" x="16" y="22">VRAM and cloud price per hour</text>
<text x="16" y="60">T4</text>
<rect class="bx" x="70" y="46" width="48" height="20"/>
<text class="s" x="126" y="61">16 GB</text>
<text class="s m" x="464" y="61" text-anchor="end">$0.50–1.00</text>
<text x="16" y="100">L4</text>
<rect class="bx" x="70" y="86" width="72" height="20"/>
<text class="s" x="150" y="101">24 GB</text>
<text class="s m" x="464" y="101" text-anchor="end">$0.80–1.20</text>
<text x="16" y="140">A100</text>
<rect class="bxa" x="70" y="126" width="240" height="20"/>
<text class="s" x="318" y="141">80 GB</text>
<text class="s m" x="464" y="141" text-anchor="end">$3–5</text>
<text x="16" y="180">H100</text>
<rect class="bxw" x="70" y="166" width="240" height="20"/>
<text class="s" x="318" y="181">80 GB</text>
<text class="s m" x="464" y="181" text-anchor="end">$8–12</text>
<text class="s m" x="16" y="214">Same 80 GB, but bandwidth A100 2,039 GB/s,</text>
<text class="s m" x="16" y="230">H100 3,350 GB/s.</text>
</svg>
<figcaption>Memory size jumps from 16–24 GB on the inference cards to 80 GB on the training cards, and the price per hour jumps with it.</figcaption>
</figure>

Beyond NVIDIA, know two more players. **Google TPUs** (Tensor Processing Units) are custom silicon for matrix multiplications. TPU v5e offers 16 GB HBM at about $1.20–2.00 per hour. Good pricing, but locked into Google's JAX/TensorFlow ecosystem and XLA compilation. TPU v5p, with 95 GB HBM and 459 TFLOPS, competes with A100 for large GCP training runs. **AWS custom chips** — Trainium2 for training and Inferentia2 for inference — can offer good performance at lower prices, but require Amazon's NeuronSDK, which means rewriting parts of training code.

Rule of thumb: if team is already deep in GCP with JAX, TPUs make sense. If team is already on AWS and running standard PyTorch, stay with NVIDIA GPUs unless cost pressure forces exploration of alternatives. Lock-in cost matters.

## The VRAM Calculation You'll Do a Hundred Times

Every infrastructure decision starts with one question: how much GPU memory do I need? Learn arithmetic once. GPU choices get much easier.

Back to PetSnap. Upgrade from ResNet-50 (25M parameters) to 7-billion parameter vision-language model so users can ask pet questions in natural language. How much VRAM needed?

For **inference**, main cost is model weights. Each parameter uses bytes based on numerical precision. **FP32** uses 4 bytes per parameter. **FP16** and **BF16** use 2 bytes. **INT8** uses 1 byte. **INT4** uses half byte. So 7B model in FP16 takes 14 GB. In INT4, 3.5 GB. Then add KV cache overhead — memory for previous tokens during text generation — usually 20–30% more. Result: FP16 inference needs about 18 GB. INT4 inference needs about 4.5 GB.

Meaning: INT4 inference fits on L4 (24 GB). FP16 inference needs A100 (80 GB) or at least GPU with 24+ GB if setup is careful. Hardware choice gets concrete: L4 for quantized serving. A100 for full precision.

For **training**, story gets harsher. Need memory for model weights, gradients, optimizer states. Adam — most common optimizer — stores two extra FP32 copies of every parameter (first and second moment estimates). So 7B model training in BF16 needs about 14 GB (weights in BF16) + 14 GB (gradients in BF16) + 56 GB (optimizer states in FP32, 7B × 4 bytes × 2 copies). That is about 84 GB before activations. Add activation memory — highly variable with batch size and sequence length, often 20–50 GB — and total goes well above 100 GB. No single GPU handles that. Need multiple GPUs together.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Stacked memory bars for a 7B model. INT4 inference about 4.5 GB. FP16 inference about 18 GB, fits an L4 at 24 GB. BF16 training: 14 GB weights, 14 GB gradients, 56 GB Adam states, 84 GB total before activations of 20 to 50 GB, above the 80 GB A100 line."><title>Stacked memory bars for a 7B model. INT4 inference about 4.5 GB. FP16 inference about 18 GB, fits an L4 at 24 GB. BF16 training: 14 GB weights, 14 GB gradients, 56 GB Adam states, 84 GB total before activations of 20 to 50 GB, above the 80 GB A100 line.</title><desc>Inference needs little more than the weights; training adds gradients and much larger Adam states, and no single 80 GB card holds it.</desc>
<text class="h" x="16" y="22">7B model: how much VRAM?</text>
<path class="ln dash" d="M183,40 V174"/>
<text class="s m" x="183" y="36" text-anchor="middle">L4 24</text>
<path class="lw dash" d="M329,40 V174"/>
<text class="s wa" x="329" y="36" text-anchor="middle">A100 80</text>
<text x="16" y="70">INT4 infer</text>
<rect class="bxa" x="120" y="56" width="9" height="20"/><rect class="bx" x="129" y="56" width="3" height="20"/>
<text class="s" x="140" y="71">~4.5 GB</text>
<text x="16" y="114">FP16 infer</text>
<rect class="bxa" x="120" y="100" width="37" height="20"/><rect class="bx" x="157" y="100" width="10" height="20"/>
<text class="s" x="192" y="115">~18 GB</text>
<text x="16" y="158">BF16 train</text>
<rect class="bxa" x="120" y="144" width="37" height="24"/><text class="s" x="138" y="161" text-anchor="middle">W</text>
<rect class="bxa" x="157" y="144" width="37" height="24"/><text class="s" x="175" y="161" text-anchor="middle">G</text>
<rect class="bxw" x="194" y="144" width="146" height="24"/><text class="s" x="267" y="161" text-anchor="middle">Adam 56</text>
<rect class="bx dash" x="340" y="144" width="131" height="24"/><text class="s m" x="405" y="161" text-anchor="middle">act 20–50</text>
<text class="s" x="230" y="194" text-anchor="middle">84 GB before activations</text>
<path class="ln" d="M120,206 H474"/>
<text class="s m" x="120" y="222" text-anchor="middle">0</text>
<text class="s m" x="474" y="222" text-anchor="end">GB →</text>
<rect class="bxa" x="16" y="240" width="12" height="12"/><text class="s" x="34" y="251">weights</text>
<rect class="bx" x="110" y="240" width="12" height="12"/><text class="s" x="128" y="251">KV cache</text>
<text class="s" x="212" y="251">W weights, G gradients (14 each)</text>
</svg>
<figcaption>Inference needs little more than the weights; training adds gradients and much larger Adam states, and no single 80 GB card holds it.</figcaption>
</figure>

```python
def estimate_vram_gb(params_billions, precision="fp16", mode="inference"):
    """The back-of-envelope VRAM calculation every ML engineer needs."""
    bytes_per_param = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}
    bp = bytes_per_param[precision]
    model_mem = params_billions * 1e9 * bp / (1024**3)

    if mode == "inference":
        # Model weights + KV cache overhead (~20-30%)
        return model_mem * 1.3
    else:
        # Weights + gradients + Adam optimizer (2 × FP32 copies) + activations
        optimizer_mem = params_billions * 1e9 * 4 * 2 / (1024**3)
        grad_mem = model_mem
        activation_mem = model_mem  # rough lower bound
        return model_mem + optimizer_mem + grad_mem + activation_mem

# PetSnap's 7B vision-language model:
# INT4 inference: ~4.5 GB  → fits on an L4 (24 GB) with room to spare
# BF16 training:  ~105 GB  → needs multiple GPUs (2× A100 80GB, or 1 H100 with FSDP)
```

Important asymmetry: inference memory scales linearly with model size and precision. Predictable. Easy to plan. Training memory grows faster because optimizer-states term gets added. That is why teams often *serve* model on cheaper hardware than hardware used to *train* model.

## When One GPU Isn't Enough: Scaling Up and Scaling Out

PetSnap 7B model needs ~105 GB for training. A100 has 80 GB. Model does not fit. Now what?

Two directions exist. Trade-offs differ a lot. Think bigger kitchen versus second kitchen across town.

**Scaling up** (also called **vertical scaling**) means adding more GPUs inside same machine. Server with 8× A100 GPUs connected by **NVLink** — high-speed interconnect moving data between GPUs at 600 GB/s on A100s and 900 GB/s on H100s — acts like one giant kitchen with many stoves sharing one counter. Data moves between GPUs almost as fast as inside one GPU. Usually first move for most teams. PetSnap training job needing 105 GB across two A100s on one node works well. NVLink keeps overhead low.

**Scaling out** (also called **horizontal scaling**) means adding more machines. Go from one 8×A100 node to four nodes. Now kitchens sit in different buildings. Data travels between machines over **InfiniBand** (50–100 GB/s) or, in cheaper setups, plain Ethernet (~12.5 GB/s for 100 Gigabit). That is 10–70× slower than NVLink. Every time GPUs on different machines exchange information — especially gradient updates after every batch — they pay communication tax.

Hierarchy matters: NVLink within node at 900 GB/s, InfiniBand between nodes at 50–100 GB/s, Ethernet at 12.5 GB/s. If NVLink transfer takes one second for some data size, same transfer takes about 10 seconds over InfiniBand and 70 seconds over Ethernet. Not minor detail. This decides which parallelism strategies are feasible.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Two nodes, each with four GPUs joined by NVLink at 900 GB/s. The nodes are joined by InfiniBand at 50 to 100 GB/s, or Ethernet at 12.5 GB/s. Moving the same data takes 1 second on NVLink, about 10 on InfiniBand and about 70 on Ethernet."><title>Two nodes, each with four GPUs joined by NVLink at 900 GB/s. The nodes are joined by InfiniBand at 50 to 100 GB/s, or Ethernet at 12.5 GB/s. Moving the same data takes 1 second on NVLink, about 10 on InfiniBand and about 70 on Ethernet.</title><desc>GPUs in one node share a very fast link; crossing to another node is 10 to 70 times slower, which limits how you split the work.</desc>
<text class="h" x="16" y="22">Fast inside a node, slow between nodes</text>
<rect class="bx" x="16" y="38" width="180" height="96" rx="8"/>
<text class="s m" x="26" y="56">node 1</text>
<rect class="bxa" x="30" y="66" width="34" height="26" rx="3"/><rect class="bxa" x="72" y="66" width="34" height="26" rx="3"/><rect class="bxa" x="114" y="66" width="34" height="26" rx="3"/><rect class="bxa" x="156" y="66" width="34" height="26" rx="3"/>
<path class="la" d="M47,100 H173 M47,92 V100 M89,92 V100 M131,92 V100 M173,92 V100"/>
<text class="s ac" x="110" y="122" text-anchor="middle">NVLink 900 GB/s</text>
<rect class="bx" x="284" y="38" width="180" height="96" rx="8"/>
<text class="s m" x="294" y="56">node 2</text>
<rect class="bxa" x="298" y="66" width="34" height="26" rx="3"/><rect class="bxa" x="340" y="66" width="34" height="26" rx="3"/><rect class="bxa" x="382" y="66" width="34" height="26" rx="3"/><rect class="bxa" x="424" y="66" width="34" height="26" rx="3"/>
<path class="la" d="M315,100 H441 M315,92 V100 M357,92 V100 M399,92 V100 M441,92 V100"/>
<text class="s ac" x="378" y="122" text-anchor="middle">NVLink 900 GB/s</text>
<path class="lw" d="M196,86 H284"/>
<text class="s wa" x="240" y="78" text-anchor="middle">IB</text>
<text class="s wa" x="240" y="152" text-anchor="middle">InfiniBand 50–100 GB/s · Ethernet 12.5 GB/s</text>
<line class="gr" x1="16" y1="168" x2="464" y2="168"/>
<text class="h" x="16" y="194">Time to move the same data</text>
<text class="s" x="16" y="226">NVLink</text>
<rect class="bxa" x="110" y="214" width="5" height="16"/>
<text class="s" x="122" y="226">1 s</text>
<text class="s" x="16" y="262">InfiniBand</text>
<rect class="bxw" x="110" y="250" width="49" height="16"/>
<text class="s" x="166" y="262">~10 s</text>
<text class="s" x="16" y="298">Ethernet</text>
<rect class="bxw" x="110" y="286" width="340" height="16"/>
<text class="s" x="446" y="320" text-anchor="end">~70 s</text>
</svg>
<figcaption>GPUs in one node share a very fast link; crossing to another node is 10 to 70 times slower, which limits how you split the work.</figcaption>
</figure>

For **inference** scaling, life is easier. Each model replica serves requests independently, so machines can be added without communication between replicas. Put load balancer in front. Add replicas as traffic grows. Hard part is auto-scaling: GPUs cost money when idle and cold-start slowly — loading large model takes 30–60 seconds. For PetSnap, pre-warm some replicas for expected spikes instead of scaling from zero.

## Multi-GPU Strategies: Data, Tensor, and Pipeline Parallelism

When training needs multiple GPUs, next question is simple: how split work? Three strategies exist. Trade-offs differ. Concrete example makes them stick.

Assume PetSnap's 7B model has 32 transformer layers, and we have 4 GPUs on one machine.

**Data parallelism** is most intuitive. Every GPU gets full copy of model. Training data splits into 4 chunks — GPU 0 handles batch chunk 0, GPU 1 handles batch chunk 1, and so on. After each forward and backward pass, GPUs exchange gradient updates with **AllReduce** so every copy stays synchronized. This is what PyTorch's **DistributedDataParallel (DDP)** does. Easy to set up. Works when model fits on one GPU. But PetSnap's 7B model needs 105 GB for training. It does not fit on one A100. Data parallelism alone cannot help.

Then **Fully Sharded Data Parallelism (FSDP)** enters. Instead of replicating whole model on every GPU, FSDP shards parameters, gradients, optimizer states across GPUs. Each GPU holds only 1/N of model memory footprint, where N is number of GPUs. When layer needs full parameters for forward or backward pass, GPUs gather relevant shard, compute, then release it. Our 105 GB training job across 4 GPUs becomes about 26 GB per GPU. Each A100 handles that comfortably.

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy

# Wrap an existing model with FSDP — shards across all GPUs
model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,
    mixed_precision=MixedPrecision(param_dtype=torch.bfloat16),
)
# 105 GB model → ~26 GB per GPU across 4 A100s
# The trade-off: more communication between GPUs, but the model fits
```

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: plain data parallel puts the full 105 GB training state on each of four GPUs, above the 80 GB limit. Right: FSDP shards it so each GPU holds about 26 GB."><title>Left: plain data parallel puts the full 105 GB training state on each of four GPUs, above the 80 GB limit. Right: FSDP shards it so each GPU holds about 26 GB.</title><desc>Sharding weights, gradients and optimizer states over four GPUs turns one 105 GB job into four 26 GB pieces.</desc>
<text class="h" x="16" y="22">DDP vs FSDP on 4 × A100 80 GB</text>
<text class="s" x="134" y="46" text-anchor="middle">DDP: full copy each</text>
<text class="s" x="360" y="46" text-anchor="middle">FSDP: 1/4 each</text>
<path class="lw dash" d="M10,102 H222"/>
<text class="s wa" x="46" y="96" text-anchor="end">80 GB</text>
<rect class="bxw" x="50" y="62" width="36" height="168"/><rect class="bxw" x="94" y="62" width="36" height="168"/><rect class="bxw" x="138" y="62" width="36" height="168"/><rect class="bxw" x="182" y="62" width="36" height="168"/>
<text class="s wa" x="134" y="248" text-anchor="middle">105 GB each: OOM</text>
<path class="ln dash" d="M260,102 H460"/>
<text class="s m" x="460" y="96" text-anchor="end">80 GB limit</text>
<rect class="bxo" x="270" y="188" width="36" height="42"/><rect class="bxo" x="314" y="188" width="36" height="42"/><rect class="bxo" x="358" y="188" width="36" height="42"/><rect class="bxo" x="402" y="188" width="36" height="42"/>
<text class="s ok" x="356" y="248" text-anchor="middle">~26 GB each: fits</text>
<path class="ln" d="M10,230 H222 M260,230 H460"/>
<text class="s m" x="16" y="278">FSDP gathers a layer's shard when needed, then frees it.</text>
</svg>
<figcaption>Sharding weights, gradients and optimizer states over four GPUs turns one 105 GB job into four 26 GB pieces.</figcaption>
</figure>

**Tensor parallelism** slices differently. It does not split data or full memory footprint. It splits individual layers. Imagine PetSnap transformer layer with weight matrix shape [4096, 16384]. Tensor parallelism splits matrix into 4 columns — GPU 0 handles columns 0–4095, GPU 1 handles 4096–8191, and so on. Each GPU computes part of layer output, then results get combined. NVIDIA's **Megatron-LM** does this. Catch: GPUs must exchange partial results inside every layer. Communication must be extremely fast. NVLink works. InfiniBand does not. So tensor parallelism is viable only inside one node.

**Pipeline parallelism** splits model by layers. GPU 0 gets layers 0–7, GPU 1 gets layers 8–15, GPU 2 gets layers 16–23, GPU 3 gets layers 24–31. Data moves through GPU 0, then GPU 1, then GPU 2, then GPU 3 — assembly line style. Communication happens only between adjacent stages, and transfer size is smaller than in tensor parallelism. That tolerates higher-latency interconnects, so it works for multi-node training. Downside: **pipeline bubbles**. While GPU 0 processes micro-batch 2, GPU 3 may wait for micro-batch 1 to finish earlier stages. Idle time appears unless micro-batches are interleaved carefully.

<figure class="dg">
<svg viewBox="0 0 480 426" role="img" aria-label="Tensor parallel splits a 4096 by 16384 weight matrix into four column blocks of 4096, one per GPU, which must talk inside every layer. Pipeline parallel gives GPUs 0 to 3 layers 0-7, 8-15, 16-23 and 24-31, and only neighbours talk. A timeline of four micro-batches shows idle slots, the pipeline bubble."><title>Tensor parallel splits a 4096 by 16384 weight matrix into four column blocks of 4096, one per GPU, which must talk inside every layer. Pipeline parallel gives GPUs 0 to 3 layers 0-7, 8-15, 16-23 and 24-31, and only neighbours talk. A timeline of four micro-batches shows idle slots, the pipeline bubble.</title><desc>Tensor parallel cuts each layer into column blocks; pipeline parallel hands whole layer groups down a line, and the start and end of the line sit idle.</desc>
<defs><marker id="b1507b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Tensor parallel: split one layer</text>
<text class="s mono" x="40" y="44">W: [4096, 16384]</text>
<rect class="bxa" x="40" y="52" width="100" height="56"/><text class="s" x="90" y="74" text-anchor="middle">GPU 0</text><text class="s mono" x="90" y="96" text-anchor="middle">cols 0–4095</text>
<rect class="bxa" x="140" y="52" width="100" height="56"/><text class="s" x="190" y="74" text-anchor="middle">GPU 1</text><text class="s mono" x="190" y="96" text-anchor="middle">4096–8191</text>
<rect class="bxa" x="240" y="52" width="100" height="56"/><text class="s" x="290" y="74" text-anchor="middle">GPU 2</text><text class="s mono" x="290" y="96" text-anchor="middle">8192–12287</text>
<rect class="bxa" x="340" y="52" width="100" height="56"/><text class="s" x="390" y="74" text-anchor="middle">GPU 3</text><text class="s mono" x="390" y="96" text-anchor="middle">12288–16383</text>
<text class="s wa" x="16" y="128">talks inside every layer: NVLink, one node</text>
<line class="gr" x1="16" y1="142" x2="464" y2="142"/>
<text class="h" x="16" y="166">Pipeline parallel: split by layers</text>
<rect class="bxa" x="16" y="180" width="100" height="50" rx="6"/><text class="s" x="66" y="200" text-anchor="middle">GPU 0</text><text class="s" x="66" y="220" text-anchor="middle">layers 0–7</text>
<path class="la" d="M116,205 H130" marker-end="url(#b1507b)"/>
<rect class="bxa" x="132" y="180" width="100" height="50" rx="6"/><text class="s" x="182" y="200" text-anchor="middle">GPU 1</text><text class="s" x="182" y="220" text-anchor="middle">layers 8–15</text>
<path class="la" d="M232,205 H246" marker-end="url(#b1507b)"/>
<rect class="bxa" x="248" y="180" width="100" height="50" rx="6"/><text class="s" x="298" y="200" text-anchor="middle">GPU 2</text><text class="s" x="298" y="220" text-anchor="middle">layers 16–23</text>
<path class="la" d="M348,205 H362" marker-end="url(#b1507b)"/>
<rect class="bxa" x="364" y="180" width="100" height="50" rx="6"/><text class="s" x="414" y="200" text-anchor="middle">GPU 3</text><text class="s" x="414" y="220" text-anchor="middle">layers 24–31</text>
<text class="s ok" x="16" y="252">only neighbours talk: works across nodes</text>
<line class="gr" x1="16" y1="266" x2="464" y2="266"/>
<text class="h" x="16" y="290">Pipeline bubble (4 micro-batches)</text>
<text class="s" x="16" y="318">GPU 0</text>
<rect class="bxa" x="80" y="302" width="34" height="22"/><text class="s" x="97" y="318" text-anchor="middle">1</text>
<rect class="bxa" x="116" y="302" width="34" height="22"/><text class="s" x="133" y="318" text-anchor="middle">2</text>
<rect class="bxa" x="152" y="302" width="34" height="22"/><text class="s" x="169" y="318" text-anchor="middle">3</text>
<rect class="bxa" x="188" y="302" width="34" height="22"/><text class="s" x="205" y="318" text-anchor="middle">4</text>
<rect class="bxw dash" x="224" y="302" width="34" height="22"/>
<rect class="bxw dash" x="260" y="302" width="34" height="22"/>
<rect class="bxw dash" x="296" y="302" width="34" height="22"/>
<text class="s" x="16" y="344">GPU 1</text>
<rect class="bxw dash" x="80" y="328" width="34" height="22"/>
<rect class="bxa" x="116" y="328" width="34" height="22"/><text class="s" x="133" y="344" text-anchor="middle">1</text>
<rect class="bxa" x="152" y="328" width="34" height="22"/><text class="s" x="169" y="344" text-anchor="middle">2</text>
<rect class="bxa" x="188" y="328" width="34" height="22"/><text class="s" x="205" y="344" text-anchor="middle">3</text>
<rect class="bxa" x="224" y="328" width="34" height="22"/><text class="s" x="241" y="344" text-anchor="middle">4</text>
<rect class="bxw dash" x="260" y="328" width="34" height="22"/>
<rect class="bxw dash" x="296" y="328" width="34" height="22"/>
<text class="s" x="16" y="370">GPU 2</text>
<rect class="bxw dash" x="80" y="354" width="34" height="22"/>
<rect class="bxw dash" x="116" y="354" width="34" height="22"/>
<rect class="bxa" x="152" y="354" width="34" height="22"/><text class="s" x="169" y="370" text-anchor="middle">1</text>
<rect class="bxa" x="188" y="354" width="34" height="22"/><text class="s" x="205" y="370" text-anchor="middle">2</text>
<rect class="bxa" x="224" y="354" width="34" height="22"/><text class="s" x="241" y="370" text-anchor="middle">3</text>
<rect class="bxa" x="260" y="354" width="34" height="22"/><text class="s" x="277" y="370" text-anchor="middle">4</text>
<rect class="bxw dash" x="296" y="354" width="34" height="22"/>
<text class="s" x="16" y="396">GPU 3</text>
<rect class="bxw dash" x="80" y="380" width="34" height="22"/>
<rect class="bxw dash" x="116" y="380" width="34" height="22"/>
<rect class="bxw dash" x="152" y="380" width="34" height="22"/>
<rect class="bxa" x="188" y="380" width="34" height="22"/><text class="s" x="205" y="396" text-anchor="middle">1</text>
<rect class="bxa" x="224" y="380" width="34" height="22"/><text class="s" x="241" y="396" text-anchor="middle">2</text>
<rect class="bxa" x="260" y="380" width="34" height="22"/><text class="s" x="277" y="396" text-anchor="middle">3</text>
<rect class="bxa" x="296" y="380" width="34" height="22"/><text class="s" x="313" y="396" text-anchor="middle">4</text>
<text class="s wa" x="340" y="330">dashed = idle</text>
<text class="s wa" x="340" y="348">(the bubble)</text>
<text class="s m" x="80" y="420">time →</text>
</svg>
<figcaption>Tensor parallel cuts each layer into column blocks; pipeline parallel hands whole layer groups down a line, and the start and end of the line sit idle.</figcaption>
</figure>

In practice, large-scale training combines all three. **3D parallelism** means data parallelism across nodes, tensor parallelism inside node, pipeline parallelism across groups of nodes. Frontier labs use this for models with hundreds of billions of parameters. DeepSpeed and Megatron-LM provide machinery. For PetSnap's 7B model, FSDP across 4 GPUs on one node is enough. 3D approach becomes necessary around 70B+ scale.

Rule of thumb: doubling GPUs rarely halves training time. Communication overhead eats gains. 75% scaling efficiency — 8 GPUs delivering 6× throughput of 1 GPU — counts as good. Below 60%, money burns on communication. Benchmark before committing to larger clusters.

## The Three Cloud Kingdoms: SageMaker, Vertex AI, and Azure ML

Say PetSnap has grown. We train models regularly, serve millions of users, and choose cloud instead of buying hardware. Three platforms dominate: AWS SageMaker, GCP Vertex AI, Azure ML. Key question is not "best platform." Key question is: where does data already live?

**AWS SageMaker** is kitchen-sink option. It has service for almost everything — training jobs, real-time endpoints, batch inference, feature stores, pipelines, experiment tracking, AutoML (Autopilot), bias detection (Clarify). For PetSnap on AWS, training data goes to S3, training job gets defined with instance type and count, and SageMaker provisions GPU cluster, runs job, then tears cluster down. Billing covers training time only. No idle GPUs.

```python
from sagemaker.pytorch import PyTorch

estimator = PyTorch(
    entry_point="train.py",
    instance_count=2,
    instance_type="ml.g5.2xlarge",  # 1× A10G per node, 2 nodes total
    distribution={"torch_distributed": {"enabled": True}},
    hyperparameters={"epochs": 10, "lr": 1e-4},
)
estimator.fit({"train": "s3://petsnap-data/images/"})
# Cluster spins up → trains → saves model to S3 → tears down
```

Trade-off: SageMaker instances cost 20–40% more than raw EC2 GPU instances. Premium buys cluster management, auto-teardown, integration with rest of AWS ML stack. Teams that want focus on models often accept premium. Teams with strong DevOps skills may save money with raw EC2 plus custom orchestration.

**GCP Vertex AI** has two real differentiators. First: TPU access — Google's custom AI chips exist nowhere else. For teams using JAX, TPUs can be 30–50% cheaper per training-FLOP than equivalent NVIDIA GPUs. Second: Model Garden offers one-click fine-tuning and deployment for foundation models like Gemini, Llama, Mistral. Vertex AI Pipelines run on Kubeflow under hood, which is open-source and somewhat portable across clouds. Feature Store is backed by BigQuery, natural fit when data warehouse already lives there.

**Azure ML** wins on enterprise governance. Responsible AI Dashboard bundles fairness assessment, interpretability, error analysis, counterfactual explanations in one interface. It is most comprehensive of three. Azure OpenAI Service gives enterprise-grade GPT-4o access with data residency guarantees, VNet isolation, content filtering that regulated industries like healthcare and finance require. If PetSnap were veterinary AI company under data regulations, Azure would be strong choice for that reason alone.

Honest assessment: all three platforms can do almost everything. Feature checklists are converging. Real decider is **data gravity** — ML infrastructure orbits data. If PetSnap images already sit in S3, use SageMaker. Moving terabytes to another cloud costs money ($0.09 per GB of egress) and time. If analytics pipeline runs on BigQuery, use Vertex AI. If company is Microsoft shop with Active Directory and Power BI, use Azure ML. That is decision.

## Spot Instances: 70% Savings with a Catch

Cloud GPU instances at on-demand prices are expensive. PetSnap training on two A10G instances for 20 hours costs about $60. Fine. But training 70B model on 8× H100 nodes for one week costs more than $13,000. At that scale, cost optimization stops being optional.

**Spot instances** (AWS term) or **preemptible VMs** (GCP term) are cloud GPUs sold at 60–90% discount because provider uses spare capacity. Catch: cloud can reclaim them with as little as 30 seconds notice. Training job dies mid-step. If progress is not saved, everything since last checkpoint is gone.

Lesson is simple. Run training without checkpointing once, get burned once, never repeat. Spot requires checkpoint-and-resume pattern.

Pattern: save checkpoints to durable storage (S3, GCS) every N steps. When job restarts — because spot reclaimed instance or any other interruption happened — load latest checkpoint and continue. Loss is capped at N steps of work.

```python
import torch, os

CHECKPOINT_DIR = "s3://petsnap-checkpoints/"  # Durable storage, survives instance death
def save_checkpoint(model, optimizer, epoch, step, path):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
    }, path)

def resume_from_checkpoint(model, optimizer, checkpoint_dir):
    checkpoints = sorted(list_s3_objects(checkpoint_dir))
    if not checkpoints:
        return 0, 0  # Fresh start
    latest = torch.load(download(checkpoints[-1]))
    model.load_state_dict(latest["model"])
    optimizer.load_state_dict(latest["optimizer"])
    return latest["epoch"], latest["step"]

# Every 500 steps, save. If spot reclaims, we lose at most 500 steps.
# At 60-90% discount, the savings easily justify the occasional re-work.
```

For PetSnap training, spot instances with checkpointing every 500 steps cut compute bill by 60–70%. Job may get interrupted 2–3 times, losing maybe 20 minutes total across 20-hour run. Math strongly favors spot.

For inference, spot is riskier. Reclaimed instance means dropped requests — users stare at loading screen. Use spot for batch inference, like processing image queue overnight, where latency does not matter. Keep **on-demand** or **reserved instances** for real-time serving. Reserved instances (AWS) and committed use discounts (GCP) lock you into 1–3 year contracts at 30–60% savings over on-demand. Rule: commit only for baseline load — minimum compute always needed. Handle spikes with on-demand. Handle experiments with spot.

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="GPU use over one day. Reserved capacity covers the flat baseline. On-demand covers the daytime traffic spike. Spot covers overnight batch jobs and experiments."><title>GPU use over one day. Reserved capacity covers the flat baseline. On-demand covers the daytime traffic spike. Spot covers overnight batch jobs and experiments.</title><desc>Commit to reserved machines only for the load you always have, pay on-demand for peaks, and use spot for work that can wait.</desc>
<text class="h" x="16" y="22">Match the pricing to the load</text>
<rect class="bxo" x="60" y="160" width="390" height="40"/>
<text class="s" x="255" y="185" text-anchor="middle">reserved: always-on baseline</text>
<rect class="bx dash" x="60" y="118" width="98" height="42"/>
<text class="s" x="109" y="143" text-anchor="middle">spot: batch</text>
<path class="bxa" d="M206,160 C250,160 260,92 304,92 C348,92 358,160 401,160 Z"/>
<text class="s ac" x="304" y="80" text-anchor="middle">on-demand: spikes</text>
<path class="ln" d="M60,40 V200 H454"/>
<text class="s m" x="52" y="54" text-anchor="end">GPUs</text>
<text class="s m" x="60" y="218" text-anchor="middle">0h</text>
<text class="s m" x="158" y="218" text-anchor="middle">6h</text>
<text class="s m" x="255" y="218" text-anchor="middle">12h</text>
<text class="s m" x="353" y="218" text-anchor="middle">18h</text>
<text class="s m" x="450" y="218" text-anchor="middle">24h</text>
<text class="s wa" x="16" y="250">Real-time serving never on spot: a reclaim drops requests.</text>
</svg>
<figcaption>Commit to reserved machines only for the load you always have, pay on-demand for peaks, and use spot for work that can wait.</figcaption>
</figure>

## The On-Prem vs. Cloud Decision

Eventually every serious ML team asks one question: buy our own GPUs or not?

Arithmetic is more nuanced than either side admits. Cloud side says flexibility wins. On-prem side says hardware purchase saved 60%. Both can be right. Numbers decide.

Suppose PetSnap now runs GPU workloads 18 hours a day, 7 days a week. That is about 6,500 GPU-hours per year per GPU. In cloud, one A100 at $4/hour costs about $26,000/year. Buying A100-based server — around $150,000 for 8-GPU system, about $19,000 per GPU slot after amortization — plus $2,000/year for electricity and cooling gives about $21,000 for first year, then about $2,000/year for remaining life. Over three years, cloud costs about $78,000 per GPU. On-prem costs about $25,000 per GPU. Savings are real.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Cumulative cost per GPU over three years at 18 hours a day. Cloud A100 at 4 dollars per hour grows 26 thousand per year to 78 thousand. On-prem starts at 19 thousand and adds 2 thousand per year to 25 thousand."><title>Cumulative cost per GPU over three years at 18 hours a day. Cloud A100 at 4 dollars per hour grows 26 thousand per year to 78 thousand. On-prem starts at 19 thousand and adds 2 thousand per year to 25 thousand.</title><desc>At steady high use, owning the GPU costs about a third of renting it over three years.</desc>
<text class="h" x="16" y="22">One A100 slot, 18 h/day: total cost</text>
<line class="gr" x1="80" y1="130" x2="450" y2="130"/>
<path class="ln" d="M80,30 V230 H454"/>
<text class="s m" x="72" y="234" text-anchor="end">$0</text>
<text class="s m" x="72" y="134" text-anchor="end">$40k</text>
<text class="s m" x="72" y="40" text-anchor="end">$80k</text>
<path class="lw" d="M80,230 L200,165 L320,100 L440,35"/>
<circle class="fw" cx="440" cy="35" r="4"/>
<text class="s wa" x="430" y="40" text-anchor="end">cloud $78k</text>
<text class="s wa" x="330" y="112">+$26k/yr</text>
<path class="lo" d="M80,183 L200,178 L320,173 L440,168"/>
<circle class="fo" cx="440" cy="168" r="4"/>
<text class="s ok" x="440" y="160" text-anchor="end">on-prem $25k</text>
<text class="s ok" x="88" y="200">$19k up front, +$2k/yr</text>
<text class="s m" x="80" y="250" text-anchor="middle">year 0</text>
<text class="s m" x="200" y="250" text-anchor="middle">1</text>
<text class="s m" x="320" y="250" text-anchor="middle">2</text>
<text class="s m" x="440" y="250" text-anchor="middle">3</text>
<text class="s m" x="16" y="268">Only pays off if the GPUs stay busy for years.</text>
</svg>
<figcaption>At steady high use, owning the GPU costs about a third of renting it over three years.</figcaption>
</figure>

But hidden costs matter. On-prem means owning capacity planning — if PetSnap traffic doubles overnight, new GPUs do not appear in minutes. It means owning maintenance — when GPU fails, and at scale they do, spare hardware and skilled people are needed. It means owning cooling — room full of H100s throws huge heat. It means owning depreciation risk — $150,000 server bought today may be beaten by hardware costing half as much in 18 months.

Break-even point from most analyses: if GPU capacity stays at 40–50% utilization or higher for 3+ years, on-prem becomes cheaper. Below that, or with unpredictable workloads, cloud wins on flexibility.

Pattern that works for many teams: **on-prem for steady-state** — inference fleet running 24/7 — and **cloud for burst** — large training runs, experiments, traffic spikes. PetSnap might own 4 GPUs for always-on inference and rent cloud GPUs for monthly retraining. This captures benefits of both without full commitment to either.

## Serverless Inference: When You Don't Want GPUs at All

Question keeps coming up: what if team does not want to manage any of this?

**Serverless ML inference** means team deploys model and platform handles rest — provisioning GPUs when requests arrive, scaling to zero when traffic disappears, billing by millisecond of actual compute. No GPU instance to manage. No auto-scaler to configure. Model wakes when called and sleeps otherwise.

For early PetSnap — sporadic traffic, unpredictable usage, three-person team that wants model work instead of infrastructure work — serverless is compelling. AWS SageMaker Serverless Inference, Google Cloud Run with GPU support, and platforms like Modal and Replicate all offer this model.

Trade-off is **cold start latency**. If requests stop for a while, platform deallocates GPU. Next request triggers reallocation and model loading — from about 5 seconds for small model to 60+ seconds for large one. For PetSnap, user uploading photo and waiting 30 seconds for breed prediction gets bad experience. Serverless works when cold starts are acceptable — batch processing, internal tools, low-traffic APIs. It falls apart when consistent low latency matters.

Other limit: serverless platforms give less control over GPU type, quantization settings, batching strategy, memory configuration. If serving setup must squeeze every ounce of performance, serverless gets outgrown and dedicated instances with custom configs become necessary.

Good rule: use serverless for prototypes and internal tools. For production-facing inference with latency requirements, dedicated GPU instances plus proper auto-scaler are more reliable.

## Cluster Management: Kubernetes, Ray, or Managed Platforms

As PetSnap grows — multiple models, multiple teams, mix of training and inference workloads — somebody must decide how GPU resources get shared and orchestrated. This is cluster management question. Three main answers exist.

**Managed platforms** (SageMaker, Vertex AI, Azure ML) are lowest-resistance path. Team does not manage cluster at all. Jobs get submitted. Endpoints get deployed. Platform handles scheduling, scaling, GPU allocation. For PetSnap with team of 5–15 ML engineers, this is right starting point. Running own cluster is not worth overhead until pain shows up: auto-scaling mismatches traffic, container constraints block model architecture, or team needs fine-grained GPU scheduling priorities.

**Kubernetes** (K8s) is industry standard for running own cluster. It lets team request GPUs like CPU or memory, schedule jobs across machine pool, enforce resource quotas per team, and auto-scale serving deployments from metrics like queue depth or latency. **Kubeflow** adds ML-specific layers: pipeline orchestration, hyperparameter tuning via Katib, model serving via KServe. Investment is real. Installing, configuring, maintaining Kubeflow requires dedicated platform engineers. Best fit: organizations that already know Kubernetes and need multi-cloud portability.

**Ray** takes different path. It does not build on Kubernetes abstractions first. Ray provides its own distributed runtime where team writes Python and Ray handles cluster distribution. **Ray Train** orchestrates distributed training. **Ray Serve** handles serving with request batching and multi-model composition. **Ray Data** manages distributed preprocessing. Ray can run on Kubernetes via KubeRay operator or on bare VMs. Strength is composability. If PetSnap needs pipeline where breed classifier feeds health assessment model which feeds recommendation engine, Ray Serve wires pieces together in Python instead of YAML.

```python
from ray import serve

@serve.deployment(num_replicas=2, ray_actor_options={"num_gpus": 1})
class BreedClassifier:
    def __init__(self):
        self.model = load_model("petsnap-breed-v3")

    async def __call__(self, request):
        image = (await request.json())["image"]
        return self.model.predict(image)

# Each replica gets its own GPU. Ray handles load balancing and scaling.
app = BreedClassifier.bind()
serve.run(app, host="0.0.0.0", port=8000)
```

Honest recommendation: start with managed platforms. Move to Ray when team needs multi-model composition or has Python-heavy engineers who do not want Kubernetes. Move to Kubeflow/KServe when dedicated platform engineers exist and Kubernetes-native infrastructure must span multiple clouds or on-prem clusters.

## Recall
1. Which GPU number usually bottlenecks training, and which bottlenecks LLM inference?
2. Roughly how much memory does training a 7B model in BF16 with Adam need before activations?
3. How do FSDP, tensor parallelism and pipeline parallelism split work?
4. What is the real decider between SageMaker, Vertex AI and Azure ML?

<details><summary>Answers</summary>

1. Training is usually compute-bound (TFLOPS). LLM inference is usually memory-bandwidth-bound.
2. About 84 GB: 14 GB weights + 14 GB gradients + 56 GB optimizer states (FP32, two copies).
3. FSDP shards parameters, gradients and optimizer states across GPUs. Tensor parallelism splits individual layers (needs NVLink, one node). Pipeline parallelism splits the model by layers into stages.
4. Data gravity: use the cloud where your data already lives.

</details>

## Related on BackpropBytes
- [056 — The GPU: A Factory Floor, Not an Office](../topics/056-the-gpu-a-factory-floor-not-an-office.html)
- [Lineage: training precision formats](../learn/27-lineage-training-precision-formats.html)
- [128 — FP8 E4M3/E5M2 & MXFP8 (2022–) — per-tensor/block scaling, Hopper/Blackwell pretraining](../topics/128-fp8-e4m3-e5m2-mxfp8.html)
- [12 MLOps](../parts/12-mlops.html)
