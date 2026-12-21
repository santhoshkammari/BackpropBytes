# 503 — GPU cost and capacity planning

**Part:** 12 MLOps > Compute — Hardware, Containers, Kubernetes, Cloud
**Status:** done
**Date:** 2026-12-21
**Method:** Search → read vendor docs, pricing pages and papers → compute every example → report

## The question

A model that answers in 300 ms is not free. The bill is set by four numbers: how many GPUs, for how long, at what price, and how busy they are. Capacity planning picks the first two; cost planning picks the last two. This note does the arithmetic that connects them, then turns it into a recipe.

## 1. The unit of account: dollars per million tokens

GPUs are rented by the hour, but work is sold by the token. Convert:

    $/1M tokens = 277.78 × ($/GPU-hour) / (tokens per second per GPU)

Derivation: tokens/hour = tok/s × 3,600, so millions of tokens/hour = tok/s × 0.0036. Dividing the hourly price by that gives `$/M = price / (0.0036 × tok/s)`, which is the same as `277.78 × price / tok/s`.

At $4.69 per GPU-hour (Lambda H100 SXM list price, December 2026):

| tokens/s per GPU | $/1M tokens |
|---:|---:|
| 100 | 13.03 |
| 500 | 2.61 |
| 1,000 | 1.30 |
| 2,500 | 0.52 |
| 3,350 | 0.39 |

The same GPU is a 33× different product at 100 versus 3,350 tokens/s. That is why "which GPU" is never answered by TFLOPS alone.

Utilization is the second divisor. If you pay for 730 hours a month but the GPU is busy 30% of the time, each busy hour costs $4.69 / 0.30 = $15.63. At 70% it costs $6.70. Idle capacity is the most common reason a GPU bill is several times the estimate.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Cost per token comes from GPU price divided by throughput, and utilization divides again: 4.69 dollars per hour at 1000 tokens per second is 1.30 dollars per million tokens; at 30 percent utilization the effective price is 15.63 dollars per busy hour, or 4.34 dollars per million tokens.">
<text class="h" x="20" y="24">From $/hour to $/million tokens</text>
<rect class="bxa" x="20" y="44" width="140" height="44" rx="6"/>
<text class="s mono" x="90" y="62" text-anchor="middle">GPU price</text>
<text class="s m" x="90" y="78" text-anchor="middle">$4.69 / hr</text>
<path class="la" d="M160,66 H196" marker-end="url(#p503a)"/>
<rect class="bx" x="200" y="44" width="120" height="44" rx="6"/>
<text class="s mono" x="260" y="62" text-anchor="middle">÷ throughput</text>
<text class="s m" x="260" y="78" text-anchor="middle">1,000 tok/s</text>
<path class="la" d="M320,66 H356" marker-end="url(#p503a)"/>
<rect class="bxo" x="360" y="44" width="100" height="44" rx="6"/>
<text class="s mono" x="410" y="62" text-anchor="middle">$ / 1M tok</text>
<text class="s ok" x="410" y="78" text-anchor="middle">$1.30</text>
<path class="ln dash" d="M90,88 V116" marker-end="url(#p503b)"/>
<text class="s m" x="98" y="106">÷ utilization</text>
<rect class="bxw" x="20" y="120" width="140" height="44" rx="6"/>
<text class="s mono" x="90" y="138" text-anchor="middle">effective price</text>
<text class="s m" x="90" y="154" text-anchor="middle">30% busy → $15.63 / hr</text>
<path class="lw" d="M160,142 H196" marker-end="url(#p503c)"/>
<rect class="bx" x="200" y="120" width="120" height="44" rx="6"/>
<text class="s mono" x="260" y="138" text-anchor="middle">÷ throughput</text>
<text class="s m" x="260" y="154" text-anchor="middle">1,000 tok/s</text>
<path class="lw" d="M320,142 H356" marker-end="url(#p503c)"/>
<rect class="bxw" x="360" y="120" width="100" height="44" rx="6"/>
<text class="s mono" x="410" y="138" text-anchor="middle">$ / 1M tok</text>
<text class="s wa" x="410" y="154" text-anchor="middle">$4.34</text>
<text class="s m" x="20" y="196">Same GPU, different speeds:</text>
<text class="s mono" x="20" y="218">100 tok/s  → $13.03 / M</text>
<text class="s mono" x="20" y="238">1,000 tok/s → $1.30 / M</text>
<text class="s mono ok" x="20" y="258">3,350 tok/s → $0.39 / M</text>
<defs><marker id="p503a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p503b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p503c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Price per hour is only the starting point: divide by tokens per second, then divide again by how busy the GPU really is.</figcaption>
</figure>

## 2. Throughput math

### Two phases, two bottlenecks

- **Prefill** processes the prompt. It is a stack of large matrix multiplies, so it is **compute-bound**, and it sets time-to-first-token (TTFT).
- **Decode** generates one token per step. Each step must read the weights and the KV cache, so it is **memory-bound**, and it sets time-per-output-token (TPOT, also called inter-token latency).

Serving systems schedule both phases together (chunked prefill in vLLM mixes them so a long prompt does not stall decode).

### Decode is a bandwidth problem

Every decode step reads the weights once (shared by the batch) and the KV cache of every request in the batch:

    time per step ≈ (weights_bytes + KV_bytes(batch)) / HBM_bandwidth
    throughput     = batch / time per step

Worked example: an 8B model in FP16 has 16 GB of weights. On an H100 with 3.35 TB/s:

- Batch 1, short context: 16 GB / 3.35 TB/s = 4.8 ms per token → **209 tokens/s**.
- Batch 32, 4k context: KV = 32 requests × 4,096 tokens × 128 KiB = 16 GiB. (16 + 16) GB / 3.35 TB/s ≈ 9.6 ms per step → **≈3,300 tokens/s** aggregate.

The compute in that step is 2 × 8e9 × 32 = 0.51 TFLOP, which is 0.5 ms at the 989 TFLOPS dense BF16 peak. Bandwidth dominates by about 20×. This is why HBM, not TFLOPS, decides decode speed.

### Prefill and training are FLOP problems

- Inference forward pass: about **2·N** FLOPs per token, for N parameters.
- Training: about **6·N** per token (forward plus backward), so a run over D tokens costs about **6·N·D** FLOPs.
- **MFU** (model FLOPs utilization) = achieved FLOP/s ÷ peak FLOP/s. Always check whether the "peak" is dense or sparse: NVIDIA's H100 headline of 1,979 TFLOPS BF16 is with sparsity, so the dense number is 989.

Prefill example: 8B model, 4,096-token prompt → 2 × 8e9 × 4,096 = 65.5 TFLOP. At 989 TFLOPS that is 66 ms; at 30% MFU it is 221 ms. That is the TTFT floor before queueing.

Training example: 8B model on 1T tokens → 6 × 8e9 × 1e12 = 4.8e22 FLOP. At 40% MFU on H100s: 33,700 GPU-hours, about **$158k** at $4.69/hour. (Chinchilla's result says a compute-optimal run uses roughly 20 tokens per parameter, so these two sides of the bill are linked.)

### The roofline: where the two regimes meet

Arithmetic intensity is FLOPs per byte moved. The **ridge point** is peak FLOP/s ÷ peak bandwidth:

    989 TFLOP/s ÷ 3.35 TB/s ≈ 295 FLOP/byte   (H100, dense BF16)

Decode at batch B has an intensity of roughly **B FLOP/byte**: each weight byte read does 2 FLOPs for each of B tokens. Below 295 you are on the memory roof; above it, on the compute roof. Real decode batches sit below the ridge, so decode is memory-bound; long prefill has high intensity and hits the compute roof.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Roofline for an H100: the memory roof rises with arithmetic intensity at 3.35 terabytes per second, and the compute roof is flat at 989 teraflops. They meet at the ridge point of 295 flops per byte. Decode at batch 1 and batch 32 sits on the memory roof; prefill sits on the compute roof.">
<text class="h" x="20" y="24">Roofline: memory roof, then compute roof</text>
<path class="ln" d="M60,230 H440"/>
<path class="ln" d="M60,230 V60"/>
<text class="s m" x="250" y="268" text-anchor="middle">arithmetic intensity (FLOP / byte, log scale)</text>
<text class="s m" x="20" y="150" transform="rotate(-90 20 150)" text-anchor="middle">FLOP/s</text>
<text class="s m" x="60" y="248" text-anchor="middle">1</text>
<text class="s m" x="187" y="248" text-anchor="middle">10</text>
<text class="s m" x="313" y="248" text-anchor="middle">100</text>
<text class="s m" x="440" y="248" text-anchor="middle">1000</text>
<path class="la" d="M60,230 L373,80"/>
<path class="lo" d="M373,80 H440"/>
<path class="gr dash" d="M373,80 V230"/>
<text class="s ac" x="200" y="180" transform="rotate(-24 200 180)">memory roof: 3.35 TB/s × intensity</text>
<text class="s ok" x="406" y="70" text-anchor="middle">compute roof: 989 TFLOP/s</text>
<text class="s m" x="373" y="248" text-anchor="middle">295</text>
<text class="s m" x="373" y="52" text-anchor="middle">ridge</text>
<circle class="fa" cx="60" cy="230" r="4"/>
<text class="s" x="70" y="222">decode B=1</text>
<circle class="fa" cx="227" cy="190" r="4"/>
<text class="s" x="236" y="184">decode B=32</text>
<circle class="fo" cx="400" cy="80" r="4"/>
<text class="s ok" x="400" y="98" text-anchor="middle">prefill / training</text>
</svg>
<figcaption>Left of the ridge, more bandwidth buys speed; right of it, only more FLOPs do. Decode lives on the left, prefill and training on the right.</figcaption>
</figure>

## 3. KV cache: the memory that caps the batch

Per token, per layer, the cache stores a key and a value vector:

    KV bytes/token = 2 × layers × KV_heads × head_dim × bytes_per_element

For an 8B model with 32 layers, 8 KV heads, head dim 128, FP16: 2 × 32 × 8 × 128 × 2 = 131,072 bytes = **128 KiB per token**.

- 4k context: 0.5 GiB per request.
- 100 concurrent 4k requests: 50 GiB.
- A 70B model with 80 layers and the same KV shape: 320 KiB per token, 1.25 GiB per request at 4k.

Consequences:

- The batch is capped by `(GPU memory − weights − activations) ÷ KV per request`.
- Long context costs memory linearly and attention compute quadratically.
- Fragmentation wastes memory. PagedAttention stores KV in fixed blocks, and vLLM improved serving throughput 2–4× at the same latency (arXiv 2309.06180).
- At batch 512 with 2,048-token contexts, KV can reach 3 TB, three times the model size (Lilian Weng).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Stacked bars on an 80 gigabyte H100 at 4k context: weights are 16 gigabytes; KV cache is 0.5 gigabytes at batch 1, 16 gigabytes at batch 32, and 64 gigabytes at batch 128, which fills the GPU.">
<text class="h" x="20" y="24">8B weights + KV at 4k context (GiB)</text>
<path class="ln" d="M70,250 H450"/>
<path class="ln" d="M70,250 V70"/>
<text class="s m" x="62" y="254" text-anchor="end">0</text>
<text class="s m" x="62" y="209" text-anchor="end">20</text>
<text class="s m" x="62" y="164" text-anchor="end">40</text>
<text class="s m" x="62" y="119" text-anchor="end">60</text>
<text class="s m" x="62" y="74" text-anchor="end">80</text>
<path class="lw dash" d="M70,70 H450"/>
<text class="s wa" x="450" y="62" text-anchor="end">H100 80 GB</text>
<rect class="bxa" x="110" y="214" width="70" height="36"/>
<rect class="bxo" x="110" y="213" width="70" height="1"/>
<text class="s m" x="145" y="270" text-anchor="middle">B=1</text>
<text class="s" x="145" y="205" text-anchor="middle">16.5</text>
<rect class="bxa" x="230" y="214" width="70" height="36"/>
<rect class="bxo" x="230" y="178" width="70" height="36"/>
<text class="s m" x="265" y="270" text-anchor="middle">B=32</text>
<text class="s" x="265" y="170" text-anchor="middle">32</text>
<rect class="bxa" x="350" y="214" width="70" height="36"/>
<rect class="bxo" x="350" y="70" width="70" height="144"/>
<text class="s m" x="385" y="270" text-anchor="middle">B=128</text>
<text class="s" x="385" y="62" text-anchor="middle">80</text>
<rect class="bxa" x="180" y="284" width="12" height="8"/>
<text class="s m" x="198" y="292">weights</text>
<rect class="bxo" x="300" y="284" width="12" height="8"/>
<text class="s m" x="318" y="292">KV cache</text>
</svg>
<figcaption>Weights are fixed; KV grows with batch × context. At 4k context, 128 concurrent requests fill an 80 GB H100.</figcaption>
</figure>

## 4. Batch size versus latency

A bigger batch raises throughput up to a point, and makes every request slower:

- **TTFT** grows with queue wait plus prefill.
- **TPOT** grows with batch, because each step touches more KV.
- The curve has a **knee**: past it you add latency for little extra throughput.

**Little's law** connects the two: `concurrency = arrival rate × latency`. 10 QPS at 2 s means 20 requests in flight. That is the batch you must hold, and the KV you must fit.

**Queueing** explains why 100% utilization is a trap. For M/M/1, expected wait is `ρ/(1−ρ)` service times:

| utilization ρ | wait (service times) |
|---:|---:|
| 0.5 | 1.0 |
| 0.7 | 2.3 |
| 0.9 | 9.0 |
| 0.95 | 19.0 |

Plan for 60–70% average utilization, not 95%. Continuous batching (Orca, vLLM) admits and retires requests every step instead of waiting for a static batch to drain, which improves both latency and throughput.

## 5. Picking a GPU

Four questions, in order:

1. **Does it fit?** weights + KV + activations ≤ memory.
2. **Is decode fast enough?** bandwidth-bound; more bandwidth means more tokens/s.
3. **Is prefill or training fast enough?** compute-bound; more dense TFLOPS means lower TTFT and shorter jobs.
4. **What does it cost per unit of work?** `$/hour ÷ measured tokens/s at your SLA`.

| GPU | Memory | Bandwidth | TDP | Rent (Dec 2026) |
|---|---|---:|---:|---:|
| H100 SXM | 80 GB HBM3 | 3.35 TB/s | up to 700 W | $4.69/hr |
| H200 SXM | 141 GB HBM3e | 4.8 TB/s | up to 700 W | higher |
| A100 80GB | 80 GB HBM2e | 2.04 TB/s | 400 W | $3.19/hr |
| L40S | 48 GB GDDR6 | 864 GB/s | — | lower |
| L4 | 24 GB GDDR6 | 300 GB/s | 72 W | much lower |
| MI300X | 192 GB HBM3 | 5.3 TB/s | 750 W | varies |

(Sources: NVIDIA product pages, AMD, Lambda pricing.)

Rules of thumb:

- Memory decides whether it fits; bandwidth decides decode; compute decides prefill and training.
- H100 → H200 is the same compute with 1.76× the memory and 1.43× the bandwidth: better for big models and long context.
- L40S and L4 are cheap with low bandwidth: fine for small models, embeddings, vision and dev; weak for big-model decode.
- MI300X has the most memory (192 GB) and high bandwidth; check that your software stack supports it before committing.
- Consumer cards are cheap per FLOP but small, without NVLink or data-center support.
- Multi-GPU: H100 NVLink is 900 GB/s versus 128 GB/s over PCIe Gen5. Tensor parallelism over PCIe is about 7× slower on the interconnect, so it can lose more than it gains.

## 6. Spot versus reserved versus on-demand

| Option | Discount | Commitment | Can you lose it? | Use for |
|---|---|---|---|---|
| On-demand | 0% | none | no | bursts, spiky traffic, short jobs |
| Savings plan / reserved | up to 72% (AWS), 36–72% (Azure), up to 70% (GCP CUD) | 1–3 years | no, you pay anyway | the steady baseline |
| Spot / preemptible | up to 90% (AWS) | none | yes, with a short warning (two minutes on AWS, except hibernation) | training with checkpoints, batch inference, data prep |
| Capacity block / reservation | small or none | days to months | no | guaranteed peak capacity |

**Break-even.** If reserved costs a fraction f of on-demand, reserved wins when average utilization `u > f`:

    f × P × 730  (reserved)   vs   P × 730 × u  (on-demand)

A 3-year plan at half the on-demand price breaks even at 50% utilization. At 30% you lose money by committing.

**Spot's real price** is `spot price ÷ (1 − wasted fraction)`. If spot is 30% of on-demand and an interruption wastes 10% of the work, the effective price is 33% of on-demand: still about 3× cheaper, but only for work that can restart.

Decision rules:

- One replica serving a latency SLO: on-demand or reserved. Never single-replica spot.
- Several replicas plus a spare: spot for the flexible extra replicas.
- Long training: spot with frequent checkpoints, or a capacity block for the final run.
- Batch or offline: spot by default.
- Steady floor of demand: reserved. Everything above it: on-demand or spot.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Cost per GPU-hour against utilization: on-demand rises linearly from 0 to 4.69 dollars, reserved is flat at 2.35 dollars. They cross at 50 percent utilization; below that on-demand is cheaper, above it reserved is cheaper.">
<text class="h" x="20" y="24">Reserved break-even at 50% utilization</text>
<path class="ln" d="M60,230 H430"/>
<path class="ln" d="M60,230 V60"/>
<text class="s m" x="60" y="250" text-anchor="middle">0%</text>
<text class="s m" x="152" y="250" text-anchor="middle">25%</text>
<text class="s m" x="245" y="250" text-anchor="middle">50%</text>
<text class="s m" x="337" y="250" text-anchor="middle">75%</text>
<text class="s m" x="430" y="250" text-anchor="middle">100%</text>
<text class="s m" x="245" y="272" text-anchor="middle">average utilization</text>
<text class="s m" x="52" y="234" text-anchor="end">$0</text>
<text class="s m" x="52" y="154" text-anchor="end">$2.35</text>
<text class="s m" x="52" y="75" text-anchor="end">$4.69</text>
<path class="la" d="M60,230 L430,71"/>
<path class="lo" d="M60,150 H430"/>
<path class="gr dash" d="M245,150 V230"/>
<circle class="fo" cx="245" cy="150" r="4"/>
<text class="s ac" x="330" y="120">on-demand</text>
<text class="s ok" x="330" y="142">reserved</text>
<text class="s wa" x="80" y="190">on-demand cheaper</text>
<text class="s ok" x="255" y="190">reserved cheaper</text>
</svg>
<figcaption>Flat reserved cost crosses the on-demand line at the discount fraction: half price breaks even at half utilization.</figcaption>
</figure>

## 7. Capacity planning recipe

Inputs: peak request rate, output tokens per request, input tokens, and a latency target (p95). Benchmark tokens/s per GPU at that target; never use a vendor peak number.

1. Peak token rate = QPS × output tokens per request (handle prefill tokens separately).
2. GPUs for decode = `ceil(peak token rate ÷ per-GPU tokens/s)`.
3. Memory check: `concurrent requests × KV per request ≤ GPUs × (memory − weights)`, with concurrency = QPS × latency (Little).
4. Add headroom (×1.3) and N+1 (one spare).
5. Monthly cost = `GPUs × 730 × $/hour`.
6. Sanity check: peak utilization = demand ÷ capacity, target 60–70%.

Worked example:

- 50 QPS peak × 500 output tokens = 25,000 tokens/s.
- A benchmark shows 2,500 tokens/s per H100 at p95 TPOT ≤ 50 ms.
- 25,000 ÷ 2,500 = 10 GPUs; × 1.3 = 13; + 1 spare = **14**.
- 14 × 730 × $4.69 = **$47,932 per month**.
- Cost per million output tokens at that SLA: 4.69 / (0.0036 × 2,500) = **$0.52**.
- If average demand is 20 QPS, average utilization is about 40%, so the real cost per request is 2.5× the peak-time number. Size for peak;, but watch average utilization for the bill.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Capacity pipeline: 50 queries per second times 500 tokens is 25,000 tokens per second; divided by 2,500 per GPU is 10 GPUs; times 1.3 headroom is 13; plus one spare is 14 GPUs; times 730 hours and 4.69 dollars is 47.9 thousand dollars per month. Memory check: 100 concurrent requests times 0.5 gigabytes is 50 gigabytes, below the fleet's free memory.">
<text class="h" x="20" y="24">From demand to a monthly bill</text>
<rect class="bxa" x="20" y="44" width="100" height="48" rx="6"/>
<text class="s mono" x="70" y="63" text-anchor="middle">demand</text>
<text class="s m" x="70" y="80" text-anchor="middle">50 QPS × 500</text>
<path class="la" d="M120,68 H136" marker-end="url(#p503d)"/>
<rect class="bx" x="140" y="44" width="100" height="48" rx="6"/>
<text class="s mono" x="190" y="63" text-anchor="middle">token rate</text>
<text class="s m" x="190" y="80" text-anchor="middle">25,000 /s</text>
<path class="la" d="M240,68 H256" marker-end="url(#p503d)"/>
<rect class="bx" x="260" y="44" width="100" height="48" rx="6"/>
<text class="s mono" x="310" y="63" text-anchor="middle">per GPU</text>
<text class="s m" x="310" y="80" text-anchor="middle">2,500 /s</text>
<path class="la" d="M360,68 H376" marker-end="url(#p503d)"/>
<rect class="bxo" x="380" y="44" width="80" height="48" rx="6"/>
<text class="s mono" x="420" y="63" text-anchor="middle">GPUs</text>
<text class="s ok" x="420" y="80" text-anchor="middle">10</text>
<rect class="bx" x="20" y="130" width="100" height="48" rx="6"/>
<text class="s mono" x="70" y="149" text-anchor="middle">headroom</text>
<text class="s m" x="70" y="166" text-anchor="middle">× 1.3 = 13</text>
<path class="la" d="M120,154 H136" marker-end="url(#p503d)"/>
<rect class="bx" x="140" y="130" width="100" height="48" rx="6"/>
<text class="s mono" x="190" y="149" text-anchor="middle">redundancy</text>
<text class="s m" x="190" y="166" text-anchor="middle">+ 1 = 14</text>
<path class="la" d="M240,154 H256" marker-end="url(#p503d)"/>
<rect class="bx" x="260" y="130" width="100" height="48" rx="6"/>
<text class="s mono" x="310" y="149" text-anchor="middle">hours</text>
<text class="s m" x="310" y="166" text-anchor="middle">730 × $4.69</text>
<path class="la" d="M360,154 H376" marker-end="url(#p503d)"/>
<rect class="bxw" x="380" y="130" width="80" height="48" rx="6"/>
<text class="s mono" x="420" y="149" text-anchor="middle">bill</text>
<text class="s wa" x="420" y="166" text-anchor="middle">$47.9k</text>
<rect class="bx" x="20" y="216" width="440" height="70" rx="6"/>
<text class="s mono" x="36" y="240">memory check (separate from throughput)</text>
<text class="s m" x="36" y="260">concurrent = 50 QPS × 2 s = 100 requests (Little)</text>
<text class="s m" x="36" y="278">100 × 0.5 GiB KV = 50 GiB ≤ 14 GPUs × 64 GiB free</text>
<text class="s m" x="20" y="316">Headroom covers spikes; the spare covers a GPU failure.</text>
<text class="s m" x="20" y="334">Round up: 14 GPUs, $47,932 per month at list.</text>
<defs><marker id="p503d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Throughput sets the GPU count, headroom and redundancy set the fleet, and the fleet sets the bill. Memory is a separate gate.</figcaption>
</figure>

## 8. What the GPU-hour price hides

The sticker price is not the cost. Add:

- **Idle time**, the big one: a 14-GPU fleet at 40% average utilization costs 2.5× its busy-hour price.
- Storage, network egress, load balancers, logging and the control plane.
- Staff and tooling.
- Power and cooling, if you own the hardware.

**On-prem TCO**, with assumptions clearly labelled:

- 8×H100 server at $300k, 3-year life → $100k/year.
- 10 kW IT load, PUE 1.4, $0.10/kWh → 122,640 kWh/year → $12,264/year.
- Total ≈ $112k/year for 70,080 GPU-hours.
- At 100% utilization: $1.60/GPU-hour. At 60%: $2.67. At 40%: $4.00.
- Versus $4.69 cloud: break-even at **34%** utilization. Add $50k/year of staff and network and it moves to **49%**.

So on-prem wins only if you can keep it busy; cloud wins for spiky or uncertain demand. A GPU is a depreciating asset: idle or not, it loses value.

**Carbon** follows the same math: kWh × grid carbon intensity. A 700 W GPU-hour at 400 gCO2/kWh is 0.28 kg; with PUE 1.4 it is 0.39 kg. Part 12 has a separate note on the carbon cost of ML.

## 9. Gotchas

- Price per GPU-hour is not cost. Cost is price ÷ utilization ÷ throughput.
- Peak TFLOPS is not throughput. Memory bandwidth usually binds decode.
- "Reserved" is not free when idle; it is a bet on utilization.
- Spot is not cheap if the job restarts every two hours. Checkpoint, or do not use it.
- Benchmark at your SLA and your sequence lengths. Vendor numbers use best-case batches.
- Tokens are not comparable across tokenizers: the same text is about 19% longer in Llama 2's tokenizer than ChatGPT's (Databricks).
- Context length is a bill multiplier: KV grows linearly and attention compute quadratically.
- Power per rack can cap you before the budget does.

## Sources

- NVIDIA H100, H200, L40S, L4, A100 product pages: https://www.nvidia.com/en-us/data-center/h100/ · /h200/ · /l40s/ · /l4/ · /a100/
- AMD Instinct MI300X: https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html
- Lambda GPU pricing (Dec 2026): https://www.lambda.ai/pricing
- Instance price data: https://instances.vantage.sh/
- AWS Spot (up to 90% off): https://aws.amazon.com/ec2/spot/ · interruption behaviour: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html
- AWS Savings Plans (up to 72%): https://aws.amazon.com/savingsplans/
- Google Cloud committed use discounts: https://cloud.google.com/compute/docs/instances/committed-use-discounts-overview
- Azure Reserved VM Instances (36–72%): https://azure.microsoft.com/en-us/pricing/reserved-vm-instances/
- Transformer Inference Arithmetic: https://kipp.ly/transformer-inference-arithmetic/
- Mastering LLM Techniques: Inference Optimization (NVIDIA): https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/
- vLLM optimization docs: https://docs.vllm.ai/en/latest/configuration/optimization.html
- Hugging Face KV cache docs: https://huggingface.co/docs/transformers/en/kv_cache
- PagedAttention / vLLM: https://arxiv.org/abs/2309.06180
- Roofline model: https://en.wikipedia.org/wiki/Roofline_model
- Little's law: https://en.wikipedia.org/wiki/Little%27s_law
- M/M/c queue: https://en.wikipedia.org/wiki/M/M/c_queue
- Lilian Weng, LLM inference optimization: https://lilianweng.github.io/posts/2023-01-10-inference-optimization/
- Databricks LLM inference performance engineering: https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices
- Anyscale, continuous batching: https://www.anyscale.com/blog/continuous-batching-llm-inference
- EleutherAI, Transformer Math 101: https://blog.eleuther.ai/transformer-math/
- Scaling laws: https://arxiv.org/abs/2001.08361 · Chinchilla: https://arxiv.org/abs/2203.15556 · PaLM: https://arxiv.org/abs/2204.02311
- Megatron-LM: https://arxiv.org/abs/2104.04473 · ZeRO: https://arxiv.org/abs/1910.02054 · FlashAttention: https://arxiv.org/abs/2205.14135
