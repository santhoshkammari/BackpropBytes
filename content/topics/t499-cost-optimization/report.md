# 499 — Cost optimization

**Part:** 12 MLOps > System Design & Optimization
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## The shape of the problem

A cloud bill is a rate multiplied by a quantity: `cost = price per unit × units consumed`. For ML the units are GPU-hours, GB-months, tokens, and GB transferred. Optimization therefore has only three moves: use fewer units (usage optimization), pay less per unit (rate optimization), or change what you buy so the same outcome needs fewer units (value optimization). The FinOps Foundation defines FinOps as "an operational framework and cultural practice which maximizes the business value of technology, enables timely data-driven decision making, and creates financial accountability through collaboration between engineering, finance, and business teams" (https://www.finops.org/framework/). Cost is a constraint, not the objective: the cheapest run that does not ship is the most expensive run.

What makes ML different from ordinary cloud workloads:

- **Lumpy, spiky spend.** One training job can cost more than a year of serving. A single GPU node costs hundreds of times a small VM, and it is either saturated or idle.
- **Wasted capacity is invisible.** A CPU service at 10% utilization is cheap; a GPU at 10% utilization is a bonfire. Utilization must be measured in *useful* work (MFU), not “busy”.
- **The unit is the product.** Cost per 1k tokens, per prediction, per training run, per successful document parsed. These are the numbers that can be compared across teams and tied to business value.
- **Many knobs are engineering knobs.** Batching, caching, quantization, distillation and checkpointing are as much cost levers as reserved instances.

## FinOps for ML

The FinOps Framework is built around three phases that repeat: **Inform** (visibility and allocation), **Optimize** (rates and usage), and **Operate** (continuous improvement) (https://www.finops.org/framework/phases/). Its domains are Understand Usage & Cost, Quantify Business Value, Optimize Usage & Cost, and Manage the FinOps Practice (https://www.finops.org/framework/). AI is now a technology category of its own in the framework (https://www.finops.org/framework/technology-categories/ai/), and the FOCUS specification standardizes the billing data that feeds all of it (https://focus.finops.org/).

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="The FinOps loop: Inform sees cost and usage, Optimize picks the levers, Operate acts and measures, then the loop returns to Inform.">
<defs><marker id="r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="30" width="130" height="50" rx="6"/>
<text x="85" y="60" text-anchor="middle">Inform</text>
<rect class="bx" x="175" y="30" width="130" height="50" rx="6"/>
<text x="240" y="60" text-anchor="middle">Optimize</text>
<rect class="bx" x="330" y="30" width="130" height="50" rx="6"/>
<text x="395" y="60" text-anchor="middle">Operate</text>
<path class="la" d="M150,55 H172" marker-end="url(#r2a)"/>
<path class="la" d="M305,55 H327" marker-end="url(#r2a)"/>
<text class="s m" x="85" y="100" text-anchor="middle">see cost + usage</text>
<text class="s m" x="240" y="100" text-anchor="middle">pick the levers</text>
<text class="s m" x="395" y="100" text-anchor="middle">act and measure</text>
<path class="ln dash" d="M450,80 V128 H8 V55 H17" marker-end="url(#r2a)"/>
<text class="s m" x="240" y="162" text-anchor="middle">repeat: the loop never ends</text>
</svg>
<figcaption>Inform → Optimize → Operate, forever. Each turn should shrink a unit cost, not just a monthly total.</figcaption>
</figure>

The four practices that make it real:

1. **Allocation and tagging.** Every GPU, bucket and endpoint carries `team`, `project`, `env` and `workload` tags, so spend lands on an owner. Shared clusters need namespace or queue labels; untagged spend is the default bucket nobody defends.
2. **Showback and chargeback.** Showback publishes each team's cost; chargeback moves it onto their budget. Showback changes behavior with much less political cost, so start there.
3. **Unit economics.** The framework's Unit Economics capability asks for metrics that connect technology use to product value, and distinguishes resource-efficiency metrics from business metrics (https://www.finops.org/framework/capabilities/unit-economics/). For ML: cost per 1k tokens, cost per training run, cost per 1k predictions, cost per document ingested.
4. **Anomaly detection, budgets and forecasting.** Training clusters make spend jump by thousands of dollars in an hour. Alert on rate-of-change and on idle GPU-hours, not only on the monthly total.

A useful maturity ladder: (a) you can see the bill; (b) you can attribute it; (c) you can predict it; (d) engineers change designs because of it; (e) unit cost falls while quality rises.

## Cloud cost structure

Every cloud bill has the same skeleton, and each line has a different optimization.

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="The ML bill splits into four buckets: compute for training, tuning and inference; storage for datasets, checkpoints and embeddings; network for internet egress and cross-zone traffic; and idle waste such as notebooks, endpoints and orphaned disks.">
<defs><marker id="r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="10" width="140" height="34" rx="6"/>
<text x="240" y="32" text-anchor="middle">ML bill</text>
<path class="ln" d="M240,44 V64" marker-end="url(#r1a)"/>
<path class="gr" d="M55,64 H385"/>
<path class="ln" d="M55,64 V78" marker-end="url(#r1a)"/>
<path class="ln" d="M165,64 V78" marker-end="url(#r1a)"/>
<path class="ln" d="M275,64 V78" marker-end="url(#r1a)"/>
<path class="ln" d="M385,64 V78" marker-end="url(#r1a)"/>
<rect class="bx" x="10" y="80" width="90" height="34" rx="5"/>
<text x="55" y="102" text-anchor="middle">Compute</text>
<rect class="bx" x="120" y="80" width="90" height="34" rx="5"/>
<text x="165" y="102" text-anchor="middle">Storage</text>
<rect class="bx" x="230" y="80" width="90" height="34" rx="5"/>
<text x="275" y="102" text-anchor="middle">Network</text>
<rect class="bxw" x="340" y="80" width="90" height="34" rx="5"/>
<text x="385" y="102" text-anchor="middle">Idle waste</text>
<text class="s m" x="55" y="136" text-anchor="middle">training</text>
<text class="s m" x="55" y="152" text-anchor="middle">tuning</text>
<text class="s m" x="55" y="168" text-anchor="middle">inference</text>
<text class="s m" x="165" y="136" text-anchor="middle">datasets</text>
<text class="s m" x="165" y="152" text-anchor="middle">checkpoints</text>
<text class="s m" x="165" y="168" text-anchor="middle">embeddings</text>
<text class="s m" x="275" y="136" text-anchor="middle">internet egress</text>
<text class="s m" x="275" y="152" text-anchor="middle">cross-zone</text>
<text class="s m" x="275" y="168" text-anchor="middle">NAT processing</text>
<text class="s m" x="385" y="136" text-anchor="middle">notebooks</text>
<text class="s m" x="385" y="152" text-anchor="middle">endpoints</text>
<text class="s m" x="385" y="168" text-anchor="middle">orphan disks</text>
</svg>
<figcaption>Four buckets, four different fixes: utilization, tiering, placement, and deletion.</figcaption>
</figure>

**Compute** is usually the dominant line for ML. It is priced per instance-hour, with a menu of commitment levels: on-demand (flexible, most expensive), savings plans or reserved capacity (cheaper for steady load; AWS advertises up to 72% off with Savings Plans, https://aws.amazon.com/savingsplans/), committed-use discounts on Google Cloud (https://cloud.google.com/compute/docs/instances/committed-use-discounts-overview), and Spot (cheapest, interruptible). GPU generation matters too: AWS says P5 instances can reduce the cost to train ML models by up to 40% versus the previous generation, while giving 8 H100s, 640 GB of HBM and 3,200 Gbps of EFA networking per instance (https://aws.amazon.com/ec2/instance-types/p5/).

**Storage** is priced per GB-month, plus requests and retrieval, and almost every tier has a minimum storage duration and an early-deletion fee. AWS S3 ranges from Standard through Infrequent Access to Glacier Instant Retrieval, Flexible Retrieval and Deep Archive, with Intelligent-Tiering moving objects automatically (40% lower-cost infrequent tier, 68% lower archive-instant tier, up to 95% savings in Deep Archive) (https://aws.amazon.com/s3/storage-classes/). Google Cloud's Nearline, Coldline and Archive classes have 30-, 90- and 365-day minimums (https://cloud.google.com/storage/docs/storage-classes); Azure's cool, cold and archive tiers have 30-, 90- and 180-day minimums (https://learn.microsoft.com/en-us/azure/storage/blobs/access-tiers-overview). The ML trap is keeping every checkpoint forever in the hot tier: a few training runs can produce terabytes of checkpoints that are read once.

**Network** is the line everyone forgets. Ingress is normally free; egress is not. AWS states that data transfer into AWS is $0.00 per GB, that traffic inside one Availability Zone is free, and that crossing an AZ boundary typically incurs a charge; NAT gateways add a per-GB processing charge (https://aws.amazon.com/blogs/architecture/overview-of-data-transfer-costs-for-common-architectures/). Azure gives the first 100 GB/month of internet egress free, then charges $0.087/GB for the next 10 TB in Zone 1, falling to $0.08/GB beyond 100 TB (https://azure.microsoft.com/en-us/pricing/details/bandwidth/). For ML this means: keep data next to the GPUs that read it, avoid pulling giant datasets across regions per experiment, and serve models near users.

**Idle waste** is the easiest saving and the hardest to keep. Notebooks left running, inference endpoints at zero traffic, unattached GPUs after a job dies, old volumes and snapshots. A single idle 8-GPU node at an assumed $2/GPU-hour burns $384/day.

## Compute costs

The same GPU-hour can cost 10× more depending on how you buy it:

| Purchase mode | Best for | Documented discount |
|---|---|---|
| On-demand | spiky, short, unknown duration | list price |
| Savings Plans / reserved / CUD | steady baseline, 1–3 year | up to 72% (AWS Savings Plans) |
| Spot / preemptible | fault-tolerant training, batch, elastic serving | up to 90% (AWS), up to 91% (GCP) |
| Batch API | offline inference, no latency requirement | 50% (OpenAI and Anthropic) |

Sources: https://aws.amazon.com/savingsplans/, https://aws.amazon.com/ec2/spot/, https://cloud.google.com/compute/docs/instances/spot, https://platform.openai.com/docs/guides/batch, https://docs.claude.com/en/docs/build-with-claude/batch-processing.

A worked example makes the scale concrete. The Megatron-LM paper reports training a 175B-parameter GPT-3-style model on 300B tokens with 1,024 A100s at 140 TFLOP/s per GPU, taking about 34 days (https://ar5iv.labs.arxiv.org/html/2104.04473). At an assumed $2 per GPU-hour that is `1024 × 34 × 24 × $2 ≈ $1.67M` for one run. At a 70% Spot discount it is about $0.50M; at 90% it is about $0.17M. The arithmetic is simple; the point is that a 1% utilization improvement or a 10% better discount is worth tens of thousands of dollars per run.

Three multipliers matter more than the sticker price:

- **Utilization (MFU).** Paying for a GPU-hour and using 20% of its FLOPs is effectively paying 5× the peak rate.
- **Time-to-train.** A faster interconnect or better parallelism shortens wall-clock time, which cuts cost linearly (and lets the team iterate more).
- **Right-sizing.** A 70B model on 8 GPUs may be slower and no cheaper per token than a 7B model that meets quality, or a quantized 70B that fits on 4.

## GPU utilization

Model FLOPs Utilization (MFU) is the ratio of observed throughput to the theoretical maximum, counting only the FLOPs the model actually needs for forward and backward, not rematerialization (https://ar5iv.labs.arxiv.org/html/2204.02311). It is the honest measure of “how much of what I paid for becomes model work”.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Bar chart of reported model FLOPs utilization as a share of peak: GPT-3 21.3 percent, Megatron-Turing NLG 29.7, Gopher 32.5, PaLM 46.2, and Megatron-LM 52 percent of peak device throughput.">
<text class="h" x="20" y="22">Useful FLOPs as a share of peak</text>
<path class="gr" d="M220,40 V230"/>
<path class="gr" d="M310,40 V230"/>
<path class="gr" d="M400,40 V230"/>
<text class="s m" x="130" y="54" text-anchor="end">GPT-3</text>
<rect class="bxw" x="130" y="38" width="96" height="24"/>
<text class="s mono" x="232" y="55">21.3%</text>
<text class="s m" x="130" y="90" text-anchor="end">MT-NLG</text>
<rect class="bx" x="130" y="74" width="134" height="24"/>
<text class="s mono" x="270" y="91">29.7%</text>
<text class="s m" x="130" y="126" text-anchor="end">Gopher</text>
<rect class="bx" x="130" y="110" width="146" height="24"/>
<text class="s mono" x="282" y="127">32.5%</text>
<text class="s m" x="130" y="162" text-anchor="end">PaLM</text>
<rect class="bxo" x="130" y="146" width="208" height="24"/>
<text class="s mono" x="344" y="163">46.2%</text>
<text class="s m" x="130" y="198" text-anchor="end">Megatron</text>
<rect class="bxo" x="130" y="182" width="234" height="24"/>
<text class="s mono" x="370" y="199">52%</text>
<path class="ln" d="M130,232 H430"/>
<text class="s m" x="130" y="250" text-anchor="middle">0%</text>
<text class="s m" x="220" y="250" text-anchor="middle">20</text>
<text class="s m" x="310" y="250" text-anchor="middle">40</text>
<text class="s m" x="400" y="250" text-anchor="middle">60</text>
</svg>
<figcaption>Reported MFU (percent of peak): most large runs leave half the hardware or more unused. Each team measured differently, so read this as scale, not a leaderboard. Sources: PaLM paper Table 3 (GPT-3, Gopher, MT-NLG, PaLM), Megatron-LM paper (52% of peak).</figcaption>
</figure>

Where the FLOPs go when they are not doing model work: communication between GPUs (tensor, pipeline and data parallelism), pipeline bubbles, small matrix multiplications that cannot fill the chip, memory stalls waiting on HBM, and recomputation. The Megatron-LM paper reports 52% of peak device throughput at scale, and the PaLM paper reports 46.2% MFU (57.8% hardware FLOPs utilization including rematerialization) for 540B on 6,144 TPU v4 chips, versus 21.3% for GPT-3, 32.5% for Gopher and 29.7% for Megatron-Turing NLG (https://ar5iv.labs.arxiv.org/html/2204.02311; https://ar5iv.labs.arxiv.org/html/2104.04473). OPT-175B reports up to 147 TFLOP/s per GPU on 992 A100-80GB (https://ar5iv.labs.arxiv.org/html/2205.01068), which is roughly 47% of the A100's 312 TFLOP/s dense FP16 peak.

Inference has a different bottleneck. Decoding one token is **memory-bound**: the GPU must stream all weights to compute a tiny amount of arithmetic. A 70B model in FP16 is ~140 GB of weights; at H100's 3 TB/s of memory bandwidth (https://www.nvidia.com/en-us/data-center/h100/) that is at best ~47 ms per token for a single sequence (140 GB ÷ 3,000 GB/s), or about 21 tokens/s, no matter how fast the tensor cores are. Batching amortizes the weight read across many sequences and is the single biggest serving lever. Then the KV cache becomes the limit: every concurrent token keeps its keys and values in GPU memory.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="KV cache arithmetic: two tensors times 32 layers times 8 KV heads times 128 dimensions times 2 bytes equals 128 KiB per token. Times 8,192 tokens equals 1 GiB per request. With about 60 GiB free on the GPU, about 60 requests fit.">
<text class="s m" x="8" y="18">per token</text>
<rect class="bx" x="8" y="26" width="64" height="30" rx="4"/>
<text class="s" x="40" y="46" text-anchor="middle">2 (K,V)</text>
<text class="s" x="80" y="46" text-anchor="middle">×</text>
<rect class="bx" x="88" y="26" width="64" height="30" rx="4"/>
<text class="s" x="120" y="46" text-anchor="middle">32 layers</text>
<text class="s" x="160" y="46" text-anchor="middle">×</text>
<rect class="bx" x="168" y="26" width="64" height="30" rx="4"/>
<text class="s" x="200" y="46" text-anchor="middle">8 heads</text>
<text class="s" x="240" y="46" text-anchor="middle">×</text>
<rect class="bx" x="248" y="26" width="64" height="30" rx="4"/>
<text class="s" x="280" y="46" text-anchor="middle">128 dim</text>
<text class="s" x="320" y="46" text-anchor="middle">×</text>
<rect class="bx" x="328" y="26" width="64" height="30" rx="4"/>
<text class="s" x="360" y="46" text-anchor="middle">2 bytes</text>
<text class="s mono ac" x="400" y="46">= 128 KiB</text>
<text class="s m" x="8" y="86">per 8k request</text>
<rect class="bx" x="60" y="94" width="120" height="30" rx="4"/>
<text class="s" x="120" y="114" text-anchor="middle">8,192 tokens</text>
<text class="s" x="190" y="114" text-anchor="middle">×</text>
<rect class="bx" x="200" y="94" width="100" height="30" rx="4"/>
<text class="s" x="250" y="114" text-anchor="middle">128 KiB</text>
<text class="s" x="310" y="114" text-anchor="middle">=</text>
<rect class="bxa" x="326" y="94" width="100" height="30" rx="4"/>
<text class="s" x="376" y="114" text-anchor="middle">1 GiB</text>
<text class="s m" x="8" y="154">concurrency</text>
<rect class="bx" x="60" y="162" width="120" height="30" rx="4"/>
<text class="s" x="120" y="182" text-anchor="middle">~60 GiB free</text>
<text class="s" x="190" y="182" text-anchor="middle">÷</text>
<rect class="bx" x="200" y="162" width="100" height="30" rx="4"/>
<text class="s" x="250" y="182" text-anchor="middle">1 GiB</text>
<text class="s" x="310" y="182" text-anchor="middle">=</text>
<rect class="bxo" x="326" y="162" width="100" height="30" rx="4"/>
<text class="s" x="376" y="182" text-anchor="middle">~60 requests</text>
</svg>
<figcaption>KV cache for a 32-layer GQA model with 8 KV heads of size 128, FP16: 128 KiB per token, 1 GiB per 8k-token request. The cache, not the weights, decides batch size.</figcaption>
</figure>

PagedAttention attacked exactly this: existing serving systems used only 20.4–38.2% of their KV memory for real token states (60–80% lost to fragmentation and over-reservation), while paging on demand cut waste below 4% and raised throughput (https://ar5iv.labs.arxiv.org/html/2309.06180). The vLLM launch post measured up to 24× higher throughput than HuggingFace Transformers and up to 3.5× over TGI (https://blog.vllm.ai/2023/06/20/vllm.html).

Measure before optimizing: NVIDIA DCGM provides GPU monitoring, health checks and telemetry (https://developer.nvidia.com/dcgm), and DCGM-Exporter brings it into Kubernetes and Prometheus. Track GPU utilization, SM occupancy, memory used, power, and per-job MFU. A GPU that is “100% utilized” can still be 80% wasted.

The standard utilization levers, roughly in order of return:

1. **Batch** requests or sequences until memory is the limit (continuous batching for serving).
2. **Fix the memory layout**: paged KV cache, flash attention, fused kernels.
3. **Quantize** weights and KV cache (FP8, INT8, 4-bit) when accuracy allows (https://docs.vllm.ai/en/latest/configuration/optimization.html).
4. **Parallelize correctly**: tensor parallel inside a node, pipeline across nodes, data parallel for throughput.
5. **Right-size the model** to the task, then **distill** if a smaller one can learn the behavior.

## Spot instances

Spot sellers auction unused capacity at a steep discount but can reclaim it. AWS offers up to 90% off On-Demand (https://aws.amazon.com/ec2/spot/), Google Cloud up to 91% for many machine types including GPUs and TPUs (https://cloud.google.com/compute/docs/instances/spot), and Azure Spot VMs are cheaper still with no SLA and eviction whenever capacity is needed (https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms).

The notice window is what shapes the engineering:

- **AWS:** a two-minute Spot interruption notice (plus an earlier rebalance recommendation that lets you move before the notice) (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances.html).
- **Google Cloud:** Spot VMs get a best-effort termination notice of up to 30 seconds (https://cloud.google.com/compute/docs/instances/spot).
- **Azure:** eviction events are delivered on a best-effort basis up to 30 seconds before eviction (https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A Spot training loop: start on Spot capacity at up to 90 percent off, train and checkpoint every 30 minutes to durable storage, receive an interruption notice (2 minutes on AWS, 30 seconds on GCP or Azure), save the last checkpoint and exit, then resume on new capacity from that checkpoint.">
<defs><marker id="r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="30" y="16" width="200" height="30" rx="5"/>
<text class="s" x="130" y="36" text-anchor="middle">Spot capacity</text>
<text class="s m" x="250" y="36">up to 90% off</text>
<path class="ln" d="M130,46 V64" marker-end="url(#r4a)"/>
<rect class="bx" x="30" y="66" width="240" height="30" rx="5"/>
<text class="s" x="150" y="86" text-anchor="middle">train, checkpoint every 30 min</text>
<text class="s m" x="290" y="86">to durable storage</text>
<path class="ln" d="M150,96 V114" marker-end="url(#r4a)"/>
<rect class="bxw" x="30" y="116" width="200" height="30" rx="5"/>
<text class="s" x="130" y="136" text-anchor="middle">interruption notice</text>
<text class="s m" x="250" y="136">AWS 2 min · GCP/Azure 30 s</text>
<path class="ln" d="M130,146 V164" marker-end="url(#r4a)"/>
<rect class="bx" x="30" y="166" width="240" height="30" rx="5"/>
<text class="s" x="150" y="186" text-anchor="middle">save last checkpoint, exit</text>
<text class="s m" x="290" y="186">lose ≤ 30 min</text>
<path class="ln" d="M150,196 V214" marker-end="url(#r4a)"/>
<rect class="bxo" x="30" y="216" width="240" height="30" rx="5"/>
<text class="s" x="150" y="236" text-anchor="middle">new capacity: resume</text>
<text class="s m" x="290" y="236">same job, same checkpoint</text>
</svg>
<figcaption>Spot is a checkpointing strategy, not a pricing trick. The checkpoint interval bounds the work you can lose.</figcaption>
</figure>

Practical rules for Spot training:

- **Checkpoint to durable object storage, not local disk.** SageMaker Managed Spot Training does exactly this: it copies checkpoints from the local path to S3, and on restart copies them back so the job resumes instead of restarting; AWS advertises up to 90% savings and recommends checkpointing for long jobs (https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html).
- **Size the checkpoint.** Mixed-precision Adam keeps ~16 bytes per parameter (FP16 weights 2, FP16 gradients 2, FP32 master weights 4, Adam m and v 8), so a 7B model writes ~112 GB per checkpoint before optimizer sharding (https://arxiv.org/abs/1910.02054). Checkpoint every N minutes such that `N × cluster cost` is much less than the cost of redoing the work, and keep only the last few.
- **Diversify capacity pools.** Ask for many instance types and AZs; a single pool is a single point of preemption.
- **Handle SIGTERM.** Catch the notice, finish the current step, write a checkpoint, exit cleanly. Do not let the kernel kill a half-written file.
- **Test the resume path.** A checkpoint you have never restored is a hope, not a backup.
- **Use Spot for the elastic part, on-demand or committed capacity for the small steady part.** For serving, mix Spot and on-demand behind a queue and drain Spot replicas on notice.

## Caching strategies

Caching trades memory and staleness for repeated computation. In ML there are several distinct caches, each with its own hit-rate economics:

| Cache | What it saves | Key metric |
|---|---|---|
| KV / prefix cache | prefill FLOPs for a shared prompt prefix | prefix hit rate |
| Provider prompt cache | input-token price on repeated context | cached input share |
| Semantic answer cache | a whole model call for similar questions | hit rate × correctness |
| Dataset / feature cache | re-reading and re-tokenizing data | cache hit vs storage cost |
| Model artifact cache | re-downloading weights to every node | GB re-read per job |
| CDN / object cache | egress and latency for static assets | origin offload |

**Prefix/KV caching** is the safest and often the biggest win. vLLM's Automatic Prefix Caching stores the KV of completed requests and reuses the longest run of full blocks at the start of a new prompt; each block hash covers every token before it, so a single changed token invalidates that block and everything after it (https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html). PagedAttention additionally lets parallel samples and beam search share blocks, cutting memory up to 55% and improving throughput up to 2.2× (https://blog.vllm.ai/2023/06/20/vllm.html).

**Provider prompt caching** turns this into a line-item discount. Anthropic's cache has a 5-minute default lifetime (1 hour optional); 5-minute cache writes cost 1.25× the base input price, 1-hour writes 2×, and cache reads 0.1× (https://docs.claude.com/en/docs/build-with-claude/prompt-caching). OpenAI's prompt caching is automatic for supported models and discounts reused input tokens by up to 95% (https://platform.openai.com/docs/guides/prompt-caching). The engineering rule: put stable content (system prompt, tools, documents) first, variable content last, and never insert a timestamp before the cached prefix.

**Semantic caching** stores answers keyed by embedding similarity, as GPTCache does (https://github.com/zilliztech/GPTCache). It can cut cost and latency dramatically for FAQ-like traffic, but it can also return a confidently wrong answer to a slightly different question. Use it only where a wrong hit is cheap, with a similarity threshold, TTL, and an eval set that measures wrong-hit rate.

**Data and artifact caching** is unglamorous but real: keep datasets on fast local storage next to GPUs instead of pulling them across regions every epoch, cache tokenized datasets, and pre-bake model weights into the node image so 100 nodes do not each download 140 GB. Every cache has a cost (storage, invalidation, staleness); the only question is whether the saved work is larger.

## Model distillation

Distillation trains a small **student** to imitate a large **teacher**. Hinton, Vinyals and Dean showed that the teacher's soft probabilities carry more information than hard labels, because they encode similarity between classes, and that an ensemble can be compressed into one model (https://arxiv.org/abs/1503.02531). The same idea now compresses LLMs.

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="Distillation: a large teacher model produces soft labels or reasoning traces, a smaller student is trained on them, and the student is deployed at lower cost. DistilBERT is 40 percent smaller and 60 percent faster with 97 percent of BERT's quality; DeepSeek-R1 released six dense students from 1.5B to 70B.">
<defs><marker id="r6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="16" y="36" width="150" height="70" rx="6"/>
<text class="h" x="91" y="64" text-anchor="middle">teacher</text>
<text class="s m" x="91" y="84" text-anchor="middle">large model</text>
<text class="s m" x="91" y="100" text-anchor="middle">soft labels, traces</text>
<path class="la" d="M166,71 H226" marker-end="url(#r6a)"/>
<rect class="bxo" x="228" y="44" width="120" height="54" rx="6"/>
<text class="h" x="288" y="68" text-anchor="middle">student</text>
<text class="s m" x="288" y="86" text-anchor="middle">smaller model</text>
<path class="la" d="M348,71 H396" marker-end="url(#r6a)"/>
<rect class="bx" x="398" y="44" width="70" height="54" rx="6"/>
<text class="s" x="433" y="68" text-anchor="middle">deploy</text>
<text class="s m" x="433" y="86" text-anchor="middle">cheaper</text>
<text class="s" x="16" y="140">DistilBERT: 40% smaller · 60% faster · 97% of BERT</text>
<text class="s" x="16" y="162">DeepSeek-R1: six dense students, 1.5B to 70B</text>
</svg>
<figcaption>Distillation moves cost from every inference to one training run. The student's quality ceiling is the teacher's behavior on the data you distill.</figcaption>
</figure>

Evidence that it works:

- **DistilBERT** (Sanh et al.) distilled BERT during pre-training with a triple loss (language modeling, distillation, cosine distance) and kept 97% of its language understanding while being 40% smaller and 60% faster (https://arxiv.org/abs/1910.01108).
- **MiniLLM** (Gu et al.) replaces forward KL with reverse KL and trains on-policy, which avoids the student over-estimating the teacher's low-probability regions; it scales from 120M to 13B parameters (https://arxiv.org/abs/2306.08543).
- **DeepSeek-R1** distilled its reasoning traces into six dense models from 1.5B to 70B based on Qwen and Llama; the 32B student scored 72.6% on AIME 2024, and the authors report that distilling a strong teacher beat applying RL directly to a small base (https://ar5iv.labs.arxiv.org/html/2501.12948).

The economics: distillation has a fixed cost (run the teacher over a large corpus, or collect its traces, then train the student) and a per-token payoff (the student serves every future request). It pays when traffic is high and the task is narrow enough that the teacher's behavior transfers. It does not pay when the student loses the long tail you need, or when the teacher's output is licensed or inaccessible. Always compare against the simpler alternatives: a smaller base model, a better prompt, quantization, or routing easy requests to a small model and hard ones to a big one (a cascade).

## A playbook

Order matters: measure, then delete, then tune, then discount, then re-architect.

1. **Instrument.** Tag everything. Build a dashboard of spend by workload and a unit cost per workload. Nothing else works without this.
2. **Delete waste.** Stop idle notebooks and endpoints, delete orphan disks and snapshots, expire old checkpoints to cold storage.
3. **Raise utilization.** Batch, page the KV cache, quantize, fix parallelism, right-size the instance. This is where engineering effort has the highest return.
4. **Move time and risk.** Spot plus checkpointing for fault-tolerant jobs; Batch API for offline work.
5. **Move rate.** Savings Plans or committed use for the steady baseline; Spot for the elastic part.
6. **Move work.** Cache the repeated prefix, cache the repeated answer, distill or cascade to a smaller model.
7. **Govern.** Budgets, anomaly alerts, a monthly review where the owner of each workload explains their unit cost. Without this the savings drift back.

## Pitfalls

- **Optimizing the bill instead of unit cost.** Cutting GPU spend by serving fewer users is not improvement.
- **Spot without checkpoints.** The discount disappears the first time a run dies at hour 20.
- **Caching a moving prefix.** A timestamp or a changing system prompt before the cached block gives a 0% hit rate while you pay the write premium.
- **Distilling without an eval.** A smaller student that looks good on 20 examples can lose the task entirely.
- **Forgetting egress and cross-AZ traffic.** Moving terabytes between regions to “cheap storage” can cost more than the storage saved.
- **Storage tiers with minimum durations.** Deleting an Archive object after a week can cost more than keeping it.
- **Idle reservations.** A 3-year commitment on a workload you kill in month 4 is a loss, not a discount.

## Sources

- FinOps Foundation: https://www.finops.org/framework/ · https://www.finops.org/framework/phases/ · https://www.finops.org/framework/capabilities/unit-economics/ · https://www.finops.org/framework/technology-categories/ai/
- AWS: https://aws.amazon.com/ec2/spot/ · https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances.html · https://aws.amazon.com/savingsplans/ · https://aws.amazon.com/s3/storage-classes/ · https://aws.amazon.com/ec2/instance-types/p5/ · https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html · https://aws.amazon.com/blogs/architecture/overview-of-data-transfer-costs-for-common-architectures/
- Google Cloud: https://cloud.google.com/compute/docs/instances/spot · https://cloud.google.com/storage/docs/storage-classes · https://cloud.google.com/compute/docs/instances/committed-use-discounts-overview
- Azure: https://learn.microsoft.com/en-us/azure/virtual-machines/spot-vms · https://learn.microsoft.com/en-us/azure/storage/blobs/access-tiers-overview · https://azure.microsoft.com/en-us/pricing/details/bandwidth/
- Serving and caching: https://ar5iv.labs.arxiv.org/html/2309.06180 · https://blog.vllm.ai/2023/06/20/vllm.html · https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html · https://docs.vllm.ai/en/latest/configuration/optimization.html · https://docs.claude.com/en/docs/build-with-claude/prompt-caching · https://platform.openai.com/docs/guides/prompt-caching · https://platform.openai.com/docs/guides/batch · https://docs.claude.com/en/docs/build-with-claude/batch-processing · https://github.com/zilliztech/GPTCache
- Training and utilization: https://ar5iv.labs.arxiv.org/html/2104.04473 · https://ar5iv.labs.arxiv.org/html/2204.02311 · https://ar5iv.labs.arxiv.org/html/2205.01068 · https://arxiv.org/abs/2203.15556 · https://arxiv.org/abs/2001.08361 · https://arxiv.org/abs/1910.02054 · https://developer.nvidia.com/dcgm · https://www.nvidia.com/en-us/data-center/h100/
- Distillation: https://arxiv.org/abs/1503.02531 · https://arxiv.org/abs/1910.01108 · https://arxiv.org/abs/2306.08543 · https://ar5iv.labs.arxiv.org/html/2501.12948
