# 210 — Clusters & scheduling

**Part:** 05 Deep Learning > Training at Scale — Memory, Precision, Parallelism, Scaling Laws
**Status:** done
**Started:** 2026-12-21
**Method:** Primary documentation (Slurm, Kubernetes, Kueue, Volcano, Ray, NVIDIA, AWS, GCP, PyTorch) and training papers, cross-read, then this report.

A training run is not a program on a GPU. It is a claim on thousands of GPUs for weeks, and every layer between the kernel and the queue is making the same decision: who gets the resource next, and for how long. This note walks that stack from one GPU to a cluster, then covers the systems that run it, the bandwidth that constrains it, the failures that interrupt it, and the money that pays for it.

## 1. The shape of the problem

Three resources are being scheduled at once:

- **Compute:** SMs, tensor cores, warps.
- **Memory:** HBM, then host RAM, then storage.
- **Communication:** NVLink inside a node, the fabric between nodes.

A scheduler is any policy that assigns those resources to work. There are at least five schedulers in a normal training stack, nested inside each other:

1. the GPU's warp scheduler, assigning issue slots inside an SM;
2. the CUDA/driver scheduler, assigning kernels from streams and processes to the GPU;
3. the node's OS and container runtime, assigning GPUs and memory to processes and pods;
4. the cluster scheduler (Slurm, Kubernetes, Ray), assigning nodes to jobs;
5. the queue policy (priority, fair share, quota, preemption), deciding who goes first when demand exceeds supply.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Five nested schedulers: the SM picks a warp, the GPU shares SMs among streams and processes, the node shares GPUs among pods, the cluster gives nodes to jobs, and the queue decides who goes first.">
<text class="h" x="20" y="24">One cluster, five schedulers</text>
<text class="s m" x="20" y="44">each layer hides the one below it</text>
<rect class="bx" x="20" y="58" width="440" height="38" rx="6"/>
<text class="h" x="34" y="82">SM</text>
<text class="s m" x="150" y="82">which warp issues next</text>
<rect class="bx" x="20" y="106" width="440" height="38" rx="6"/>
<text class="h" x="34" y="130">GPU</text>
<text class="s m" x="150" y="130">streams · MPS · MIG</text>
<rect class="bx" x="20" y="154" width="440" height="38" rx="6"/>
<text class="h" x="34" y="178">Node</text>
<text class="s m" x="150" y="178">8 GPUs on NVLink</text>
<rect class="bxa" x="20" y="202" width="440" height="38" rx="6"/>
<text class="h" x="34" y="226">Cluster</text>
<text class="s m" x="150" y="226">Slurm · Kubernetes · Ray</text>
<rect class="bx" x="20" y="250" width="440" height="38" rx="6"/>
<text class="h" x="34" y="274">Queue</text>
<text class="s m" x="150" y="274">priority · quota · preemption</text>
<text class="s m" x="20" y="304">coarser scope downward · every layer is a queue</text>
</svg>
<figcaption>The same decision repeats at five scales: pick the next unit of work, and decide how long it may hold the resource.</figcaption>
</figure>

Each level hides the one below it, and each level can waste the one above it. A perfectly scheduled cluster running a badly occupied kernel still gets low MFU; a perfectly occupied GPU waiting in a queue still earns nothing.

## 2. A single GPU is already a scheduling problem

A GPU is built for throughput, not latency. It runs thousands of lightweight threads, grouped in warps of 32. The CUDA best-practices guide states that modern NVIDIA GPUs support up to 2048 active threads per multiprocessor; with 80 multiprocessors that is more than 160,000 concurrently active threads (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html). When one warp stalls on memory, the SM issues another. That is a scheduler, implemented in hardware, and it exists because memory latency is hundreds of cycles while issue slots are one cycle wide.

**Occupancy is the first quota.** How many warps can be resident depends on registers, shared memory and block size. You can have a huge queue of blocks and still run at 25% occupancy because each thread uses too many registers. The hardware time-slices and interleaves, but it cannot exceed what the resident warps allow.

**Streams are the second queue.** A stream is an ordered sequence of operations; operations in different streams can be interleaved and sometimes overlapped. Asynchronous copies on non-default streams overlap data movement with compute (https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html). Training loops use this to hide H2D copies and to overlap communication kernels with compute kernels.

**Processes are the third tenant.** By default one CUDA context per process has its own resources. The Multi-Process Service (MPS) multiplexes several processes onto one GPU through a shared server, "improved GPU utilization and reduced GPU context switching", and provides memory and SM partitioning, priorities and dynamic resource adjustment (https://docs.nvidia.com/deploy/mps/index.html). MPS v3 adds weighted time slicing and named servers (same doc).

**Partitioning is the fourth policy.** NVIDIA MIG gives hardware-level partitions with memory and fault isolation; time-slicing gives oversubscription without either (https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html). Kubernetes exposes GPUs through a device plugin as an integer resource such as `nvidia.com/gpu` (https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/), so without MIG, MPS or time-slicing, one pod owns a whole GPU even if it uses 5% of it.

The mental model: a GPU is a small computer with a queue of runnable work and a fixed set of execution units. Sharing it well (MPS for throughput, MIG for isolation) raises utilization; sharing it badly (two jobs contending for the same SMs and HBM) lowers both jobs' throughput. This is the same trade-off that reappears at cluster scale, with the same words: packing, fragmentation, isolation, priority.

## 3. Multi-GPU scheduling

Move from one GPU to a job that wants `N` GPUs for `T` hours. The scheduler now packs rectangles into a graph of machines. Four things make it hard.

**Gang scheduling (all-or-nothing).** A data-parallel job cannot start on 7 of its 8 GPUs and wait for the last one: the collective in step 1 needs all ranks. So the scheduler reserves the entire set, atomically. Ray calls this out directly: placement groups "atomically reserve groups of resources across multiple nodes, a concept commonly known as gang scheduling" (https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html). Volcano lists gang scheduling as a core policy (https://volcano.sh/en/docs/), and Slurm's preemption machinery contains a GANG mode that time-slices jobs in a partition (https://slurm.schedmd.com/preempt.html).

Gang scheduling is correct and expensive. The Philly trace study found that gang scheduling plus locality constraints "increas[es] the risk of resource fragmentation and low utilization in shared clusters" (https://arxiv.org/abs/1901.05758). A job holding 63 GPUs while waiting for the 64th does no work but also does not release the 63.

**Fragmentation.** Free GPUs are not fungible. Eight free GPUs scattered as two per node cannot satisfy an 8-GPU job that needs eight GPUs on one NVLink domain. The right metric is not "free GPUs" but "largest feasible allocation", which depends on the job's shape. This is why schedulers do bin packing (Volcano's binpack policy: https://volcano.sh/en/docs/) and why Slurm's backfill scheduler, for performance, "reserves whole nodes for jobs, even if jobs don't require whole nodes" (https://slurm.schedmd.com/sched_config.html).

**Topology.** Two GPUs on the same NVSwitch are not the same resource as two GPUs in different pods. Slurm's topology/tree plugin "identif[ies] the lowest level switch in the hierarchy that can satisfy a job's request and then allocate[s] resources on its underlying leaf switches using a best-fit algorithm"; users can bound the number of leaf switches and the time they will wait for them with `--switches` (https://slurm.schedmd.com/topology.html). Llama 3's scheduler and parallelism are "optimized to be aware of network topology, aiming to minimize network communication across pods" (https://arxiv.org/abs/2407.21783). Volcano and Kueue both advertise topology-aware scheduling (https://volcano.sh/en/docs/; https://kueue.sigs.k8s.io/docs/overview/).

**Sharing and shape.** A cluster runs many shapes: 1 GPU for a notebook, 8 for a fine-tune, 512 for a pretrain, 8 GPUs of a different generation. Slurm handles this with partitions, GRES and heterogeneous job components (https://slurm.schedmd.com/heterogeneous_jobs.html); Kubernetes with node selectors, taints, priority classes and DRA; Ray with resource requests and custom resources. Add multi-tenancy and you need quotas and fairness on top.

### 3.1 Job shapes and packing, in one picture

The fragmentation trap: total free capacity can be large while the largest contiguous block is small. Four nodes with four free GPUs each have 16 free GPUs and cannot start an 8-GPU job that requires one node.

<figure class="dg">
<svg viewBox="0 0 480 352" role="img" aria-label="Two panels of four nodes with eight GPU slots each. Packed: two nodes full for job A, one for B, four slots for C, so four free slots and the largest block is four. Fragmented: four jobs of four GPUs spread over all nodes, so sixteen slots are free but the largest block is still four. A new eight-GPU job waits in both cases.">
<text class="h" x="20" y="22">Free GPUs ≠ usable GPUs</text>
<text class="s m" x="20" y="46">packed</text>
<text class="s m" x="90" y="72" text-anchor="end">node 1</text>
<rect class="bxa" x="110" y="58" width="34" height="20" rx="2"/>
<rect class="bxa" x="147" y="58" width="34" height="20" rx="2"/>
<rect class="bxa" x="184" y="58" width="34" height="20" rx="2"/>
<rect class="bxa" x="221" y="58" width="34" height="20" rx="2"/>
<rect class="bxa" x="258" y="58" width="34" height="20" rx="2"/>
<rect class="bxa" x="295" y="58" width="34" height="20" rx="2"/>
<rect class="bxa" x="332" y="58" width="34" height="20" rx="2"/>
<rect class="bxa" x="369" y="58" width="34" height="20" rx="2"/>
<text class="s m" x="90" y="98" text-anchor="end">node 2</text>
<rect class="bxa" x="110" y="84" width="34" height="20" rx="2"/>
<rect class="bxa" x="147" y="84" width="34" height="20" rx="2"/>
<rect class="bxa" x="184" y="84" width="34" height="20" rx="2"/>
<rect class="bxa" x="221" y="84" width="34" height="20" rx="2"/>
<rect class="bxa" x="258" y="84" width="34" height="20" rx="2"/>
<rect class="bxa" x="295" y="84" width="34" height="20" rx="2"/>
<rect class="bxa" x="332" y="84" width="34" height="20" rx="2"/>
<rect class="bxa" x="369" y="84" width="34" height="20" rx="2"/>
<text class="s m" x="90" y="124" text-anchor="end">node 3</text>
<rect class="bxa" x="110" y="110" width="34" height="20" rx="2"/>
<rect class="bxa" x="147" y="110" width="34" height="20" rx="2"/>
<rect class="bxa" x="184" y="110" width="34" height="20" rx="2"/>
<rect class="bxa" x="221" y="110" width="34" height="20" rx="2"/>
<rect class="bxa" x="258" y="110" width="34" height="20" rx="2"/>
<rect class="bxa" x="295" y="110" width="34" height="20" rx="2"/>
<rect class="bxa" x="332" y="110" width="34" height="20" rx="2"/>
<rect class="bxa" x="369" y="110" width="34" height="20" rx="2"/>
<text class="s m" x="90" y="150" text-anchor="end">node 4</text>
<rect class="bxa" x="110" y="136" width="34" height="20" rx="2"/>
<rect class="bxa" x="147" y="136" width="34" height="20" rx="2"/>
<rect class="bxa" x="184" y="136" width="34" height="20" rx="2"/>
<rect class="bxa" x="221" y="136" width="34" height="20" rx="2"/>
<rect class="bx dash" x="258" y="136" width="34" height="20" rx="2"/>
<rect class="bx dash" x="295" y="136" width="34" height="20" rx="2"/>
<rect class="bx dash" x="332" y="136" width="34" height="20" rx="2"/>
<rect class="bx dash" x="369" y="136" width="34" height="20" rx="2"/>
<text class="s" x="110" y="180">free 4 · largest block 4</text>
<text class="s wa" x="300" y="180">new 8-GPU job waits</text>
<text class="s m" x="20" y="212">fragmented</text>
<text class="s m" x="90" y="238" text-anchor="end">node 1</text>
<rect class="bxa" x="110" y="224" width="34" height="20" rx="2"/>
<rect class="bxa" x="147" y="224" width="34" height="20" rx="2"/>
<rect class="bxa" x="184" y="224" width="34" height="20" rx="2"/>
<rect class="bxa" x="221" y="224" width="34" height="20" rx="2"/>
<rect class="bx dash" x="258" y="224" width="34" height="20" rx="2"/>
<rect class="bx dash" x="295" y="224" width="34" height="20" rx="2"/>
<rect class="bx dash" x="332" y="224" width="34" height="20" rx="2"/>
<rect class="bx dash" x="369" y="224" width="34" height="20" rx="2"/>
<text class="s m" x="90" y="264" text-anchor="end">node 2</text>
<rect class="bxa" x="110" y="250" width="34" height="20" rx="2"/>
<rect class="bxa" x="147" y="250" width="34" height="20" rx="2"/>
<rect class="bxa" x="184" y="250" width="34" height="20" rx="2"/>
<rect class="bxa" x="221" y="250" width="34" height="20" rx="2"/>
<rect class="bx dash" x="258" y="250" width="34" height="20" rx="2"/>
<rect class="bx dash" x="295" y="250" width="34" height="20" rx="2"/>
<rect class="bx dash" x="332" y="250" width="34" height="20" rx="2"/>
<rect class="bx dash" x="369" y="250" width="34" height="20" rx="2"/>
<text class="s m" x="90" y="290" text-anchor="end">node 3</text>
<rect class="bxa" x="110" y="276" width="34" height="20" rx="2"/>
<rect class="bxa" x="147" y="276" width="34" height="20" rx="2"/>
<rect class="bxa" x="184" y="276" width="34" height="20" rx="2"/>
<rect class="bxa" x="221" y="276" width="34" height="20" rx="2"/>
<rect class="bx dash" x="258" y="276" width="34" height="20" rx="2"/>
<rect class="bx dash" x="295" y="276" width="34" height="20" rx="2"/>
<rect class="bx dash" x="332" y="276" width="34" height="20" rx="2"/>
<rect class="bx dash" x="369" y="276" width="34" height="20" rx="2"/>
<text class="s m" x="90" y="316" text-anchor="end">node 4</text>
<rect class="bxa" x="110" y="302" width="34" height="20" rx="2"/>
<rect class="bxa" x="147" y="302" width="34" height="20" rx="2"/>
<rect class="bxa" x="184" y="302" width="34" height="20" rx="2"/>
<rect class="bxa" x="221" y="302" width="34" height="20" rx="2"/>
<rect class="bx dash" x="258" y="302" width="34" height="20" rx="2"/>
<rect class="bx dash" x="295" y="302" width="34" height="20" rx="2"/>
<rect class="bx dash" x="332" y="302" width="34" height="20" rx="2"/>
<rect class="bx dash" x="369" y="302" width="34" height="20" rx="2"/>
<text class="s" x="110" y="346">free 16 · largest block 4</text>
<text class="s wa" x="300" y="346">new 8-GPU job still waits</text>
</svg>
<figcaption>The fragmented cluster has four times as many free GPUs, but no node with eight free, so the same job waits. Schedulers must track shape, not just count.</figcaption>
</figure>

A cluster scheduler's job is to keep the largest feasible block large enough, without starving small jobs. Packing (binpack) helps big jobs and hurts isolation; spreading helps availability and hurts big jobs. There is no free choice, only a policy.

### 3.2 Backfill: the scheduler's most useful trick

Strict priority order means the head job runs first and nothing else starts if it cannot fit. That is simple and wastes the machine. Backfill starts lower-priority jobs if doing so "does not delay the expected start time of any higher priority jobs" (https://slurm.schedmd.com/sched_config.html). The scheduler computes a reservation for the big job, then fills the gap with shorter jobs that finish before the reservation begins.

Backfill only works with honest time limits. Slurm's docs are blunt: "reasonably accurate time limits are important for backfill scheduling to work well" (same page). A job that lies about its duration either gets killed or breaks the reservation. A job that over-requests time gets fewer backfill opportunities.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A timeline over 24 hours. The big job waits until hour 14, when its reservation starts. Job A runs from 0 to 7 hours; small job B from 7 to 10; small job C from 10 to 14. The small jobs fill gaps without delaying the big job's 14-hour start.">
<text class="h" x="20" y="22">Backfill: wait without idling</text>
<text class="s" x="90" y="86" text-anchor="end">big job</text>
<rect class="bx dash" x="100.0" y="70" width="204.2" height="22" rx="2"/>
<rect class="bxo" x="304.2" y="70" width="145.8" height="22" rx="2"/>
<text class="s" x="90" y="136" text-anchor="end">job A</text>
<rect class="bxa" x="100.0" y="120" width="102.1" height="22" rx="2"/>
<text class="s" x="90" y="186" text-anchor="end">small B</text>
<rect class="bxa" x="202.1" y="170" width="43.8" height="22" rx="2"/>
<text class="s" x="90" y="236" text-anchor="end">small C</text>
<rect class="bxa" x="245.8" y="220" width="58.3" height="22" rx="2"/>
<line class="ln" x1="100" y1="256" x2="450" y2="256"/>
<text class="s m" x="100.0" y="274" text-anchor="middle">0h</text>
<text class="s m" x="187.5" y="274" text-anchor="middle">6h</text>
<text class="s m" x="275.0" y="274" text-anchor="middle">12h</text>
<text class="s m" x="362.5" y="274" text-anchor="middle">18h</text>
<text class="s m" x="450.0" y="274" text-anchor="middle">24h</text>
<line class="lw dash" x1="304.2" y1="52" x2="304.2" y2="256"/>
<text class="s wa" x="310.2" y="48">reservation holds 14 h</text>
</svg>
<figcaption>The big job reserves hour 14; small jobs run in the gaps and finish before it. Patience and utilization at once.</figcaption>
</figure>

Backfill is a patience machine: the big job waits, but the cluster does not idle while it waits. It is the difference between a queue that is a parking lot and a queue that is a schedule.

## 4. The control room: Slurm, Kubernetes, Ray

These three are not competitors at the same layer, although they overlap. Slurm is an HPC batch system for whole nodes. Kubernetes is a container orchestrator for services and increasingly for batch. Ray is a Python-native distributed runtime that can run on either.

### 4.1 Slurm

Slurm allocates exclusive or shared nodes to jobs, launches tasks, and manages a queue with accounting. The pieces: `slurmctld` (controller), `slurmd` (per node), `slurmdbd` (accounting). Users submit with `sbatch`, allocate with `salloc`, run steps with `srun`.

What matters for training:

- **Resource model.** GRES (generic resources) covers GPUs; TRES covers trackable resources (GPU, CPU, memory, node). `--gres=gpu:8`, `--gpus-per-node=8`, `--gpus-per-task=1` (https://slurm.schedmd.com/sbatch.html). GPU sharing via MPS is a GRES configuration (https://slurm.schedmd.com/gres.html).
- **Priority.** The multifactor plugin has nine factors: age, association, fair-share, job size, nice, partition, QOS, site, TRES (https://slurm.schedmd.com/priority_multifactor.html). Weights decide whether fairness or size wins.
- **Backfill.** Covered above; the default plugin, `sched/backfill`.
- **Preemption.** Modes OFF, CANCEL, GANG, REQUEUE, SUSPEND. `REQUEUE` needs `--requeue` or `JobRequeue=1`; `SUSPEND` keeps the job's memory on the node, which is why Slurm recommends tracking memory (https://slurm.schedmd.com/preempt.html). GraceTime is the warning window before SIGKILL.
- **Topology.** `topology/tree`, `topology/block`, `topology/ring` and 3D torus support (https://slurm.schedmd.com/topology.html).
- **Heterogeneous jobs.** One job with several components, each with its own resource request, co-scheduled; used for train-plus-inference or CPU-plus-GPU stages (https://slurm.schedmd.com/heterogeneous_jobs.html).

Slurm's strengths are exactly the training job's needs: whole-node allocations, gang-like semantics, topology, preemption and a mature queue. Its weakness is that it is not a service platform: no autoscaling pods, no replication, no rolling deployment. GPU sharing is possible but limited, and the cluster is static from the job's point of view.

### 4.2 Kubernetes

Kubernetes schedules pods to nodes. The kube-scheduler runs a two-phase loop: filter nodes that are feasible, then score the survivors and bind the best (https://kubernetes.io/docs/concepts/scheduling-eviction/kube-scheduler/). The scheduling framework exposes plugins at stages named QueueSort, Filter, Score, Reserve, Permit, Bind; preemption is one more plugin (same page).

Training on Kubernetes needs more than the built-in scheduler:

- **Devices.** The NVIDIA device plugin advertises `nvidia.com/gpu` as an integer. Sharing needs MIG, MPS or time-slicing configurations (https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/; https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html).
- **Workloads.** A Job has `parallelism`, `completions`, `backoffLimit`, and Indexed mode for stable identities (https://kubernetes.io/docs/concepts/workloads/controllers/job/). JobSet groups several Jobs as one unit, with failure policies that recreate the group so it can resume from a checkpoint, exclusive placement per topology domain, and startup sequencing (https://jobset.sigs.k8s.io/docs/overview/). Kubeflow Trainer gives a `TrainJob` API over PyTorch/JAX/TensorFlow (https://www.kubeflow.org/docs/components/trainer/overview/).
- **Queueing.** Kueue is the Kubernetes-native quota and admission layer. It "does not replace any existing Kubernetes components": autoscaling stays with cluster-autoscaler, pod-to-node scheduling with kube-scheduler, lifecycle with kube-controller-manager (https://kueue.sigs.k8s.io/docs/overview/). It adds ClusterQueues with `nominalQuota`, `borrowingLimit`, `lendingLimit`, cohorts that share unused quota, StrictFIFO or BestEffortFIFO, fair sharing, preemption, partial admission, and topology-aware scheduling. It integrates RayJob, RayCluster, JobSet, Kubeflow TrainJob, LeaderWorkerSet and Pod groups (same page).
- **Gang scheduling.** Kueue's "all-or-nothing with ready Pods" and Volcano's gang plugin provide what the core scheduler does not. Volcano is a CNCF batch scheduler with gang, binpack, DRF, queue quotas, preemption/reclaim, NUMA-aware and task-topology plugins (https://volcano.sh/en/docs/).

Kubernetes' strength is one cluster for training and inference, with autoscaling and a huge operator ecosystem. Its weakness is that a GPU is an opaque integer and a real training stack is a pile of CRDs (JobSet + Kueue + device plugin + trainer). The complexity is not less than Slurm's; it is distributed differently.

### 4.3 Ray

Ray is a distributed runtime for Python. A Ray cluster has a head node and worker nodes; the head runs the GCS, the autoscaler and the driver, and each node runs a raylet that schedules tasks and actors. Resources are declared (`--num-gpus`), and tasks/actors request them (`num_gpus=...`). Placement groups do gang reservation with PACK, STRICT_PACK, SPREAD and STRICT_SPREAD strategies (https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html). The autoscaler "only reacts to task and actor resource requests, and not application metrics or physical resource utilization": pending demand adds nodes, idle nodes are removed (https://docs.ray.io/en/latest/cluster/key-concepts.html).

Ray's value is the library layer above the scheduler: Ray Train for data-parallel training, Ray Tune for hyperparameter search, Ray Serve for inference. It can run on Kubernetes (via KubeRay) or on bare VMs, and it can sit inside a Slurm allocation. It is the easiest of the three to use for a Python experiment and the least opinionated about the hardware.

### 4.4 Which one

| Need | First choice | Why |
|---|---|---|
| One huge pretraining job, whole nodes, MPI | Slurm | Native whole-node gang allocation, topology, preemption |
| Shared cluster, training plus inference, autoscaling | Kubernetes + Kueue/Volcano + JobSet | Quotas, gang, operators, one control plane |
| Many small experiments, HPO, Python code | Ray | Placement groups, Tune, Train, fractional GPUs |
| HPC plus cloud burst | Slurm + Ray or K8s | Ray can run inside either |

Most serious labs use more than one. The cluster is heterogeneous in policy as well as hardware.

## 5. Queue management and preemption

A queue is a buffer between demand and supply. Every queue answers four questions:

1. **Order:** FIFO, priority, fair share, or a mix.
2. **Admission:** can a job start if it only partially fits?
3. **Reservation:** should idle capacity be held for a future big job?
4. **Eviction:** can a running job be taken back, and at what cost?

### 5.1 Order and fairness

Slurm's multifactor priority is a weighted sum of nine factors (https://slurm.schedmd.com/priority_multifactor.html). Fair-share compares promised vs consumed resources; age prevents starvation; QOS encodes tiers. Kueue uses StrictFIFO or BestEffortFIFO within a ClusterQueue and shares quota across queues through cohorts, borrowing unused nominal quota up to `borrowingLimit` and lending up to `lendingLimit` (https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/). Kubernetes uses PriorityClasses, an integer up to one billion (https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/).

Fairness is not a nicety. A cluster where one team's 512-GPU job can block everyone else for a week is a cluster that gets used by one team. Fair share and quotas are what make a shared cluster politically stable.

### 5.2 Preemption

Preemption evicts running work to start higher-priority work. The scheduler must pick victims and the runtime must handle the eviction:

- **Slurm:** CANCEL (kill), REQUEUE (restart from checkpoint, if allowed), SUSPEND (pause, memory retained), GANG (time-slice). GraceTime gives the job a warning before the kill (https://slurm.schedmd.com/preempt.html).
- **Kubernetes:** the scheduler preempts lower-priority pods when a higher-priority pod cannot be scheduled; victims are chosen to respect PodDisruptionBudgets where possible (best effort, not a guarantee), and the evicted pods are recreated (https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/).
- **Kueue:** preemption happens within a ClusterQueue for lower-priority workloads, and across a cohort when a queue is borrowing; the docs describe evicting borrowing queues first, then lowest priority (https://kueue.sigs.k8s.io/docs/concepts/preemption/).

The economics of preemption are simple: **a preempted job loses all work since its last checkpoint, plus restart time.** If checkpointing is free and instant, preemption is free; if a job has been running 3 hours since its last checkpoint, preemption throws away 3 GPU-hours per GPU. That is why checkpoint policy and preemption policy must be designed together, and why "preemptible" jobs should checkpoint on a timer, not only at the end.

`SUSPEND` looks cheaper than `REQUEUE` because it keeps state in memory, but the GPUs are still held (or the memory is), so it does not actually return the resource. It is useful for short, high-priority bursts, not for a long queue.

### 5.3 Reservations, deadlines, and head-of-line blocking

A reservation holds capacity for a job that will start later. It protects the big job from starvation and lets backfill use the gap. It also reduces utilization if the reservation is pessimistic. Slurm computes expected start times and shows them in `squeue --start`; Kueue does admission with quotas; Kubernetes has no native reservation, which is one reason Kueue exists.

Head-of-line blocking is the failure mode: one unschedulable job at the head prevents everything behind it. Backfill is the usual cure, partial admission another. Kueue's partial admission lets a job run with fewer pods than requested and reclaim them as more capacity appears (https://kueue.sigs.k8s.io/docs/overview/); the training code must then handle a changing world size. This is the same elastic trade-off as torchrun's elastic launch.

### 5.4 Queue policy checklist

- Give every job a truthful time limit; backfill depends on it.
- Set a checkpoint interval from MTBF and checkpoint cost (Section 8), not from habit.
- Decide preemption modes per partition/QOS: never suspend a job that holds a scarce GPU for hours.
- Use quotas plus borrowing, not hard walls only; idle quota is wasted.
- Make the priority order visible; users behave better when they can see the queue.
- Reserve for the jobs that matter, but expire the reservation.

## 6. Ray cluster for hyperparameter search

Hyperparameter search is the workload where the cluster is most obviously a scheduler. Each trial is a small job with a resource request, a score, and a decision: keep it, kill it, or give it more resources. The scheduler's job is to spend a fixed GPU-hour budget on the most informative trials.

### 6.1 The Ray pieces

- **Cluster:** head plus workers, autoscaled on resource demand (https://docs.ray.io/en/latest/cluster/key-concepts.html).
- **Placement groups:** one bundle per trial, gang-reserved; PACK keeps a trial's actors together (node failure hits fewer trials), SPREAD keeps them apart (a trial survives a node loss) (https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html).
- **Fractional GPUs:** `num_gpus=0.5` lets several actors share one GPU; Ray packs one accelerator before moving to the next to avoid fragmentation (https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html). For small models and HPO this multiplies throughput; for big models it just thrashes memory.
- **Tune:** search space + search algorithm + trial scheduler. Built-in schedulers include FIFO (default), ASHA, HyperBand, median stopping, PBT, PB2 and BOHB (https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.ASHA.md).
- **Train:** data-parallel and model-parallel training over placement groups (https://docs.ray.io/en/latest/train/overview.html).
- **Fault tolerance:** Ray retries tasks and actors and can recover from some node failures (https://docs.ray.io/en/latest/ray-core/fault_tolerance/index.html); Tune checkpoints trial state so a failed trial can resume.

### 6.2 The algorithms

**ASHA (asynchronous successive halving).** Run many trials on a small budget, keep the top fraction at each rung, promote them to a larger budget, repeat. It is asynchronous: a trial that finishes a rung is promoted without waiting for all trials on that rung. Bad hyperparameters die after a few epochs instead of after a full training run. Tune's default scheduler is FIFO (no early stopping); ASHA and HyperBand are opt-in (https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.ASHA.md).

**PBT (population based training).** Keep a population; periodically copy the weights of the best members into the worst ("exploit") and perturb their hyperparameters ("explore"). It discovers a *schedule*, not a single setting, and it never stops training, so it is expensive per trial but strong for long runs (https://arxiv.org/abs/1711.09846).

**BOHB, PB2, median stopping.** Model-based search plus early stopping; useful when trials are cheap and the space is structured.

### 6.3 A working pattern

1. Reserve a placement group per trial: `{"GPU": 1, "CPU": 4}` for a small model, `{"GPU": 8}` for a distributed one.
2. Use ASHA first: `max_t=epochs`, `grace_period` large enough that a bad trial shows its shape, `reduction_factor=3`.
3. Log the metric at every rung; the scheduler compares within a rung.
4. Checkpoint to shared storage so a preempted trial resumes.
5. Cap concurrency at the GPUs you have; Tune queues the rest.
6. When the search converges, promote the best config to a full training job on the full allocation.

The scheduling insight: HPO is a portfolio problem. Spending all GPUs on one config is a gamble; spending them on 100 configs with no early stopping is a waste. ASHA is the compromise, and its parameter `reduction_factor` is exactly a patience knob.

## 7. Multi-node bandwidth

A GPU cluster is a hierarchy of bandwidths, and every parallelism strategy is a response to that hierarchy.

### 7.1 The numbers

| Link | Bandwidth | Source |
|---|---:|---|
| HBM3 on H100 SXM | 3.35 TB/s | https://www.nvidia.com/en-us/data-center/h100/ |
| NVLink 4, per GPU (H100) | 900 GB/s bidirectional | same |
| NVLink 5, per GPU (Blackwell) | 1.8 TB/s | https://www.nvidia.com/en-us/data-center/gb200-nvl72/ |
| NVLink domain, GB200 NVL72 | 130 TB/s aggregate over 72 GPUs | same |
| PCIe Gen5 x16 | 128 GB/s bidirectional | https://www.nvidia.com/en-us/data-center/h100/ |
| InfiniBand NDR | 400 Gb/s per port (50 GB/s) | https://www.nvidia.com/en-us/networking/infiniband-switching/ |
| InfiniBand XDR | 800 Gb/s per port (100 GB/s) | same |

A typical H100 node has eight GPUs and eight 400 Gb/s NICs, one per GPU: 3.2 Tb/s (400 GB/s) per node. AWS's P5 instance is exactly this shape: 8 H100s, 900 GB/s NVSwitch per GPU, 3.6 TB/s bisectional bandwidth, up to 3,200 Gbps EFA networking (https://aws.amazon.com/ec2/instance-types/p5/).

The ratio that matters: **NVLink is roughly 9× the per-GPU InfiniBand bandwidth in each direction** (450 GB/s per direction vs 50 GB/s), or 18× if you compare bidirectional aggregates. That single ratio explains the standard parallelism layout: tensor parallelism, which needs all-reduce of activations every layer, stays inside a node; pipeline and data parallelism, which communicate less often or in larger chunks, cross nodes.

### 7.2 Why bandwidth dominates

Alibaba's production trace found that weight/gradient communication took almost **62% of total execution time** on average across their workloads, and that 60% of parameter-server/worker workloads could be sped up by moving to all-reduce over NVLink (https://arxiv.org/abs/1910.05930). This is not a small-model artifact; it is the default unless you engineer around it.

The ring all-reduce is the canonical collective: each of N ranks talks to two peers, and the algorithm moves `2(N-1)/N × S` bytes per rank for a message of S bytes, which is bandwidth-optimal as N grows (https://arxiv.org/abs/1802.05799). Double the message, double the time; double the ranks, the per-rank time approaches 2S and stops improving.

A concrete estimate. Take a 70B-parameter model, gradients in bf16: S = 140 GB. A pure data-parallel all-reduce moves about 280 GB per GPU. At 50 GB/s that is ~5.6 s per step; at NVLink's 450 GB/s per direction it is ~0.6 s. The compute for a step at 4M tokens is on the order of 1.7e15 FLOPs, well under a second on 8 H100s at 50% MFU. Communication would dominate by an order of magnitude. That is why 70B training does not use naive DP: it shards the model (ZeRO/FSDP reduce-scatter, TP, PP), so each GPU moves a fraction of S and the collective is overlapped with compute.

### 7.3 Topology and oversubscription

A fat tree gives full bisection bandwidth at the bottom layers and oversubscription at the top. Llama 3's RoCE cluster is explicit: 24K GPUs, three-layer Clos; the bottom layer is one ToR per two servers (16 GPUs); 192 racks form a 3,072-GPU pod with full bisection; eight pods join at the aggregation layer with **1:7 oversubscription** (https://arxiv.org/abs/2407.21783). Their parallelism and scheduler are both topology-aware to keep communication inside a pod. They also open 16 flows per GPU pair instead of one and use Enhanced-ECMP, because a few elephant flows otherwise collide on one path (same paper).

InfiniBand supports fat tree, hypercube, torus and Dragonfly+ topologies (https://www.nvidia.com/en-us/networking/products/infiniband/); Quantum-2 can build "over 10,000 nodes in two-level fat tree" (https://www.nvidia.com/en-us/networking/infiniband-switching/). The topology determines which collectives are cheap. On a rail-aligned fabric, the same-rank-across-nodes traffic stays on one rail; crossing rails costs a spine hop.

TPU v4 shows the other design: a 3D torus of 4,096 chips, with optical circuit switches that reconfigure the topology and route around failed units. The paper argues OCS is cheaper, lower power and more available than InfiniBand, and that the 3D torus improves bisection bandwidth (https://arxiv.org/abs/2304.01433). The scheduler and the network are co-designed: a slice is allocated, and the OCS makes that slice's topology real.

### 7.4 Pipeline bubbles and the parallelism budget

Pipeline parallelism does not move much data, but it idles. With `MB` micro-batches and `PP` stages, the achievable efficiency is `MB / (MB + PP - 1)`; at 4× micro-batches per stage that is 81%, at 8× it is 90% (https://arxiv.org/abs/2201.11990). A 16-stage pipeline with 32 micro-batches runs at 68% before any other overhead. Deep pipelines are cheap on bandwidth and expensive on bubbles; tensor parallelism is the reverse. 3D parallelism is a budget: spend NVLink on TP, spend pipeline depth on PP, spend the rest on DP.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two eight-GPU nodes. Inside each node the eight GPUs are one NVLink domain, so tensor parallelism stays there. Pipeline and data parallelism cross the slower InfiniBand link between nodes.">
<defs><marker id="r210tpa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Parallelism follows bandwidth</text>
<rect class="bx" x="20" y="70" width="190" height="160" rx="8"/>
<text class="s m" x="115" y="90" text-anchor="middle">node 1 · 8 GPUs</text>
<rect class="bxa" x="35" y="104" width="34" height="34" rx="4"/>
<rect class="bxa" x="79" y="104" width="34" height="34" rx="4"/>
<rect class="bxa" x="123" y="104" width="34" height="34" rx="4"/>
<rect class="bxa" x="167" y="104" width="34" height="34" rx="4"/>
<rect class="bxa" x="35" y="148" width="34" height="34" rx="4"/>
<rect class="bxa" x="79" y="148" width="34" height="34" rx="4"/>
<rect class="bxa" x="123" y="148" width="34" height="34" rx="4"/>
<rect class="bxa" x="167" y="148" width="34" height="34" rx="4"/>
<text class="s ac" x="115" y="214" text-anchor="middle">TP = 8 (NVLink)</text>
<rect class="bx" x="270" y="70" width="190" height="160" rx="8"/>
<text class="s m" x="365" y="90" text-anchor="middle">node 2 · 8 GPUs</text>
<rect class="bxa" x="285" y="104" width="34" height="34" rx="4"/>
<rect class="bxa" x="329" y="104" width="34" height="34" rx="4"/>
<rect class="bxa" x="373" y="104" width="34" height="34" rx="4"/>
<rect class="bxa" x="417" y="104" width="34" height="34" rx="4"/>
<rect class="bxa" x="285" y="148" width="34" height="34" rx="4"/>
<rect class="bxa" x="329" y="148" width="34" height="34" rx="4"/>
<rect class="bxa" x="373" y="148" width="34" height="34" rx="4"/>
<rect class="bxa" x="417" y="148" width="34" height="34" rx="4"/>
<text class="s ac" x="365" y="214" text-anchor="middle">TP = 8 (NVLink)</text>
<line class="la" x1="212" y1="150" x2="268" y2="150" marker-start="url(#r210tpa)" marker-end="url(#r210tpa)"/>
<text class="s ac" x="240" y="136" text-anchor="middle">PP / DP</text>
<text class="s m" x="240" y="172" text-anchor="middle">400G IB</text>
<text class="s m" x="20" y="256">TP all-reduces every layer: keep it on ~900 GB/s.</text>
<text class="s m" x="20" y="278">PP/DP move less often: they can cross ~50 GB/s.</text>
</svg>
<figcaption>Tensor parallelism lives inside the NVLink domain; pipeline and data parallelism live across the slower fabric.</figcaption>
</figure>

A practical rule set:

- Keep TP within one NVLink domain (8 GPUs on H100; 72 on GB200 NVL72).
- Put PP across nodes; its traffic is small but its bubbles are not.
- Put DP/FSDP across the widest span; it communicates once per step, and sharding cuts the bytes.
- Match the job's node count to the topology's islands; a job that straddles a pod boundary pays the oversubscription.
- Measure busbw and step time, not the datasheet.

## 8. Cheap compute reliability

At scale, failure is not an exception. It is the steady state.

### 8.1 The evidence

- **Llama 3 405B:** 16K H100s, 54-day snapshot, 466 job interruptions, of which 47 planned and **419 unexpected**; ~78% of the unexpected ones were confirmed or suspected hardware, GPU issues alone 58.7%; still **>90% effective training time** (https://arxiv.org/abs/2407.21783). That is one unexpected interruption every ~3.1 hours across the cluster. The paper also notes a single straggler "can slow down thousands of other GPUs" and a 1–2% diurnal throughput swing from GPU clock behavior (same).
- **OPT-175B:** 992 A100s, at least **35 manual restarts** plus an estimated **70+ automatic restarts** from hardware failures, and **over 100 hosts cycled** in two months (https://arxiv.org/abs/2205.01068).
- **BLOOM:** 384 A100s, 1–2 GPU failures per week, four spare nodes, checkpoints every three hours; 156 TFLOP/s, half of the A100's 312 TFLOP/s peak (https://arxiv.org/abs/2211.05100).
- **MegaScale:** 12,288 GPUs for a 175B model, 55.2% MFU; over a multi-week production run it repaired and recovered the job **more than 100 times**, with over 90% of exceptions detected and recovered automatically (https://arxiv.org/abs/2402.15627).
- **Philly:** about **30% of jobs** were killed or finished unsuccessfully (https://arxiv.org/abs/1901.05758).

The causes are mundane: GPU, host, NIC/network, SSD, power, firmware, plus silent data corruption and slow stragglers. The larger the job, the more components, and the mean time between failures falls with the component count. A cluster with 16,000 GPUs has 16,000 chances to fail every second.

### 8.2 Why it hurts more in training

Synchronous data-parallel training is a barrier per step. One failed rank stalls or kills the whole job; one slow rank slows every rank that waits on it. Unlike a web service, you cannot serve a degraded answer: the gradient is wrong if a rank is missing. This is the "blast radius" problem: a single GPU's fault costs the whole allocation's time.

### 8.3 Checkpoint math

Let `C` be checkpoint cost (pause time), `M` the MTBF of the job (time between failures), `T` the interval between checkpoints. Per unit time:

- checkpoint overhead = `C / T`;
- lost work per failure ≈ `T / 2`, so lost work rate = `T / (2M)`.

Total waste `W(T) = C/T + T/(2M)` is minimized at

```
T* = sqrt(2 · C · M),   W* = 2 · sqrt(C / (2M)).
```

This is the Young/Daly result (Young 1974; Daly 2006). Plug in `C = 30 s` and `M = 3 h`: `T* = sqrt(2 × 0.5 min × 180 min) ≈ 13.4 min`, and the waste is ~7.5%. With `C = 10 s` it is ~4.3%; with `M = 24 h` it is ~2.6%.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A curve of checkpointing waste against checkpoint interval. Waste is high for very frequent checkpoints because each one costs 30 seconds, falls to a minimum of about 7.5 percent at 13 minutes, then rises as more work is lost per failure. The failure mean time is 3 hours.">
<text class="h" x="20" y="22">Checkpoint interval: cost vs lost work</text>
<line class="gr" x1="80" y1="210" x2="440" y2="210"/>
<text class="s m" x="72" y="214" text-anchor="end">5%</text>
<line class="gr" x1="80" y1="160" x2="440" y2="160"/>
<text class="s m" x="72" y="164" text-anchor="end">10%</text>
<line class="gr" x1="80" y1="110" x2="440" y2="110"/>
<text class="s m" x="72" y="114" text-anchor="end">15%</text>
<line class="gr" x1="80" y1="60" x2="440" y2="60"/>
<text class="s m" x="72" y="64" text-anchor="end">20%</text>
<line class="ln" x1="80" y1="260" x2="440" y2="260"/>
<line class="ln" x1="80" y1="260" x2="80" y2="60"/>
<text class="s m" x="80" y="278" text-anchor="middle">0</text>
<text class="s m" x="140" y="278" text-anchor="middle">10</text>
<text class="s m" x="200" y="278" text-anchor="middle">20</text>
<text class="s m" x="260" y="278" text-anchor="middle">30</text>
<text class="s m" x="320" y="278" text-anchor="middle">40</text>
<text class="s m" x="380" y="278" text-anchor="middle">50</text>
<text class="s m" x="440" y="278" text-anchor="middle">60</text>
<text class="s m" x="260" y="292" text-anchor="middle">minutes between checkpoints</text>
<polyline class="la" points="104.0,124.0 116.0,160.0 128.0,175.3 140.0,182.2 160.4,185.5 200.0,179.4 260.0,160.0 320.0,136.4 380.0,111.0 440.0,85.0"/>
<line class="ln dash" x1="160" y1="186" x2="160" y2="260"/>
<circle class="fa" cx="160" cy="186" r="4"/>
<text class="s ok" x="168" y="178">T* ≈ 13 min</text>
<text class="s m" x="300" y="230">waste = C/T + T/2M</text>
<text class="s m" x="300" y="248">C = 30 s, M = 3 h</text>
</svg>
<figcaption>Frequent checkpoints cost pause time; rare ones lose more work per failure. The minimum is at the square root of twice cost times MTBF.</figcaption>
</figure>

Two lessons follow. First, checkpoint cost enters the square root, so halving pause time (async checkpointing, fast storage) reduces waste by only ~30%; increasing MTBF by 4× halves it. Second, at 3-hour MTBF a 30-second blocking checkpoint every 13 minutes is a 7% tax: real, but smaller than losing 3 hours. Llama 3 explicitly optimized to "minimize GPU pause time during checkpointing and increase checkpoint frequency" and notes that checkpoint writes saturate the storage fabric in bursts (https://arxiv.org/abs/2407.21783).

Async checkpointing changes the math: the GPU resumes while the write drains, so `C` in the formula is the pause, not the write. That is why checkpoint-to-fast-storage is a scheduling feature, not a storage detail.

### 8.4 Mitigations that actually work

- **Checkpoint often, asynchronously, to fast storage.** The formula above; BLOOM every 3 h, Llama 3 optimizing pause.
- **Health checks and fast node replacement.** MegaScale runs diagnostics, blocks bad nodes, and lets Kubernetes replenish them (https://arxiv.org/abs/2402.15627).
- **Straggler detection.** Per-rank timing, NCCL flight recorder, process-group-level traces (Llama 3 uses NCCL's flight recorder: https://arxiv.org/abs/2407.21783).
- **Elastic or partial admission.** Restart with whatever is available, then grow. JobSet failure policies, Kueue partial admission, torchrun elastic.
- **Redundancy.** Hot spares, redundant ranks, or replicas for the weakest components; expensive, used when the job is more valuable than the hardware.
- **Silent data corruption.** Checksums, loss-spike detection, replay from checkpoint. Harder than a crash because nothing reports an error.

### 8.5 Spot and preemptible compute

Cheap compute is the same trade with a price attached:

- AWS Spot: up to **90%** off On-Demand, reclaimable at any time (https://aws.amazon.com/ec2/spot/), with interruption notices (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html).
- GCP Spot: up to **91%** off, preempted at any time, with a preemption notice of 120 s if you opt in (default 0 s) plus a best-effort shutdown of up to 30 s (https://cloud.google.com/compute/docs/instances/spot).

Realized discounts are not the advertised maximum. The public p5.48xlarge (8×H100) listing shows $55.04/h On-Demand, $29.056/h Spot and $23.777/h for 1-year reserved (https://instances.vantage.sh/aws/ec2/p5.48xlarge): Spot is ~47% off, not 90%. The p4d.24xlarge (8×A100) shows $21.958 On-Demand vs $14.61 Spot, ~33% off (https://instances.vantage.sh/aws/ec2/p4d.24xlarge).

Spot is worth it when `savings × hours > preemption loss`. With 47% savings and a 3-hour MTBF, you can lose up to ~1.4 hours of every 3 and still break even; with a 10-minute checkpoint interval you lose ~5 minutes plus restart, so it wins by a wide margin. With no checkpointing, a single preemption can erase the discount. **Cheap compute is only cheap if restart is cheap.**

## 9. Cluster economics and patience

### 9.1 What a GPU-hour costs

Using the public p5 listing above: $6.88 per GPU-hour On-Demand, $3.63 Spot, $2.97 reserved (8-GPU instance price divided by 8). A 1,024-GPU cluster at On-Demand runs $5.14M per month of wall time (1,024 × 730 h × $6.88); at Spot it is $2.71M. A 10,000-GPU cluster is $50M/month at list, before storage and networking.

The number that matters is not $/GPU-hour but **$/useful-FLOP-hour**, which is $/GPU-hour divided by MFU and availability. Reported MFU across generations:

| Model | Hardware | MFU |
|---|---|---:|
| GPT-3 | V100 | 21.3% |
| Gopher | 4,096 TPU v3 | 32.5% |
| Megatron-Turing NLG 530B | 2,240 A100 | 30.2% |
| PaLM 540B | 6,144 TPU v4 | 46.2% |
| Llama 3 405B | 16,384 H100 | 38–43% |
| MegaScale 175B | 12,288 GPUs | 55.2% |
| BLOOM 176B | 384 A100 | ~50% (156 of 312 TFLOP/s) |

Sources: PaLM's Table 3 for GPT-3, Gopher, MT-NLG and PaLM (https://arxiv.org/abs/2204.02311); Llama 3 (https://arxiv.org/abs/2407.21783); MegaScale (https://arxiv.org/abs/2402.15627); BLOOM (https://arxiv.org/abs/2211.05100).

A 2× difference in MFU is a 2× difference in cost per useful FLOP. At 20% MFU you pay $34 per useful H100-hour at list; at 45% you pay $15. This is why kernels, overlap, topology and batch size are finance decisions as much as engineering ones.

And MFU is only one factor. Philly found GPUs were allocated to users but had only **~52% average hardware utilization** in use (https://arxiv.org/abs/1901.05758). Multiply: 52% utilization × 40% MFU = 21% of the purchased FLOPs doing useful work. The rest is waiting, straggling, failing, or idling.

### 9.2 Queue time vs utilization

Every scheduler faces the same curve. Packing jobs tightly raises utilization and raises wait time; starting jobs early lowers wait time and fragments the machine.

- Strict FIFO: one big job at the head can idle the cluster for hours. Backfill fixes this only when time limits are honest (https://slurm.schedmd.com/sched_config.html).
- Locality-aware placement: Philly explicitly "trades off locality for lower waiting" and documents the queueing cost of locality constraints (https://arxiv.org/abs/1901.05758).
- Partial admission: start with fewer pods, reclaim later (Kueue).
- Gang scheduling: no partial start by construction, which is correct for synchronous training and wasteful for everything else.

The right question is not "maximize utilization" but "maximize value per GPU-hour". A job that finishes 20% sooner at 60% utilization can be worth more than one that runs at 90% utilization three days later. Utilization is an input, not the objective.

### 9.3 Patience

"Patience" is the policy of waiting when waiting is cheaper than acting. It appears at four scales:

1. **Queue patience.** Wait for the 512-GPU allocation or start on 500? If the job is elastic, starting sooner is usually right; if it is not, the 500 GPUs sit idle while you wait, so the comparison is "wait with idle GPUs" vs "start slower". If the cluster is shared, your wait does not idle it: someone else runs. Then patience is nearly free for the cluster and costs only your latency.
2. **Checkpoint patience.** Kill a job that has been running 3 hours without a checkpoint? No: patience until the next checkpoint is exactly the right policy, which is why checkpoint interval is a scheduling parameter.
3. **HPO patience.** ASHA's `grace_period` and `reduction_factor` decide how long a trial gets before it is judged. Too little patience kills slow starters; too much wastes GPU-hours on losers.
4. **Failure patience.** One more restart or give up? The checkpoint math says each restart costs at most one interval of work; if failures are independent, restarting is right until the failure rate exceeds the checkpoint rate.

The economic framing: patience buys information or a better allocation, and it costs wall-clock (and, if the GPUs are yours and idle, money). Wait when the expected gain exceeds the idle cost; act when it does not. Backfill is the scheduler's way of making patience productive.

### 9.4 A back-of-envelope budget

For a 1,024-GPU H100 cluster at $6.88/GPU-hour:

- One hour of full utilization: $7,045.
- One hour of a stalled 512-GPU job: $3,523.
- 10% idle capacity for a month: ~$514k.
- 30 minutes of blocking checkpointing every 3 hours (1/6 of the time): ~$857k/month in lost compute, if the GPUs are idle during the write.
- Spot at 47% off for half the fleet: saves ~$1.2M/month, worth it if preemption overhead stays under ~10%.

These are list-price estimates; contracted and reserved prices are lower, and owned hardware changes the accounting (capex instead of rent). But the ratios are the point: at this scale, scheduling decisions are measured in hundreds of thousands of dollars per month, and a 5% MFU improvement is worth more than most engineering projects.

Power is a smaller line item than people expect at rental prices: an H100 is 700 W TDP (https://arxiv.org/abs/2407.21783), so 1,024 GPUs draw ~717 kW; at $0.08/kWh that is ~$57/hour, under 1% of the rental bill. At owned-hardware economics, power and cooling are a much larger share, and the grid is a real constraint: Llama 3 reports power swings of tens of megawatts when thousands of GPUs synchronize, "stretching the limits of the power grid" (https://arxiv.org/abs/2407.21783).

## 10. Putting it together

A cluster is a stack of schedulers over a bandwidth hierarchy, wrapped in a queue, paid for by the hour, and interrupted by hardware.

- **Single GPU:** occupancy and streams decide whether the hardware is busy; MPS/MIG decide who shares.
- **Multi-GPU:** gang scheduling prevents half-started jobs; packing prevents fragmentation; topology-aware placement keeps communication on fast links.
- **Control plane:** Slurm for whole-node HPC, Kubernetes plus Kueue/Volcano for shared cloud-native clusters, Ray for Python experiments and HPO.
- **Queue:** priority, fair share, quotas, backfill and preemption are the policy layer; checkpointing is what makes preemption cheap.
- **Bandwidth:** NVLink is an order of magnitude faster than the fabric; put TP inside a node and PP/DP across.
- **Reliability:** at 16K GPUs, expect an interruption every few hours; treat checkpoints and restart as first-class.
- **Economics:** MFU × utilization is the real price multiplier; patience is a bet that waiting is cheaper than running badly.

The one-line summary: **the GPU is fast, the network is slow, the hardware fails, and the scheduler is where all three meet.**

## References

Primary documentation and papers used above:

- Slurm: https://slurm.schedmd.com/sbatch.html, https://slurm.schedmd.com/sched_config.html, https://slurm.schedmd.com/preempt.html, https://slurm.schedmd.com/topology.html, https://slurm.schedmd.com/gres.html, https://slurm.schedmd.com/priority_multifactor.html, https://slurm.schedmd.com/heterogeneous_jobs.html
- Kubernetes: https://kubernetes.io/docs/concepts/scheduling-eviction/kube-scheduler/, https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/, https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/, https://kubernetes.io/docs/concepts/workloads/controllers/job/
- Kueue: https://kueue.sigs.k8s.io/docs/overview/, https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/, https://kueue.sigs.k8s.io/docs/concepts/preemption/
- Volcano: https://volcano.sh/en/docs/ ; JobSet: https://jobset.sigs.k8s.io/docs/overview/ ; Kubeflow Trainer: https://www.kubeflow.org/docs/components/trainer/overview/
- Ray: https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html, https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html, https://docs.ray.io/en/latest/cluster/key-concepts.html, https://docs.ray.io/en/latest/tune/index.html, https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.ASHA.md, https://docs.ray.io/en/latest/train/overview.html, https://docs.ray.io/en/latest/ray-core/fault_tolerance/index.html
- NVIDIA: https://www.nvidia.com/en-us/data-center/h100/, https://www.nvidia.com/en-us/data-center/gb200-nvl72/, https://www.nvidia.com/en-us/networking/infiniband-switching/, https://www.nvidia.com/en-us/networking/products/infiniband/, https://docs.nvidia.com/deploy/mps/index.html, https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html, https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html, https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
- Cloud: https://aws.amazon.com/ec2/spot/, https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html, https://cloud.google.com/compute/docs/instances/spot, https://aws.amazon.com/ec2/instance-types/p5/, https://instances.vantage.sh/aws/ec2/p5.48xlarge, https://instances.vantage.sh/aws/ec2/p4d.24xlarge
- Papers: Llama 3 https://arxiv.org/abs/2407.21783 ; OPT https://arxiv.org/abs/2205.01068 ; PaLM https://arxiv.org/abs/2204.02311 ; BLOOM https://arxiv.org/abs/2211.05100 ; Megatron-Turing NLG https://arxiv.org/abs/2201.11990 ; MegaScale https://arxiv.org/abs/2402.15627 ; Philly https://arxiv.org/abs/1901.05758 ; Alibaba PAI https://arxiv.org/abs/1910.05930 ; TPU v4 https://arxiv.org/abs/2304.01433 ; Pathways https://arxiv.org/abs/2203.12533 ; Megatron-LM https://arxiv.org/abs/2104.04473 ; Horovod https://arxiv.org/abs/1802.05799 ; PBT https://arxiv.org/abs/1711.09846
