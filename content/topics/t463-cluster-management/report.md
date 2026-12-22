# 463 — Cluster management (Kubernetes, Ray)

**Part:** 12 MLOps › Compute — Hardware, Containers, Kubernetes, Cloud
**Status:** done
**Started:** 2026-12-22
**Method:** Official docs (Kubernetes, Ray/KubeRay, NVIDIA, AWS/GCP/Azure) → notes → diagrams → report

## The three layers you meet in an ML stack

"Cluster management" means turning a pile of machines into one schedulable pool. In ML you meet three layers, usually nested:

1. **Infrastructure layer — Kubernetes or Slurm.** It owns the machines, containers, networking, storage and the final decision of which pod lands on which node. Kubernetes is the container-centric default; Slurm (`slurmctld` + `slurmd`) is the HPC-style, queue-centric alternative, still common on GPU training clusters.
2. **Application layer — Ray, Dask or Spark.** Ray turns a cluster into a pool of CPUs, GPUs and custom resources and schedules Python tasks, actors and placement groups on it. It can run on Kubernetes, on VMs, or on one laptop.
3. **Managed platform layer — EKS/GKE/AKS, SageMaker HyperPod, Vertex AI, Databricks, Anyscale.** Someone else operates one or more of the layers. Managed Kubernetes runs the control plane; managed ML platforms also run the training/serving stack.

They compose, they do not compete. KubeRay runs Ray *on* Kubernetes; Ray can also run without Kubernetes; Kubernetes can run without Ray. The skill is knowing which layer owns which decision.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Kubernetes architecture: a control plane with API server, etcd, scheduler and controller manager, connected to two worker nodes. Each node runs a kubelet, a container runtime and kube-proxy, which together host pods.">
<defs><marker id="r463a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Control plane</text>
<rect class="bxa" x="16" y="32" width="448" height="96" rx="8"/>
<rect class="bx" x="28" y="46" width="104" height="36" rx="4"/>
<text class="s mono" x="80" y="69" text-anchor="middle">apiserver</text>
<rect class="bx" x="142" y="46" width="104" height="36" rx="4"/>
<text class="s mono" x="194" y="69" text-anchor="middle">etcd</text>
<rect class="bx" x="256" y="46" width="104" height="36" rx="4"/>
<text class="s mono" x="308" y="69" text-anchor="middle">scheduler</text>
<rect class="bx" x="370" y="46" width="82" height="36" rx="4"/>
<text class="s mono" x="411" y="69" text-anchor="middle">controller</text>
<text class="s m" x="28" y="108">every component talks to the apiserver; etcd holds all state</text>
<path class="ln" d="M240,128 V168" marker-end="url(#r463a1)"/>
<text class="s m" x="248" y="153">binds pod to node</text>
<text class="h" x="16" y="192">Worker nodes</text>
<rect class="bx" x="16" y="202" width="216" height="120" rx="8"/>
<text class="s" x="124" y="222" text-anchor="middle">node 1</text>
<rect class="bx" x="28" y="234" width="86" height="30" rx="4"/>
<text class="s mono" x="71" y="254" text-anchor="middle">kubelet</text>
<rect class="bx" x="126" y="234" width="94" height="30" rx="4"/>
<text class="s mono" x="173" y="254" text-anchor="middle">runtime</text>
<rect class="bx" x="28" y="276" width="86" height="30" rx="4"/>
<text class="s mono" x="71" y="296" text-anchor="middle">kube-proxy</text>
<rect class="bxo" x="126" y="276" width="94" height="30" rx="4"/>
<text class="s mono" x="173" y="296" text-anchor="middle">pods</text>
<rect class="bx" x="248" y="202" width="216" height="120" rx="8"/>
<text class="s" x="356" y="222" text-anchor="middle">node 2</text>
<rect class="bx" x="260" y="234" width="86" height="30" rx="4"/>
<text class="s mono" x="303" y="254" text-anchor="middle">kubelet</text>
<rect class="bx" x="358" y="234" width="94" height="30" rx="4"/>
<text class="s mono" x="405" y="254" text-anchor="middle">runtime</text>
<rect class="bx" x="260" y="276" width="86" height="30" rx="4"/>
<text class="s mono" x="303" y="296" text-anchor="middle">kube-proxy</text>
<rect class="bxo" x="358" y="276" width="94" height="30" rx="4"/>
<text class="s mono" x="405" y="296" text-anchor="middle">pods</text>
</svg>
<figcaption>The control plane stores desired state and decides placement; kubelets on each node make the containers real.</figcaption>
</figure>

## Kubernetes architecture: control plane and nodes

The control plane makes global decisions (scheduling, reacting to events); the nodes run the actual workloads. The components are documented at https://kubernetes.io/docs/concepts/overview/components/ and https://kubernetes.io/docs/concepts/architecture/.

**Control plane**

- **kube-apiserver** — the front end of the control plane, exposing the Kubernetes HTTP API. It validates and persists objects, and it is the only component that talks to etcd. It scales horizontally by running more instances.
- **etcd** — a consistent, highly available key-value store and the backing store for *all* cluster data. If etcd is lost and not backed up, the cluster state is lost.
- **kube-scheduler** — watches for newly created Pods with no node assigned, filters feasible nodes, scores them, and binds the Pod to the winner.
- **kube-controller-manager** — runs the built-in controllers (Node, Job, EndpointSlice, ServiceAccount, …) as one binary. Each controller is a control loop: compare desired state with actual state and act.
- **cloud-controller-manager** (optional) — the cloud-specific controllers: node lifecycle, routes, and load balancers for Services.

**Node components** (every worker node)

- **kubelet** — the agent that registers the node, watches PodSpecs from the API server, ensures the containers run, and reports node and pod status.
- **kube-proxy** (optional) — programs the node's packet rules (iptables, IPVS or nftables) so Service virtual IPs work.
- **Container runtime** (containerd, CRI-O, …) via the Container Runtime Interface (CRI) — actually runs the containers.
- **A network plugin (CNI)** and, for GPUs, a **device plugin** as a DaemonSet.

The whole system is a **reconciliation loop**. `kubectl apply` sends YAML to the apiserver, which validates it and writes it to etcd. Controllers notice the new object and create children. The scheduler binds unscheduled Pods to nodes. The kubelet on the chosen node pulls the image and starts the container. Status flows back up the same way. Controllers are level-triggered: they act on the current observed state, not on the individual event, which is why a controller that was down can catch up.

## Pods, ReplicaSets and Deployments

A **Pod** is the smallest deployable unit: one or more containers that share a network namespace (one IP and port space) and volumes, scheduled together on one node. Containers in a Pod can talk over `localhost`. A Pod is also the unit that gets a GPU or any other device.

A **ReplicaSet** ensures a number of identical Pod replicas exist. It has a selector and a Pod template; it creates and deletes Pods to match `replicas`. Pods are owned by the ReplicaSet through `ownerReferences`.

A **Deployment** manages ReplicaSets. You describe desired state (image, replicas, template); the Deployment controller creates a ReplicaSet and scales it. Every change to the Pod template produces a *new* ReplicaSet named `<deployment>-<hash>`, where the hash is the `pod-template-hash` label. During a **rolling update** the Deployment scales the new ReplicaSet up while scaling the old one down, bounded by `maxSurge` and `maxUnavailable` (both default to 25%). The old ReplicaSets are kept for rollback (bounded by `revisionHistoryLimit`). Source: https://kubernetes.io/docs/concepts/workloads/controllers/deployment/

Other workload types matter in ML:

- **StatefulSet** — stable pod identity and per-pod storage (databases, distributed stores).
- **DaemonSet** — exactly one Pod per node (GPU device plugin, log shipper, node exporter).
- **Job / CronJob** — run to completion, or on a schedule (batch training, nightly evals).
- **LeaderWorkerSet / JobSet** — newer APIs for multi-node inference and distributed jobs.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A Deployment creates a ReplicaSet, which creates three Pods. The ReplicaSet name carries the pod-template-hash of the Pod template, and the Deployment keeps old ReplicaSets for rollback.">
<defs><marker id="r463a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="12" width="200" height="40" rx="6"/>
<text class="s mono" x="240" y="37" text-anchor="middle">Deployment/nginx</text>
<path class="ln" d="M240,52 V86" marker-end="url(#r463a2)"/>
<text class="s m" x="248" y="73">creates</text>
<rect class="bxa" x="140" y="88" width="200" height="40" rx="6"/>
<text class="s mono" x="240" y="113" text-anchor="middle">ReplicaSet/nginx-7d9f</text>
<path class="ln" d="M240,128 V162" marker-end="url(#r463a2)"/>
<text class="s m" x="248" y="149">creates 3</text>
<rect class="bx" x="22" y="168" width="136" height="46" rx="6"/>
<text class="s mono" x="90" y="188" text-anchor="middle">Pod</text>
<text class="s m" x="90" y="204" text-anchor="middle">hash=7d9f</text>
<rect class="bx" x="172" y="168" width="136" height="46" rx="6"/>
<text class="s mono" x="240" y="188" text-anchor="middle">Pod</text>
<text class="s m" x="240" y="204" text-anchor="middle">hash=7d9f</text>
<rect class="bx" x="322" y="168" width="136" height="46" rx="6"/>
<text class="s mono" x="390" y="188" text-anchor="middle">Pod</text>
<text class="s m" x="390" y="204" text-anchor="middle">hash=7d9f</text>
<text class="s m" x="22" y="244">Old ReplicaSet (hash=1a2b) is kept at 0 replicas</text>
<text class="s m" x="22" y="262">for kubectl rollout undo.</text>
</svg>
<figcaption>Deployment → ReplicaSet → Pods. A template change makes a new ReplicaSet whose hash separates it from the old one.</figcaption>
</figure>

## Services and Ingress

Pods are ephemeral: their IPs change when they restart. A **Service** gives a stable virtual IP and DNS name in front of a set of Pods selected by labels. The control plane maintains **EndpointSlices** with the current backend IPs, and `kube-proxy` on every node programs the packet path (DNAT to a backend). Types (https://kubernetes.io/docs/concepts/services-networking/service/):

- **ClusterIP** (default) — reachable only inside the cluster.
- **NodePort** — a static port (default range 30000–32767) on every node.
- **LoadBalancer** — a cloud load balancer in front, built on NodePort.
- **ExternalName** — a DNS CNAME, no proxying.
- **Headless** (`clusterIP: None`) — per-pod DNS records instead of a VIP; used by StatefulSets and some gRPC clients.

**Ingress** is an HTTP/HTTPS routing layer (host and path rules) in front of Services. It only works if an **Ingress controller** is installed (NGINX, Traefik, cloud load balancers). The Ingress API is frozen; the Kubernetes project now recommends the Gateway API instead (https://kubernetes.io/docs/concepts/services-networking/ingress/). For ML serving the pattern is: vLLM Pods → Service → Ingress/Gateway (TLS, host, path) → users. Non-HTTP protocols (gRPC, Ray client) need a Service of type LoadBalancer or a layer-4 proxy instead.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Traffic path: a client reaches an Ingress on host and path, which forwards to a Service with a stable ClusterIP. kube-proxy maps that virtual IP to the pod IPs kept in an EndpointSlice, load-balancing over three pods.">
<defs><marker id="r463a3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="140" y="12" width="200" height="34" rx="6"/>
<text class="s mono" x="240" y="34" text-anchor="middle">client</text>
<path class="ln" d="M240,46 V62" marker-end="url(#r463a3)"/>
<rect class="bxa" x="120" y="64" width="240" height="38" rx="6"/>
<text class="s mono" x="240" y="88" text-anchor="middle">Ingress host/path → service</text>
<path class="ln" d="M240,102 V118" marker-end="url(#r463a3)"/>
<rect class="bxa" x="120" y="120" width="240" height="38" rx="6"/>
<text class="s mono" x="240" y="144" text-anchor="middle">Service 10.96.0.10:80</text>
<text class="s m" x="400" y="134" text-anchor="middle">kube-proxy</text>
<text class="s m" x="400" y="150" text-anchor="middle">DNAT</text>
<path class="la" d="M180,158 V196" marker-end="url(#r463a3)"/>
<path class="la" d="M240,158 V196" marker-end="url(#r463a3)"/>
<path class="la" d="M300,158 V196" marker-end="url(#r463a3)"/>
<text class="s m" x="168" y="182" text-anchor="end">selector app=web</text>
<rect class="bx" x="22" y="198" width="136" height="48" rx="6"/>
<text class="s mono" x="90" y="218" text-anchor="middle">pod 10.244.1.3</text>
<text class="s m" x="90" y="234" text-anchor="middle">app=web</text>
<rect class="bx" x="172" y="198" width="136" height="48" rx="6"/>
<text class="s mono" x="240" y="218" text-anchor="middle">pod 10.244.2.5</text>
<text class="s m" x="240" y="234" text-anchor="middle">app=web</text>
<rect class="bx" x="322" y="198" width="136" height="48" rx="6"/>
<text class="s mono" x="390" y="218" text-anchor="middle">pod 10.244.2.9</text>
<text class="s m" x="390" y="234" text-anchor="middle">app=web</text>
<text class="s m" x="16" y="276">EndpointSlice keeps the ready pod IPs; a failed</text>
<text class="s m" x="16" y="294">readiness probe removes a pod from the list.</text>
</svg>
<figcaption>Ingress routes by host and path, the Service gives one stable address, and kube-proxy spreads connections over the ready pods.</figcaption>
</figure>

## ConfigMaps and Secrets

Both are key-value objects mounted into Pods, and both are namespaced.

- **ConfigMap** holds non-confidential configuration: `data` for UTF-8 strings, `binaryData` for base64 bytes. Max size is **1 MiB**. It can be consumed as environment variables, command-line arguments, or files in a volume. Immutable ConfigMaps reduce API-server watch load. (https://kubernetes.io/docs/concepts/configuration/configmap/)
- **Secret** has the same shape but is meant for sensitive data (tokens, passwords, TLS keys, image pull credentials). Values in `data` are **base64-encoded, which is encoding, not encryption**. By default Secrets are stored *unencrypted* in etcd, and anyone with API access or etcd access can read them. Kubernetes' own guidance: enable encryption at rest, use least-privilege RBAC, restrict which containers can read a Secret, and prefer external secret stores/KMS. (https://kubernetes.io/docs/concepts/configuration/secret/, https://kubernetes.io/docs/concepts/security/secrets-good-practices/)

In ML this is where the Hugging Face token, W&B key, database password and TLS cert live. Mount them as files or env vars; never bake them into the image, the notebook, or git. `stringData` lets you write plain text in the manifest, but it is converted to base64 on write.

## Resource requests and limits

Every container can declare `requests` and `limits` for CPU, memory, ephemeral storage, hugepages and extended resources (https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/).

- **requests** are what the scheduler reserves. A node only accepts a Pod if the sum of requests fits in `status.allocatable`.
- **limits** are enforced at runtime by cgroups. **CPU is compressible**: above its limit a container is throttled. **Memory is not**: above its limit it is OOM-killed.

Units: CPU in cores or millicores (`100m` = 0.1 core); memory in bytes with decimal (M, G) or binary (Mi, Gi) suffixes.

This produces the **QoS classes** (https://kubernetes.io/docs/concepts/workloads/pods/pod-qos/), which decide eviction order under node pressure:

- **Guaranteed** — every container sets CPU and memory request = limit. Evicted last.
- **Burstable** — at least one request/limit set, but not Guaranteed.
- **BestEffort** — nothing set. Evicted first.

Two ML gotchas: a tight CPU limit throttles the data loader and makes training slower even though the GPU is idle; a tight memory limit kills a job at a random epoch with `OOMKilled`. `LimitRange` sets namespace defaults, and `ResourceQuota` caps total namespace usage so one team cannot eat the cluster.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: a node with 8 CPUs allocatable, where pods A, B and C each request 2 and 2 remain free. Middle: one pod with a request of 2 and a limit of 4. Bottom: CPU over the limit is throttled, memory over the limit is OOM-killed.">
<text class="h" x="16" y="20">Requests reserve, limits cap</text>
<rect class="bx" x="16" y="30" width="448" height="82" rx="8"/>
<text class="s" x="28" y="50">node allocatable: 8 CPU</text>
<rect class="bxa" x="28" y="60" width="100" height="30" rx="4"/>
<text class="s mono" x="78" y="80" text-anchor="middle">A req 2</text>
<rect class="bxa" x="132" y="60" width="100" height="30" rx="4"/>
<text class="s mono" x="182" y="80" text-anchor="middle">B req 2</text>
<rect class="bxa" x="236" y="60" width="100" height="30" rx="4"/>
<text class="s mono" x="286" y="80" text-anchor="middle">C req 2</text>
<rect class="bx dash" x="340" y="60" width="110" height="30" rx="4"/>
<text class="s mono m" x="395" y="80" text-anchor="middle">free 2</text>
<text class="s m" x="28" y="106">the scheduler fits pods by requests, not by limits</text>
<text class="s" x="16" y="142">pod A</text>
<rect class="bxa" x="16" y="150" width="160" height="30" rx="4"/>
<text class="s mono" x="96" y="170" text-anchor="middle">request 2</text>
<rect class="bxw" x="16" y="190" width="320" height="30" rx="4"/>
<text class="s mono" x="176" y="210" text-anchor="middle">limit 4 (can burst)</text>
<text class="s m" x="344" y="210">cgroup cap</text>
<rect class="bxw" x="16" y="240" width="212" height="48" rx="6"/>
<text class="s" x="122" y="260" text-anchor="middle">CPU over limit</text>
<text class="s m" x="122" y="278" text-anchor="middle">throttled, not killed</text>
<rect class="bxw" x="252" y="240" width="212" height="48" rx="6"/>
<text class="s" x="358" y="260" text-anchor="middle">memory over limit</text>
<text class="s m" x="358" y="278" text-anchor="middle">OOMKilled</text>
<text class="s m" x="16" y="312">Guaranteed: every container has request = limit.</text>
</svg>
<figcaption>A request is a scheduling reservation; a limit is a runtime ceiling. CPU is throttled, memory is killed.</figcaption>
</figure>

## Horizontal Pod Autoscaling

The **HorizontalPodAutoscaler** adjusts the replica count of a Deployment, StatefulSet or other scale target from observed metrics (https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/). It needs a metrics source: `metrics-server` for CPU/memory, or the custom/external metrics API (Prometheus adapter, KEDA) for anything else.

The core formula:

```
desiredReplicas = ceil(currentReplicas × currentMetricValue / desiredMetricValue)
```

Details that matter in production:

- The controller tolerates a ratio within **0.1** (10%) of the target by default, so it does not flap.
- With several metrics it computes each and takes the **largest** desired replica count.
- Missing metrics and not-yet-ready pods are treated conservatively (assumed 100% of target when scaling down, 0% when scaling up).
- Scale-down is stabilized for **5 minutes** by default (`--horizontal-pod-autoscaler-downscale-stabilization`), so a brief dip does not shrink the fleet.
- HPA scales **pods**, not nodes. If the new pods do not fit, they stay `Pending` until the Cluster Autoscaler or Karpenter adds capacity.

For GPU serving, CPU utilization is a poor proxy: the GPU can be saturated while the CPU is idle. Better signals are queue depth, request latency, or GPU utilization exported by DCGM and turned into a custom metric. Ray Serve and KEDA have their own autoscalers that can do this from application metrics.

## GPU scheduling on Kubernetes

GPUs are **extended resources**: vendor-specific devices advertised by a **device plugin** (https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/, https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/).

- The NVIDIA device plugin (usually installed by the **NVIDIA GPU Operator** along with drivers, container toolkit, DCGM monitoring and node feature discovery) advertises `nvidia.com/gpu` on each node. The kubelet includes it in node `status.allocatable`.
- The scheduler treats it like any other resource: a Pod asking for 1 GPU only fits a node with 1 free.
- **Rules:** GPUs go in `limits` only; `requests` defaults to the limit; if both are set they must be equal; quantities are **integers** and cannot be overcommitted. There is no `nvidia.com/gpu: 0.5` in plain Kubernetes.
- On `Allocate`, the device plugin tells the runtime which device to expose; the container sees only that GPU (e.g. `CUDA_VISIBLE_DEVICES=3`).
- Nodes are labelled by NFD (`nvidia.com/gpu.product`, memory, MIG profile) and often tainted, so GPU Pods need a toleration plus a nodeSelector/affinity.
- **Sharing:** MIG partitions one GPU into isolated instances advertised as `nvidia.com/mig-<profile>`; time-slicing advertises several replicas of the same GPU with no memory or fault isolation (https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html). The GPU Operator configures both.
- **Gang scheduling** (Volcano, Kueue) prevents half of a distributed job from starting and deadlocking while it waits for the other half. Kueue also manages GPU quota across teams and integrates RayCluster/RayJob.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A pod requests one nvidia.com/gpu. The scheduler checks a node with 8 GPUs, 6 in use, and admits the pod. The device plugin allocates GPU 3 and the container starts with CUDA_VISIBLE_DEVICES=3.">
<defs><marker id="r463a4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="130" y="10" width="220" height="38" rx="6"/>
<text class="s mono" x="240" y="34" text-anchor="middle">pod: nvidia.com/gpu: 1</text>
<path class="ln" d="M240,48 V66" marker-end="url(#r463a4)"/>
<rect class="bxa" x="110" y="68" width="260" height="38" rx="6"/>
<text class="s mono" x="240" y="92" text-anchor="middle">scheduler: free GPU on node?</text>
<path class="ln" d="M180,106 V136" marker-end="url(#r463a4)"/>
<rect class="bx" x="16" y="138" width="220" height="96" rx="6"/>
<text class="s" x="28" y="158">node: 8 GPUs allocatable</text>
<rect class="fm" x="28" y="170" width="20" height="20"/>
<rect class="fm" x="52" y="170" width="20" height="20"/>
<rect class="fm" x="76" y="170" width="20" height="20"/>
<rect class="fm" x="100" y="170" width="20" height="20"/>
<rect class="fm" x="124" y="170" width="20" height="20"/>
<rect class="fm" x="148" y="170" width="20" height="20"/>
<rect class="bxo" x="172" y="170" width="20" height="20"/>
<rect class="bxo" x="196" y="170" width="20" height="20"/>
<text class="s m" x="28" y="212">6 used · 2 free</text>
<text class="s m" x="28" y="228">integers only</text>
<path class="ln" d="M236,186 H258" marker-end="url(#r463a4)"/>
<rect class="bx" x="260" y="138" width="204" height="96" rx="6"/>
<text class="s" x="272" y="158">device plugin</text>
<text class="s mono" x="272" y="180">Allocate(gpu 3)</text>
<text class="s m" x="272" y="200">advertises nvidia.com/gpu</text>
<text class="s m" x="272" y="218">kubelet → runtime</text>
<path class="ln" d="M362,234 V254" marker-end="url(#r463a4)"/>
<rect class="bxo" x="130" y="256" width="220" height="38" rx="6"/>
<text class="s mono" x="240" y="280" text-anchor="middle">CUDA_VISIBLE_DEVICES=3</text>
<text class="s m" x="16" y="312">MIG or time-slicing can share a card; plain k8s cannot.</text>
</svg>
<figcaption>The device plugin is what makes a GPU schedulable, and it is also what decides which physical card the container sees.</figcaption>
</figure>

## Ray: a Python-native cluster manager

Ray (https://docs.ray.io/) is a distributed computing framework that turns a cluster into a pool of logical resources and schedules Python functions ("tasks") and stateful classes ("actors") on it.

**Anatomy of a Ray cluster** (https://docs.ray.io/en/latest/cluster/key-concepts.html):

- **Head node** — one per cluster. Besides running user work it runs singleton control processes: the **GCS** (cluster metadata), the **autoscaler**, and the driver/job submission endpoints (dashboard, Ray Jobs API on port 8265 by default).
- **Worker nodes** — run user tasks and actors and participate in distributed scheduling and object storage.
- **raylet** on every node — the local scheduler and object-store manager. Ray's scheduler is distributed: the submitting worker asks the raylets, which know node capacity.
- **Object store** — shared memory for large arguments and return values. Objects are addressed by ID, so passing a big array between tasks does not copy it through Python.

**Resources are logical.** `ray.init(num_cpus=..., num_gpus=...)` declares what each node offers; `@ray.remote(num_gpus=1)` asks for it. A GPU task gets a GPU id and `CUDA_VISIBLE_DEVICES` is set. Two things Kubernetes cannot do are natural in Ray:

- **Fractional GPUs** — `@ray.remote(num_gpus=0.25)` lets four tasks share one GPU. Ray packs tasks onto one GPU before moving to the next to avoid fragmentation. (https://docs.ray.io/en/latest/ray-core/scheduling/accelerators.html)
- **Accelerator types** — `accelerator_type="A100"` is a custom resource, so work can target a specific GPU model.

**Placement groups** (https://docs.ray.io/en/latest/ray-core/scheduling/placement-group.html) reserve bundles of resources atomically across nodes: gang scheduling. Bundles are all-or-nothing, and strategies are `PACK`, `SPREAD`, `STRICT_PACK`, `STRICT_SPREAD`. Ray Train and Ray Tune use them so a distributed trial either gets all its workers or waits.

**KubeRay** (https://github.com/ray-project/kuberay) is the Kubernetes operator that runs Ray well:

- **RayCluster** — a head pod plus one or more worker groups, each with `replicas`, `minReplicas`, `maxReplicas`, a pod template and resources.
- **RayJob** — creates a RayCluster, submits an entrypoint job, and optionally deletes the cluster when done (`shutdownAfterJobFinishes`). Submitter modes include `K8sJobMode` (default) and `SidecarMode`.
- **RayService** — a RayCluster plus a Ray Serve application graph, with zero-downtime upgrades and high availability.

The Ray autoscaler runs on the head (as a sidecar in Kubernetes) and reacts to *task and actor resource requests*, not CPU utilization: pending tasks that do not fit trigger more worker nodes; idle ones are removed. In KubeRay this is `enableInTreeAutoscaling: true`.

**Ray Serve** is Ray's model-serving layer: Python deployments, per-deployment replicas, autoscaling, and request routing. It is a natural fit when the model *is* Python code you want to compose, and it can coexist with a plain Kubernetes Deployment for simple cases.

**Ray vs Kubernetes vs Slurm:** Kubernetes is unmatched for container lifecycle, networking, storage, multi-tenancy and hardware allocation; Ray is unmatched for Python-level task/actor scheduling, fractional accelerators and gang scheduling; Slurm is unmatched for a simple, centralized HPC queue with strong batch semantics. Real ML platforms mix them (Kubernetes + Ray, Slurm + a scheduler plugin, or managed services that hide both).

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="KubeRay operator reconciles a RayCluster custom resource into a Ray head pod running GCS and the autoscaler, and worker pods running raylets and actors. The Ray scheduler places tasks and actors over the logical CPU and GPU resources of those pods.">
<defs><marker id="r463a5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="130" y="10" width="220" height="38" rx="6"/>
<text class="s mono" x="240" y="34" text-anchor="middle">KubeRay operator</text>
<path class="ln" d="M240,48 V66" marker-end="url(#r463a5)"/>
<text class="s m" x="248" y="61">reconciles</text>
<rect class="bx" x="130" y="68" width="220" height="38" rx="6"/>
<text class="s mono" x="240" y="92" text-anchor="middle">RayCluster CR</text>
<path class="ln" d="M150,106 V136" marker-end="url(#r463a5)"/>
<path class="ln" d="M330,106 V136" marker-end="url(#r463a5)"/>
<text class="s m" x="158" y="124">creates</text>
<text class="s m" x="338" y="124">creates</text>
<rect class="bx" x="16" y="138" width="210" height="94" rx="6"/>
<text class="s" x="121" y="158" text-anchor="middle">Ray head pod</text>
<text class="s mono" x="121" y="180" text-anchor="middle">GCS</text>
<text class="s mono" x="121" y="200" text-anchor="middle">autoscaler</text>
<text class="s mono" x="121" y="220" text-anchor="middle">dashboard :8265</text>
<rect class="bx" x="254" y="138" width="210" height="94" rx="6"/>
<text class="s" x="359" y="158" text-anchor="middle">Ray worker pods</text>
<text class="s mono" x="359" y="180" text-anchor="middle">raylet + object store</text>
<text class="s mono" x="359" y="200" text-anchor="middle">tasks / actors</text>
<text class="s mono" x="359" y="220" text-anchor="middle">num_gpus=0.5 ok</text>
<path class="ln" d="M121,232 V254" marker-end="url(#r463a5)"/>
<path class="ln" d="M359,232 V254" marker-end="url(#r463a5)"/>
<rect class="bxo" x="60" y="252" width="360" height="56" rx="6"/>
<text class="s mono" x="240" y="274" text-anchor="middle">Ray scheduler: tasks, actors, placement groups</text>
<text class="s m" x="240" y="294" text-anchor="middle">sees CPUs, GPUs and custom resources of each pod</text>
<text class="s m" x="16" y="322">Fractional GPUs are logical sharing inside one pod.</text>
</svg>
<figcaption>KubeRay turns Ray CRs into pods; Ray then schedules Python work over the resources those pods expose.</figcaption>
</figure>

## Managed platforms: who runs the cluster?

**Managed Kubernetes** keeps the control plane for you and leaves you the nodes and workloads:

- **Amazon EKS** (https://aws.amazon.com/eks/) — AWS runs the control plane; you choose node groups or EKS Auto Mode. EKS charges **$0.10 per cluster per hour** on standard support (plus the nodes).
- **Google GKE** (https://cloud.google.com/kubernetes-engine) — Autopilot hides nodes and bills per pod; Standard gives you node pools. The cluster management fee is **$0.10 per cluster per hour**, with a $74.40 monthly free-tier credit.
- **Azure AKS** (https://learn.microsoft.com/azure/aks/) — Azure runs the control plane. The Free tier has no control-plane charge (no SLA); the Standard tier adds an SLA-backed, scalable control plane.

**Node autoscaling** is the other half. The **Cluster Autoscaler** adds/removes nodes in node groups when pods are unschedulable. **Karpenter** watches unschedulable pods, reads their requests, affinities and tolerations, and provisions the cheapest suitable node directly, then consolidates. GKE Autopilot does this invisibly.

**Managed ML platforms** sit above that: **SageMaker AI** (training jobs, endpoints, pipelines), **SageMaker HyperPod** (long-lived GPU clusters that support both Slurm and EKS, with self-healing and checkpointing, and managed Ray), **Vertex AI** (GCP; its Pipelines run on Kubeflow), and **Databricks** (Spark/MLflow). Anyscale is managed Ray.

The practical rule: let the cloud run the control plane, spend your own effort on GPU capacity, quotas, scheduling policy and the training/serving stack.

## Helm, health checks, rolling updates, debugging

- **Helm** is the package manager: a *chart* is `Chart.yaml` + `values.yaml` + `templates/`, and a *release* is an installed instance. `helm install vllm vllm/vllm-stack -f values.yaml` replaces a pile of hand-edited YAML. KubeRay itself is installed from a Helm chart.
- **Probes** (https://kubernetes.io/docs/concepts/workloads/pods/probes/): `startupProbe` for slow boot, `readinessProbe` to gate traffic (a failing readiness probe removes the Pod from EndpointSlice), `livenessProbe` to restart a deadlocked container. A badly tuned liveness probe under load is a classic self-inflicted crash loop.
- **Rolling updates** are driven by the Deployment: new ReplicaSet up, old down, governed by `maxSurge`/`maxUnavailable`. `kubectl rollout status`, `kubectl rollout undo`, and a PodDisruptionBudget for drains. Readiness probes are what make the update truly zero-downtime.
- **Debugging pods** (https://kubernetes.io/docs/tasks/debug/debug-application/debug-pods/): `kubectl get pods -o wide`, `kubectl describe pod` (Events: `FailedScheduling`, `ImagePullBackOff`, `OOMKilled`), `kubectl logs [-c container] [--previous]`, `kubectl exec -it pod -- bash`, `kubectl port-forward`, `kubectl top pod`, `kubectl get events --sort-by=.lastTimestamp`. For a GPU pod, `nvidia-smi` inside and compare node allocatable with requests.

## A concrete ML example

vLLM on Kubernetes (https://docs.vllm.ai/en/latest/deployment/k8s.html): a Deployment whose container requests `nvidia.com/gpu: 1`, mounts a PVC for the model cache, reads the HF token from a Secret, and exposes `/health` for readiness and liveness; a Service in front; an Ingress or LoadBalancer for users. For batch work, a RayJob that creates a GPU RayCluster, runs the training script, and tears the cluster down fits the same cluster.

## Sources

- Kubernetes: components, architecture, nodes, controllers, scheduler, device plugins, GPU scheduling, services, ingress, configmaps, secrets, resources, QoS, HPA, probes, debugging, DRA.
- Ray: key concepts, scheduling, accelerators, placement groups, KubeRay README, RayCluster/RayJob/RayService quickstarts, Ray Serve.
- NVIDIA: GPU Operator overview, GPU sharing (MIG and time-slicing).
- Cloud: EKS, GKE, AKS docs and pricing; SageMaker, HyperPod, Vertex AI, Databricks.
- Batch/HPC context: Slurm overview. Gang/quota scheduling: Volcano, Kueue. Node autoscaling: Cluster Autoscaler, Karpenter. Packaging: Helm.
