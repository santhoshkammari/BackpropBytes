# 459 — Infrastructure as code & DevOps

**Part:** 12 MLOps > Testing, CI/CD & the ML Platform
**Status:** done
**Started:** 2026-12-22
**Method:** primary docs -> notes -> diagrams -> report

## What we are looking at

**Infrastructure as code (IaC)** is the practice of describing servers, networks, clusters and cloud services in versioned files that a tool applies, instead of creating them by hand in a console. **DevOps** is the wider loop around that: the same change is reviewed, planned, tested, applied, deployed and observed like application code.

The section's long reads already introduce the idea: `content/book/ch15/05-mlops.md` has a short "Infrastructure as Code for ML" section (Terraform for a GPU instance, an S3 bucket and a Redis cluster), and `content/book/ch15/07-infrastructure-cloud.md` covers the cloud side (GPU hardware, SageMaker/Vertex/Azure ML, spot). This report goes one level down into the tooling: what Terraform actually is, how GPU clusters get provisioned, what the alternatives are, where Ansible fits, and how GitOps with Argo CD closes the loop.

The one-sentence version: **ML infrastructure is a zoo of heterogeneous, expensive, short-lived resources; IaC is the only way to make it reproducible, reviewable and disposable.**

## The three layers (and why one tool is not enough)

A GPU training platform has three distinct jobs, with different lifecycles and different blast radii:

| Layer | Question it answers | Changes | Typical tools |
|---|---|---|---|
| **Provision** | What resources exist? | rarely, slowly, dangerously | Terraform / OpenTofu, Pulumi, AWS CDK, Crossplane |
| **Configure** | What is installed and set up on them? | often, per machine | Ansible, cloud-init, Packer-baked images |
| **Deploy** | What runs on them? | continuously | Argo CD, Flux, Helm, Kustomize |

Conflating them is a classic source of pain. If a model rollout can mutate a VPC, a bad YAML file can delete a cluster. Keeping provisioning (slow, rare, high blast radius) separate from deployment (fast, continuous, low blast radius) is the core architectural decision in an ML platform.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three stacked layers. Provision creates the VPC, cluster and GPU node pools with Terraform, Pulumi, CDK or Crossplane. Configure installs drivers, CUDA and kubelet with Ansible, cloud-init or Packer. Deploy runs pods, jobs and models with Argo CD, Flux, Helm or Kustomize.">
<text class="h" x="16" y="22">One platform, three lifecycles</text>
<rect class="bxa" x="16" y="36" width="448" height="56" rx="6"/>
<text class="h" x="32" y="58">Provision</text>
<text class="s" x="32" y="78">what exists: VPC, cluster, GPU node pools</text>
<text class="s m" x="448" y="78" text-anchor="end">Terraform · Pulumi · CDK</text>
<path class="ln" d="M240,92 V104"/>
<rect class="bx" x="16" y="108" width="448" height="56" rx="6"/>
<text class="h" x="32" y="130">Configure</text>
<text class="s" x="32" y="150">what is installed: drivers, CUDA, kubelet</text>
<text class="s m" x="448" y="150" text-anchor="end">Ansible · cloud-init · Packer</text>
<path class="ln" d="M240,164 V176"/>
<rect class="bxo" x="16" y="180" width="448" height="56" rx="6"/>
<text class="h" x="32" y="202">Deploy</text>
<text class="s" x="32" y="222">what runs: pods, jobs, models</text>
<text class="s m" x="448" y="222" text-anchor="end">Argo CD · Flux · Helm · Kustomize</text>
</svg>
<figcaption>Provisioning is rare and dangerous, configuration is per-machine, deployment is continuous: separate them so a model release cannot touch the network.</figcaption>
</figure>

## Why infrastructure as code

The failure mode that sells IaC is simple. Someone clicks a GPU quota increase, a Redis instance, an S3 bucket and a Kubernetes cluster into existence. Six months later nobody knows what exists, staging cannot be rebuilt, the monthly bill has no owner, and the person who built it has left. IaC turns all of that into a file in Git with a diff and a history.

Concretely, IaC buys:

1. **Reproducibility.** The same configuration creates the same environment in dev, staging and prod. Terraform calls this a consistent, repeatable workflow over human-readable configuration that you can version, reuse and share (https://developer.hashicorp.com/terraform/intro).
2. **Review.** Every change is a pull request with a diff, and `terraform plan` shows the effect before it happens. Reviewing a plan is far cheaper than debugging a console change.
3. **Audit.** `git log` on the infra directory is the complete record of who changed what, when, and why.
4. **Drift detection.** Plan compares desired state with what actually exists, so a manual console change shows up instead of hiding.
5. **Idempotence.** Applying the same config twice converges to the same result instead of creating duplicates (the same property Ansible modules aim for: https://docs.ansible.com/ansible/latest/playbook_guide/playbooks_intro.html).
6. **Disaster recovery.** Code plus state can rebuild a lost environment; memory cannot.
7. **Cost control.** Tearing down an idle GPU pool is a line of code, not a ticket. For GPU-heavy ML this alone can cut bills dramatically.
8. **Self-service.** A platform team publishes modules; product teams consume them without becoming cloud experts.

The discipline is the hard part: IaC is only true if the console is read-only for managed resources. One manual click and the state file is a lie until the next plan.

## Terraform basics

Terraform is HashiCorp's IaC tool. It "lets you define both cloud and on-prem resources in human-readable configuration files that you can version, reuse, and share" and then use "a consistent workflow to provision and manage all of your infrastructure throughout its lifecycle" (https://developer.hashicorp.com/terraform/intro). It manages low-level things (compute, storage, networking) and high-level things (DNS entries, SaaS features) through provider APIs.

### Providers

Terraform itself is a small engine. The actual work is done by **providers**, which are plugins that talk to an API. Each provider "adds a set of resource types and/or data sources that Terraform can manage" (https://developer.hashicorp.com/terraform/language/providers).

```hcl
terraform {
  required_providers {
    aws        = { source = "hashicorp/aws" }
    kubernetes = { source = "hashicorp/kubernetes" }
    helm       = { source = "hashicorp/helm" }
  }
}

provider "aws" {
  region = "us-east-1"
}
```

Facts that matter:

- Providers are released separately from Terraform and have their own version numbers. Pin versions, and commit `.terraform.lock.hcl` so every machine installs the same provider build (https://developer.hashicorp.com/terraform/language/providers).
- One provider can be configured many times with **aliases** (for example one AWS provider per region, or one Kubernetes provider per cluster). This is how a single config talks to several clusters.
- Providers exist for everything from AWS, GCP, Azure and Kubernetes to GitHub, Datadog, Snowflake and MLflow.

### Resources and data sources

A **resource** block declares one object Terraform should manage:

```hcl
resource "aws_s3_bucket" "model_artifacts" {
  bucket = "fraudshield-model-artifacts"
}

data "aws_ami" "training" {
  most_recent = true
  owners      = ["amazon"]
  filter {
    name   = "name"
    values = ["Deep Learning AMI GPU PyTorch*"]
  }
}
```

- `resource "TYPE" "NAME"` has the address `TYPE.NAME`.
- A **data source** (`data "TYPE" "NAME"`) reads existing information without managing it. It is how you look up the latest GPU AMI, the VPC ID, or the current account.
- Dependencies are inferred from references: if a subnet uses `vpc_id = aws_vpc.main.id`, Terraform creates the VPC first. You can also force ordering with `depends_on`.
- `count` and `for_each` create many instances of one block. `count` gives `count.index`; `for_each` gives distinct keys. The docs recommend `count` for near-identical instances and `for_each` when values differ per instance (https://developer.hashicorp.com/terraform/language/meta-arguments/count).
- `lifecycle` blocks tune destruction and replacement: `create_before_destroy`, `prevent_destroy`, `ignore_changes`, `replace_triggered_by` (https://developer.hashicorp.com/terraform/language/meta-arguments/lifecycle).
- `moved` blocks rename an address without destroying the object, and `import` blocks adopt resources that already exist, optionally generating the config with `terraform plan -generate-config-out=...` (https://developer.hashicorp.com/terraform/language/block/moved, https://developer.hashicorp.com/terraform/language/import).

### The workflow: write, plan, apply

Terraform's core workflow is **Write -> Plan -> Apply** (https://developer.hashicorp.com/terraform/intro):

```bash
terraform init            # download providers/modules, configure backend
terraform fmt && terraform validate
terraform plan -out=tfplan # refresh + diff: what would change?
terraform apply tfplan    # do it, respecting the dependency graph
terraform destroy         # remove everything this config manages
```

Terraform builds a **resource graph** and creates or changes independent resources in parallel, which is why a plan on a big config is not just a linear loop.

In a team, the plan runs in CI on the pull request and the apply runs on merge, in a locked environment. Applying production from a laptop is how you get two people applying at once and a corrupted state.

### State: the file everyone forgets

Terraform keeps **state**: a record of what it believes it created. The docs are blunt about why it exists (https://developer.hashicorp.com/terraform/language/state/purpose):

- **Mapping to the real world.** Config says `aws_instance.foo`; state says that instance is `i-abcd1234`. Without it, Terraform would have to guess by tags, and "not all resources support tags, and not all cloud providers support tags".
- **Metadata.** It remembers dependencies so it knows in what order to destroy resources that were removed from config.
- **Performance.** It caches attribute values so a plan does not have to re-read every object from every API.

The state file is JSON. Do not edit it by hand; use `terraform state mv`, `terraform state rm`, `terraform import` or the `moved`/`import` blocks (https://developer.hashicorp.com/terraform/language/state).

Two warnings that cost real money:

1. **State may contain secrets.** The docs say to avoid storing state "in a version control system or other storage solution that does not support Terraform state locking and secure access control, because doing so can result in data loss or exposure of secrets stored in the state file" (https://developer.hashicorp.com/terraform/language/state). A database password created by Terraform is in state. Marking a value `sensitive` only hides it in output; it does not encrypt state.
2. **State is the source of truth for Terraform, not for reality.** If someone deletes a resource in the console, the next plan notices and offers to recreate it. If someone creates one, Terraform does not know it exists until you import it.

### Backends and locking

A **backend** decides where state lives and how operations run (https://developer.hashicorp.com/terraform/language/backend). The default is `local` (a `terraform.tfstate` file next to the config). For teams, use a remote backend:

```hcl
terraform {
  backend "s3" {
    bucket = "fraudshield-tfstate"
    key    = "ml-platform/prod/terraform.tfstate"
    region = "us-east-1"
  }
}
```

Backends supported natively include S3, GCS, AzureRM, Consul, Kubernetes, PostgreSQL, OSS and HCP Terraform's remote backend. A remote backend gives shared access and **state locking**:

> "If supported by your backend, Terraform will lock your state for all operations that could write state. This prevents others from acquiring the lock and potentially corrupting your state." (https://developer.hashicorp.com/terraform/language/state/locking)

If a lock is stuck, `terraform force-unlock <ID>` exists, but "force unlock should only be used to unlock your own lock in the situation where automatic unlocking failed" (same page). Unlocking while someone else is applying causes two writers.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top: configuration and state feed a plan that changes real infrastructure; refresh brings real attribute values back into state. Bottom: three workspaces, default, staging and prod, each with its own state file in one shared S3 backend, so they share credentials and access control.">
<defs><marker id="d459sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d459sw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="16" y="20" width="130" height="44" rx="6"/>
<text class="h" x="81" y="47" text-anchor="middle">config</text>
<rect class="bxa" x="175" y="20" width="130" height="44" rx="6"/>
<text class="h" x="240" y="47" text-anchor="middle">state</text>
<rect class="bx" x="334" y="20" width="130" height="44" rx="6"/>
<text class="h" x="399" y="47" text-anchor="middle">real infra</text>
<path class="la" d="M146,42 H171" marker-end="url(#d459sa)"/>
<path class="la" d="M305,42 H330" marker-end="url(#d459sa)"/>
<path class="lw dash" d="M399,64 V78 H240 V68" marker-end="url(#d459sw)"/>
<text class="s wa" x="320" y="94" text-anchor="middle">refresh</text>
<line class="gr" x1="16" y1="112" x2="464" y2="112"/>
<text class="h" x="16" y="136">workspaces: separate state, shared backend</text>
<rect class="bx" x="16" y="150" width="120" height="70" rx="6"/>
<text class="h" x="76" y="178" text-anchor="middle">S3 backend</text>
<text class="s m" x="76" y="198" text-anchor="middle">one bucket</text>
<path class="ln" d="M136,185 H160 M160,165 V249 M160,165 H176 M160,207 H176 M160,249 H176"/>
<rect class="bx" x="180" y="150" width="284" height="30" rx="4"/>
<text class="s mono" x="192" y="170">default → terraform.tfstate</text>
<rect class="bx" x="180" y="192" width="284" height="30" rx="4"/>
<text class="s mono" x="192" y="212">staging → env/staging/…</text>
<rect class="bxw" x="180" y="234" width="284" height="30" rx="4"/>
<text class="s mono" x="192" y="254">prod → env/prod/…</text>
<text class="s wa" x="180" y="284">same credentials for all three: not isolation</text>
</svg>
<figcaption>State maps config to real objects and is refreshed from them; workspaces only rename the state file, so all of them still share one backend and one set of credentials.</figcaption>
</figure>

### Drift

**Drift** is the difference between what the config says, what state remembers, and what exists. Every plan refreshes state from the provider APIs and shows the difference. Drift is not an error; it is information. The usual causes: a console click, another tool managing the same resource, an autoscaler changing a count, or a provider defaulting a field.

Terraform does not watch for drift continuously by itself. Either CI runs a scheduled plan, or a GitOps controller (Argo CD, Flux, Crossplane) reconciles continuously.

### Secrets and state

Since state can hold secrets, the practical rules are:

- Keep the backend encrypted and access-controlled, with locking.
- Never put credentials in `.tf` files or `-backend-config` values that end up in plan files; the backend docs warn that credentials passed this way are written to `.terraform` and plan files (https://developer.hashicorp.com/terraform/language/backend).
- Use a secret manager (Vault, AWS Secrets Manager, GCP Secret Manager) and fetch at apply time.
- For values that must never touch state, Terraform has **ephemeral resources** and **write-only arguments**: "Terraform does not store information about ephemeral resources in state or plan files" (https://developer.hashicorp.com/terraform/language/manage-sensitive-data/ephemeral).
- OpenTofu goes further and supports encryption of state and plan files at rest with a passphrase or a KMS key provider (https://opentofu.org/docs/language/state/encryption/).

### Layout at scale

A single state for everything is a single point of failure and a slow plan. Split by **blast radius and lifecycle**: network, cluster, data stores, platform add-ons, and per-app states. Each directory is a root module with its own backend key. Cross-stack values flow through `terraform_remote_state` data sources or (better) through a small set of published outputs.

## Terraform modules and workspaces

### Modules

A **module** is "a container for multiple resources that are used together" (https://developer.hashicorp.com/terraform/language/modules/develop). Every directory of `.tf` files is a root module; a `module` block calls a child module.

A reusable module typically has:

```text
modules/gpu-node-pool/
  main.tf        # resources
  variables.tf   # inputs
  outputs.tf     # results the caller can use
  versions.tf    # required providers/versions
  README.md
  examples/
```

```hcl
module "gpu_pool" {
  source  = "./modules/gpu-node-pool"
  cluster = module.eks.cluster_name
  gpu_type = "a10g"
  min_size = 0
  max_size = 4
}

output "gpu_pool_arn" {
  value = module.gpu_pool.node_group_arn
}
```

The docs' guidance is worth following literally (https://developer.hashicorp.com/terraform/language/modules/develop):

- Keep the module tree **flat**: prefer one level of child modules and compose them at the root.
- Use **dependency inversion**: pass dependencies in (a VPC ID, a subnet list, an AMI object) instead of having the module create its own. This makes modules reusable in different contexts.
- Do **not** write modules that are thin wrappers around a single resource. "If you have trouble finding a name for your module that isn't the same as the main resource type inside it, that may be a sign that your module is not creating any new abstraction" (same page).
- Publish modules to the registry (or an internal registry) and pin their versions.

The registry's `terraform-aws-modules/eks/aws` module is the canonical example of a large community module: it creates the control plane, IAM, node groups, add-ons and (optionally) EFA support for multi-node GPU training in one call (https://github.com/terraform-aws-modules/terraform-aws-eks).

Modules are testable: `terraform test` runs `.tftest.hcl` files against plan or apply results with optional mocks (https://developer.hashicorp.com/terraform/language/tests), and Terratest is the common Go-based integration alternative.

### Workspaces

A **CLI workspace** is a named state instance inside one working directory and one backend: "Workspaces are technically equivalent to renaming your state file" (https://developer.hashicorp.com/terraform/cli/workspaces).

```bash
terraform workspace new staging
terraform workspace select prod
terraform workspace list
```

Inside the config, `terraform.workspace` is available for naming or sizing differences.

Workspaces are genuinely useful for **temporary copies**: a feature-branch workspace to try a change against a throwaway copy of the infrastructure, then destroy it. They are a poor fit for **environment isolation**, and the docs say so explicitly:

> "Workspaces are not appropriate for system decomposition or deployments requiring separate credentials and access controls." (https://developer.hashicorp.com/terraform/language/state/workspaces)

Because all workspaces share one backend, one bucket and one set of credentials, `prod` and `dev` are one typo apart. The recommended pattern instead is **one root module per environment**, each with its own backend and credentials, sharing the same child modules:

```text
envs/dev/main.tf      backend key env/dev/…
envs/staging/main.tf  backend key env/staging/…
envs/prod/main.tf     backend key env/prod/…
modules/…            the shared building blocks
```

For teams that want DRY across those directories, **Terragrunt** generates the backend/provider blocks and runs plan/apply per unit (https://terragrunt.gruntwork.io). **HCP Terraform Stacks** takes the same idea into the managed product: components plus deployments, each deployment with isolated state, currently limited to 20 deployments, 100 components and 10,000 resources per Stack (https://developer.hashicorp.com/terraform/language/stacks).

## Provisioning GPU clusters with Terraform

### What a GPU cluster is made of

Provisioning "a GPU cluster" is really provisioning a stack:

1. **Network**: VPC, subnets, security groups, NAT, often a placement group for multi-node training.
2. **Control plane**: EKS / GKE / AKS, or a bare-metal Kubernetes / Slurm cluster.
3. **Node pools**: a CPU pool for system pods, and one or more GPU pools (training vs. inference, different GPU types).
4. **GPU software**: drivers, container toolkit, device plugin, DCGM metrics, often via the NVIDIA GPU Operator.
5. **Storage**: object store for datasets/checkpoints, block/file storage for model caches.
6. **Identity**: node IAM roles, IRSA/Workload Identity for pods, image pull secrets.
7. **Autoscaling and quota**: cloud GPU quota, cluster autoscaler or Karpenter, queueing.
8. **Platform add-ons**: ingress, cert-manager, Prometheus, GPU dashboards, Kubeflow/Ray/KServe.
9. **Observability and cost**: DCGM metrics, logs, labels for chargeback.

Terraform can own 1-6 and the add-on installs, while Argo CD owns day-2 add-ons and workloads.

### The GPU software stack

Kubernetes does not know what a GPU is. A **device plugin** advertises it as an extended resource, usually `nvidia.com/gpu` (https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/):

- GPUs are requested in the **limits** section only; Kubernetes copies the limit into the request, and request and limit must be equal if both are set.
- Different GPU types on different nodes are separated with **node labels and selectors**; Node Feature Discovery (NFD) labels nodes automatically, and can taint them too.
- Without a device plugin, GPU nodes are just expensive CPU nodes.

The **NVIDIA GPU Operator** is the usual way to install and manage the stack:

> "The NVIDIA GPU Operator uses the operator framework within Kubernetes to automate the management of all NVIDIA software components needed to provision GPU. These components include the NVIDIA drivers (to enable CUDA), Kubernetes device plugin for GPUs, the NVIDIA Container Toolkit, automatic node labeling using GFD, DCGM based monitoring and others." (https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html)

You can also ask the cloud to manage it: GKE manages the driver and DCGM by default and offers the GPU Operator as an alternative for a consistent experience across clouds (https://cloud.google.com/kubernetes-engine/docs/concepts/gpus); AKS recommends managed GPU node pools because AKS installs the NVIDIA driver, device plugin and DCGM metrics exporter for you (https://learn.microsoft.com/en-us/azure/aks/gpu-cluster).

### GKE

- **Standard** mode: GPUs are attached to node pools (`guest_accelerator` in Terraform's `google_container_node_pool`), then pods request them.
- **Autopilot** mode: you request GPU resources in the workload and GKE provisions the right nodes.
- **Quota**: the project has a GPU quota; with autoscaling it should be at least max nodes × GPUs per node (https://cloud.google.com/kubernetes-engine/docs/concepts/gpus).
- **Sharing**: GKE supports GPU time-sharing, Multi-Instance GPU (MIG) and MIG with NVIDIA MPS to raise utilization.

```hcl
resource "google_container_node_pool" "gpu" {
  name       = "gpu-l4"
  cluster    = google_container_cluster.ml.id
  node_count = 0
  autoscaling { min_node_count = 0  max_node_count = 4 }
  node_config {
    machine_type = "g2-standard-4"   # 1x NVIDIA L4
    guest_accelerator {
      type  = "nvidia-l4"
      count = 1
      gpu_driver_version = "LATEST"
    }
    taint {
      key    = "nvidia.com/gpu"
      value  = "present"
      effect = "NO_SCHEDULE"
    }
  }
}
```

For full AI-optimized clusters on GCP, **Cluster Toolkit** generates the Terraform for you (see below).

### EKS

- **Managed node groups** with a GPU AMI (`ami_type` such as the GPU variants), or **Karpenter** for just-in-time GPU nodes.
- The `terraform-aws-modules/eks/aws` module handles the control plane, IAM, node groups and add-ons. For multi-node training it can enable **EFA** (Elastic Fabric Adapter) support: "The EKS AL2 GPU AMI comes with the necessary EFA components pre-installed - you just need to expose the EFA devices on the nodes via their launch templates... and deploy the `aws-efa-k8s-device-plugin`" (https://github.com/terraform-aws-modules/terraform-aws-eks).
- Install the GPU Operator with `helm_release` in Terraform, or better, with an Argo CD Application so day-2 upgrades are GitOps.
- Use IRSA (IAM Roles for Service Accounts) for node and pod permissions.

```hcl
resource "aws_eks_node_group" "gpu" {
  cluster_name    = module.eks.cluster_name
  node_group_name = "gpu-a10g"
  node_role_arn   = aws_iam_role.gpu.arn
  subnet_ids      = module.vpc.private_subnets
  instance_types  = ["g5.2xlarge"]          # 1x A10G, 24 GB
  capacity_type   = "SPOT"                  # checkpoint or lose it
  scaling_config {
    min_size = 0
    max_size = 4
    desired_size = 1
  }
  labels = { "nvidia.com/gpu.present" = "true" }
  taint {
    key    = "nvidia.com/gpu"
    effect = "NO_SCHEDULE"
  }
}
```

### AKS

AKS's recommended path is **managed GPU node pools**: AKS installs and maintains the NVIDIA driver, Kubernetes device plugin, GPU metrics exporter and health signals, so you manage only your workloads (https://learn.microsoft.com/en-us/azure/aks/gpu-cluster). Key details from the docs:

- Use a supported GPU VM size (`Standard_NC4as_T4_v3` is the documented minimum; AMD NVv4 series is not supported).
- Taint GPU pools (`sku=gpu:NoSchedule`) and enable the cluster autoscaler with min/max counts.
- The self-managed path exists for teams that need a specific driver or device plugin version, or that standardize on the GPU Operator; then you install the device plugin yourself.

In Terraform this is an `azurerm_kubernetes_cluster_node_pool` with the GPU VM size, taints and `enable_auto_scaling`.

### GCP Cluster Toolkit and Slurm

**Cluster Toolkit** is Google's open-source IaC for HPC/AI/ML clusters: "a YAML file that defines your cluster's architecture by specifying which modules to use and how to configure them", and the `gcluster` tool "compiles your blueprint and modules into a deployment folder" containing "the Terraform and Packer configurations needed to deploy your cluster" (https://cloud.google.com/cluster-toolkit/docs/overview). It is how Google builds AI-optimized GKE clusters (A4X Max, A4X, A4, A3 Ultra) and Slurm clusters.

**Slurm** is the HPC alternative to Kubernetes: "an open source, fault-tolerant, and highly scalable cluster management and job scheduling system" that allocates nodes, launches parallel jobs and queues pending work (https://slurm.schedmd.com/quickstart.html). For a fixed set of big training nodes, Slurm is simpler and closer to the metal. For a shared platform that also serves models, multi-tenant Kubernetes usually wins.

### Scheduling, quota and sharing

Provisioning is half the job; the other half is deciding who gets the GPUs.

- **Kueue** is "a kubernetes-native system that manages quotas and how jobs consume them. Kueue decides when a job should wait, when a job should be admitted to start ... and when a job should be preempted" (https://kueue.sigs.k8s.io/docs/overview/). It integrates with Kubeflow TrainJob, RayJob, JobSet, plain Pods and more, and supports cohorts, fair sharing and topology-aware scheduling.
- **Volcano** is a CNCF batch scheduler for high-performance workloads with gang scheduling ("ensure all tasks of a job start simultaneously"), queue quotas and GPU sharing including dynamic MIG partitioning and vCUDA.
- **Karpenter** manages node lifecycle: it watches for pods the scheduler cannot place, evaluates their constraints, provisions matching nodes, and disrupts nodes that are no longer needed (https://karpenter.sh/docs/). A `NodePool` can require GPU instance families and a spot capacity type.
- **KubeRay** runs Ray on Kubernetes through `RayCluster`, `RayJob`, `RayService` and `RayCronJob`. Autoscaling has three levels: Ray actors/tasks, Ray nodes (pods), and Kubernetes nodes, each handled by a different autoscaler (https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/configuring-autoscaling.html).
- **SkyPilot** is a higher-level multi-cloud layer: "run, manage, and scale AI workloads on any AI infrastructure", including Kubernetes, Slurm and 20+ clouds, with gang scheduling, failover and autostop (https://github.com/skypilot-org/skypilot).

GPU sharing deserves its own paragraph because it is where money is made or lost:

- **MIG (Multi-Instance GPU)** partitions one GPU into isolated instances with dedicated compute and memory, with hardware isolation (https://docs.nvidia.com/datacenter/tesla/mig-user-guide/). Good for many small inference jobs, bad for elastic training.
- **Time-slicing** lets several pods share one GPU by taking turns. Good for notebooks and bursty inference, dangerous without memory limits (one pod can OOM the others).
- **MPS** (Multi-Process Service) allows concurrent CUDA processes with better utilization than naive time-slicing, still with weaker isolation than MIG.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="A chain from Terraform creating the network and cluster, to a GPU node pool with a taint, to the NVIDIA GPU Operator installing the driver, device plugin and DCGM, to the device plugin advertising nvidia.com/gpu, to the scheduler placing a pod that requests it in limits.">
<defs><marker id="d459ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">What Terraform builds for a GPU cluster</text>
<rect class="bxa" x="16" y="32" width="300" height="42" rx="6"/>
<text class="s" x="30" y="49">Terraform: network + cluster</text>
<text class="s m" x="30" y="66">VPC, subnets, control plane</text>
<rect class="bxa" x="16" y="90" width="300" height="42" rx="6"/>
<text class="s" x="30" y="107">GPU node pool</text>
<text class="s m" x="30" y="124">GPU AMI · taint · label</text>
<rect class="bxa" x="16" y="148" width="300" height="42" rx="6"/>
<text class="s" x="30" y="165">NVIDIA GPU Operator</text>
<text class="s m" x="30" y="182">driver, toolkit, plugin, DCGM</text>
<rect class="bxo" x="16" y="206" width="300" height="42" rx="6"/>
<text class="s" x="30" y="223">device plugin advertises</text>
<text class="s mono" x="30" y="240">nvidia.com/gpu: 1</text>
<rect class="bxo" x="16" y="264" width="300" height="42" rx="6"/>
<text class="s" x="30" y="281">scheduler places the pod</text>
<text class="s m" x="30" y="298">limits: nvidia.com/gpu: 1</text>
<path class="la" d="M166,74 V86" marker-end="url(#d459ga)"/>
<path class="la" d="M166,132 V144" marker-end="url(#d459ga)"/>
<path class="la" d="M166,190 V202" marker-end="url(#d459ga)"/>
<path class="la" d="M166,248 V260" marker-end="url(#d459ga)"/>
<text class="s m" x="330" y="53">one apply</text>
<text class="s m" x="330" y="111">NFD labels</text>
<text class="s m" x="330" y="169">a DaemonSet</text>
<text class="s m" x="330" y="227">extended resource</text>
<text class="s m" x="330" y="285">no sharing by default</text>
<text class="s m" x="330" y="303">time-slice / MIG to share</text>
</svg>
<figcaption>Terraform stops at the cluster and node pool; the GPU Operator turns a GPU node into a schedulable <code>nvidia.com/gpu</code> resource that pods request in limits.</figcaption>
</figure>

### A Terraform layout for an ML platform

```text
ml-platform-infra/
  envs/
    dev/     main.tf  backend.tf  terraform.tfvars
    prod/    main.tf  backend.tf  terraform.tfvars
  modules/
    network/
    eks-gpu-cluster/
    ml-serving/
    data-buckets/
  policies/            # OPA / Sentinel
```

- `terraform plan` in every PR, `apply` only on merge, with a lock.
- **Infracost** posts the cost diff of the plan as a PR comment (https://www.infracost.io/docs/).
- Policy as code (OPA or Sentinel) blocks public buckets, untagged GPUs or oversized instance types.
- `prevent_destroy` on stateful resources (datasets, model registries).

## Pulumi and CDK alternatives

Terraform is not the only way to express infrastructure.

### Pulumi

Pulumi "uses existing programming languages - TypeScript, JavaScript, Python, Go, .NET, Java, and markup languages like YAML - and their native ecosystems to interact with cloud resources" (https://www.pulumi.com/docs/iac/concepts/). The model is the same as Terraform's in spirit: you declare resource objects, the engine computes a plan, and state records what exists.

Key pieces:

- **Stacks** are isolated instances of a program (dev/staging/prod), roughly Terraform workspaces but with their own config and secrets.
- **State** lives in Pulumi Cloud by default, or DIY backends (S3, Azure Blob, GCS, local). Pulumi encrypts secrets in state per stack, and supports KMS-backed encryption (https://www.pulumi.com/docs/iac/concepts/state-and-backends/).
- **Providers** can be native (generated from the cloud API schema), bridged from Terraform providers, parameterized, or dynamic. Pulumi can consume Terraform modules and convert HCL (https://www.pulumi.com/docs/iac/comparisons/terraform/).
- **Automation API** embeds deployments in your own services, useful for ephemeral preview environments and internal developer platforms.
- Testing uses normal language frameworks (pytest, Jest, Go testing) with mocked resource calls.

The honest trade-off: Pulumi gives you loops, conditionals, classes, package managers, IDEs and real test frameworks, at the price of a smaller module ecosystem than Terraform's and the usual danger of arbitrary code in the deployment path. Terraform's HCL constrains what you can express, which is sometimes a feature.

### AWS CDK

The AWS Cloud Development Kit is "an open-source set of libraries and command-line tools for building and deploying applications on AWS" (https://docs.aws.amazon.com/cdk/v2/guide/home.html). Its model:

- **Constructs** are reusable pieces (L1 wraps a CloudFormation resource, L2 adds sensible defaults, L3 composes whole patterns).
- Constructs compose into **stacks**, and stacks into an **app**.
- `cdk synth` turns the app into a CloudFormation template; `cdk deploy` deploys it through CloudFormation.
- Supports TypeScript, JavaScript, Python, Java, C#/.NET and Go.

The docs' own example is instructive: a load-balanced Fargate service in ~15 lines of TypeScript "produces an AWS CloudFormation template of more than 500 lines" and "more than 50 resources" (https://docs.aws.amazon.com/cdk/v2/guide/home.html). That is the value: high-level defaults and correct glue. It is also the cost: you are debugging generated CloudFormation, and you inherit CloudFormation's limits and AWS lock-in.

### CDK for Terraform (CDKTF): a cautionary tale

CDKTF let you define Terraform with TypeScript/Python/Java/C#/Go. HashiCorp announced its sunset: "Terraform CDK (CDKTF) will sunset and be archived on December 10, 2025... Unfortunately, Terraform CDK did not find product-market fit at scale" (https://github.com/hashicorp/terraform-cdk). Migrate with `cdktf synth --hcl` to plain HCL or move to another ecosystem. This is a good example of why platform choices need a maintenance story, not just a demo.

### Crossplane

Crossplane is "a control plane framework for platform engineering" that runs inside Kubernetes (https://docs.crossplane.io/latest/). Instead of a separate CLI, managed resources (cloud objects as CRDs) and compositions (higher-level APIs built from them) reconcile continuously inside the cluster. Combined with Argo CD, the Kubernetes cluster becomes the single control plane for both apps and cloud infra. The cost is real: you operate a control plane, pin provider versions, and debug reconciliation loops.

### OpenTofu

After Terraform moved to the Business Source License 1.1 (the `LICENSE` file says "Licensed Work: Terraform Version 1.6.0 or later"), OpenTofu forked it under the Mozilla Public License 2.0 (https://github.com/opentofu/opentofu). It is broadly drop-in, adds native state encryption, and is governed under the Linux Foundation. Choose it when license terms or open governance matter.

### Terragrunt

Terragrunt is a thin wrapper around Terraform/OpenTofu that keeps configurations DRY: it generates backend and provider blocks, runs plan/apply per "unit", understands dependencies between units, and can run many units at once (https://terragrunt.gruntwork.io). It is what many teams use instead of workspaces for environment separation.

### Choosing

| If you need… | Reach for |
|---|---|
| The largest provider/module ecosystem, the default hiring pool | Terraform (or OpenTofu) |
| Infra written in Python/TS with real unit tests and abstractions | Pulumi |
| Deep AWS integration and high-level constructs | AWS CDK |
| Everything reconciled inside Kubernetes, GitOps-native | Crossplane |
| DRY across many environments/units | Terragrunt |
| A permissive license | OpenTofu, Pulumi |

## Ansible for configuration management

### What Ansible is

Ansible is an IT automation engine for "cloud provisioning, configuration management, application deployment, intra-service orchestration" (https://docs.ansible.com/ansible/latest/dev_guide/overview_architecture.html). Its defining properties:

- **Agentless.** "It uses no agents and no additional custom security infrastructure" and connects to nodes over SSH by default, pushing small modules, executing them, and removing them. No server, daemon or database is required.
- **YAML playbooks** for readable automation.
- **Idempotent modules** wherever possible.

### Inventory

Inventory is the list of managed nodes and their variables. It can be INI or YAML, static or dynamic (https://docs.ansible.com/ansible/latest/inventory_guide/intro_inventory.html):

```ini
[gpu_nodes]
gpu01.example.com
gpu02.example.com

[gpu_nodes:vars]
ansible_user=mlops
nvidia_driver_branch=550
```

Groups can be nested, and variables live in `group_vars/` and `host_vars/`. Dynamic inventory plugins pull hosts from AWS, GCP, Azure, Kubernetes or any JSON source, which is how Ansible stays in sync with what Terraform just created.

### Playbooks, tasks and roles

A playbook is "one or more 'plays' in an ordered list"; each play targets hosts and runs tasks, and "each task calls an Ansible module" (https://docs.ansible.com/ansible/latest/playbook_guide/playbooks_intro.html):

```yaml
- name: GPU node baseline
  hosts: gpu_nodes
  become: true
  roles:
    - nvidia_driver
    - container_toolkit
    - node_exporter
  tasks:
    - name: Mount the data disk
      ansible.posix.mount:
        path: /data
        src: /dev/nvme1n1
        fstype: ext4
        state: mounted
```

- Use **fully-qualified collection names** (`ansible.builtin.apt`, `ansible.posix.mount`) so the right module is chosen.
- **Roles** bundle tasks, handlers, templates, files, vars, defaults and metadata in a standard directory tree (https://docs.ansible.com/ansible/latest/playbook_guide/playbooks_reuse_roles.html).
- **Collections** package modules, plugins and roles; Galaxy is the distribution channel.

### Idempotence and testing

> "Most Ansible modules check whether the desired final state has already been achieved and exit without performing any actions if that state has been achieved... Modules that behave this way are 'idempotent'." (https://docs.ansible.com/ansible/latest/playbook_guide/playbooks_intro.html)

But "not all playbooks and not all modules behave this way", so test.

- `ansible-playbook --check --diff` shows what would change without changing it.
- `ansible-lint` is the opinionated linter (https://ansible.readthedocs.io/projects/lint/).
- **Molecule** tests roles and collections against containers, VMs or cloud instances (https://ansible.readthedocs.io/projects/molecule/).
- **AWX** is the web UI/API/controller for Ansible; the AWX Operator installs and manages it on Kubernetes (https://ansible.readthedocs.io/projects/awx-operator/).
- `ansible-pull` inverts the model: nodes check out a Git repo and run the playbook themselves, which is useful for fleets that self-configure (https://docs.ansible.com/ansible/latest/playbook_guide/playbooks_intro.html).

### Where Ansible fits in ML

Ansible is the right tool when you have **machines** (bare metal GPU boxes, on-prem Slurm nodes, VMs) that need to be configured:

- users, SSH keys, mount data disks, set ulimits, HugePages;
- install NVIDIA drivers, CUDA, container toolkit, NCCL, GPUDirect Storage;
- set up Slurm (compute nodes, controller) or join nodes to a cluster;
- install monitoring agents, log shippers, time synchronization.

It is the wrong tool for provisioning cloud resources (no plan, no state, weaker dependency handling than Terraform) and usually the wrong tool for deploying applications to Kubernetes (GitOps is better: continuous reconciliation, no SSH). The clean split is: Terraform creates the machines, Ansible configures them, Argo CD deploys onto them. Packer can run Ansible at image build time so nodes boot already configured.

## GitOps and Argo CD

### Four principles

OpenGitOps defines GitOps with exactly four principles (https://opengitops.dev/):

1. **Declarative.** The desired state is expressed declaratively.
2. **Versioned and immutable.** It is stored with immutability, versioning and full history.
3. **Pulled automatically.** Software agents pull the desired state from the source.
4. **Continuously reconciled.** Agents observe the actual state and apply the desired state.

Note what is *not* in the definition: Git itself. Git is the near-universal implementation, but the principles say "versioned and immutable" and "pulled", which is why Flux can do "Gitless GitOps" from OCI artifacts.

### Push vs pull

- **Push**: CI runs `kubectl apply` or `helm upgrade` against the cluster, holding cluster credentials. The pipeline is the only actor, and drift accumulates between runs.
- **Pull**: an agent inside the cluster watches Git/OCI, renders, and reconciles. Credentials stay in the cluster; CI only writes to Git.

Pull wins on security (no production kubeconfig in CI), on drift (continuous reconciliation, not just at deploy time), on audit (the Git history is the deployment history), and on rollback (revert the commit). It requires that Git really is the only way in. If people still `kubectl edit`, you have two sources of truth.

### Argo CD architecture

Argo CD is a Kubernetes controller that does pull-based continuous delivery. Its three components (https://github.com/argoproj/argo-cd/blob/master/docs/operator-manual/architecture.md):

- **API server**: gRPC/REST API for UI, CLI and CI; application management, auth, RBAC, Git webhook listener.
- **Repository server**: local cache of Git repos; generates Kubernetes manifests from repo URL, revision, path and tool settings (Helm values, Kustomize, etc.).
- **Application controller**: continuously compares live state with desired state, marks applications `OutOfSync`, and optionally takes corrective action (sync), running lifecycle hooks.

The core object is the **Application** CRD: "a group of Kubernetes resources as defined by a manifest" (https://github.com/argoproj/argo-cd/blob/master/docs/core_concepts.md). The concepts are:

- **Target state**: what Git says. **Live state**: what the cluster has.
- **Sync status**: do they match? **Sync**: the action of making them match.
- **Health**: is the app actually working (pods ready, service serving)?
- **Refresh**: re-read Git and compare.

### Auto-sync, prune and self-heal

By default Argo CD only reports. Automated sync is opt-in (https://github.com/argoproj/argo-cd/blob/master/docs/user-guide/auto_sync.md):

```yaml
spec:
  syncPolicy:
    automated:
      prune: true      # delete resources removed from Git (off by default)
      selfHeal: true   # revert manual cluster edits
```

- **Prune is off by default** because deleting resources is dangerous. Turn it on deliberately, per app, after you trust the manifests.
- **Self-heal** reverts changes made directly in the cluster. If it is disabled, manual edits persist until the next sync.
- If the app is `OutOfSync` because a controller (HPA, VPA, a webhook) legitimately mutates a field, configure `ignoreDifferences` rather than disabling self-heal.

### Sync waves and hooks

Argo CD applies resources in order and supports hooks (https://github.com/argoproj/argo-cd/blob/master/docs/user-guide/sync-waves.md):

| Hook | When |
|---|---|
| `PreSync` | before the manifests |
| `Sync` | with the manifests |
| `PostSync` | after everything is healthy |
| `SyncFail` | when the sync failed |
| `PreDelete` / `PostDelete` | around Application deletion |

`argocd.argoproj.io/sync-wave` orders resources within a phase (lower wave first). Pruning runs in reverse wave order so dependents are deleted first. This is how you install a CRD before its custom resources, or run a migration Job before the new deployment.

### ApplicationSet: one template, many apps

The **ApplicationSet** controller "enables both automation and greater flexibility managing Argo CD Applications across a large number of clusters and within monorepos" (https://github.com/argoproj/argo-cd/blob/master/docs/operator-manual/applicationset/index.md). Generators produce parameters that are substituted into a template:

- **List**: fixed cluster/URL pairs.
- **Cluster**: every cluster registered in Argo CD.
- **Git**: files or directories in a repo (each directory becomes an app).
- **OCI**: pre-rendered manifests as versioned artifacts.
- **Matrix**: cross-product of two generators (for example every app × every cluster).

This is the standard way to run a multi-cluster ML platform: one ApplicationSet installs the GPU Operator into every GPU cluster, another deploys each model into each environment.

### Bootstrapping

You need Argo CD installed before it can manage anything. The usual pattern is **app-of-apps**: a root Application points at a directory of Applications (or an ApplicationSet), and those install everything else, including Argo CD itself. The docs recommend the ApplicationSet cluster generator for this (https://github.com/argoproj/argo-cd/blob/master/docs/operator-manual/cluster-bootstrapping.md).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="CI builds and tests an image, pushes it, and writes a new image tag to Git. Argo CD pulls the manifests from Git, compares them with the live cluster, and syncs the difference. When someone changes the cluster by hand, the controller sees the drift and reverts it.">
<defs><marker id="d459ga2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d459gw2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="16" y="20" width="190" height="56" rx="6"/>
<text class="h" x="111" y="46" text-anchor="middle">Git</text>
<text class="s m" x="111" y="64" text-anchor="middle">manifests + pinned digest</text>
<rect class="bxa" x="274" y="20" width="190" height="56" rx="6"/>
<text class="h" x="369" y="46" text-anchor="middle">Argo CD</text>
<text class="s m" x="369" y="64" text-anchor="middle">desired vs live</text>
<rect class="bx" x="274" y="160" width="190" height="56" rx="6"/>
<text class="h" x="369" y="186" text-anchor="middle">cluster</text>
<text class="s m" x="369" y="204" text-anchor="middle">GPU pods, jobs</text>
<rect class="bx" x="16" y="160" width="190" height="56" rx="6"/>
<text class="h" x="111" y="186" text-anchor="middle">CI</text>
<text class="s m" x="111" y="204" text-anchor="middle">build, test, push</text>
<path class="la" d="M206,48 H270" marker-end="url(#d459ga2)"/>
<text class="s m" x="238" y="40" text-anchor="middle">pull</text>
<path class="la" d="M340,76 V156" marker-end="url(#d459ga2)"/>
<text class="s m" x="348" y="120">sync</text>
<path class="lw dash" d="M410,160 V80" marker-end="url(#d459gw2)"/>
<text class="s wa" x="418" y="120">drift</text>
<path class="la" d="M111,160 V80" marker-end="url(#d459ga2)"/>
<text class="s m" x="119" y="124">new image tag</text>
</svg>
<figcaption>CI writes to Git, never to the cluster; Argo CD pulls, syncs and reverts manual drift, so the Git history is the deployment history.</figcaption>
</figure>

### Image updater and progressive delivery

- **Argo CD Image Updater** watches registries and updates image versions for Applications built with Kustomize, Helm or a config-management plugin, either through the Argo CD API or by committing to Git (https://github.com/argoproj-labs/argocd-image-updater).
- **Argo Rollouts** adds blue-green and canary strategies with metric analysis and automated promotion/rollback, integrating with ingress controllers, service meshes and metric providers like Prometheus (https://github.com/argoproj/argo-rollouts).
- **Argo Workflows** runs DAG-style pipelines on Kubernetes; it is often the execution engine behind ML training and data pipelines.

### Flux

Flux is the other major GitOps implementation. Its GitOps Toolkit is a set of controllers with composable APIs (https://fluxcd.io/flux/concepts/):

- **Sources**: `GitRepository`, `OCIRepository`, `HelmRepository`, `Bucket` produce artifacts.
- **Kustomization**: reconciles a set of resources from a source into the cluster. The reconciliation runs "every five minutes by default"; manual `kubectl edit` changes "will be promptly reverted" (same page).
- **Helm controller**: reconciles `HelmRelease` objects.
- **Bootstrap**: installs Flux into a cluster GitOps-style and pushes the manifests to Git, so Flux manages itself.
- **Flagger**: progressive delivery (canary, blue-green, A/B) built on top.

Flux is more composable and CLI/controller-centric; Argo CD is more application-centric with a strong UI. Both are CNCF projects and both satisfy the OpenGitOps principles.

### What GitOps is not

- It is not a substitute for Terraform. Argo CD deploys workloads *onto* clusters; something still has to create the clusters, networks and databases. (Crossplane or the Terraform controller can blur that line, at the cost of complexity.)
- It is not "we have a repo". Without automated pull and continuous reconciliation, it is just a repo.
- It is not a free pass on secrets. Put secrets in Sealed Secrets, SOPS + age, or External Secrets Operator, never in plain manifests.

### GitOps for ML

What goes in Git: the manifests for GPU Operator, Kubeflow/Ray/KServe, vLLM deployments, pipeline definitions, monitoring dashboards, and the *pointers* to model artifacts (image digests, model version tags). What does not: datasets and model weights, which live in object stores and registries.

A typical promotion flow:

1. A training run registers a model and a serving image digest.
2. A bot (or a person) opens a PR from `overlays/staging` to `overlays/prod` changing the digest.
3. The PR triggers a build/plan and a review.
4. Merge; Argo CD syncs prod; Argo Rollouts canaries it with a latency/error analysis.
5. If the analysis fails, Rollouts aborts and the previous ReplicaSet stays.

## Putting it together: a reference ML platform

| Layer | Tool | Why |
|---|---|---|
| Accounts, projects, quotas | Terraform modules | guardrails, audit |
| Network | Terraform | VPC, subnets, placement groups |
| Kubernetes | Terraform (EKS/GKE/AKS) | cluster + node pools |
| GPU software | NVIDIA GPU Operator or cloud-managed | drivers, device plugin, DCGM |
| Node autoscaling | Karpenter + cluster autoscaler | just-in-time capacity |
| Job queueing / quota | Kueue or Volcano | fair sharing, gang scheduling |
| Platform add-ons | Argo CD ApplicationSets | GitOps everywhere |
| Training | Ray/Kubeflow Trainer, PyTorchJob | distributed jobs |
| Serving | KServe + vLLM | model servers, canary |
| Pipelines | Argo Workflows / Kubeflow Pipelines | DAGs |
| Tracking / registry | MLflow or W&B + registry | artifacts, lineage |
| Observability | Prometheus + Grafana + DCGM exporter | GPU utilization, temperature, memory |
| Policy | OPA/Gatekeeper or Kyverno | guardrails |
| Cost | Infracost, Kubecost | showback, PR cost diffs |
| Config management | Ansible | non-K8s machines, drivers |

A day in the life:

1. The platform team merges a Terraform PR that adds an H100 node pool; CI posts the cost diff, apply runs after review.
2. Argo CD's ApplicationSet sees the new cluster label and installs the GPU Operator, Kueue and monitoring there.
3. A data scientist commits a KServe `InferenceService` for a new model; Argo CD syncs it and Argo Rollouts canaries it.
4. A training job lands in Kueue, Karpenter adds spot GPU nodes, the job runs, nodes consolidate away.
5. DCGM alerts on GPU memory pressure; the retraining workflow publishes a new image digest; a PR promotes it to prod.

## Anti-patterns and gotchas

- **State in Git.** It contains secrets and has no locking. Use an encrypted remote backend.
- **One giant state.** Slow plans, huge blast radius. Split by lifecycle.
- **Clicking in the console** on resources Terraform manages. Drift, then a surprise replacement.
- **Workspaces as prod isolation.** Shared backend and credentials. Use separate roots/backends.
- **Thin module wrappers.** They add indirection without abstraction.
- **`terraform apply` from a laptop** against production.
- **No version pinning.** Provider upgrades break plans at the worst time; commit the lock file.
- **GPU node pool without a taint.** CPU workloads happily eat your A100s.
- **No quota request.** Plan succeeds, apply fails at the cloud API. Request GPU quota early.
- **Autoscaling to zero with a 60-second model load.** Cold starts destroy latency; keep a warm floor for serving.
- **Spot for real-time inference.** A reclaim drops requests; spot is for training with checkpoints and batch work.
- **Argo CD auto-sync + prune on a shared cluster** deletes things you did not mean to manage.
- **Argo CD managing CRDs without sync waves.** CRD and its custom resources race.
- **Plain-text secrets in the GitOps repo.** Use Sealed Secrets, SOPS or External Secrets.
- **Ansible and Terraform both managing the same resource.** Pick one owner per object.
- **Time-slicing GPUs without memory limits.** One pod OOMs the others.

## Recall

1. Why does Terraform need a state file at all?
2. When are workspaces the wrong tool for environment separation?
3. What are the four GitOps principles?
4. What is the difference between provisioning, configuration management and deployment?
5. What does the NVIDIA GPU Operator install, and why is it needed?
6. Why is `prune` off by default in Argo CD?

<details><summary>Answers</summary>

1. To map each resource instance to a real remote object, to remember dependencies for correct destruction, and to cache attributes for performance. Terraform cannot reliably rediscover all of this from cloud APIs.
2. When environments need separate credentials, access control or blast radius: workspaces share one backend and one set of credentials. Use separate configurations and backends instead.
3. Declarative desired state; versioned and immutable; pulled automatically by an agent; continuously reconciled against reality.
4. Provisioning creates the resources (Terraform), configuration management sets up what is installed on machines (Ansible), deployment decides what runs on them (Argo CD/Flux).
5. Drivers, the container toolkit, the Kubernetes device plugin, GFD node labeling and DCGM monitoring, so that GPUs become schedulable `nvidia.com/gpu` resources instead of inert hardware.
6. Because pruning deletes resources that disappeared from Git, and a mistaken manifest can remove something important. It is opt-in per application once the manifests are trusted.

</details>

## Sources

Primary sources read for this report:

Terraform (HashiCorp): intro, core workflow, providers, resources, data sources, count meta-argument, lifecycle, state, state purpose, backends, locking, workspaces (language + CLI), modules (develop + composition), moved and import blocks, ephemeral values, tests, Stacks, Sentinel, license.
- https://developer.hashicorp.com/terraform/intro
- https://developer.hashicorp.com/terraform/language/providers
- https://developer.hashicorp.com/terraform/language/state
- https://developer.hashicorp.com/terraform/language/state/purpose
- https://developer.hashicorp.com/terraform/language/state/workspaces
- https://developer.hashicorp.com/terraform/language/backend
- https://developer.hashicorp.com/terraform/language/state/locking
- https://developer.hashicorp.com/terraform/language/modules/develop
- https://developer.hashicorp.com/terraform/language/modules/develop/composition
- https://developer.hashicorp.com/terraform/language/block/moved
- https://developer.hashicorp.com/terraform/language/import
- https://developer.hashicorp.com/terraform/language/manage-sensitive-data/ephemeral
- https://developer.hashicorp.com/terraform/language/stacks
- https://developer.hashicorp.com/terraform/language/tests
- https://developer.hashicorp.com/terraform/cli/workspaces
- https://raw.githubusercontent.com/hashicorp/terraform/main/LICENSE

Alternatives: Pulumi concept and Terraform comparison docs, AWS CDK developer guide, CDKTF README, OpenTofu docs/README and state encryption, Terragrunt docs, Crossplane docs, Infracost docs, Packer docs, Atlantis docs.
- https://www.pulumi.com/docs/iac/concepts/
- https://www.pulumi.com/docs/iac/comparisons/terraform/
- https://www.pulumi.com/docs/iac/concepts/state-and-backends/
- https://docs.aws.amazon.com/cdk/v2/guide/home.html
- https://github.com/hashicorp/terraform-cdk
- https://opentofu.org/docs/intro/
- https://opentofu.org/docs/language/state/encryption/
- https://github.com/opentofu/opentofu
- https://terragrunt.gruntwork.io/docs/getting-started/overview
- https://docs.crossplane.io/latest/
- https://www.infracost.io/docs/
- https://www.runatlantis.io/docs.html

Ansible: architecture, playbooks, inventory, roles, Galaxy, Molecule, ansible-lint, AWX Operator.
- https://docs.ansible.com/ansible/latest/dev_guide/overview_architecture.html
- https://docs.ansible.com/ansible/latest/playbook_guide/playbooks_intro.html
- https://docs.ansible.com/ansible/latest/inventory_guide/intro_inventory.html
- https://docs.ansible.com/ansible/latest/playbook_guide/playbooks_reuse_roles.html
- https://ansible.readthedocs.io/projects/molecule/
- https://ansible.readthedocs.io/projects/lint/
- https://ansible.readthedocs.io/projects/awx-operator/en/latest/

GitOps and Kubernetes: OpenGitOps principles, Argo CD docs, Flux docs, Kubernetes GPU scheduling and device plugins, NVIDIA GPU Operator, GKE/AKS GPU docs, Karpenter, Kueue, Volcano, KubeRay, Kubeflow, KServe, vLLM Production Stack, SkyPilot, Cluster Toolkit, Slurm.
- https://opengitops.dev/
- https://github.com/argoproj/argo-cd/blob/master/docs/core_concepts.md
- https://github.com/argoproj/argo-cd/blob/master/docs/operator-manual/architecture.md
- https://github.com/argoproj/argo-cd/blob/master/docs/user-guide/auto_sync.md
- https://github.com/argoproj/argo-cd/blob/master/docs/user-guide/sync-waves.md
- https://github.com/argoproj/argo-cd/blob/master/docs/operator-manual/applicationset/index.md
- https://github.com/argoproj/argo-cd/blob/master/docs/operator-manual/cluster-bootstrapping.md
- https://github.com/argoproj/argo-rollouts
- https://fluxcd.io/flux/concepts/
- https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/
- https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/
- https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html
- https://docs.nvidia.com/datacenter/tesla/mig-user-guide/
- https://cloud.google.com/kubernetes-engine/docs/concepts/gpus
- https://cloud.google.com/cluster-toolkit/docs/overview
- https://learn.microsoft.com/en-us/azure/aks/gpu-cluster
- https://karpenter.sh/docs/
- https://kueue.sigs.k8s.io/docs/overview/
- https://volcano.sh/en/docs/
- https://docs.ray.io/en/latest/cluster/kubernetes/index.html
- https://docs.ray.io/en/latest/cluster/kubernetes/user-guides/configuring-autoscaling.html
- https://www.kubeflow.org/docs/started/introduction/
- https://github.com/kserve/kserve
- https://github.com/vllm-project/production-stack
- https://github.com/skypilot-org/skypilot
- https://slurm.schedmd.com/quickstart.html
- https://github.com/terraform-aws-modules/terraform-aws-eks
