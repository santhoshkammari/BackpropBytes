# 464 — AWS core services (learn these first)

**Part:** MLOps > Compute — Hardware, Containers, Kubernetes, Cloud
**Status:** done
**Started:** 2026-12-22
**Method:** Read the AWS docs → pick the services that carry everything else → notes → report

## The problem: 200+ services, learned backwards

AWS offers over 200 services (AWS Overview whitepaper, June 2026: https://docs.aws.amazon.com/whitepapers/latest/aws-overview/introduction.html). Nobody learns that by walking the list. The usual path is backwards: a tutorial uses a service, you copy it, and the mental map grows in random order. Six months later you know twelve services and still cannot say what a VPC is.

The fix is to learn by **job**, not by service name. Every AWS service answers one of a handful of jobs:

- **Who is allowed?** → IAM
- **Where does it live on the network?** → VPC
- **Where does the code run?** → EC2, Lambda
- **Where does the data sit?** → S3, RDS
- **How do I see what happened?** → CloudWatch

Learn one service per job first. Then a new service is easy to place: "that is the managed version of X" or "that is the serverless version of Y".

## The AWS Core Seven

There is no official AWS grouping called the "core seven". This is a learning order, chosen so each step only depends on the ones before it.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Seven core services in learning order: 1 IAM, 2 VPC, 3 EC2, 4 S3, 5 RDS, 6 Lambda, 7 CloudWatch. After these come containers ECS and EKS, SageMaker, ECR and CloudTrail.">
<text class="h" x="20" y="22">The seven, in the order you meet them</text>
<rect class="bxa" x="20" y="40" width="210" height="54" rx="6"/>
<text class="h" x="34" y="62">1 IAM</text>
<text class="s m" x="34" y="80">who can do what</text>
<rect class="bxa" x="250" y="40" width="210" height="54" rx="6"/>
<text class="h" x="264" y="62">2 VPC</text>
<text class="s m" x="264" y="80">the private network</text>
<rect class="bx" x="20" y="106" width="210" height="54" rx="6"/>
<text class="h" x="34" y="128">3 EC2</text>
<text class="s m" x="34" y="146">a virtual server</text>
<rect class="bx" x="250" y="106" width="210" height="54" rx="6"/>
<text class="h" x="264" y="128">4 S3</text>
<text class="s m" x="264" y="146">files as objects</text>
<rect class="bx" x="20" y="172" width="210" height="54" rx="6"/>
<text class="h" x="34" y="194">5 RDS</text>
<text class="s m" x="34" y="212">a managed database</text>
<rect class="bx" x="250" y="172" width="210" height="54" rx="6"/>
<text class="h" x="264" y="194">6 Lambda</text>
<text class="s m" x="264" y="212">code without a server</text>
<rect class="bxo" x="20" y="238" width="210" height="54" rx="6"/>
<text class="h" x="34" y="260">7 CloudWatch</text>
<text class="s m" x="34" y="278">metrics, logs, alarms</text>
<text class="s m" x="264" y="252">Then branch out:</text>
<text class="s m" x="264" y="270">ECS · EKS · ECR</text>
<text class="s m" x="264" y="288">SageMaker · CloudTrail</text>
</svg>
<figcaption>Identity and network come first because every other service lands inside them; monitoring comes last because it watches all of them.</figcaption>
</figure>

Why this order:

1. **IAM** is the key to the building. Every other service checks it on every call.
2. **VPC** is the floor plan. EC2, RDS, and Lambda all launch into one.
3. **EC2** is where you feel a real machine: CPU, disk, IP, SSH.
4. **S3** is where data actually lives. Almost every other service reads or writes it.
5. **RDS** is the managed version of the database you would otherwise run on EC2.
6. **Lambda** is the serverless version of compute: same job, no machine to patch.
7. **CloudWatch** is how you see any of it: metrics, logs, alarms.

Then build two or three small projects that force the pieces to touch. Each project should cross at least four of the seven:

- **SSH box** (IAM, VPC, EC2, EBS): one instance, one security group open only to your IP, one extra data volume, one snapshot.
- **Model endpoint** (IAM, VPC, EC2, S3, CloudWatch): a model file in S3, a GPU instance reading it with an IAM role, a port open only to you, a dashboard for CPU and latency.
- **Event pipeline** (S3, Lambda, RDS, CloudWatch): upload a file to S3, a Lambda writes a row into RDS, an alarm fires if the Lambda errors.

## The map under every service: account, region, Availability Zone

Before the services, three containers that explain most confusion:

- **Account** is the security and billing boundary. You start with a **root user** that has complete access to everything. AWS strongly recommends not using it for everyday work, and creating IAM identities instead (https://docs.aws.amazon.com/IAM/latest/UserGuide/introduction.html).
- **Region** is a separate geographic area. Regions are isolated from each other, and AWS does not automatically replicate your resources across them (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-regions-availability-zones.html). This is why an AMI or a bucket "disappears" when you switch the console region: it is still there, in the other region.
- **Availability Zone (AZ)** is one or more discrete data centers inside a region, with independent power, networking, and cooling (https://docs.aws.amazon.com/whitepapers/latest/aws-overview/global-infrastructure.html). AZ codes look like `us-east-1a`. A subnet lives entirely in one AZ, an EBS volume lives in one AZ, and an instance and its EBS volume must be in the same AZ.

Rule of thumb: **region for everything regional, AZ for anything attached to a machine, account for who pays and who is allowed.**

## IAM: identity before compute

IAM is the service that answers "who is calling, and are they allowed to do this?". Four pieces:

- **Identities**: users (a person or app), groups (a bundle of users), roles (assumed temporarily by a service or person).
- **Policies**: JSON documents that allow or deny actions on resources. Two kinds you will see constantly: **identity-based** (attached to a user or role) and **resource-based** (attached to a resource, like an S3 bucket policy).
- **Roles**: an identity that a service can assume. An EC2 instance with a role can read S3 without any password on disk.
- **Least privilege**: grant only the permissions the job needs (https://docs.aws.amazon.com/IAM/latest/UserGuide/access_policies.html).

The practical advice that saves you from the classic incident: **never put access keys on an instance or in a notebook.** Give the instance a role. Keys in a notebook are the number one way AWS accounts get drained.

IAM is eventually consistent: a new user or policy may take a moment to be visible everywhere. Do not put IAM changes in a startup path that must work instantly.

## VPC: the network every resource sits in

A VPC is a logically isolated virtual network that you define, with its own IP range (CIDR block) (https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html). Inside it:

- **Subnets**: a range of IPs tied to exactly one AZ. A subnet that routes to an internet gateway is **public**; one that does not is **private** and needs a NAT device to reach the internet (https://docs.aws.amazon.com/vpc/latest/userguide/configure-subnets.html).
- **Route tables**: one per subnet, deciding where outbound traffic goes.
- **Gateways**: internet gateway for public traffic, NAT gateway for private subnets, VPC endpoints for private access to AWS services.
- **Security groups**: the resource-level firewall (next section).
- **Network ACLs**: subnet-level allow/deny lists, stateless, the second layer you rarely touch.

Every account gets a **default VPC** per region, already wired with subnets, an internet gateway, and a default security group. This is why your first EC2 instance "just works" and why people never learn networking. Recommended: build one VPC by hand once, with two subnets in two AZs, a public and a private one. That one afternoon explains more than a dozen console tours.

## EC2: the compute you can see

An EC2 instance is a virtual server (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/concepts.html). One launch request is really six decisions:

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="One EC2 launch combines six choices: AMI, instance type, key pair, security group, EBS volume and subnet in an Availability Zone, all attached to one EC2 instance such as m5.large.">
<defs><marker id="t464d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One EC2 launch: six choices</text>
<rect class="bxa" x="170" y="118" width="140" height="50" rx="6"/>
<text class="h" x="240" y="140" text-anchor="middle">EC2 instance</text>
<text class="s mono" x="240" y="158" text-anchor="middle">m5.large</text>
<rect class="bx" x="15" y="50" width="135" height="44" rx="5"/>
<text class="h" x="82" y="68" text-anchor="middle">AMI</text>
<text class="s m" x="82" y="86" text-anchor="middle">OS + software</text>
<rect class="bx" x="330" y="50" width="135" height="44" rx="5"/>
<text class="h" x="397" y="68" text-anchor="middle">instance type</text>
<text class="s m" x="397" y="86" text-anchor="middle">CPU · RAM · GPU</text>
<rect class="bx" x="15" y="118" width="135" height="44" rx="5"/>
<text class="h" x="82" y="136" text-anchor="middle">key pair</text>
<text class="s m" x="82" y="154" text-anchor="middle">SSH login</text>
<rect class="bx" x="330" y="118" width="135" height="44" rx="5"/>
<text class="h" x="397" y="136" text-anchor="middle">security group</text>
<text class="s m" x="397" y="154" text-anchor="middle">firewall rules</text>
<rect class="bx" x="15" y="186" width="135" height="44" rx="5"/>
<text class="h" x="82" y="204" text-anchor="middle">EBS volume</text>
<text class="s m" x="82" y="222" text-anchor="middle">the disk</text>
<rect class="bx" x="330" y="186" width="135" height="44" rx="5"/>
<text class="h" x="397" y="204" text-anchor="middle">subnet</text>
<text class="s m" x="397" y="222" text-anchor="middle">one AZ, one IP range</text>
<path class="ln" d="M150,72 L185,118" marker-end="url(#t464d2a)"/>
<path class="ln" d="M330,72 L295,118" marker-end="url(#t464d2a)"/>
<path class="ln" d="M150,140 H170" marker-end="url(#t464d2a)"/>
<path class="ln" d="M330,140 H310" marker-end="url(#t464d2a)"/>
<path class="ln" d="M150,208 L185,168" marker-end="url(#t464d2a)"/>
<path class="ln" d="M330,208 L295,168" marker-end="url(#t464d2a)"/>
<text class="s m" x="20" y="266">AMI = disk image · type = hardware</text>
<text class="s m" x="20" y="284">key pair = door · security group = lock</text>
</svg>
<figcaption>The instance is the meeting point: an image to boot, a type for hardware, a key to log in, a firewall, a disk and a subnet.</figcaption>
</figure>

### Instance types and sizing

An instance type name is a compressed spec, for example `c7gn.2xlarge` (https://docs.aws.amazon.com/ec2/latest/instancetypes/instance-type-names.html):

- **Series** (`c`): the family. `m` general purpose, `c` compute optimized, `r` memory optimized, `t` burstable, `g`/`p` GPU-accelerated, `inf` Inferentia, `trn` Trainium, `i`/`d` storage optimized, `x`/`u` high memory.
- **Generation** (`7`): newer is usually faster per dollar.
- **Options** (`gn`): `g` Graviton, `i` Intel, `a` AMD, `n` network/EBS optimized, `d` instance store, `e` extra memory or GPU memory.
- **Size** (`2xlarge`): how much of the family's CPU, memory, and network you get. Sizes go nano, micro, small, medium, large, xlarge, 2xlarge, and up. Bigger size, bigger bill.

Sizing method: pick the family by the bottleneck (CPU, RAM, GPU, I/O), start small, measure, then resize. You can stop an instance and change its type (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html). `t` instances are special: they have a baseline CPU and burst above it using CPU credits (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/burstable-performance-instances.html). Great for a small web app, bad for a steady training job.

For ML the accelerated families matter: `g` and `p` for NVIDIA GPUs, `inf` for Inferentia inference, `trn` for Trainium training.

### AMIs and key pairs

An **AMI** is the template an instance boots from: operating system, installed software, and a block-device mapping (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/AMIs.html). An AMI is specific to a region, OS, processor architecture, root volume type, and virtualization type. You can create an AMI from a configured instance, copy it to another region, and share it with another account. That is the standard "golden image" pattern: configure once, launch many.

A **key pair** is the SSH credential (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-key-pairs.html):

- AWS stores the **public** key and puts it in `~/.ssh/authorized_keys` on the instance at first boot.
- You keep the **private** key (`.pem` for OpenSSH, `.ppk` for PuTTY). `chmod 400` it or SSH refuses.
- Supported: RSA 2048 (Linux and Windows) and ED25519 (Linux only).
- AWS cannot recover a lost private key. You can still replace the public key on a running instance by other means, or use Systems Manager Session Manager instead of SSH.

### EBS volumes and snapshots

**EBS** is network-attached block storage: it behaves like a hard disk, but it lives independently of the instance (https://docs.aws.amazon.com/ebs/latest/userguide/what-is-ebs.html). Key properties:

- It **persists** when the instance stops or terminates (unless `DeleteOnTermination` is set, which is the default for the root volume).
- A volume lives in **one AZ**. An instance can only attach volumes from its own AZ (https://docs.aws.amazon.com/ebs/latest/userguide/ebs-volumes.html).
- Volume types: `gp3` general-purpose SSD (baseline 3,000 IOPS and 125 MiB/s, provisionable to 80,000 IOPS and 2,000 MiB/s), `io2` provisioned IOPS SSD, `st1`/`sc1` HDD for throughput, `standard` old magnetic (https://docs.aws.amazon.com/ebs/latest/userguide/ebs-volume-types.html).
- The **root volume** holds the OS; extra **data volumes** are where datasets and checkpoints go.
- **Instance store** is the alternative: physically local disk, faster, but the data is erased when the instance stops or terminates (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instance-store-volumes.html).

A **snapshot** is a point-in-time backup of a volume: incremental (only changed blocks after the first), stored in S3 behind the scenes, automatically replicated across all AZs of the region, and restorable into any AZ of that region. Snapshots can also be copied to other regions and accounts (https://docs.aws.amazon.com/ebs/latest/userguide/ebs-snapshots.html).

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A region with two Availability Zones. An EC2 instance and its EBS volume sit in AZ a. A snapshot taken from that volume is regional, replicated across every AZ, and can be restored as a new volume in AZ b. The volume itself cannot move between AZs.">
<defs><marker id="t464d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Volume = one AZ · snapshot = the region</text>
<rect class="bx dash" x="15" y="38" width="450" height="240" rx="8"/>
<text class="s m" x="30" y="58">Region us-east-1</text>
<rect class="bx" x="30" y="72" width="195" height="105" rx="6"/>
<text class="s m" x="40" y="90">AZ us-east-1a</text>
<rect class="bxa" x="42" y="100" width="80" height="32" rx="4"/>
<text class="s" x="82" y="120" text-anchor="middle">EC2</text>
<rect class="bxa" x="130" y="100" width="85" height="32" rx="4"/>
<text class="s" x="172" y="120" text-anchor="middle">EBS gp3</text>
<path class="ln" d="M122,116 H130" marker-end="url(#t464d3a)"/>
<rect class="bx" x="250" y="72" width="200" height="105" rx="6"/>
<text class="s m" x="260" y="90">AZ us-east-1b</text>
<rect class="bxa" x="280" y="100" width="80" height="32" rx="4"/>
<text class="s" x="320" y="120" text-anchor="middle">EBS gp3</text>
<rect class="bxa" x="372" y="100" width="66" height="32" rx="4"/>
<text class="s" x="405" y="120" text-anchor="middle">EC2</text>
<path class="ln" d="M360,116 H372" marker-end="url(#t464d3a)"/>
<rect class="bxo" x="30" y="205" width="420" height="52" rx="6"/>
<text class="h" x="240" y="226" text-anchor="middle">EBS snapshot</text>
<text class="s m" x="240" y="245" text-anchor="middle">incremental · stored in S3 · replicated across every AZ</text>
<path class="ln" d="M172,132 V205" marker-end="url(#t464d3a)"/>
<text class="s m" x="180" y="178">backup</text>
<path class="ln" d="M340,205 V132" marker-end="url(#t464d3a)"/>
<text class="s m" x="348" y="190">restore</text>
<text class="s m" x="20" y="302">Move data between AZs or regions: snapshot first,</text>
<text class="s m" x="20" y="320">then restore a new volume on the other side.</text>
</svg>
<figcaption>A volume is pinned to one AZ; its snapshot is regional, so snapshots are how you move disks between AZs, regions, and accounts.</figcaption>
</figure>

### Security groups

A security group is a virtual firewall attached to an instance's network interface (https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html). The rules that matter:

- **Allow rules only.** There is no "deny" in a security group. Anything not allowed is dropped.
- **Stateful.** If a request is allowed in, the reply is allowed out even if no outbound rule covers it. And vice versa (https://docs.aws.amazon.com/vpc/latest/userguide/security-group-rules.html).
- **Default deny inbound.** A newly created group has no inbound rules and one outbound rule allowing everything.
- **The default group** (the one every VPC gets) allows inbound traffic only from resources that share the same group, and all outbound traffic (https://docs.aws.amazon.com/vpc/latest/userguide/default-security-group.html).
- **Rules are aggregated.** If an instance has three groups, the union of their rules applies.
- **A rule can name another group** as its source, e.g. "allow 8000 from the load balancer's group" instead of a CIDR.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A client at 203.0.113.10 sends a request to port 22 of an EC2 instance. The security group allows inbound TCP 22 from the client and has no outbound rule, yet the reply still reaches the client because security groups are stateful.">
<defs><marker id="t464d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t464d4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Security groups: allow-list + memory</text>
<rect class="bx" x="15" y="100" width="105" height="50" rx="5"/>
<text class="h" x="67" y="122" text-anchor="middle">client</text>
<text class="s mono" x="67" y="140" text-anchor="middle">203.0.113.10</text>
<rect class="bxa" x="165" y="55" width="150" height="145" rx="6"/>
<text class="h" x="240" y="76" text-anchor="middle">SG</text>
<text class="s mono" x="240" y="98" text-anchor="middle">in: TCP 22</text>
<text class="s mono" x="240" y="116" text-anchor="middle">from client</text>
<text class="s mono" x="240" y="138" text-anchor="middle">out: none</text>
<text class="s m" x="240" y="156" text-anchor="middle">(still works)</text>
<text class="s ok" x="240" y="184" text-anchor="middle">stateful</text>
<rect class="bx" x="360" y="100" width="105" height="50" rx="5"/>
<text class="h" x="412" y="122" text-anchor="middle">EC2</text>
<text class="s mono" x="412" y="140" text-anchor="middle">:22</text>
<path class="la" d="M120,115 H165 M315,115 H360" marker-end="url(#t464d4a)"/>
<text class="s ac" x="142" y="106" text-anchor="middle">req</text>
<path class="lo" d="M360,145 H315 M165,145 H120" marker-end="url(#t464d4b)"/>
<text class="s ok" x="142" y="163" text-anchor="middle">reply</text>
<text class="s m" x="20" y="230">New SG: no inbound rules, all outbound allowed.</text>
<text class="s m" x="20" y="248">Default SG: inbound only from itself.</text>
<text class="s m" x="20" y="266">Allow rules only: there is no deny rule in a SG.</text>
</svg>
<figcaption>The reply is not a new decision: the connection is already tracked, so it passes without an outbound rule.</figcaption>
</figure>

### Lifecycle and billing

Instance states: `pending → running → stopping → stopped → terminated` (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html).

- **Stop/start**: no instance billing while stopped, but EBS storage is still billed. The instance may move to new hardware, the public IPv4 changes, instance-store data is lost, and the private IPv4 stays.
- **Terminate**: the instance is gone. The root EBS volume is deleted by default; other volumes are kept.
- **Reboot**: same host, same IPs, instance store kept.

Purchasing options: **On-Demand** (per second, 60-second minimum), **Savings Plans / Reserved** (commit for 1–3 years for a discount), **Spot** (spare capacity, steep discount, can be interrupted with a two-minute notice), **Dedicated Hosts** (compliance or licenses). Spot is the standard ML training hack: checkpoint to S3 every N steps and resume (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances.html).

## S3: the storage everything else uses

S3 is object storage: a **bucket** holds **objects**, each identified by a **key** (https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html).

- General-purpose bucket names are globally unique; the bucket itself lives in one region.
- Buckets are private by default. Access comes from IAM policies, bucket policies, or access points.
- S3 Standard is designed for 99.999999999% durability and 99.99% availability over a year, and is strongly consistent for reads after writes (https://docs.aws.amazon.com/AmazonS3/latest/userguide/DataDurability.html).
- The "folders" are just prefixes in a flat key space.
- Storage classes trade retrieval speed for price (Standard, Intelligent-Tiering, Standard-IA, Glacier...). Lifecycle rules move objects automatically.
- For ML: datasets, model artifacts, checkpoints, logs, and static site hosting all end up here.

## RDS: the managed database

Amazon RDS runs a relational database (PostgreSQL, MySQL, MariaDB, SQL Server, Oracle, Db2) on managed infrastructure (https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/Welcome.html). AWS handles installing the engine, OS patching, backups, and failure detection; you handle schema, queries, and tuning. A DB instance class is like an EC2 type (`db.m7g.2xlarge`), storage is EBS-backed, **Multi-AZ** keeps a synchronous standby in another AZ for failover, and read replicas scale reads.

When not to use RDS: a single-user analysis is better served by SQLite or DuckDB (no server, no bill), and analytics over terabytes is a warehouse job (Redshift, Athena), not an OLTP database.

## Lambda: compute without a machine

Lambda runs a function when an event arrives (https://docs.aws.amazon.com/lambda/latest/dg/welcome.html). You upload code, pick a runtime and memory, set a trigger (API Gateway, S3 event, SQS, EventBridge), and pay per request plus execution time. AWS handles servers, patching, and scaling, including scale to zero.

The trade-offs are the shape of the tool: execution time limits, fixed memory ceiling, cold starts when nothing is warm, and an ephemeral `/tmp`. It is excellent glue (resize an image, react to an upload, run a small API) and wrong for long training jobs or anything needing a GPU.

## CloudWatch: the eyes

CloudWatch collects **metrics** (CPU, network, custom numbers), **logs** (log groups and streams), **alarms** (act when a metric crosses a threshold), and **dashboards** (https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/WhatIsCloudWatch.html). For a first project: one CPU alarm, one billing alarm, and the instance's logs shipped to a log group.

Do not confuse it with **CloudTrail**, which records API calls ("who terminated that instance?"). CloudWatch is what is happening; CloudTrail is who asked for it.

## Where ML fits: the same seven, plus ML on top

A training job on AWS is the seven in a costume:

- **IAM role** so the instance can read data and write checkpoints.
- **VPC subnet** with a security group that exposes nothing (or only your IP for SSH/Jupyter).
- **EC2 GPU instance** (`g5`, `p4d`, `p5`...), **EBS** for scratch, **S3** for the dataset and checkpoints.
- **Spot** for cheap training, with checkpoint-and-resume.
- **CloudWatch** for metrics and logs.
- Then the managed layer: **SageMaker AI** for managed training and endpoints (https://docs.aws.amazon.com/sagemaker/latest/dg/whatis.html), **ECR** for container images, **ECS/EKS** for running containers (https://docs.aws.amazon.com/AmazonECR/latest/userguide/what-is-ecr.html).

The bill is the product of all of it, and idle resources still cost: EBS volumes, snapshots, NAT gateways, public IPv4 addresses, and stopped-instance disks. Set a billing alarm on day one.

## Recall

1. Why learn IAM and VPC before EC2?
2. What is the difference in scope between an EBS volume and an EBS snapshot?
3. What survives stopping an instance, and what does not?

<details><summary>Answers</summary>

1. Every service authenticates through IAM and launches into a VPC; without those two, EC2 is just a black box that happens to work in the default VPC.
2. A volume is a block device in one AZ. A snapshot is an incremental, regional backup (replicated across AZs) that can be restored to a volume in any AZ of the region, or copied to another region/account.
3. Survives: EBS volumes, the private IPv4 address, the instance ID. Lost: instance-store data, the RAM contents, and the public IPv4 address (it changes on start).

</details>

## Sources

- Amazon EC2 User Guide, "What is Amazon EC2?": https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/concepts.html
- EC2 instance type naming conventions: https://docs.aws.amazon.com/ec2/latest/instancetypes/instance-type-names.html
- EC2 instance lifecycle: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html
- AMIs: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/AMIs.html · key pairs: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-key-pairs.html
- EBS: https://docs.aws.amazon.com/ebs/latest/userguide/what-is-ebs.html · volume types: https://docs.aws.amazon.com/ebs/latest/userguide/ebs-volume-types.html · snapshots: https://docs.aws.amazon.com/ebs/latest/userguide/ebs-snapshots.html
- Security groups: https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html · rules: https://docs.aws.amazon.com/vpc/latest/userguide/security-group-rules.html
- VPC: https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html · subnets: https://docs.aws.amazon.com/vpc/latest/userguide/configure-subnets.html
- IAM: https://docs.aws.amazon.com/IAM/latest/UserGuide/introduction.html · policies: https://docs.aws.amazon.com/IAM/latest/UserGuide/access_policies.html
- S3: https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html · durability: https://docs.aws.amazon.com/AmazonS3/latest/userguide/DataDurability.html
- RDS: https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/Welcome.html · Lambda: https://docs.aws.amazon.com/lambda/latest/dg/welcome.html · CloudWatch: https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/WhatIsCloudWatch.html
- AWS Overview whitepaper: https://docs.aws.amazon.com/whitepapers/latest/aws-overview/introduction.html · global infrastructure: https://docs.aws.amazon.com/whitepapers/latest/aws-overview/global-infrastructure.html

## Related on BackpropBytes

- [Infrastructure & Cloud](../notes/infrastructure-cloud.html) — the long read in the same section
- [12 MLOps](../parts/12-mlops.html)
