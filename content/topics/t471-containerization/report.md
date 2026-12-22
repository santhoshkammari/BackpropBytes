# Packing the Kitchen Into a Box — Containerization

A container is not a tiny computer. It is an ordinary Linux process wearing a
disguise: the kernel gives it its own view of the filesystem, network, process
tree and hostname (namespaces), and it caps what that process may consume
(cgroups). Everything else about containers follows from that one sentence.
The image is just the filesystem and metadata the process starts with; the
registry is where that bundle is stored; Docker is one client for building,
shipping and running it.

This note follows the containerization atoms from the MLOps syllabus:
containers versus VMs, images and layers, writing a Dockerfile, multi-stage
builds, registries and tagging, `docker run` with volumes and networking,
Compose for multi-service apps, and GPU containers. ML serving adds its own
twist: a model server image is large, needs a GPU, loads weights for minutes,
and must not leak tokens.

## The box is two kernel features

### Namespaces: what the process can see

A namespace wraps a global resource so processes inside it see their own
instance. The kernel man page lists eight:

| Namespace | Isolates |
|---|---|
| mount | mount points and filesystem view |
| PID | process IDs (the container sees its app as PID 1) |
| network | interfaces, IP addresses, ports, routing |
| IPC | SysV IPC and POSIX message queues |
| UTS | hostname and NIS domain |
| user | user and group IDs, capabilities |
| cgroup | the visible cgroup root |
| time | boot and monotonic clocks |

`clone(2)` with `CLONE_NEW*` flags creates them, `unshare(2)` moves the caller
into new ones, `setns(2)` joins an existing one. That is why `docker exec` can
enter a running container: it calls `setns` on the container's namespaces.

### cgroups: what the process may consume

Control groups organize processes into a hierarchy whose resource use can be
accounted and limited. cgroups v2 has one unified hierarchy and controllers for
CPU, memory, pids, io, cpuset, hugetlb, freezer and more. Docker's `--memory`,
`--cpus`, `--pids-limit` and Kubernetes' `resources.requests/limits` all end up
as cgroup settings.

```text
docker run -m 8g --cpus 4  ->  cgroup: memory.max=8G, cpu.max=...
```

Two consequences matter for ML:

- A memory limit applies to host RAM, not GPU memory. A container can be well
  inside its 32 GB RAM limit and still die with `CUDA out of memory`.
- CPU and memory limits shape throughput. A model server that is starved of
  CPU cannot feed the GPU, even when the GPU is idle.

### Why this is lighter than a VM

A VM virtualizes hardware; each guest boots its own kernel. A container shares
the host kernel and boots nothing, so Docker can describe it as starting in
about a second, and a host can run many containers where it would run a handful
of VMs. The price is isolation: containers are separated by kernel features,
VMs by a hypervisor boundary. On macOS and Windows, Docker Desktop quietly runs
the Linux containers inside a small Linux VM, because Linux containers need a
Linux kernel.

```text
VM:         app | guest OS + kernel | hypervisor | hardware
container:  app | shared host kernel | hardware
```

## Images: a stack of diffs plus a manifest

### Layers

An image is an ordered stack of read-only filesystem layers. Each filesystem
change from a Dockerfile instruction (`RUN`, `COPY`, `ADD`) becomes a layer,
stored as a tar archive (usually gzip or zstd compressed) identified by the
SHA-256 digest of its content. Metadata instructions (`ENV`, `CMD`,
`ENTRYPOINT`, `USER`, `LABEL`, `EXPOSE`, `WORKDIR`) go into the image config,
not into a filesystem layer.

When a container starts, the runtime stacks the image layers and adds one thin
writable layer on top. Writes go there. Delete the container and that layer is
deleted; the image is untouched. This copy-on-write arrangement is why ten
containers from one image cost almost nothing extra, and why two images sharing
a base share its layers once on disk and once on the network.

The catch that bites everyone: **deleting a file in a later layer does not
shrink the image**. The bytes remain in the earlier layer:

```dockerfile
RUN pip install torch            # layer: +several GB
RUN rm -rf /root/.cache/pip      # layer: -0 B, cache still in the image
```

Fix it by never creating the junk in the final stage (multi-stage), by using
cache mounts, and by cleaning up in the same `RUN` that created the files.

### The OCI image format

The Open Container Initiative image spec defines the interoperable format:

- **Image index** (optional): a list of manifests, usually one per platform
  (`linux/amd64`, `linux/arm64`), each with media type, digest and size.
- **Image manifest**: JSON with a `config` descriptor and an ordered `layers`
  array. Each descriptor has `mediaType`, `digest` and `size`.
- **Config**: JSON with the rootfs `diff_ids`, environment, entrypoint, command,
  labels and history.
- **Layers**: tar changesets applied in order, base layer first.

```json
{
  "schemaVersion": 2,
  "mediaType": "application/vnd.oci.image.manifest.v1+json",
  "config": {"mediaType": "application/vnd.oci.image.config.v1+json",
             "digest": "sha256:b5b2...", "size": 7023},
  "layers": [
    {"mediaType": "application/vnd.oci.image.layer.v1.tar+gzip",
     "digest": "sha256:9834...", "size": 32654}
  ]
}
```

Because every object is addressed by the hash of its content, the whole image
is a Merkle DAG. A digest names exactly one image; a tag is only a movable
pointer to a digest. Docker, containerd, Podman and Kubernetes all speak this
format, which is why an image built with one tool runs with another.

### Layers and the build cache

The builder walks the Dockerfile in order. For each instruction it looks for a
cached layer with the same parent and the same instruction inputs. A miss
invalidates that layer and every layer after it. So order instructions from
least to most frequently changing:

```dockerfile
COPY requirements.txt .        # changes rarely
RUN pip install -r requirements.txt
COPY src/ src/                 # changes on every commit
```

Change `src/` and only the last layer rebuilds. Put `COPY src/` first and every
edit reinstalls every dependency.

## Writing a Dockerfile

### The instructions that matter

| Instruction | Role |
|---|---|
| `FROM` | base image (first stage; `ARG` may precede it) |
| `ARG` | build-time variable, not available at runtime |
| `ENV` | runtime environment baked into the image |
| `WORKDIR` | `cd` for later instructions; always an absolute path |
| `COPY` / `ADD` | bring files in (`ADD` also untars and fetches URLs) |
| `RUN` | execute at build time; commits a layer |
| `USER` | switch to non-root for the rest of the build and at runtime |
| `EXPOSE` | documentation of the port; does not publish it |
| `HEALTHCHECK` | command Docker runs to mark the container healthy |
| `ENTRYPOINT` | the executable |
| `CMD` | default arguments, overridden by `docker run image ...` |
| `VOLUME` | declare a mount point |
| `LABEL` | metadata, e.g. OCI source/version labels |

Use the exec form (`CMD ["uvicorn", ...]`) so the process is PID 1 and receives
SIGTERM directly. Shell form wraps it in `/bin/sh -c`, which may not forward
signals, and a shell as PID 1 reaps no zombies. If your entrypoint is a script,
end it with `exec "$@"`, or run the container with `--init`.

### A realistic ML serving Dockerfile

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    pip install uv && uv sync --frozen --no-dev --no-install-project
COPY src/ src/
RUN uv sync --frozen --no-dev

FROM python:3.12-slim AS runtime
WORKDIR /app
RUN groupadd -r app && useradd -r -g app app
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/src /app/src
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
ENTRYPOINT ["uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "8000"]
```

Ideas in that file:

- **Two stages.** The build stage may carry `uv`, compilers and caches. The
  runtime stage carries a virtualenv and source only.
- **Cache mount.** `/root/.cache/uv` persists between builds without becoming a
  layer. `--mount=type=cache` is BuildKit syntax.
- **Lockfile first.** `uv.lock` and `pyproject.toml` are copied before source.
- **`--frozen`.** The lockfile decides versions; the build does not resolve new
  ones.
- **Non-root.** A named user, not `USER 0`.
- **Healthcheck with `start-period`.** A model server is not ready in seconds.

### Pin, but not blindly

Tags are mutable. `python:3.12-slim` today is not the same bytes as next month.
For reproducibility, pin a digest:

```dockerfile
FROM python:3.12-slim@sha256:...
```

Digests stop surprise changes but also stop security patches. A common split:
pin digests for production artifacts, use tags plus a scheduled rebuild
(`docker build --pull`) so patches arrive on purpose. Dependabot understands
Dockerfiles and can raise the digest bumps for you.

Pin application dependencies with a lockfile as well. The classic ML failure
is `torch>=2.0` resolving to a new minor version that no longer matches the
CUDA driver or the compiled kernels.

### Keep secrets out of layers

Every layer is downloadable from the registry by anyone who can pull. `ARG
HF_TOKEN` is worse than it looks: build arguments can appear in image history
and provenance attestations. `COPY .env` is permanent even if a later `RUN`
deletes it.

Use BuildKit secrets instead:

```dockerfile
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN=$(cat /run/secrets/hf_token) python download.py
```

```bash
docker build --secret id=hf_token,src=$HOME/.hf_token .
```

The secret is mounted for one instruction and is not committed. Runtime
secrets belong in the orchestrator's secret store, injected as env vars or
files at run time, never baked.

### Reduce size where it pays

Big images are not a moral failing, but they cost pull time, registry storage,
cold-start latency and vulnerability surface:

- Start slim: `python:3.12-slim`, distroless, or a CUDA `runtime` base instead
  of `devel`.
- Multi-stage: compilers, headers and test dependencies stay in the build stage.
- One `RUN` per package-manager operation, with cleanup in the same layer.
- `.dockerignore` the dataset, `.git`, notebooks, checkpoints and local venvs.
  The build context is sent to the builder; a 20 GB context is 20 GB of I/O.
- Do not bake model weights into the image if they change independently.
  Mount them or pull them at startup into a cache volume.

## Registries, tags and digests

A reference has three parts, any of which can be implicit:

```text
registry / repository : tag @ digest
docker.io/library/node:22-slim
ghcr.io/acme/dish-classifier:v3@sha256:...
```

- Registry: the service (`docker.io`, `ghcr.io`, `nvcr.io`, ECR, GCR, ACR, an
  in-house Harbor).
- Repository: a named collection of images, e.g. `acme/dish-classifier`.
- Tag: a human pointer (`v3`, `latest`, `cu124`).
- Digest: the content hash, immutable.

Docker Hub is the default registry and `latest` the default tag. Both defaults
are convenient in a shell and dangerous in production: `docker run
dish-classifier` is not a version. Kubernetes adds a second trap:
`imagePullPolicy: IfNotPresent` with a mutable tag means a node that already
has `latest` keeps the old image silently. Use explicit versions or digests,
and `imagePullPolicy: Always` only when you mean it.

Registries implement the OCI distribution API: `/v2/` for a version check,
`/v2/<name>/manifests/<tag-or-digest>`, `/v2/<name>/blobs/<digest>`, and upload
endpoints for pushing. Layers are pushed as blobs and deduplicated by digest,
so pushing ten variants of a fine-tune uploads the base layers once.

Practical hygiene:

- One repository per model/service; tags for versions and environments.
- Never reuse a tag for different bytes. Deploy by digest when it matters.
- Private registry: `docker login`, then an `imagePullSecret` in Kubernetes.
- Scan on push (Trivy, Grype, Docker Scout) and sign (cosign) if the pipeline
  can verify signatures at admission.
- Registries need garbage collection; untagged layers otherwise accumulate.

## Running: `docker run`, volumes, networking

### The command

```bash
docker run --rm -d --name dish \
  -p 8000:8000 \
  -e LOG_LEVEL=info \
  --memory 8g --cpus 4 \
  -v dish-cache:/root/.cache \
  dish-classifier:v3
```

What each flag does:

- `--rm`: delete the container (and its anonymous volumes) on exit.
- `-d`: detached; logs via `docker logs -f dish`.
- `-p host:container`: publish a port through the host's NAT/firewall rules.
- `-e`: environment variable; `-e NAME` copies it from the host shell.
- `--memory`, `--cpus`: cgroup limits.
- `-v name:/path`: mount a named volume.
- `--name`: stable handle for `exec`, `logs`, `stop`.

Exit codes worth knowing: `125` Docker itself failed, `126` command not
executable, `127` command not found, `137` = 128 + 9 (SIGKILL, usually the OOM
killer), `143` = 128 + 15 (SIGTERM, a polite stop).

### The writable layer is not storage

Anything written to the container filesystem lives in the writable layer and
dies with the container. Two mount types solve that:

| | Volume | Bind mount |
|---|---|---|
| Managed by | Docker (`/var/lib/docker/volumes`) | You (any host path) |
| Survives container | yes | yes |
| Good for | databases, caches, shared data | configs, source code, host datasets |
| Portability | high | tied to host layout |
| Syntax | `-v myvol:/data` | `-v /host/path:/data:ro` |

Volumes are also faster for write-heavy work: the writable layer goes through a
copy-on-write storage driver, while a volume writes to the host filesystem
directly. For a model cache, a named volume for `~/.cache/huggingface` turns a
cold download into a warm start.

Do not confuse this with the image's `VOLUME` instruction: it only declares a
mount point and creates an anonymous volume if the user does not provide one.
Anonymous volumes are easy to leak. Use `--rm` or explicit named volumes.

### Networking

By default a container joins the default bridge network. It can reach the
internet through masquerading, but containers on that network cannot resolve
each other by name. Create a user-defined network and DNS starts working:

```bash
docker network create ml-net
docker run -d --name vllm --network ml-net vllm/vllm-openai ...
docker run --rm --network ml-net curlimages/curl http://vllm:8000/v1/models
```

Drivers: `bridge` (default, isolated), `host` (no network isolation, best
latency, port conflicts), `none` (fully isolated), `overlay` (multi-host
Swarm), `macvlan`/`ipvlan` (appear on the physical network). For a local ML
stack, a user-defined bridge plus published ports covers almost everything.

## Compose: the whole kitchen on one stove

Compose describes several containers as services in one YAML file:

```yaml
services:
  vllm:
    image: vllm/vllm-openai:latest
    command: ["--model", "Qwen/Qwen3-0.6B", "--port", "8000"]
    ports: ["8000:8000"]
    volumes: ["hf-cache:/root/.cache/huggingface"]
    ipc: host
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      start_period: 300s
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

  api:
    build: .
    ports: ["8080:8080"]
    environment:
      VLLM_URL: http://vllm:8000/v1
    depends_on:
      vllm:
        condition: service_healthy

volumes:
  hf-cache:
```

`docker compose up -d --build` creates a network, starts services in dependency
order, and gives every service DNS by service name. `depends_on` alone only
waits for the process to start; `condition: service_healthy` waits for the
healthcheck. That distinction is exactly the difference between "the server
process exists" and "the model is loaded".

Compose is a development and single-host tool. It is not a scheduler: no
multi-node placement, no rescheduling, no autoscaling. That is the point where
Kubernetes takes over.

## GPU containers

### Driver on the host, CUDA in the container

A GPU container does not bring a driver. The NVIDIA kernel driver runs on the
host and owns the device nodes. The container carries the CUDA *userland*
(libraries, `nvcc` if needed) from a base image such as `nvidia/cuda`. The
NVIDIA Container Toolkit sits between them: configured as a runtime for Docker
(or a hook for containerd/CRI-O), it injects the host's device nodes
(`/dev/nvidia*`), the matching driver libraries, and environment variables such
as `NVIDIA_VISIBLE_DEVICES` and `NVIDIA_DRIVER_CAPABILITIES` when the container
starts.

The NVIDIA toolkit README states the split plainly: you need the NVIDIA driver
on the host, but not the CUDA toolkit.

```bash
# host: driver installed, toolkit configured
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
docker run --rm --gpus '"device=0,1"' my-trainer
```

`--gpus all` is shorthand for requesting all GPUs with the `nvidia` driver. In
Compose, the equivalent is the `deploy.resources.reservations.devices` block
above; in Kubernetes it is `nvidia.com/gpu` in `resources.limits`.

### Version matching

The host driver must be new enough for the CUDA userland in the image. A newer
driver generally runs older CUDA; an older driver fails with:

```text
CUDA driver version is insufficient for CUDA runtime version
```

CUDA minor-version compatibility and forward-compatibility packages can widen
the window, and NVIDIA's container images sometimes ship compatibility
libraries. vLLM, for example, documents `VLLM_ENABLE_CUDA_COMPATIBILITY=1` for
older drivers on supported data-center GPUs. But the robust move is to match
the image's CUDA to the fleet's driver, and to pin both.

Also match the CPU architecture: an image built for `linux/amd64` does not run
on an arm64 Grace Hopper node without emulation. Multi-platform builds
(`docker buildx build --platform linux/amd64,linux/arm64`) publish one tag with
a manifest list per platform.

### GPU memory is not a cgroup

The container's `--memory` limit does not bound GPU VRAM. VRAM is allocated by
the CUDA driver and belongs to the GPU, not to the container's memory cgroup.
Two containers on one GPU can each believe they own all 80 GB; the second one
gets `CUDA out of memory` or, worse, an Xid error. Control that at the
scheduler level (one GPU per pod), with MIG partitions, or with time-slicing
plus trust.

### Sharing a GPU

The NVIDIA device plugin for Kubernetes exposes `nvidia.com/gpu` and supports:

- **MIG** (`migStrategy: none | single | mixed`): hardware partitions with
  isolated memory and fault domains on A100/H100-class GPUs.
- **Time-slicing**: advertise N replicas per GPU. Cheap, but no memory or fault
  isolation; one workload's OOM can take down the others.
- **MPS**: a daemon partitions memory and compute between clients, better
  isolation than time-slicing, still one fault domain.

For a single model server, one GPU per pod is the sane default.

## From `docker run` to Kubernetes

The container is the unit of packaging; Kubernetes is the unit of scheduling.
The mapping:

| Docker | Kubernetes |
|---|---|
| `docker run image` | Pod (one or more containers) |
| restart policy | Deployment / ReplicaSet |
| `-p 8000:8000` | Service + Ingress |
| `-v vol:/data` | PersistentVolumeClaim / `emptyDir` |
| `-e` | ConfigMap / Secret |
| `--memory`, `--cpus` | `resources.requests` / `limits` |
| `--gpus all` | `nvidia.com/gpu` limit + device plugin |
| `docker compose` | Helm chart / Kustomize / operator |

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: dish-classifier}
spec:
  replicas: 2
  selector: {matchLabels: {app: dish-classifier}}
  template:
    metadata: {labels: {app: dish-classifier}}
    spec:
      containers:
      - name: server
        image: ghcr.io/acme/dish-classifier@sha256:...
        ports: [{containerPort: 8000}]
        resources:
          requests: {cpu: "4", memory: 16Gi}
          limits: {nvidia.com/gpu: 1, memory: 32Gi}
        readinessProbe:
          httpGet: {path: /health, port: 8000}
          periodSeconds: 10
        startupProbe:
          httpGet: {path: /health, port: 8000}
          failureThreshold: 60
          periodSeconds: 10
        envFrom:
        - secretRef: {name: hf-token}
```

Details that matter:

- GPUs are requested only in `limits`; `requests` defaults to the limit and
  both must be equal if both are set. The value must be an integer; you cannot
  ask for half a GPU this way.
- The device plugin DaemonSet on each GPU node advertises the resource. Without
  it, pods requesting `nvidia.com/gpu` stay Pending.
- A long model load needs a `startupProbe`; a `livenessProbe` that fires during
  loading will restart the pod forever.
- `readinessProbe` keeps traffic away until the model is usable.
- `/dev/shm` in a pod is a small `emptyDir` by default. For vLLM-style tensor
  parallelism, mount a memory-backed `emptyDir` at `/dev/shm` or use
  `--ipc=host` equivalent settings.
- Termination: a slow model server needs `terminationGracePeriodSeconds` and a
  handler for SIGTERM that stops accepting requests and finishes in-flight ones.

## Serving containers in practice

The vLLM docs give a good reference invocation:

```bash
docker run --runtime nvidia --gpus all \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=$HF_TOKEN" \
  -p 8000:8000 \
  --ipc=host \
  vllm/vllm-openai:latest \
  --model Qwen/Qwen3-0.6B
```

Why each piece:

- `--gpus all`: the toolkit injects devices and driver libraries.
- Hugging Face cache volume: weights survive the container, so a restart does
  not re-download tens of GB.
- `HF_TOKEN` as a runtime env var: gated models need it, and it must not be in
  the image.
- `--ipc=host` (or `--shm-size`): PyTorch uses shared memory for tensor-parallel
  workers; the default 64 MB of `/dev/shm` is far too small. Docker's default
  is 64 MB.
- The image is the serving engine; the model is an argument. That separation
  lets one image serve many models.

For production, add: a pinned image digest, a read-only root filesystem plus a
writable cache volume, a non-root user (vLLM documents a `vllm` user), a
healthcheck, a startup probe, and weights from a controlled source rather than
an ad hoc download.

## Hardening and supply chain

A serving container is a public-facing process, so treat its image as an
artifact to be verified, not a bag of files:

- **Least privilege at runtime**: `--user`, `--cap-drop=ALL`,
  `--security-opt=no-new-privileges`, `--read-only` with tmpfs for `/tmp`, and
  seccomp/AppArmor defaults. Do not use `--privileged` to "fix" a GPU issue; the
  toolkit does not need it.
- **Rootless** where possible: the Docker daemon and containers run inside a
  user namespace as a normal user.
- **No secrets in layers**: build secrets for build time, orchestrator secrets
  at run time.
- **Provenance**: BuildKit attaches an SBOM and provenance attestation to the
  image index; inspect them without pulling the image.
- **Scanning and signing**: scan layers on push, sign with cosign, verify in
  admission control.
- **Rebuild on a schedule**: a pinned digest is reproducible but frozen. Let
  automation bump the base digest, rebuild, and redeploy.
- **Keep weights and code separate**: code in the image, weights in a
  versioned volume or object store. One image can then serve many model
  versions, and a model update does not require a 20 GB rebuild.

## Debugging playbook

| Symptom | First checks |
|---|---|
| container exits immediately | `docker logs`, `docker run --entrypoint sh image` |
| exit 137 | OOM? `docker inspect` `.State.OOMKilled`, `docker stats`, raise memory |
| GPU not visible | `--gpus all`, host `nvidia-smi`, toolkit configured, `NVIDIA_VISIBLE_DEVICES` |
| `CUDA driver version is insufficient` | image CUDA newer than host driver; use a matching base or compatibility package |
| Xid error / random GPU crash | another process on the GPU, bad driver, ECC/Xid in `dmesg` |
| `CUDA out of memory` | other containers on the GPU, batch size, weights + KV cache > VRAM |
| image huge | `docker image history`, multi-stage, `.dockerignore`, clean in the same layer |
| build slow | cache order, cache mounts, `--pull` only when needed |
| works locally, not in cluster | architecture mismatch, image pull policy, missing secret, different GPU/driver |
| port unreachable | `-p` mapping, service selector, container listens on 0.0.0.0 not 127.0.0.1 |

Useful commands:

```bash
docker inspect dish --format '{{.State.OOMKilled}} {{.State.ExitCode}}'
docker image history dish-classifier:v3
docker exec -it dish sh
docker exec dish nvidia-smi
docker stats --no-stream
docker system df
```

## The mental model, compressed

```text
Dockerfile --build--> image (OCI manifest + config + layers)
                           |
                     registry (tag -> digest)
                           |
docker run --> container = namespaces + cgroups + writable layer + mounts
                           |
                     GPU: host driver + toolkit-injected devices/libs
```

The kitchen-in-a-box metaphor is exact: the box holds the kitchen (image), it
can be shipped anywhere the dock (kernel) speaks the same standard (OCI), and
opening it produces a working kitchen (container). The stove gas line (GPU
driver) stays with the building, not the box.

## Recall

1. What does a container share with its host, and what does it isolate?
2. Why does deleting files in a later Dockerfile layer not shrink the image,
   and what fixes it?
3. Why is a GPU driver installed on the host but CUDA libraries shipped in the
   image?
4. What is the difference between a tag and a digest, and why does it matter
   in Kubernetes?
5. When is a Compose stack no longer enough?

## Sources

- Docker, "What is a container?" (docs.docker.com/get-started/docker-overview/)
- Docker, "Building best practices" and "Multi-stage builds"
- Docker, "Dockerfile reference", "Build cache", "Storage drivers", "Volumes",
  "Networking overview", "Running containers", "Rootless mode", "Build
  attestations", "Multi-platform builds"
- OCI, Image Format Specification (`spec.md`, `manifest.md`) and Distribution
  Specification
- Linux man-pages, `namespaces(7)` and `cgroups(7)`
- Kubernetes, "Schedule GPUs" and "Deployments"
- NVIDIA, NVIDIA Container Toolkit and NVIDIA device plugin for Kubernetes
- vLLM, "Using Docker"
