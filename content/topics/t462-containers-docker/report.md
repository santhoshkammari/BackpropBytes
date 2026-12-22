# 462 — Containers (Docker)

**Part:** 12 MLOps > Compute — Hardware, Containers, Kubernetes, Cloud > Containers (Docker)
**Status:** done
**Started:** 2026-12-22
**Method:** Official Docker, NVIDIA, OCI and Linux man-page sources → notes → diagrams

## The problem: the environment is part of the program

An ML service is never just Python. It is a Python version, a CUDA version, a PyTorch build, a pile of system libraries, environment variables, a model file and a start command. Move it from a laptop to CI to a GPU server and any one of those can differ. The classic failure is "it works on my machine" because the machine, not the code, supplied half the dependencies.

A container packages an application with its user-space dependencies into an image. The image runs as a container: an isolated process on the host. Docker is the tooling that builds, stores and runs them. The important promise is not "a tiny VM"; it is "the same filesystem and configuration everywhere the kernel can run the image" (Docker docs: https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-a-container/).

That promise has one large caveat: the container shares the host kernel. A Linux image does not run on a Windows kernel, and a GPU container needs the host's GPU driver.

## Containers vs virtual machines

A virtual machine virtualizes hardware. A hypervisor (KVM, Xen, ESXi, Hyper-V) gives a guest its own virtual CPU, memory, disk and network card, and the guest boots a complete operating system with its own kernel. The isolation boundary is the hypervisor and the virtual hardware, which is strong but expensive: every VM carries a kernel, an init system and a full userland, and it takes time to boot.

A container virtualizes the operating system view instead. The host kernel stays in charge; the process gets its own view of the filesystem, process tree, network, hostname and users through namespaces, and its resource use is limited through cgroups. There is no guest kernel and no boot. The isolation boundary is the kernel's namespace and security configuration, which is cheaper but thinner: a kernel bug is shared by every container on the host (Docker docs: https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-a-container/; Linux namespaces(7): https://man7.org/linux/man-pages/man7/namespaces.7.html).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: a virtual machine stack with app, libraries, guest kernel, hypervisor and hardware. Right: a container stack with app, libraries, namespaces and cgroups, then the shared host kernel and hardware.">
<text class="h" x="120" y="22" text-anchor="middle">Virtual machine</text>
<text class="h" x="360" y="22" text-anchor="middle">Container</text>
<rect class="gr dash" x="30" y="34" width="180" height="126" rx="6"/>
<rect class="bx" x="40" y="42" width="160" height="30" rx="4"/>
<text class="s" x="120" y="62" text-anchor="middle">app</text>
<rect class="bx" x="40" y="80" width="160" height="30" rx="4"/>
<text class="s" x="120" y="100" text-anchor="middle">binaries + libs</text>
<rect class="bxw" x="40" y="118" width="160" height="30" rx="4"/>
<text class="s" x="120" y="138" text-anchor="middle">guest OS + kernel</text>
<rect class="bx" x="40" y="170" width="160" height="30" rx="4"/>
<text class="s" x="120" y="190" text-anchor="middle">hypervisor</text>
<rect class="bx" x="40" y="210" width="160" height="30" rx="4"/>
<text class="s" x="120" y="230" text-anchor="middle">host hardware</text>
<rect class="gr dash" x="270" y="34" width="180" height="126" rx="6"/>
<rect class="bx" x="280" y="42" width="160" height="30" rx="4"/>
<text class="s" x="360" y="62" text-anchor="middle">app</text>
<rect class="bx" x="280" y="80" width="160" height="30" rx="4"/>
<text class="s" x="360" y="100" text-anchor="middle">binaries + libs</text>
<rect class="bxa" x="280" y="118" width="160" height="30" rx="4"/>
<text class="s" x="360" y="138" text-anchor="middle">namespaces + cgroups</text>
<rect class="bxo" x="280" y="170" width="160" height="30" rx="4"/>
<text class="s" x="360" y="190" text-anchor="middle">host kernel (shared)</text>
<rect class="bx" x="280" y="210" width="160" height="30" rx="4"/>
<text class="s" x="360" y="230" text-anchor="middle">host hardware</text>
<text class="s m" x="120" y="266" text-anchor="middle">boots an OS · GBs · slower</text>
<text class="s m" x="360" y="266" text-anchor="middle">starts a process · MBs · fast</text>
</svg>
<figcaption>A VM carries a guest kernel and boots an OS; a container is a process group on the host kernel, boxed by namespaces and cgroups.</figcaption>
</figure>

The practical split: use a VM when you need a different kernel, a hard tenant boundary, or a whole machine; use a container when you need to ship an application environment quickly and densely. In ML, the common arrangement is both: containers on a VM (the cloud node), or containers on bare metal (the GPU box).

## What a container actually is

`docker run` does not boot anything. Docker's daemon asks containerd to create a container, and containerd invokes an OCI runtime such as `runc`, which clones a process with new namespaces, sets its root filesystem, applies cgroup limits and security settings, and executes the command. The container is that process, plus everything the kernel has been told to hide from it (OCI runtime spec: https://github.com/opencontainers/runtime-spec/blob/main/spec.md; Docker run reference: https://docs.docker.com/reference/cli/docker/container/run/).

The pieces:

- **Namespaces** give the process a private view: PID, mount, network, UTS (hostname), IPC, user, cgroup and time (Linux namespaces(7): https://man7.org/linux/man-pages/man7/namespaces.7.html). Inside, PID 1 may be your app; outside, it is an ordinary process with a host PID.
- **Cgroups** account for and limit resources: CPU, memory, process count, block I/O and device access. `--memory`, `--cpus` and `--pids-limit` are cgroup knobs (Linux cgroups(7): https://man7.org/linux/man-pages/man7/cgroups.7.html).
- **Root filesystem** is the image's merged filesystem, usually assembled by an overlay filesystem. The process sees it as `/`.
- **Capabilities, seccomp, AppArmor/SELinux and user IDs** narrow what the process may do. Root in a container is not automatically host root, but `--privileged` throws most of that away (Docker run reference: https://docs.docker.com/reference/cli/docker/container/run/).

This is why "one process per container" is the normal pattern: the container is a wrapper around a process tree, not a machine. It is also why `docker exec` works: it enters the same namespaces and starts another process beside the first.

## Images and layers

An image is an immutable package: a manifest, a config JSON (environment, command, entrypoint, exposed ports, labels, user) and an ordered list of filesystem layers (OCI image spec: https://github.com/opencontainers/image-spec/blob/main/spec.md). Each layer is a diff: the files added, changed or deleted by one build step. Layers are content-addressed by digest, so identical layers are stored once and shared by every image that needs them.

A Dockerfile instruction usually makes one layer:

- `RUN`, `COPY` and `ADD` change the filesystem, so they create layers.
- `ENV`, `WORKDIR`, `USER`, `EXPOSE`, `CMD` and `ENTRYPOINT` change image metadata, not filesystem layers.

The build cache follows the same chain. A layer is reused when its parent layer and its instruction inputs are unchanged. For `RUN`, the command string is the input; for `COPY`, the checksum of the copied files is. That is why a `COPY . .` before `pip install` destroys the cache: any source edit changes the copy layer, so every later step reruns (Docker docs: https://docs.docker.com/get-started/docker-concepts/building-images/understanding-image-layers/).

A container adds one thin writable layer on top of the image. Reads come from the lower layers; the first write to an existing file copies it up. Removing the container removes that layer, which is exactly why data written inside a container disappears with it (Docker storage drivers: https://docs.docker.com/engine/storage/drivers/).

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="A stack of read-only image layers (base, dependencies, app) with a writable container layer on top. On the right, the overlay2 mapping: lowerdir is base plus dependencies plus app, upperdir is the writable layer, and merged is what the process sees.">
<text class="h" x="20" y="22">Image layers → container</text>
<rect class="bxa" x="40" y="40" width="200" height="34" rx="4"/>
<text class="s" x="140" y="62" text-anchor="middle">writable layer (container)</text>
<rect class="bx" x="40" y="78" width="200" height="34" rx="4"/>
<text class="s" x="140" y="100" text-anchor="middle">app code · COPY app.py .</text>
<rect class="bx" x="40" y="116" width="200" height="34" rx="4"/>
<text class="s" x="140" y="138" text-anchor="middle">deps · RUN pip install</text>
<rect class="bx" x="40" y="154" width="200" height="34" rx="4"/>
<text class="s" x="140" y="176" text-anchor="middle">base · FROM python:3.12-slim</text>
<text class="h" x="280" y="60">overlay2</text>
<text class="s mono" x="280" y="88">lowerdir</text>
<text class="s m" x="280" y="108">base + deps + app</text>
<text class="s mono" x="280" y="138">upperdir</text>
<text class="s m" x="280" y="158">writable layer</text>
<text class="s mono" x="280" y="188">merged</text>
<text class="s m" x="280" y="208">what the process sees</text>
<text class="s m" x="40" y="232">image = read-only layers + config</text>
<text class="s m" x="40" y="254">container = image + one writable layer</text>
<text class="s m" x="40" y="276">layers are shared; only the top is per-container</text>
</svg>
<figcaption>The image is the shared, read-only stack; the container's writable layer is the only part that belongs to it.</figcaption>
</figure>

On a classic Docker install the `overlay2` driver arranges those layers as `lowerdir` (read-only image layers), `upperdir` (the writable layer), `workdir` (kernel scratch space) and `merged` (the mount the container sees). It supports at most 128 lower layers, one reason huge Dockerfiles with dozens of layers are a bad idea (Docker overlayfs driver: https://docs.docker.com/engine/storage/drivers/overlayfs-driver/). Docker Engine 29 and later use the containerd image store with snapshotters by default on fresh installs; the layer model is the same, the storage implementation differs (Docker storage drivers: https://docs.docker.com/engine/storage/drivers/).

## Writing a Dockerfile

A Dockerfile is a recipe, executed top to bottom. `docker build -t app:1.0 .` sends the build context (the `.` directory, minus `.dockerignore`) to the builder, which runs each instruction and caches the resulting layers (Docker Dockerfile reference: https://docs.docker.com/reference/dockerfile/).

The instructions that matter most:

| Instruction | What it does | The trap |
|---|---|---|
| `FROM` | Sets the base image and starts a stage | A floating tag like `python:3.12` moves under you |
| `WORKDIR` | Creates and changes the working directory | It persists into later stages only if inherited |
| `COPY` | Copies from the build context or another stage | `COPY . .` early kills the cache |
| `RUN` | Executes a command and commits a layer | Each `RUN` is separate: `cd` does not persist |
| `ENV` | Sets an environment variable in the image and at runtime | It is baked into the image; never put secrets there |
| `ARG` | A build-time variable | It is not guaranteed to be in the final config, but it can appear in history |
| `EXPOSE` | Documents the port the app listens on | It does not publish anything |
| `USER` | Sets the runtime user | The default is root |
| `ENTRYPOINT` | The executable that always runs | It is not replaced by `docker run image cmd` |
| `CMD` | Default command or default arguments | It is replaced by `docker run image cmd` |

`ENTRYPOINT` plus `CMD` is the usual pair: entrypoint = the program, CMD = its default arguments. `docker run app --port 9000` replaces CMD but keeps the entrypoint; `docker run --entrypoint bash app` replaces the entrypoint itself (Docker Dockerfile reference: https://docs.docker.com/reference/dockerfile/).

A compact, honest ML Dockerfile:

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY app.py .
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
CMD ["python", "app.py"]
```

Rules that pay for themselves:

1. **Order from least to most changing.** Base image, system packages, dependency manifests, dependencies, source code. Then a source edit only rebuilds the last layers.
2. **Use `.dockerignore`.** Keep `.git`, `__pycache__`, datasets, checkpoints, virtualenvs and `.env` out of the context. A multi-gigabyte context is slow and can leak data into the image.
3. **Pin the base.** An exact tag is the minimum; a digest is reproducibility. `FROM python:3.12-slim@sha256:...`.
4. **Combine package installs and clean up in the same layer.** `apt-get update && apt-get install -y --no-install-recommends x && rm -rf /var/lib/apt/lists/*` is one layer; splitting it leaves the lists in an earlier layer.
5. **Do not bake secrets.** A secret copied in one layer remains in the image history even if a later layer deletes it. Use BuildKit secret mounts: `RUN --mount=type=secret,id=pip,target=/root/.pip/pip.conf pip install ...` (Docker Dockerfile reference: https://docs.docker.com/reference/dockerfile/).
6. **Run as non-root.** `USER` after creating the user. Root in the container is still a bigger blast radius than a normal user.
7. **Log to stdout/stderr and keep state out of the container.** The writable layer is the wrong place for checkpoints, databases and model caches.
8. **One concern per container.** An API server, a database and a training job are three containers, not three processes in one.

## Multi-stage builds

Every `FROM` begins a new stage. `FROM ... AS build` names it, and a later stage can copy from it with `COPY --from=build /path /path`. Only the last stage becomes the tagged image. Earlier stages stay in the build cache and are thrown away from the final result (Docker docs: https://docs.docker.com/build/building/multi-stage/).

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Build stages on the left inside a dashed group marked not shipped: a builder with compilers and development dependencies, and a test stage. An arrow labeled COPY --from carries only the artifact into the final stage on the right, which contains runtime libraries and the app.">
<defs><marker id="d462m3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Multi-stage build</text>
<rect class="gr dash" x="20" y="36" width="240" height="190" rx="6"/>
<text class="s m" x="140" y="56" text-anchor="middle">build stages: not shipped</text>
<rect class="bx" x="35" y="70" width="210" height="60" rx="4"/>
<text class="s" x="140" y="92" text-anchor="middle">builder · FROM python:3.12</text>
<text class="s m" x="140" y="112" text-anchor="middle">compiler, pip cache, dev deps</text>
<rect class="bx" x="35" y="146" width="210" height="60" rx="4"/>
<text class="s" x="140" y="168" text-anchor="middle">test · pytest</text>
<text class="s m" x="140" y="188" text-anchor="middle">fails the build before ship</text>
<rect class="bxo" x="300" y="70" width="160" height="120" rx="4"/>
<text class="s" x="380" y="94" text-anchor="middle">final stage</text>
<text class="s m" x="380" y="116" text-anchor="middle">runtime libs</text>
<text class="s m" x="380" y="136" text-anchor="middle">app artifact only</text>
<text class="s m" x="380" y="160" text-anchor="middle">FROM python:3.12-slim</text>
<path class="la" d="M245,100 H292" marker-end="url(#d462m3)"/>
<text class="s ac" x="268" y="90" text-anchor="middle">COPY --from</text>
<text class="s m" x="300" y="218">only the last stage is tagged</text>
<text class="s m" x="300" y="240">smaller image, fewer CVEs</text>
</svg>
<figcaption>The build stages can carry compilers and tests; the final stage receives only the artifact it needs.</figcaption>
</figure>

Why it matters:

- **Size.** The final image does not carry the compiler, package manager caches, test frameworks or dev dependencies. Docker's own Node example drops from 1.87 GB to 401 MB on disk (92.4 MB of compressed content) by using a slim final stage (Docker docs: https://docs.docker.com/get-started/docker-concepts/building-images/multi-stage-builds/).
- **Security surface.** Fewer packages means fewer packages to scan and patch. A final stage with only the runtime and the artifact has a much smaller attack surface.
- **Cache and parallelism.** BuildKit builds only the stages the target needs and can run independent stages at the same time. `--target build` stops at an intermediate stage for debugging (Docker docs: https://docs.docker.com/build/building/multi-stage/).

Patterns: compile wheels or a frontend in a builder, then copy the output; use `FROM scratch` for a static Go or Rust binary; use a distroless runtime for glibc apps. The common ML version is:

```dockerfile
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build
# compile flash-attn or another CUDA extension
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
COPY --from=build /opt/venv /opt/venv
```

One caveat: copying a virtualenv or `site-packages` between stages only works if the Python version, ABI, glibc and CUDA user-space match. Otherwise install into a prefix in the builder and copy that prefix into the *same* base family, or run `pip install` again in the final stage.

## Registries, tags and digests

A registry is a server that stores and serves images. A repository is a named collection inside it, and a tag is a human-readable pointer to one image in that repository. The full reference is:

```
[registry/][namespace/]repository[:tag][@digest]
```

For example `ghcr.io/acme/trainer:1.4.2` means registry `ghcr.io`, namespace `acme`, repository `trainer`, tag `1.4.2`. Short names get defaults: `node:22-slim` means `docker.io/library/node:22-slim`. `latest` is only the tag used when you omit one; it is not a promise that the image is newest (Docker docs: https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-a-container/; Docker run reference: https://docs.docker.com/reference/cli/docker/container/run/).

<figure class="dg">
<svg viewBox="0 0 520 210" role="img" aria-label="An image name split into registry ghcr.io, namespace acme, repository trainer and tag 1.4.2. Below, a digest reference is shown as immutable, and the short name node:22-slim is shown expanding to docker.io/library/node:22-slim.">
<text class="h" x="20" y="22">Reading an image name</text>
<rect class="bxa" x="20" y="42" width="90" height="36" rx="4"/>
<text class="mono" x="65" y="65" text-anchor="middle">ghcr.io</text>
<text class="s m" x="65" y="96" text-anchor="middle">registry</text>
<rect class="bx" x="116" y="42" width="80" height="36" rx="4"/>
<text class="mono" x="156" y="65" text-anchor="middle">acme</text>
<text class="s m" x="156" y="96" text-anchor="middle">namespace</text>
<rect class="bx" x="202" y="42" width="120" height="36" rx="4"/>
<text class="mono" x="262" y="65" text-anchor="middle">trainer</text>
<text class="s m" x="262" y="96" text-anchor="middle">repository</text>
<rect class="bx" x="328" y="42" width="80" height="36" rx="4"/>
<text class="mono" x="368" y="65" text-anchor="middle">1.4.2</text>
<text class="s m" x="368" y="96" text-anchor="middle">tag (mutable)</text>
<text class="mono" x="20" y="136">ghcr.io/acme/trainer@sha256:…</text>
<text class="s m" x="20" y="158">the digest names exact bytes: immutable, good for deploys</text>
<text class="s m" x="20" y="186">short names expand: node:22-slim → docker.io/library/node:22-slim</text>
</svg>
<figcaption>A tag is a movable label; the digest is the immutable identity of the image content.</figcaption>
</figure>

The everyday commands:

```console
$ docker login ghcr.io
$ docker build -t ghcr.io/acme/trainer:1.4.2 .
$ docker push ghcr.io/acme/trainer:1.4.2
$ docker pull ghcr.io/acme/trainer@sha256:...
```

Tag deliberately: a version (`1.4.2`), a git SHA (`1.4.2-a1b2c3d`), and maybe `latest` as a convenience. Deploy by digest when you need to know exactly what ran. `docker save` and `docker load` move images as tar archives for air-gapped machines; `docker export` flattens a container and loses image history, so it is not a substitute.

Public registries include Docker Hub, GitHub Container Registry (GHCR), Amazon ECR, Google Artifact Registry and Azure Container Registry. A private registry (Harbor, Nexus, cloud) is the normal home for proprietary models and internal images. Credentials belong in a CI secret store, never in a Dockerfile.

## `docker run`: ports, volumes and networking

The general form is `docker run [OPTIONS] IMAGE [COMMAND] [ARG...]`. A realistic ML command:

```console
$ docker run --rm -d --name api \
    -p 127.0.0.1:8000:8000 \
    -e MODEL_PATH=/models/llm \
    -v model-cache:/models:ro \
    --shm-size=2g \
    --gpus all \
    ghcr.io/acme/serve:1.4.2
```

### Ports

`EXPOSE 8000` in the Dockerfile is documentation; it does not open a host port. `-p 8000:8000` (host:container) asks Docker to forward traffic from the host to the container. `-p 127.0.0.1:8000:8000` binds only to localhost, which is the safe default on a shared box. `-P` publishes every exposed port on a random host port. Under the hood Docker writes NAT rules; on Linux that is the bridge, iptables/nftables and a proxy for some cases (Docker networking: https://docs.docker.com/engine/network/; Docker run reference: https://docs.docker.com/reference/cli/docker/container/run/).

### Networks

The default bridge network is where containers land without `--network`. It has no automatic name resolution: containers reach each other by IP unless you use legacy links. A user-defined bridge is better: Docker runs an embedded DNS server at `127.0.0.11`, so `db` resolves to the database container's IP, and only containers on the same network can talk to each other (Docker bridge driver: https://docs.docker.com/engine/network/drivers/bridge/).

```console
$ docker network create ml-net
$ docker run -d --name db --network ml-net postgres:16
$ docker run --rm --network ml-net curlimages/curl http://db:5432
```

`--network host` removes network isolation and shares the host stack (no port mapping, possible port conflicts). `--network none` gives a loopback-only container. Overlay networks are for multi-host Swarm; Kubernetes has its own networking model.

### Volumes

A container's writable layer is slow and dies with the container. Three mounts fix that (Docker volumes: https://docs.docker.com/engine/storage/volumes/):

- **Named volume** (`-v pgdata:/var/lib/postgresql/data`): Docker-managed, stored under `/var/lib/docker/volumes/<name>/_data`, survives `docker rm`, easy to back up and share. The right choice for databases, model caches and checkpoints.
- **Bind mount** (`-v /home/me/code:/app` or `--mount type=bind,src=...,dst=...`): maps a host path. Great for live code and config; fragile because host permissions, UIDs and paths leak into the container.
- **tmpfs** (`--tmpfs /tmp`): memory-backed and ephemeral. Good for scratch data and secrets that should not hit disk.

`--mount` is the explicit form (`type=volume,src=pgdata,dst=/data`); `-v` is the shorthand. Both work; `--mount` fails loudly on a missing source instead of silently creating a directory. Add `:ro` for read-only mounts.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="A host with an api container at 172.18.0.2 and a db container at 172.18.0.3 on a user-defined bridge network. The api publishes port 8000 to the host. The api reaches db at db:5432 through DNS. The db mounts a named volume pgdata.">
<defs><marker id="d462m5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">docker run: ports, network, volume</text>
<rect class="gr dash" x="10" y="34" width="500" height="254" rx="8"/>
<text class="s m" x="20" y="54">host</text>
<rect class="bxa" x="190" y="46" width="140" height="32" rx="4"/>
<text class="s" x="260" y="67" text-anchor="middle">host port 8000</text>
<rect class="bx" x="40" y="110" width="150" height="76" rx="4"/>
<text class="s" x="115" y="134" text-anchor="middle">api</text>
<text class="s m" x="115" y="154" text-anchor="middle">:8000 (EXPOSE)</text>
<text class="s m" x="115" y="172" text-anchor="middle">172.18.0.2</text>
<rect class="bx" x="330" y="110" width="150" height="76" rx="4"/>
<text class="s" x="405" y="134" text-anchor="middle">db</text>
<text class="s m" x="405" y="154" text-anchor="middle">postgres :5432</text>
<text class="s m" x="405" y="172" text-anchor="middle">172.18.0.3</text>
<path class="la" d="M260,78 V104" marker-end="url(#d462m5)"/>
<text class="s ac" x="268" y="96">-p 8000:8000</text>
<path class="ln" d="M190,148 H322" marker-end="url(#d462m5)" marker-start="url(#d462m5)"/>
<text class="s m" x="256" y="140" text-anchor="middle">db:5432 via DNS</text>
<rect class="bxo" x="330" y="232" width="150" height="40" rx="4"/>
<text class="s" x="405" y="257" text-anchor="middle">volume pgdata</text>
<path class="ln" d="M405,186 V224" marker-end="url(#d462m5)"/>
<text class="s m" x="40" y="240">user-defined bridge network</text>
<text class="s m" x="40" y="260">gives every service a name</text>
<text class="s m" x="40" y="280">and a private IP</text>
</svg>
<figcaption>Ports are published to the host, services find each other by name on a user-defined bridge, and the database's data lives in a volume outside the container.</figcaption>
</figure>

Resource limits are worth setting on shared machines: `--memory 32g`, `--cpus 8`, `--pids-limit 512`. Two more ML-specific flags: `--shm-size=2g` (the default `/dev/shm` is 64 MB, which breaks PyTorch DataLoader workers) and `--ipc=host` (shares host IPC instead of a private one).

## Docker Compose

Compose describes a multi-container application in one YAML file and runs it as a unit. The file has top-level `services`, `networks`, `volumes`, `configs` and `secrets`; each service is an image or build plus its runtime configuration (Compose application model: https://docs.docker.com/compose/intro/compose-application-model/; Compose services reference: https://docs.docker.com/reference/compose-file/services/).

```yaml
services:
  api:
    build: .
    ports: ["8000:8000"]
    environment:
      DATABASE_URL: postgresql://ml:ml@db:5432/ml
    depends_on:
      db:
        condition: service_healthy
  db:
    image: postgres:16
    environment:
      POSTGRES_USER: ml
      POSTGRES_PASSWORD: ml
    volumes: [pgdata:/var/lib/postgresql/data]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ml"]
      interval: 5s
      retries: 5
  gpu-worker:
    image: pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
volumes:
  pgdata:
```

Compose creates a project network, and every service can reach every other by service name (`db:5432`). It also prefixes volumes and containers with the project name. `depends_on` controls start order; with `condition: service_healthy` it waits for the healthcheck, which is the difference between "the process started" and "the database is ready" (Compose services reference: https://docs.docker.com/reference/compose-file/services/).

The commands: `docker compose up -d`, `docker compose ps`, `docker compose logs -f api`, `docker compose exec api bash`, `docker compose build`, `docker compose pull`, `docker compose down` (add `-v` to remove volumes). Compose v2 is a Docker CLI plugin; the old `docker-compose` Python binary is legacy.

Compose is excellent for local development, integration tests and small single-host deployments. It is not a cluster scheduler: no rescheduling across machines, no rolling updates, no autoscaling. That is the Kubernetes topic.

## GPU containers

A GPU is a host device, so a container cannot carry it in its image. The split is:

- **Host:** the NVIDIA driver, the GPU device nodes (`/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm`), and the NVIDIA Container Toolkit.
- **Image:** the CUDA user-space libraries (cudart, cuBLAS, cuDNN), the framework (PyTorch, TensorFlow) and the app.

You do not need the CUDA toolkit installed on the host, and you should not install the driver inside the image. The driver must be new enough for the CUDA version the image was built against; check NVIDIA's CUDA compatibility matrix rather than guessing (NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

The toolkit is the bridge. `nvidia-container-runtime` is a thin wrapper around `runc`; a prestart hook calls `nvidia-container-cli` from `libnvidia-container`, which mounts the driver libraries and creates the device nodes the container is allowed to see (NVIDIA architecture overview: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/arch-overview.html; libnvidia-container: https://github.com/NVIDIA/libnvidia-container).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A GPU container: inside the container are PyTorch and CUDA libraries from the image, plus libcuda.so and device nodes injected at start. Below, the NVIDIA Container Toolkit's runtime hook talks to the host's NVIDIA driver and GPU device.">
<defs><marker id="d462m6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">GPU container</text>
<rect class="gr dash" x="20" y="36" width="440" height="108" rx="6"/>
<text class="s m" x="240" y="54" text-anchor="middle">container</text>
<rect class="bx" x="34" y="64" width="190" height="62" rx="4"/>
<text class="s" x="129" y="88" text-anchor="middle">PyTorch + CUDA libs</text>
<text class="s m" x="129" y="108" text-anchor="middle">from the image</text>
<rect class="bx" x="256" y="64" width="190" height="62" rx="4"/>
<text class="s" x="351" y="88" text-anchor="middle">libcuda.so + devices</text>
<text class="s m" x="351" y="108" text-anchor="middle">injected at start</text>
<rect class="bxa" x="90" y="168" width="300" height="54" rx="4"/>
<text class="s" x="240" y="190" text-anchor="middle">NVIDIA Container Toolkit</text>
<text class="s m" x="240" y="210" text-anchor="middle">runtime hook → nvidia-container-cli</text>
<rect class="bx" x="40" y="250" width="170" height="40" rx="4"/>
<text class="s" x="125" y="275" text-anchor="middle">NVIDIA driver</text>
<rect class="bx" x="270" y="250" width="170" height="40" rx="4"/>
<text class="s" x="355" y="275" text-anchor="middle">GPU /dev/nvidia0</text>
<path class="la" d="M240,164 V148" marker-end="url(#d462m6)"/>
<path class="ln" d="M125,246 L180,226" marker-end="url(#d462m6)"/>
<path class="ln" d="M355,246 L300,226" marker-end="url(#d462m6)"/>
<text class="s m" x="240" y="308" text-anchor="middle">host: driver + GPU · image: CUDA user space + framework</text>
</svg>
<figcaption>The image supplies CUDA user-space libraries; the toolkit mounts the host driver and GPU devices into the container at start.</figcaption>
</figure>

Setup on a Docker host:

```console
$ nvidia-smi                                   # the driver works
$ sudo nvidia-ctk runtime configure --runtime=docker
$ sudo systemctl restart docker
$ docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

`nvidia-ctk runtime configure --runtime=docker` writes the `nvidia` runtime into `/etc/docker/daemon.json` (Docker specialized config: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html). `--gpus` has existed since Docker 19.03. Select devices with `--gpus '"device=0,1"'` or `--gpus 2`.

The environment variables underneath are `NVIDIA_VISIBLE_DEVICES` (which GPUs) and `NVIDIA_DRIVER_CAPABILITIES` (which driver libraries). The default capabilities are `utility,compute`; add `video` for NVENC/NVDEC or `graphics` for OpenGL/Vulkan (NVIDIA specialized config: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html). `NVIDIA_VISIBLE_DEVICES=all` is already set in NVIDIA's CUDA base images.

CDI is the newer, more portable interface: generate a device specification with `nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`, then run `docker run --device nvidia.com/gpu=all ...`. CDI names devices instead of relying on a runtime hook, and the same spec works with containerd, Podman and Kubernetes (NVIDIA CDI support: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html).

For Compose, the GPU reservation goes under `deploy.resources.reservations.devices` as shown above; most of `deploy` is Swarm-only, but Compose understands the device reservations (Compose deploy reference: https://docs.docker.com/reference/compose-file/deploy/).

### GPU gotchas

- **`--gpus all` requires the toolkit and runtime.** Without it: `could not select device driver "" with capabilities: [[gpu]]`.
- **Driver and CUDA must agree.** A host driver too old for the image's CUDA version fails at container start or at the first CUDA call. Pin both and read the compatibility matrix.
- **Do not install the driver in the image.** It conflicts with the host and cannot work.
- **`/dev/shm` is small.** The default is 64 MB; DataLoader workers die with bus errors. Use `--shm-size=1g` or `--ipc=host`.
- **`--privileged` is not the fix.** It is almost never needed for GPUs and gives away the isolation.
- **Multi-GPU NCCL** needs the GPUs visible, a large enough shared memory segment, and often `--ulimit memlock=-1`. 
- **MIG** exposes instances, not whole GPUs; select them by UUID or through CDI.
- **Image size is real.** CUDA base images are multiple GB. Start from `-runtime` or `-base`, not `-devel`, in the final stage; keep `-devel` in the builder.

## MLOps habits worth keeping

- Build one image per service and promote it through environments. Do not rebuild for production with different inputs.
- Tag with the git SHA; deploy by digest when it matters.
- Keep data, models and secrets out of the image. Mount them or inject them at runtime.
- Put the slow, stable layers first (CUDA, framework) and your code last.
- Make the container stateless: logs to stdout, state in volumes or object storage, health endpoint, graceful shutdown on SIGTERM.
- Test the image, not just the code: start it, hit the health endpoint, run a tiny inference, then tag it.
- Use Compose for the local stack and Kubernetes or a cloud container service for the cluster (next topics).

## Sources

- Docker, "What is a container?": https://docs.docker.com/get-started/docker-concepts/the-basics/what-is-a-container/
- Docker, "How image layers and the build cache work": https://docs.docker.com/get-started/docker-concepts/building-images/understanding-image-layers/
- Docker, "Write your first Dockerfile": https://docs.docker.com/get-started/docker-concepts/building-images/writing-a-dockerfile/
- Docker, "Shrink your image with multi-stage builds": https://docs.docker.com/get-started/docker-concepts/building-images/multi-stage-builds/
- Docker, "Multi-stage builds": https://docs.docker.com/build/building/multi-stage/
- Docker, "Building best practices": https://docs.docker.com/build/building/best-practices/
- Docker, "Dockerfile reference": https://docs.docker.com/reference/dockerfile/
- Docker, "Storage drivers": https://docs.docker.com/engine/storage/drivers/
- Docker, "OverlayFS storage driver": https://docs.docker.com/engine/storage/drivers/overlayfs-driver/
- Docker, "Volumes": https://docs.docker.com/engine/storage/volumes/
- Docker, "Networking overview": https://docs.docker.com/engine/network/
- Docker, "Bridge network driver": https://docs.docker.com/engine/network/drivers/bridge/
- Docker, "Running containers": https://docs.docker.com/engine/containers/run/
- Docker, "docker container run": https://docs.docker.com/reference/cli/docker/container/run/
- Docker, "Docker Compose": https://docs.docker.com/compose/
- Docker, "How Compose works": https://docs.docker.com/compose/intro/compose-application-model/
- Docker, "Define services in Docker Compose": https://docs.docker.com/reference/compose-file/services/
- Docker, "Compose Deploy Specification": https://docs.docker.com/reference/compose-file/deploy/
- Docker, "Share your image on Docker Hub": https://docs.docker.com/get-started/docker-concepts/building-images/build-tag-and-publish-an-image/
- OCI, "Image Format Specification": https://github.com/opencontainers/image-spec/blob/main/spec.md
- OCI, "Runtime Specification": https://github.com/opencontainers/runtime-spec/blob/main/spec.md
- Linux man-pages, `namespaces(7)`: https://man7.org/linux/man-pages/man7/namespaces.7.html
- Linux man-pages, `cgroups(7)`: https://man7.org/linux/man-pages/man7/cgroups.7.html
- NVIDIA, "NVIDIA Container Toolkit": https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html
- NVIDIA, "Architecture Overview": https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/arch-overview.html
- NVIDIA, "Installing the Toolkit": https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
- NVIDIA, "Specialized Configurations with Docker": https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html
- NVIDIA, "Container Device Interface": https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html
- NVIDIA, `libnvidia-container`: https://github.com/NVIDIA/libnvidia-container
