# PyTorch autograd, the whole system: a deep dive from the code

> Source: PyTorch `main` at commit 3c506be (`3c506be5a85915e6aee9fb55c04b1cfa44bf94d2`, 21 Dec 2026). Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says so under "Not confirmed".

## How this guide was made

1. We sparse-cloned the PyTorch repo at one pinned commit and measured the parts that matter.
2. We cut autograd into 14 subsystems, from the tensor's metadata slot up to compiled autograd.
3. One writer agent took each subsystem. It read the code in depth and wrote one section.
4. A 15th section is the full source tree of the relevant folders.
5. The sections are stitched here **whole**. Nothing is summarized or merged. Each section keeps its own diagrams, file map, pseudocode, knobs and open questions.

Read this page first. It gives the whole picture. Then go to any section for the details. Each section has the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What autograd is, in one line

Autograd records every differentiable operation in a graph as it runs, and later replays that graph backwards to compute gradients by the chain rule.

## The 5 big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **Metadata on the tensor** | A tensor is a `TensorImpl`. Autograd state is one optional pointer on it: `AutogradMeta`, holding `requires_grad`, `grad_fn`, `.grad` and hooks. `Variable` is just another name for `at::Tensor`. | §01 |
| **The graph is Nodes and Edges** | Each operation creates a `Node` (a `grad_fn`). Each input is an `Edge`: a pointer to the producer node plus an input number. Gradients flow along edges in reverse. | §02 |
| **Codegen records it** | Operators are not hand-wrapped. `derivatives.yaml` and `tools/autograd` generate a `VariableType` kernel for every differentiable op. It runs the real op, builds the node, and saves tensors for the backward. | §03, §04 |
| **The engine drains a ready queue** | `Engine::execute` counts dependencies, then worker threads pop ready nodes, run them, and pass gradients to their edges. Multiple edges into one input are summed by `InputBuffer`. `AccumulateGrad` writes `.grad`. | §05, §06 |
| **Everything above is a layer** | Python `autograd.Function`, hooks, grad modes, forward AD, `torch.func`, AOTAutograd and compiled autograd all sit on the same core and reuse it. | §07–§14 |

## The whole system in one picture

```mermaid
flowchart TD
    subgraph PY["Python API"]
        U["user: loss.backward() / torch.autograd.grad"]
        AF["autograd.Function (custom)"]
        TF["torch.func transforms: vmap, grad, vjp, jvp"]
        TC["torch.compile"]
    end
    subgraph CPP["C++ autograd core"]
        PE["python_engine.cpp: Engine::execute binding"]
        VE["VariableType kernels (generated)"]
        ADM["AutogradMeta on TensorImpl"]
        ND["Node / Edge graph"]
        SV["SavedVariable + VariableInfo"]
        ENG["Engine: GraphTask, ReadyQueue, thread_main"]
        AG["AccumulateGrad"]
        CA["compiled autograd hook"]
    end
    subgraph CG["Codegen"]
        DY["derivatives.yaml"]
        GEN["tools/autograd: gen_variable_type.py"]
    end
    U --> PE
    AF --> VE
    TF --> VE
    TC --> VE
    PE --> ENG
    VE --> ADM
    VE --> ND
    VE --> SV
    ND --> ENG
    SV --> ENG
    ENG --> AG
    ENG --> CA
    DY --> GEN
    GEN --> VE
    AG --> ADM
```

**How to read it.** The forward op runs, and the generated `VariableType` kernel attaches a node to the outputs and saves what the backward will need. `loss.backward()` enters the engine, which walks the graph in reverse and calls each node. Leaf tensors end at `AccumulateGrad`, which writes `.grad`. Everything above the core (Python functions, transforms, compile) either builds on the same nodes or replaces parts of the same loop.

## The guide map

| § | Section | What it answers |
| - | - | - |
| 01 | Tensor and AutogradMeta | Where the autograd state lives on a tensor |
| 02 | The autograd graph | What a Node, an Edge, a Function and a GraphTask are |
| 03 | Recording the graph | How generated Autograd kernels build the graph from `derivatives.yaml` |
| 04 | Saved tensors | How values are kept for the backward, and how versioning catches reuse |
| 05 | The engine | How the backward pass is executed, in one thread and many |
| 06 | AccumulateGrad | How gradients reach `.grad` |
| 07 | Python and custom Functions | How `autograd.Function` maps onto the C++ graph |
| 08 | The backward API and debugging | `backward` vs `grad`, hooks, anomaly mode, profiler |
| 09 | Grad modes | `no_grad`, `enable_grad`, inference mode, and what they change |
| 10 | Forward-mode AD | Dual tensors, levels, and JVPs |
| 11 | torch.func transforms | `vmap`, `grad`, `vjp`, `jvp`, `jacrev`, `jacfwd` and how they compose |
| 12 | AOTAutograd | Capturing the forward and backward as one graph and rebuilding it |
| 13 | Min-cut activation checkpointing | Choosing what to save and what to recompute |
| 14 | torch.compile and compiled autograd | Compiling the backward pass itself |
| 15 | Source tree | Every relevant folder and file, with counts |

## The life of one backward pass

```mermaid
sequenceDiagram
    participant U as User
    participant V as VariableType kernel
    participant E as Engine
    participant N as Node (grad_fn)
    participant I as InputBuffer
    participant A as AccumulateGrad
    U->>V: y = x.sin() with x.requires_grad
    V->>V: run the real op
    V->>N: create SinBackward0, attach to y
    V->>N: save x (SavedVariable + version counter)
    U->>E: y.backward()
    E->>E: compute_dependencies from y's graph root
    E->>N: thread_main pops ready node
    N->>N: apply(grad_output)
    N->>I: add grad to each next edge's input buffer
    I->>E: input buffer full -> target node ready
    E->>A: eventually AccumulateGrad(x)
    A->>A: x.grad = add(x.grad, grad) under the layout contract
```

## Where to start

- **Just curious how `.backward()` works?** Read §01, §02, §03, §05 in that order.
- **Debugging a gradient bug?** §04 (version counter), §08 (hooks and anomaly mode), §06 (accumulation).
- **Writing a custom Function or an extension?** §07, then §03 to see what codegen does for you.
- **Doing functorch / higher-order gradients?** §09, §10, §11.
- **Working on `torch.compile`?** §12, §13, §14.

## Naming and conventions

- The pinned commit is 3c506be. File paths are relative to the repo root.
- `Variable` and `Tensor` are the same type in modern PyTorch. The guide uses both names only because the code does.
- "Joint graph" means the FX graph that contains both the forward and the backward, as produced by AOTAutograd.
- Numbers in tables (line counts, op counts) are measured at that commit.
- Mermaid diagrams show structure; the file maps and tables give the exact names.
