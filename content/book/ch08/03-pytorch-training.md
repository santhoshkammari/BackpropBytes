# PyTorch Training

## Idea
PyTorch has no hidden `.fit()`: you write the loop yourself. This section builds PyTorch from tensors and autograd up to a production training script, so you know what each line does and what breaks without it.

## Picture
```mermaid
flowchart LR
    accTitle: PyTorch Training
    accDescr: Flowchart: Dataset __len__, __getitem__; DataLoader workers, pin_memory; inputs.to(device); optimizer.zero_grad(); outputs = model(inputs) graph is built; loss = criterion(...); ...
  A["Dataset<br/>__len__, __getitem__"] --> B["DataLoader<br/>workers, pin_memory"]
  B --> C["inputs.to(device)"]
  C --> D["optimizer.zero_grad()"]
  D --> E["outputs = model(inputs)<br/>graph is built"]
  E --> F["loss = criterion(...)"]
  F --> G["loss.backward()<br/>graph is consumed"]
  G --> H["optimizer.step()"]
  H --> I["scheduler.step()"]
  I --> J["model.eval() + inference_mode()<br/>validation"]
  J --> K["Checkpoint state_dict"]
```

PyTorch won framework war by being honest. No `.fit()` curtain. You write loop. You own every line. Need know what tensor remembers, how autograd records computation graph then deletes tape during `.backward()`, why `nn.Module` auto-registers parameters, and how DataLoader multiprocessing can bottleneck training. Section builds PyTorch bottom-up: tensors, autograd, training loop, Dataset/DataLoader, `nn.Module` internals, then patterns that make script work *well*: mixed precision, gradient accumulation, gradient checkpointing, `torch.compile`, distributed training. Learn one framework deeply. Make it this one.

## The Confession

PyTorch won because honest. No `.fit()` hiding machinery. You write loop. Need understand what `zero_grad()` clears, why graph vanishes after `.backward()`, and what `pin_memory` pins. Here dive.

PyTorch shipped from Facebook AI Research in 2016, built on Lua-based Torch. Big idea: build computation graph as Python code runs, not from pre-declared static graph. That idea — **define-by-run** — matched what researchers and engineers wanted. PyTorch now dominates arXiv, powers Hugging Face, and keeps growing in production through TorchServe, ONNX export, and `torch.compile`.

## What We'll Cover

- Tensors
- Autograd
- Training Loop
- Dataset and DataLoader
- nn.Module
- Device Management
- Saving and Loading
- Inference
- Gradient Accumulation
- Mixed Precision
- Gradient Checkpointing
- `torch.compile`
- Distributed Training
- Gotchas
- Putting It All Together

## Tensors: The Thing That Remembers

Everything in PyTorch starts with **tensor**. Multi-dimensional array, conceptually same as NumPy `ndarray`, but with two powers: can live on GPU, can remember how created.

Build running example. Tiny sentiment classifier: three movie reviews, each small feature vector. Use it through section. Start tiny. Add complexity until production-grade training pipeline.

```python
import torch

# Our three movie reviews as feature vectors (3 samples, 4 features each)
reviews = torch.tensor([
    [0.8, 0.1, 0.9, 0.2],   # positive review
    [0.1, 0.9, 0.2, 0.8],   # negative review
    [0.5, 0.5, 0.5, 0.5],   # ambiguous review
], dtype=torch.float32)

labels = torch.tensor([1, 0, 1], dtype=torch.long)  # 1=positive, 0=negative
```

`dtype=torch.float32` matters more than it looks. Tensors track data type, device, and shape as first-class properties. When two tensors meet in one operation, all three must match or PyTorch throws RuntimeError. Strict at first. Saves you from silent numerical bugs later.

NumPy interop is nearly free. `torch.from_numpy()` shares underlying memory — no copy — and `.numpy()` goes other way. Catch: shared memory means changing one changes other. Easy debug surprise.

```python
import numpy as np
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)     # shared memory — no copy
arr[0] = 99.0
print(t[0])                    # tensor(99.) — surprise
```

GPU tensors work differently. `.to('cuda')` copies data into GPU memory. CPU tensor and GPU tensor become independent.

## Autograd: The Tape Recorder

If tensors are nouns of PyTorch, autograd is verb. System makes training possible. Understanding it marks difference between writing training loop and knowing what training loop does.

Analogy: cooking show recording. Chop vegetable, add spice, camera records it. Recording is computation graph. Later someone asks "how did salt affect final taste?" Rewind tape, trace salt to finished dish. That rewind is `.backward()`.

Setting `requires_grad=True` on tensor turns camera on. From that point, every operation involving that tensor gets recorded. Each operation creates **Function** node in graph, and each tensor carries `grad_fn` pointing to Function that created it.

```python
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x + 1      # y = x² + 2x + 1

print(y.grad_fn)              # <AddBackward0> — the last operation that created y

y.backward()                  # rewind the tape: dy/dx = 2x + 2 = 8.0
print(x.grad)                 # tensor(8.)
```

Under hood: `x ** 2` creates PowBackward and saves `x` for derivative of x². `+ 2 * x` creates MulBackward and AddBackward. `+ 1` creates another AddBackward. Nodes form directed acyclic graph from `y` back to `x`.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Autograd graph for y equals x squared plus 2x plus 1 at x equals 3. x squared gives 9, 2 times x gives 6, they add to 15, plus 1 gives 16. Backward walks the graph in reverse and writes dy/dx equal to 8 into x.grad."><title>Autograd graph for y equals x squared plus 2x plus 1 at x equals 3. x squared gives 9, 2 times x gives 6, they add to 15, plus 1 gives 16. Backward walks the graph in reverse and writes dy/dx equal to 8 into x.grad.</title><desc>Forward builds one node per op that ran; backward walks the nodes in reverse and leaves 8.0 in x.grad.</desc>
<defs><marker id="b0803a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0803b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="10" y="26">requires_grad=True</text>
<rect class="bxa" x="10" y="98" width="60" height="30" rx="6"/><text x="40" y="118" text-anchor="middle">x = 3</text>
<rect class="bx" x="100" y="40" width="110" height="44" rx="6"/><text x="155.0" y="60" text-anchor="middle">x ** 2 = 9</text><text class="s m" x="155.0" y="76" text-anchor="middle">PowBackward0</text>
<rect class="bx" x="100" y="142" width="110" height="44" rx="6"/><text x="155.0" y="162" text-anchor="middle">2 * x = 6</text><text class="s m" x="155.0" y="178" text-anchor="middle">MulBackward0</text>
<rect class="bx" x="248" y="91" width="100" height="44" rx="6"/><text x="298.0" y="111" text-anchor="middle">add = 15</text><text class="s m" x="298.0" y="127" text-anchor="middle">AddBackward0</text>
<rect class="bxo" x="374" y="91" width="100" height="44" rx="6"/><text x="424.0" y="111" text-anchor="middle">+ 1 = 16</text><text class="s m" x="424.0" y="127" text-anchor="middle">AddBackward0</text>
<text class="s" x="424" y="82" text-anchor="middle">y (y.grad_fn)</text>
<path class="ln" d="M70,106 L98,70" marker-end="url(#b0803a)"/>
<path class="ln" d="M70,120 L98,156" marker-end="url(#b0803a)"/>
<path class="ln" d="M210,62 L246,102" marker-end="url(#b0803a)"/>
<path class="ln" d="M210,164 L246,124" marker-end="url(#b0803a)"/>
<path class="ln" d="M348,113 H372" marker-end="url(#b0803a)"/>
<path class="la dash" d="M424,135 V212 H40 V130" marker-end="url(#b0803b)"/>
<text class="s ac" x="60" y="236">y.backward(): dy/dx = 2·3 + 2 = 8 → x.grad</text>
<text class="s wa" x="60" y="256">then the graph is freed</text>
</svg>
<figcaption>Forward builds one node per op that ran; backward walks the nodes in reverse and leaves 8.0 in x.grad.</figcaption>
</figure>

Calling `y.backward()` walks graph in reverse — that is "back" in backpropagation — computing ∂y/∂x with chain rule at each step. Result lands in `x.grad`. Then graph is destroyed. Freed from memory. Next forward pass builds new one.

This is **define-by-run**: graph IS your Python code. Want `if` statement? Fine. Want `for` loop whose length depends on input? Fine. Graph captures whatever actually executed.

```python
def weird_function(x):
    if x.item() > 0:
        return x ** 2
    else:
        return x ** 3

x = torch.tensor(2.0, requires_grad=True)
y = weird_function(x)
y.backward()
print(x.grad)                 # tensor(4.) — gradient of x², because x > 0
```

Dynamic graph can handle arbitrary Python control flow and still compute correct gradients. Trick: autograd does not know about `if` statement. It sees only operations that actually ran. If `x > 0`, it records `x ** 2` and never sees `x ** 3`. Graph is record of what happened, not description of what could happen.

Internalize few autograd rules or get bitten. Gradients **accumulate** by default. Calling `.backward()` adds to existing `.grad`, not replaces it. Design choice we use later for gradient accumulation, but it means you must zero gradients before each training step. Tape is gone after `.backward()`; call it twice on same graph and you get RuntimeError unless you pass `retain_graph=True`. `.detach()` severs tensor from graph, producing new tensor with same values but no history. Use it for logging without leaking memory.

## The Training Loop — Seven Lines That Run the World

Keras gives `.fit()`. PyTorch gives seven lines. Feature, not limitation. Those seven lines are heartbeat of every PyTorch project. Knowing why each line exists — not only what it does, but *why* — separates use from understanding.

Let's train our sentiment classifier. One weight matrix, one bias, one loss function, one optimizer:

```python
import torch
import torch.nn as nn

# Our toy data
reviews = torch.tensor([[0.8,0.1,0.9,0.2],[0.1,0.9,0.2,0.8], [0.5,0.5,0.5,0.5]])
labels = torch.tensor([1, 0, 1])

# A single linear layer: 4 features → 2 classes
model = nn.Linear(4, 2)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(5):
    optimizer.zero_grad()            # 1. clear old gradients
    outputs = model(reviews)         # 2. forward pass — builds the graph
    loss = criterion(outputs, labels)# 3. compute scalar loss
    loss.backward()                  # 4. walk graph backward — compute gradients
    optimizer.step()                 # 5. update parameters using gradients
    print(f"Epoch {epoch}: loss={loss.item():.4f}")
```

Five lines inside toy loop. Real training loop has seven core operations. Here full canonical pattern with batched data, GPU handling, and rest real project needs:

```python
model.train()                             # set training mode

for epoch in range(num_epochs):
    for inputs, targets in dataloader:
        inputs = inputs.to(device)        # move data to GPU
        targets = targets.to(device)

        optimizer.zero_grad()             # clear accumulated gradients
        outputs = model(inputs)           # forward pass (graph is built here)
        loss = criterion(outputs, targets)# compute loss
        loss.backward()                   # backward pass (graph is consumed here)
        optimizer.step()                  # update weights

    scheduler.step()                      # adjust learning rate
```

Walk through each line. Every one can bite.

`model.train()` toggles two layer behaviors. Dropout starts randomly zeroing neurons. BatchNorm switches to current-batch statistics instead of stored running averages. That is all; it does nothing to gradient computation. Forget it after `eval()`, and model trains with dropout disabled and BatchNorm frozen. Loss curve can look fine. Model underperforms. You blame learning rate.

`inputs.to(device)` moves tensors to device where model lives. Model on GPU and data on CPU? Immediate RuntimeError. Every tensor in one operation must share device — same-room rule. Subtle asymmetry between `.to()` on modules and tensors comes later.

`optimizer.zero_grad()` catches almost everyone once. Gradients accumulate by default, so skipping it makes each step pile onto previous ones. Loss may look like it converges, but model behaves erratically because effective gradient is running sum of earlier steps. Fix is easy once known. Diagnosis is not, because nothing crashes.

`outputs = model(inputs)` runs forward pass. Calling model like function invokes `forward()` plus any registered hooks. Here computation graph gets built — every matmul, activation, and normalization becomes node that `.backward()` later traverses.

`loss = criterion(outputs, targets)` computes scalar loss. Key detail: `nn.CrossEntropyLoss` expects raw logits, not probabilities. It applies LogSoftmax internally with LogSumExp trick, which is more numerically stable than doing `softmax()` then `log()` yourself. Feed it softmax'd outputs, and loss effectively computes softmax twice. Gradients go wrong.

`loss.backward()` walks graph backward from loss scalar, applies chain rule at each node, and writes ∂loss/∂param into every parameter's `.grad`. After this call, graph is destroyed and memory freed. That is why you cannot call `.backward()` twice without `retain_graph=True`.

`optimizer.step()` reads `.grad` on each parameter and updates parameter. For SGD, literal rule is `param -= lr * param.grad`. For Adam, update is more complex: running averages of gradients and squared gradients produce adaptive learning rates. Optimizer holds references to model parameters from `model.parameters()`.

One more line matters: `scheduler.step()` adjusts learning rate. Some schedulers (CosineAnnealing, StepLR) run per epoch. Others (OneCycleLR) run per batch. Wrong frequency creates subtle bug — LR schedule becomes too aggressive or barely noticeable. Check scheduler docs.

## Dataset and DataLoader: The Data Pipeline

Training loop above fed all three reviews at once. Fine for toy data. Real datasets have millions of samples, live on disk, and need transforms. PyTorch splits job in two: Dataset defines *what* each sample is, DataLoader handles *how* samples become batches.

Grow sentiment classifier. Replace three hardcoded vectors with CSV of movie reviews and pre-extracted features.

```python
from torch.utils.data import Dataset, DataLoader
class ReviewDataset(Dataset):
    def __init__(self, csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path)
        self.features = torch.tensor(df.drop('label', axis=1).values, dtype=torch.float32)
        self.labels = torch.tensor(df['label'].values, dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
```

Two methods. That is contract. `__len__` returns sample count. `__getitem__` returns one sample for one index. PyTorch does not call Dataset with whole batch of indices; it calls `__getitem__` one by one, then DataLoader assembles batch.

DataLoader is where pipeline gets interesting — and where silent performance bottlenecks live.

```python
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=64,
    shuffle=True,              # randomize order each epoch
    num_workers=4,             # parallel loading processes
    pin_memory=True,           # page-locked memory for faster GPU transfer
    prefetch_factor=2,         # batches prefetched per worker
    persistent_workers=True,   # keep workers alive between epochs
    drop_last=True,            # drop incomplete final batch
)
```

With `num_workers=0`, data loading happens in main process, sequentially. GPU finishes training step, waits for next batch, processes it, waits again. Big chunk of training time goes to loading.

With `num_workers=4`, PyTorch spawns four Python processes. Each one calls `__getitem__`, loads data, applies transforms, and puts result into shared-memory queue. Main process pulls from queue. While GPU crunches one batch, workers prepare next. With `prefetch_factor=2`, each worker stays two batches ahead, so up to `num_workers × prefetch_factor` batches wait in queue.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Timeline. With num_workers 0 the main process loads a batch, then the GPU trains on it, then it loads again, so the GPU waits. With 4 workers, batches load in parallel and the GPU runs one batch after another with no gaps."><title>Timeline. With num_workers 0 the main process loads a batch, then the GPU trains on it, then it loads again, so the GPU waits. With 4 workers, batches load in parallel and the GPU runs one batch after another with no gaps.</title><desc>Workers prepare the next batches while the GPU trains, so the GPU stays busy instead of waiting on loading.</desc>
<text class="h" x="20" y="22">num_workers = 0</text>
<text class="s m" x="70" y="50" text-anchor="end">main</text>
<rect class="bxw" x="80" y="34" width="50" height="22" rx="3"/><text class="s" x="105.0" y="49.0" text-anchor="middle">load</text><rect class="bxw" x="170" y="34" width="50" height="22" rx="3"/><text class="s" x="195.0" y="49.0" text-anchor="middle">load</text><rect class="bxw" x="260" y="34" width="50" height="22" rx="3"/><text class="s" x="285.0" y="49.0" text-anchor="middle">load</text><rect class="bxw" x="350" y="34" width="50" height="22" rx="3"/><text class="s" x="375.0" y="49.0" text-anchor="middle">load</text>
<rect class="bxa" x="130" y="34" width="40" height="22" rx="3"/><text class="s" x="150.0" y="49.0" text-anchor="middle">GPU</text><rect class="bxa" x="220" y="34" width="40" height="22" rx="3"/><text class="s" x="240.0" y="49.0" text-anchor="middle">GPU</text><rect class="bxa" x="310" y="34" width="40" height="22" rx="3"/><text class="s" x="330.0" y="49.0" text-anchor="middle">GPU</text><rect class="bxa" x="400" y="34" width="40" height="22" rx="3"/><text class="s" x="420.0" y="49.0" text-anchor="middle">GPU</text>
<text class="s wa" x="80" y="78">GPU idles while each batch loads</text>
<line class="gr" x1="20" y1="92" x2="460" y2="92"/>
<text class="h" x="20" y="116">num_workers = 4</text>
<text class="s m" x="70" y="140" text-anchor="end">w0</text>
<text class="s m" x="70" y="162" text-anchor="end">w1</text>
<text class="s m" x="70" y="184" text-anchor="end">w2</text>
<text class="s m" x="70" y="206" text-anchor="end">w3</text>
<rect class="bxw" x="80" y="128" width="50" height="18" rx="3"/><text class="s" x="105.0" y="141.0" text-anchor="middle">load</text><rect class="bxw" x="250" y="128" width="50" height="18" rx="3"/><text class="s" x="275.0" y="141.0" text-anchor="middle">load</text>
<rect class="bxw" x="84" y="150" width="50" height="18" rx="3"/><text class="s" x="109.0" y="163.0" text-anchor="middle">load</text><rect class="bxw" x="290" y="150" width="50" height="18" rx="3"/><text class="s" x="315.0" y="163.0" text-anchor="middle">load</text>
<rect class="bxw" x="88" y="172" width="50" height="18" rx="3"/><text class="s" x="113.0" y="185.0" text-anchor="middle">load</text><rect class="bxw" x="330" y="172" width="50" height="18" rx="3"/><text class="s" x="355.0" y="185.0" text-anchor="middle">load</text>
<rect class="bxw" x="92" y="194" width="50" height="18" rx="3"/><text class="s" x="117.0" y="207.0" text-anchor="middle">load</text><rect class="bxw" x="370" y="194" width="50" height="18" rx="3"/><text class="s" x="395.0" y="207.0" text-anchor="middle">load</text>
<text class="s m" x="70" y="232" text-anchor="end">GPU</text>
<rect class="bxa" x="130" y="216" width="40" height="22" rx="3"/><text class="s" x="150.0" y="231.0" text-anchor="middle">GPU</text><rect class="bxa" x="170" y="216" width="40" height="22" rx="3"/><text class="s" x="190.0" y="231.0" text-anchor="middle">GPU</text><rect class="bxa" x="210" y="216" width="40" height="22" rx="3"/><text class="s" x="230.0" y="231.0" text-anchor="middle">GPU</text><rect class="bxa" x="250" y="216" width="40" height="22" rx="3"/><text class="s" x="270.0" y="231.0" text-anchor="middle">GPU</text><rect class="bxa" x="290" y="216" width="40" height="22" rx="3"/><text class="s" x="310.0" y="231.0" text-anchor="middle">GPU</text><rect class="bxa" x="330" y="216" width="40" height="22" rx="3"/><text class="s" x="350.0" y="231.0" text-anchor="middle">GPU</text><rect class="bxa" x="370" y="216" width="40" height="22" rx="3"/><text class="s" x="390.0" y="231.0" text-anchor="middle">GPU</text><rect class="bxa" x="410" y="216" width="40" height="22" rx="3"/><text class="s" x="430.0" y="231.0" text-anchor="middle">GPU</text>
<text class="s ok" x="130" y="258">GPU never waits</text>
<text class="s m" x="130" y="276">queue holds up to 4 × 2 = 8 batches</text>
</svg>
<figcaption>Workers prepare the next batches while the GPU trains, so the GPU stays busy instead of waiting on loading.</figcaption>
</figure>

Think kitchen: four prep cooks, one chef. Chef (GPU) should never wait for ingredients. If chef finishes dish and nothing is prepped, restaurant slows down. You want enough prep cooks to keep chef busy, not so many that they fight for counter space (RAM).

`pin_memory=True` ties pipeline to GPU. Page-locked CPU memory enables asynchronous, non-blocking transfers to GPU via `cuda.Stream`. Without it, each CPU→GPU transfer waits for copy to finish. With it, transfer happens in background while other work continues. Use this when training on CUDA.

`persistent_workers=True` keeps worker processes alive between epochs. Without it, PyTorch kills and respawns workers at every epoch boundary — 5-15 seconds of pure overhead per epoch for large datasets. With it, workers stay warm.

`worker_init_fn` matters when Dataset applies random augmentations. Each worker is forked from same parent and inherits same random seed. Without per-worker seed, all workers can produce identical augmentations. Fix:

```python
def worker_init(worker_id):
    np.random.seed(42 + worker_id)

loader = DataLoader(dataset, num_workers=4, worker_init_fn=worker_init)
```

## nn.Module: The Building Block That Registers Itself

Every model in PyTorch is `nn.Module`. Every layer is `nn.Module`. Model made of layers is Module of Modules. Turtles all way down.

Contract is two methods: define layers in `__init__`, define computation in `forward`. Machinery under that contract makes `nn.Module` powerful — and sometimes surprising.

Build proper classifier for reviews:

```python
import torch.nn as nn
import torch.nn.functional as F

class SentimentClassifier(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=32, num_classes=2):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.layer2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.layer1(x)
        x = self.bn(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        return x    # raw logits — never apply softmax here
```

When you write `self.layer1 = nn.Linear(input_dim, hidden_dim)`, something quiet happens. `nn.Module` overrides Python's `__setattr__` and inspects assigned value. If value is `nn.Parameter`, it goes into internal `_parameters` dictionary. If value is another `nn.Module`, it goes into `_modules`. That is how `model.parameters()` recursively finds every learnable weight in nested model: it walks `_modules` and `_parameters` all way down.

Auto-registration makes plain Python list a trap:

```python
# BROKEN — parameters invisible to optimizer
class BadModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(10, 10) for _ in range(3)]  # plain list!

# CORRECT — use nn.ModuleList
class GoodModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(10, 10) for _ in range(3)])
```

Plain list bypasses `__setattr__`. PyTorch never knows those layers exist. `model.parameters()` returns nothing. Optimizer has nothing to update. Training runs, loss never improves, nothing crashes.

<figure class="dg">
<svg viewBox="0 0 480 284" role="img" aria-label="Assigning an attribute on an nn.Module calls __setattr__, which checks the type. An nn.Parameter goes to _parameters, an nn.Module goes to _modules, a plain list stays a plain attribute that model.parameters() cannot see."><title>Assigning an attribute on an nn.Module calls __setattr__, which checks the type. An nn.Parameter goes to _parameters, an nn.Module goes to _modules, a plain list stays a plain attribute that model.parameters() cannot see.</title><desc>Only values that __setattr__ files under _parameters or _modules reach model.parameters(); a plain list hides its layers.</desc>
<defs><marker id="b0803c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0803d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="140" y="12" width="200" height="32" rx="6"/><text class="s mono" x="240" y="33" text-anchor="middle">self.name = value</text>
<path class="ln" d="M240,44 V62" marker-end="url(#b0803c)"/>
<rect class="bx" x="120" y="64" width="240" height="32" rx="6"/><text class="s mono" x="240" y="85" text-anchor="middle">__setattr__ checks type</text>
<path class="ln" d="M190,96 L90,134" marker-end="url(#b0803c)"/>
<path class="ln" d="M240,96 V134" marker-end="url(#b0803c)"/>
<path class="lw" d="M290,96 L390,134" marker-end="url(#b0803d)"/>
<rect class="bx" x="20" y="136" width="140" height="32" rx="6"/><text class="s" x="90" y="157" text-anchor="middle">nn.Parameter</text>
<rect class="bx" x="170" y="136" width="140" height="32" rx="6"/><text class="s" x="240" y="157" text-anchor="middle">nn.Module</text>
<rect class="bxw" x="320" y="136" width="140" height="32" rx="6"/><text class="s" x="390" y="157" text-anchor="middle">plain list</text>
<path class="ln" d="M90,168 V186" marker-end="url(#b0803c)"/>
<path class="ln" d="M240,168 V186" marker-end="url(#b0803c)"/>
<path class="lw" d="M390,168 V186" marker-end="url(#b0803d)"/>
<rect class="bxo" x="20" y="188" width="140" height="32" rx="6"/><text class="s mono" x="90" y="209" text-anchor="middle">_parameters</text>
<rect class="bxo" x="170" y="188" width="140" height="32" rx="6"/><text class="s mono" x="240" y="209" text-anchor="middle">_modules</text>
<rect class="bxw" x="320" y="188" width="140" height="32" rx="6"/><text class="s" x="390" y="209" text-anchor="middle">plain attribute</text>
<path class="lo" d="M20,236 H310"/>
<text class="s ok" x="165" y="256" text-anchor="middle">model.parameters() walks these</text>
<text class="s wa" x="390" y="256" text-anchor="middle">optimizer never</text>
<text class="s wa" x="390" y="274" text-anchor="middle">sees these layers</text>
</svg>
<figcaption>Only values that __setattr__ files under _parameters or _modules reach model.parameters(); a plain list hides its layers.</figcaption>
</figure>

Another registration mechanism matters: `register_buffer`. It stores tensors that belong to model state but are not parameters — things like BatchNorm running mean and variance. Buffers go into `state_dict()`, move with `.to(device)`, but optimizer never updates them.

```python
class ModelWithState(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 10)
        self.register_buffer('running_count', torch.zeros(1))

    def forward(self, x):
        self.running_count += 1    # tracked in state_dict, moves with .to()
        return self.linear(x)
```

Hooks are third mechanism worth knowing. `register_forward_hook` attaches function that runs after every forward pass — useful for extracting intermediate features, debugging, or monitoring activations. `register_full_backward_hook` does same for backward pass — useful for gradient analysis or custom gradient modification. Old `register_backward_hook` was deprecated because it could return wrong results for modules with multiple outputs.

## Device Management: The Same-Room Rule

Every tensor in one operation must be on same device. Model on GPU, data on CPU? RuntimeError. Two tensors on different GPUs? RuntimeError. Same-room rule. Common beginner error.

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = SentimentClassifier().to(device)   # in-place for modules
inputs = torch.randn(16, 4)
inputs = inputs.to(device)                 # NOT in-place for tensors — must reassign
```

Critical asymmetry trips almost everyone once. For `nn.Module`, `.to(device)` moves parameters and buffers in-place and returns `self`. For tensors, it returns *new* tensor on target device; original stays put. Writing `tensor.to(device)` without reassignment silently does nothing. Next line crashes with device mismatch.

Apple Silicon uses `torch.device('mps')`, not `'cuda'`. Not all operations work on MPS yet, but coverage improves each PyTorch release.

## Saving and Loading: Checkpoints Done Right

Always save `state_dict()`, never model object. Saving whole model uses Python pickle, which embeds class structure, import paths, and module layout into saved file. Rename class? Move file? Change import? Checkpoint breaks.

```python
# Save weights only
torch.save(model.state_dict(), 'model_weights.pt')

# Load weights — create architecture first, then load state
model = SentimentClassifier()
model.load_state_dict(torch.load('model_weights.pt', map_location=device))
model.to(device)
model.eval()
```

To resume training after crash, you need full training state — not only model weights, but optimizer state (momentum buffers for Adam), scheduler state, current epoch, and best validation loss. Without optimizer state, Adam adaptive learning rates reset and training takes visible hit.

```python
# Save full checkpoint
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'best_val_loss': best_val_loss,
}
torch.save(checkpoint, f'checkpoint_epoch_{epoch}.pt')

# Resume
ckpt = torch.load('checkpoint_epoch_42.pt', map_location=device)
model.load_state_dict(ckpt['model_state_dict'])
optimizer.load_state_dict(ckpt['optimizer_state_dict'])
scheduler.load_state_dict(ckpt['scheduler_state_dict'])
start_epoch = ckpt['epoch'] + 1
```

`map_location=device` is essential. Save on GPU 0 and load on CPU or different GPU, and `map_location` remaps tensors. Without it, PyTorch tries original device, which may not exist on current machine.

For partial loading — new layers added, old weights still wanted — use `strict=False`:

```python
model.load_state_dict(ckpt['model_state_dict'], strict=False)
# Missing keys: new layers initialized randomly
# Unexpected keys: old layers that no longer exist are ignored
```

## Inference: Two Switches, Not One

Correct inference needs two independent switches. Forget either one and bug appears. Different bug each time.

```python
model.eval()                              # switch 1: change layer behavior

with torch.inference_mode():              # switch 2: disable gradient tracking
    outputs = model(inputs.to(device))
    predictions = outputs.argmax(dim=1)
```

`model.eval()` changes specific layer behavior. Dropout stops zeroing neurons, so all neurons stay active. BatchNorm switches from per-batch statistics to stored running mean and variance. Without this, dropout makes inference nondeterministic and BatchNorm uses noisy single-batch statistics instead of stable running averages from training.

`torch.inference_mode()` disables tape recorder entirely. No computation graph gets built, no gradient metadata gets stored. This saves significant memory and speeds computation. It is modern replacement for `torch.no_grad()` — stricter and faster.

These two switches are independent. `eval()` changes layer behavior but not gradients. `inference_mode()` disables gradients but not layer behavior. You need both. Using only one is real production bug.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Two by two grid of model.train or model.eval against no inference_mode or inference_mode. Only eval plus inference_mode gives correct layers and no graph."><title>Two by two grid of model.train or model.eval against no inference_mode or inference_mode. Only eval plus inference_mode gives correct layers and no graph.</title><desc>The two switches control different things; only the bottom-right cell is correct, fast inference.</desc>
<text class="s m" x="200" y="40" text-anchor="middle">no inference_mode</text>
<text class="s m" x="380" y="40" text-anchor="middle">inference_mode()</text>
<text x="108" y="90" text-anchor="end">train()</text>
<text x="108" y="160" text-anchor="end">eval()</text>
<rect class="bxw" x="115" y="52" width="170" height="64" rx="6"/><text class="s" x="200" y="79" text-anchor="middle">dropout + batch stats</text><text class="s" x="200" y="98" text-anchor="middle">graph built</text>
<rect class="bxw" x="295" y="52" width="170" height="64" rx="6"/><text class="s" x="380" y="79" text-anchor="middle">dropout + batch stats</text><text class="s" x="380" y="98" text-anchor="middle">no graph</text>
<rect class="bxw" x="115" y="124" width="170" height="64" rx="6"/><text class="s" x="200" y="151" text-anchor="middle">right layers</text><text class="s" x="200" y="170" text-anchor="middle">graph wastes memory</text>
<rect class="bxo" x="295" y="124" width="170" height="64" rx="6"/><text class="s" x="380" y="151" text-anchor="middle">right layers</text><text class="s" x="380" y="170" text-anchor="middle">no graph: correct</text>
<text class="s m" x="20" y="214">rows: layer switch (dropout, BatchNorm)</text>
<text class="s m" x="20" y="232">columns: gradient switch (tape on or off)</text>
</svg>
<figcaption>The two switches control different things; only the bottom-right cell is correct, fast inference.</figcaption>
</figure>

After evaluation, switch back: `model.train()`. Otherwise next training epoch runs with dropout disabled.

## The Patterns That Matter: Gradient Accumulation

You want batch size 256, but GPU fits only 64 samples. Standard advice: use gradient accumulation. Mechanically, what does that mean?

Autograd accumulates gradients by default. Earlier footgun. Here, feature. Call `.backward()` four times before `optimizer.step()`, and each parameter's `.grad` holds sum of four backward passes. Divide loss by accumulation count to keep gradient magnitude equal to one large batch.

```python
accum_steps = 4                            # effective batch = 64 × 4 = 256
optimizer.zero_grad()

for step, (inputs, targets) in enumerate(train_loader):
    inputs, targets = inputs.to(device), targets.to(device)
    outputs = model(inputs)
    loss = criterion(outputs, targets) / accum_steps   # normalize
    loss.backward()                                     # gradients accumulate

    if (step + 1) % accum_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad()
```

Math works: if each mini-batch contributes gradients g₁, g₂, g₃, g₄, accumulated gradient is (g₁ + g₂ + g₃ + g₄) / 4. That is mean gradient over 256 samples — same as one batch of 256. Kitchen analogy: chef tastes four dishes, averages feedback, then adjusts recipe.

One subtlety: BatchNorm still sees batches of 64, not 256. Running statistics and per-batch normalization use actual batch size. For very small batches, consider GroupNorm or LayerNorm instead.

## Mixed Precision: Two Number Systems

Modern GPUs have specialized hardware — Tensor Cores on NVIDIA, Matrix Engines on AMD — that run float16 or bfloat16 at roughly 2× float32 throughput. Mixed precision uses that: expensive operations (matrix multiplications, convolutions) run in lower precision for speed, sensitive operations (loss computation, softmax, weight updates) stay in float32 for accuracy.

PyTorch's Automatic Mixed Precision (AMP) handles precision routing automatically:

```python
from torch.amp import GradScaler, autocast
scaler = GradScaler('cuda')

for inputs, targets in train_loader:
    inputs, targets = inputs.to(device), targets.to(device)
    optimizer.zero_grad()

    with autocast('cuda'):                # forward pass in mixed precision
        outputs = model(inputs)
        loss = criterion(outputs, targets)

    scaler.scale(loss).backward()         # backward in scaled float16
    scaler.unscale_(optimizer)            # unscale gradients for clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scaler.step(optimizer)                # step only if no inf/nan
    scaler.update()                       # adjust scale factor
```

`autocast` hooks into PyTorch dispatcher. For each operation, it checks policy: safe operations (matmul, conv, linear) get cast to float16; risky operations (softmax, log, loss functions) stay in float32. You do not choose casts. PyTorch does, based on core-team numerical analysis.

`GradScaler` solves float16 range problem: dynamic range is tiny (roughly 6×10⁻⁵ to 6.5×10⁴). Small gradients — especially in early layers of deep networks — can underflow to zero. GradScaler multiplies loss by large factor before backward, pushing gradients into representable range. Before optimizer step, it scales them back down. If it sees inf or nan, it skips optimizer step and lowers scale factor. Over time, scale factor finds workable range automatically.

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="Log number line from 1e-8 to 1e4. The float16 range from about 6e-5 to 6.5e4 is highlighted. A tiny gradient of 1e-8 falls below it and becomes zero. Multiplying by a scale such as 2 to the 16 moves it to about 6.6e-4, inside the range."><title>Log number line from 1e-8 to 1e4. The float16 range from about 6e-5 to 6.5e4 is highlighted. A tiny gradient of 1e-8 falls below it and becomes zero. Multiplying by a scale such as 2 to the 16 moves it to about 6.6e-4, inside the range.</title><desc>Scaling the loss shifts tiny gradients up into the range float16 can hold; they are scaled back before the update.</desc>
<defs><marker id="b0803e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s wa" x="20" y="28">grad 1e-8: becomes 0 in float16</text>
<text class="s ac" x="230" y="64">× 2¹⁶ = 65536 → 6.6e-4</text>
<rect class="bxo" x="177" y="98" width="258" height="28"/>
<path class="ln" d="M30,112 H460"/>
<path class="ln" d="M69,106 V118 M183,106 V118 M297,106 V118 M411,106 V118"/>
<circle class="fw" cx="69" cy="112" r="5"/>
<circle class="fa" cx="206" cy="112" r="5"/>
<path class="la" d="M74,104 Q138,40 202,102" marker-end="url(#b0803e)"/>
<text class="s mono" x="69" y="144" text-anchor="middle">1e-8</text>
<text class="s mono" x="183" y="144" text-anchor="middle">1e-4</text>
<text class="s mono" x="297" y="144" text-anchor="middle">1</text>
<text class="s mono" x="411" y="144" text-anchor="middle">1e4</text>
<text class="s ok" x="306" y="172" text-anchor="middle">float16: about 6×10⁻⁵ to 6.5×10⁴</text>
<text class="s m" x="20" y="202">GradScaler unscales before the step, skips it on inf/NaN</text>
</svg>
<figcaption>Scaling the loss shifts tiny gradients up into the range float16 can hold; they are scaled back before the update.</figcaption>
</figure>

Important development: **bfloat16** has same exponent range as float32 (8 exponent bits vs. float16's 5), so gradient underflow is much less likely. On Ampere and newer NVIDIA GPUs (A100, H100), bfloat16 is often preferred because you may not need GradScaler at all:

```python
with autocast('cuda', dtype=torch.bfloat16):
    outputs = model(inputs)
    loss = criterion(outputs, targets)
loss.backward()            # no scaler needed with bfloat16
optimizer.step()
```

## Gradient Checkpointing: Trading Compute for Memory

During forward pass, PyTorch stores intermediate activations at every layer because backward needs them for gradients. For transformer with 24 layers and batch size 32, activations can consume 10+ GB. Gradient checkpointing says: do not store them. Recompute them during backward.

```python
from torch.utils.checkpoint import checkpoint

class CheckpointedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(nn.Linear(256, 256), nn.ReLU())
        self.block2 = nn.Sequential(nn.Linear(256, 256), nn.ReLU())
        self.head = nn.Linear(256, 10)

    def forward(self, x):
        x = checkpoint(self.block1, x, use_reentrant=False)
        x = checkpoint(self.block2, x, use_reentrant=False)
        return self.head(x)
```

With checkpointing, forward saves only inputs to each block. During backward, when autograd needs intermediate activations from block1, it re-runs block1 forward pass to regenerate them. This roughly halves memory use for models with many sequential blocks, at cost of one extra forward pass. For N layers, optimal checkpointing drops memory from O(N) to O(√N).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Six layers. Normal training stores the activation of every layer. With checkpointing in two blocks, only each block's input is stored and the other activations are recomputed during backward."><title>Six layers. Normal training stores the activation of every layer. With checkpointing in two blocks, only each block's input is stored and the other activations are recomputed during backward.</title><desc>Checkpointing keeps only each block's input and rebuilds the rest during backward: less memory, one extra forward.</desc>
<text class="h" x="20" y="22">Normal: store every activation</text>
<rect class="bx" x="30" y="34" width="60" height="26" rx="4"/><text class="s" x="60" y="52" text-anchor="middle">L1</text><rect class="bxa" x="38" y="68" width="44" height="20" rx="3"/><text class="s" x="60" y="83" text-anchor="middle">act</text><rect class="bx" x="102" y="34" width="60" height="26" rx="4"/><text class="s" x="132" y="52" text-anchor="middle">L2</text><rect class="bxa" x="110" y="68" width="44" height="20" rx="3"/><text class="s" x="132" y="83" text-anchor="middle">act</text><rect class="bx" x="174" y="34" width="60" height="26" rx="4"/><text class="s" x="204" y="52" text-anchor="middle">L3</text><rect class="bxa" x="182" y="68" width="44" height="20" rx="3"/><text class="s" x="204" y="83" text-anchor="middle">act</text><rect class="bx" x="246" y="34" width="60" height="26" rx="4"/><text class="s" x="276" y="52" text-anchor="middle">L4</text><rect class="bxa" x="254" y="68" width="44" height="20" rx="3"/><text class="s" x="276" y="83" text-anchor="middle">act</text><rect class="bx" x="318" y="34" width="60" height="26" rx="4"/><text class="s" x="348" y="52" text-anchor="middle">L5</text><rect class="bxa" x="326" y="68" width="44" height="20" rx="3"/><text class="s" x="348" y="83" text-anchor="middle">act</text><rect class="bx" x="390" y="34" width="60" height="26" rx="4"/><text class="s" x="420" y="52" text-anchor="middle">L6</text><rect class="bxa" x="398" y="68" width="44" height="20" rx="3"/><text class="s" x="420" y="83" text-anchor="middle">act</text>
<text class="s m" x="20" y="112">memory grows with layers: O(N)</text>
<text class="h" x="20" y="146">Checkpointing: store block inputs</text>
<rect class="gr dash" x="24" y="152" width="208" height="66" rx="6"/>
<rect class="gr dash" x="240" y="152" width="208" height="66" rx="6"/>
<text class="s m" x="128" y="236" text-anchor="middle">block1</text>
<text class="s m" x="344" y="236" text-anchor="middle">block2</text>
<rect class="bx" x="30" y="158" width="60" height="26" rx="4"/><text class="s" x="60" y="176" text-anchor="middle">L1</text><rect class="bxo" x="38" y="192" width="44" height="20" rx="3"/><text class="s" x="60" y="207" text-anchor="middle">in</text><rect class="bx" x="102" y="158" width="60" height="26" rx="4"/><text class="s" x="132" y="176" text-anchor="middle">L2</text><rect class="bx dash" x="110" y="192" width="44" height="20" rx="3"/><text class="s m" x="132" y="207" text-anchor="middle">redo</text><rect class="bx" x="174" y="158" width="60" height="26" rx="4"/><text class="s" x="204" y="176" text-anchor="middle">L3</text><rect class="bx dash" x="182" y="192" width="44" height="20" rx="3"/><text class="s m" x="204" y="207" text-anchor="middle">redo</text><rect class="bx" x="246" y="158" width="60" height="26" rx="4"/><text class="s" x="276" y="176" text-anchor="middle">L4</text><rect class="bxo" x="254" y="192" width="44" height="20" rx="3"/><text class="s" x="276" y="207" text-anchor="middle">in</text><rect class="bx" x="318" y="158" width="60" height="26" rx="4"/><text class="s" x="348" y="176" text-anchor="middle">L5</text><rect class="bx dash" x="326" y="192" width="44" height="20" rx="3"/><text class="s m" x="348" y="207" text-anchor="middle">redo</text><rect class="bx" x="390" y="158" width="60" height="26" rx="4"/><text class="s" x="420" y="176" text-anchor="middle">L6</text><rect class="bx dash" x="398" y="192" width="44" height="20" rx="3"/><text class="s m" x="420" y="207" text-anchor="middle">redo</text>
<text class="s wa" x="20" y="262">backward re-runs each block: +1 forward pass</text>
</svg>
<figcaption>Checkpointing keeps only each block's input and rebuilds the rest during backward: less memory, one extra forward.</figcaption>
</figure>

Checkpointing payoff depends on ratio of memory savings to compute overhead. For transformers with many identical blocks, usually worth it. For models with lightweight layers, recomputation overhead may not justify memory savings.

One critical requirement: checkpointed function must be deterministic. If it contains dropout with different random seed during recomputation, gradients go wrong. PyTorch handles this by saving and restoring RNG state, but custom stochastic operations need explicit care.

## torch.compile: The JIT That Actually Works

PyTorch 2.0 introduced `torch.compile`. After years of abandoned JIT attempts, skepticism made sense. But `torch.compile` is different. It works on real code, and speedups are meaningful.

```python
model = SentimentClassifier().to(device)
model = torch.compile(model)               # one line — that's it
```

Under hood, three systems work together. **TorchDynamo** hooks into Python interpreter at bytecode level, watches model forward pass, and captures PyTorch operations into FX graph — clean intermediate representation. **TorchInductor**, compiler backend, takes FX graph and generates optimized machine code: fusing operations, cutting memory round-trips, and generating custom Triton kernels for GPU (or C++ for CPU). Compiled code gets cached, so future calls skip compilation step.

When Dynamo hits Python code it cannot trace — dynamic control flow, calls to non-PyTorch libraries — it creates **graph break**. Code on one side runs compiled, break itself runs in eager mode, and code after break gets compiled separately. This fallback is why `torch.compile` works on real models where TorchScript choked.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="torch.compile pipeline: Python forward, TorchDynamo reads bytecode, FX graph, TorchInductor fuses ops, then Triton kernels for GPU or C++ for CPU. With a graph break, code runs as compiled graph 1, then eager Python, then compiled graph 2."><title>torch.compile pipeline: Python forward, TorchDynamo reads bytecode, FX graph, TorchInductor fuses ops, then Triton kernels for GPU or C++ for CPU. With a graph break, code runs as compiled graph 1, then eager Python, then compiled graph 2.</title><desc>Dynamo captures a graph and Inductor turns it into fused kernels; code it cannot trace runs eagerly between two compiled pieces.</desc>
<defs><marker id="b0803f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="140" y="22" text-anchor="middle">torch.compile</text>
<rect class="bxa" x="30" y="34" width="220" height="32" rx="6"/><text class="s" x="140.0" y="55" text-anchor="middle">forward() in Python</text>
<path class="ln" d="M140,66 V84" marker-end="url(#b0803f)"/>
<rect class="bx" x="30" y="86" width="220" height="32" rx="6"/><text class="s" x="140.0" y="107" text-anchor="middle">TorchDynamo: reads bytecode</text>
<path class="ln" d="M140,118 V136" marker-end="url(#b0803f)"/>
<rect class="bx" x="30" y="138" width="220" height="32" rx="6"/><text class="s" x="140.0" y="159" text-anchor="middle">FX graph</text>
<path class="ln" d="M140,170 V188" marker-end="url(#b0803f)"/>
<rect class="bx" x="30" y="190" width="220" height="32" rx="6"/><text class="s" x="140.0" y="211" text-anchor="middle">TorchInductor: fuses ops</text>
<path class="ln" d="M100,222 L84,240" marker-end="url(#b0803f)"/>
<path class="ln" d="M180,222 L196,240" marker-end="url(#b0803f)"/>
<rect class="bxo" x="30" y="242" width="105" height="32" rx="6"/><text class="s" x="82.5" y="263" text-anchor="middle">Triton (GPU)</text>
<rect class="bxo" x="145" y="242" width="105" height="32" rx="6"/><text class="s" x="197.5" y="263" text-anchor="middle">C++ (CPU)</text>
<text class="s m" x="140" y="292" text-anchor="middle">compiled code is cached</text>
<line class="gr" x1="275" y1="10" x2="275" y2="290"/>
<text class="h" x="380" y="22" text-anchor="middle">with a graph break</text>
<rect class="bxa" x="295" y="86" width="170" height="32" rx="6"/><text class="s" x="380.0" y="107" text-anchor="middle">graph 1: compiled</text>
<path class="ln" d="M380,118 V136" marker-end="url(#b0803f)"/>
<rect class="bxw" x="295" y="138" width="170" height="32" rx="6"/><text class="s" x="380.0" y="159" text-anchor="middle">eager: untraceable</text>
<path class="ln" d="M380,170 V188" marker-end="url(#b0803f)"/>
<rect class="bxa" x="295" y="190" width="170" height="32" rx="6"/><text class="s" x="380.0" y="211" text-anchor="middle">graph 2: compiled</text>
<text class="s m" x="380" y="60" text-anchor="middle">Dynamo splits the code</text>
<text class="s ok" x="380" y="250" text-anchor="middle">keeps running,</text>
<text class="s ok" x="380" y="268" text-anchor="middle">no crash</text>
</svg>
<figcaption>Dynamo captures a graph and Inductor turns it into fused kernels; code it cannot trace runs eagerly between two compiled pieces.</figcaption>
</figure>

Three compilation modes matter:

```python
torch.compile(model, mode='default')          # safe, moderate speedup
torch.compile(model, mode='reduce-overhead')  # uses CUDA graphs — lower launch overhead
torch.compile(model, mode='max-autotune')     # benchmarks multiple kernel variants — slowest compile, fastest run
```

Typical speedups range from 15-40%, depending on model architecture and how memory-bound operations are. First forward pass is slow because compilation happens. Later calls run at compiled speed. In training, first batch of each epoch may be slow, but rest fly.

## Distributed Training: DDP and FSDP

When one GPU is not enough — dataset is massive or model takes days to converge — you need distributed training. PyTorch offers two main strategies: **DistributedDataParallel (DDP)** for data parallelism, and **FullyShardedDataParallel (FSDP)** when model itself does not fit on one GPU.

DDP is workhorse. Each GPU gets full copy of model and different slice of data. After each backward pass, DDP synchronizes gradients across GPUs with **all-reduce** — usually ring all-reduce via NCCL, where each GPU talks only to two neighbors and passes gradient chunks in N-1 steps for N GPUs. Clever part: DDP overlaps communication with backward pass. It groups gradients into **buckets**, and as soon as bucket gradients are ready, all-reduce starts while rest of backward continues. GPU computes and communicates at same time.

```python
import os
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group(backend='nccl')
local_rank = int(os.environ['LOCAL_RANK'])
model = SentimentClassifier().to(local_rank)
model = DDP(model, device_ids=[local_rank])

# Training loop is almost identical — DDP handles gradient sync
# Launch with: torchrun --nproc_per_node=4 train.py
```

FSDP goes further. Instead of replicating full model on each GPU, it **shards** parameters, gradients, and optimizer states across GPUs. Each GPU holds only fraction of model. During forward, it gathers needed parameters from other GPUs, computes, then releases them. This is PyTorch equivalent of DeepSpeed's ZeRO-3. It enables training models far larger than one GPU's memory.

Tradeoff: DDP is simpler, more mature, and faster for models that fit in GPU memory. FSDP has more communication overhead but unlocks models that otherwise cannot train. If model fits on one GPU, use DDP. If not, use FSDP.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Four GPUs. With DDP each GPU holds full params, grads and optimizer state, and gradients are all-reduced. With FSDP each GPU holds only a quarter shard of each, and gathers params when it needs them."><title>Four GPUs. With DDP each GPU holds full params, grads and optimizer state, and gradients are all-reduced. With FSDP each GPU holds only a quarter shard of each, and gathers params when it needs them.</title><desc>DDP copies the whole model state to every GPU; FSDP shards params, grads and optimizer state so each GPU keeps a quarter.</desc>
<defs><marker id="b0803g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">DDP: full copy on every GPU</text>
<rect class="bx" x="30" y="32" width="96" height="66" rx="6"/><rect class="bxa" x="36" y="38" width="84" height="16"/><text class="s" x="78" y="50" text-anchor="middle">params</text><rect class="bxa" x="36" y="58" width="84" height="16"/><text class="s" x="78" y="70" text-anchor="middle">grads</text><rect class="bxa" x="36" y="78" width="84" height="16"/><text class="s" x="78" y="90" text-anchor="middle">optim</text><text class="s m" x="78" y="114" text-anchor="middle">GPU 0</text><rect class="bx" x="142" y="32" width="96" height="66" rx="6"/><rect class="bxa" x="148" y="38" width="84" height="16"/><text class="s" x="190" y="50" text-anchor="middle">params</text><rect class="bxa" x="148" y="58" width="84" height="16"/><text class="s" x="190" y="70" text-anchor="middle">grads</text><rect class="bxa" x="148" y="78" width="84" height="16"/><text class="s" x="190" y="90" text-anchor="middle">optim</text><text class="s m" x="190" y="114" text-anchor="middle">GPU 1</text><rect class="bx" x="254" y="32" width="96" height="66" rx="6"/><rect class="bxa" x="260" y="38" width="84" height="16"/><text class="s" x="302" y="50" text-anchor="middle">params</text><rect class="bxa" x="260" y="58" width="84" height="16"/><text class="s" x="302" y="70" text-anchor="middle">grads</text><rect class="bxa" x="260" y="78" width="84" height="16"/><text class="s" x="302" y="90" text-anchor="middle">optim</text><text class="s m" x="302" y="114" text-anchor="middle">GPU 2</text><rect class="bx" x="366" y="32" width="96" height="66" rx="6"/><rect class="bxa" x="372" y="38" width="84" height="16"/><text class="s" x="414" y="50" text-anchor="middle">params</text><rect class="bxa" x="372" y="58" width="84" height="16"/><text class="s" x="414" y="70" text-anchor="middle">grads</text><rect class="bxa" x="372" y="78" width="84" height="16"/><text class="s" x="414" y="90" text-anchor="middle">optim</text><text class="s m" x="414" y="114" text-anchor="middle">GPU 3</text>
<path class="la" d="M80,126 H400" marker-start="url(#b0803g)" marker-end="url(#b0803g)"/>
<text class="s ac" x="240" y="144" text-anchor="middle">all-reduce gradients</text>
<text class="h" x="20" y="176">FSDP: each GPU holds 1/4</text>
<text class="s m" x="460" y="176" text-anchor="end">same rows as above</text>
<rect class="bx" x="30" y="186" width="96" height="66" rx="6"/><rect class="gr dash" x="36" y="192" width="84" height="16"/><rect class="bxa" x="36" y="192" width="21" height="16"/><rect class="gr dash" x="36" y="212" width="84" height="16"/><rect class="bxa" x="36" y="212" width="21" height="16"/><rect class="gr dash" x="36" y="232" width="84" height="16"/><rect class="bxa" x="36" y="232" width="21" height="16"/><text class="s m" x="78" y="268" text-anchor="middle">GPU 0</text><rect class="bx" x="142" y="186" width="96" height="66" rx="6"/><rect class="gr dash" x="148" y="192" width="84" height="16"/><rect class="bxa" x="169" y="192" width="21" height="16"/><rect class="gr dash" x="148" y="212" width="84" height="16"/><rect class="bxa" x="169" y="212" width="21" height="16"/><rect class="gr dash" x="148" y="232" width="84" height="16"/><rect class="bxa" x="169" y="232" width="21" height="16"/><text class="s m" x="190" y="268" text-anchor="middle">GPU 1</text><rect class="bx" x="254" y="186" width="96" height="66" rx="6"/><rect class="gr dash" x="260" y="192" width="84" height="16"/><rect class="bxa" x="302" y="192" width="21" height="16"/><rect class="gr dash" x="260" y="212" width="84" height="16"/><rect class="bxa" x="302" y="212" width="21" height="16"/><rect class="gr dash" x="260" y="232" width="84" height="16"/><rect class="bxa" x="302" y="232" width="21" height="16"/><text class="s m" x="302" y="268" text-anchor="middle">GPU 2</text><rect class="bx" x="366" y="186" width="96" height="66" rx="6"/><rect class="gr dash" x="372" y="192" width="84" height="16"/><rect class="bxa" x="435" y="192" width="21" height="16"/><rect class="gr dash" x="372" y="212" width="84" height="16"/><rect class="bxa" x="435" y="212" width="21" height="16"/><rect class="gr dash" x="372" y="232" width="84" height="16"/><rect class="bxa" x="435" y="232" width="21" height="16"/><text class="s m" x="414" y="268" text-anchor="middle">GPU 3</text>
<text class="s m" x="20" y="292">gather params for a layer, compute, free them</text>
</svg>
<figcaption>DDP copies the whole model state to every GPU; FSDP shards params, grads and optimizer state so each GPU keeps a quarter.</figcaption>
</figure>

## The Gotchas That Will Eat Your Afternoon

These come from repeated debugging. Each one is real bug that does not crash. It silently degrades results.

**Forgetting** `optimizer.zero_grad()` — Gradients pile up across batches. Loss appears to converge. Model performance plateaus far below where it should. Nothing crashes. You blame learning rate, architecture, or data.

**Forgetting** `model.eval()` **during inference** — Dropout still randomly kills neurons. BatchNorm uses noisy per-batch statistics instead of smooth running averages. Eval metrics look worse than they should and vary between runs. You think model is bad. Maybe not.

**The** `.to(device)` **asymmetry** — Writing `tensor.to('cuda')` without `tensor = tensor.to('cuda')` does nothing. Tensor stays on CPU. Next line throws device mismatch. Modules are in-place; tensors are not.

**Storing** `loss` **instead of** `loss.item()` **for logging** — Append loss tensor to list and you keep whole computation graph alive. Memory usage grows linearly with training steps. Eventually process gets OOM-killed and you blame model size. Fix: `loss.item()` extracts Python float and severs graph.

**In-place operations breaking autograd** — Operations like `relu_()` or `tensor[0] = value` modify tensors in-place. If autograd saved that tensor for backward and you modify it later, PyTorch throws "one of the variables needed for gradient computation has been modified by an inplace operation." Error message is confusing because in-place op may be far from where autograd saved tensor. Avoid in-place ops during training unless you know they are safe.

`.detach()` **vs** `.data` — Both sever tensor from graph, but `.data` is dangerous: it returns view that shares storage with original and bypasses autograd safety checks. Modify result and you can silently corrupt gradients. Use `.detach()`. Safer choice.

**CrossEntropyLoss with softmax'd inputs** — `nn.CrossEntropyLoss` expects raw logits. It applies log-softmax internally. If model already applies softmax in `forward()`, you compute softmax twice — once explicitly and once inside loss. Gradients go wrong and model converges to worse solution. Return raw logits from `forward()`. Always.

## Putting It All Together

Here is complete, production-grade training script — tiny sentiment classifier grown up. It combines patterns from this section: training loop, DataLoader, device management, mixed precision, gradient clipping, checkpointing, and evaluation.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.amp import GradScaler, autocast

# ── Setup ──────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

X_train = torch.randn(1000, 4)
y_train = torch.randint(0, 2, (1000,))
X_val = torch.randn(200, 4)
y_val = torch.randint(0, 2, (200,))

train_loader = DataLoader(TensorDataset(X_train, y_train),
    batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(TensorDataset(X_val, y_val),
    batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

# ── Model ──────────────────────────────────────────────────
model = SentimentClassifier(input_dim=4, hidden_dim=64, num_classes=2)
model = model.to(device)
# model = torch.compile(model)  # uncomment for PyTorch 2.0+ speedup

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
scaler = GradScaler('cuda', enabled=(device.type == 'cuda'))

# ── Training ───────────────────────────────────────────────
best_val_loss = float('inf')

for epoch in range(20):
    model.train()
    train_loss = 0.0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)

        with autocast('cuda', enabled=(device.type == 'cuda')):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item() * inputs.size(0)

    scheduler.step()

    # ── Validation ─────────────────────────────────────────
    model.eval()
    val_loss, correct = 0.0, 0
    with torch.inference_mode():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            val_loss += criterion(outputs, targets).item() * inputs.size(0)
            correct += (outputs.argmax(1) == targets).sum().item()

    avg_train = train_loss / len(train_loader.dataset)
    avg_val = val_loss / len(val_loader.dataset)
    val_acc = correct / len(val_loader.dataset)

    print(f"Epoch {epoch+1:>2}/20  Train: {avg_train:.4f}  "
          f"Val: {avg_val:.4f}  Acc: {val_acc:.1%}")

    if avg_val < best_val_loss:
        best_val_loss = avg_val
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'val_loss': avg_val,
        }, 'best_model.pt')
```

We started with three hardcoded tensors and five-line loop. We learned how autograd records computation graph like tape recorder, then erases tape during backward. We built canonical training loop and saw why each of its seven lines exists. We saw how DataLoader orchestrates parallel workers, pinned memory, and prefetching to keep GPU fed. We opened `nn.Module` and found hidden `__setattr__` that auto-registers parameters. Then patterns that make real training fast: mixed precision, gradient accumulation, checkpointing, compilation, and distribution.

Next time you stare at PyTorch training script — hundred lines or ten thousand — goal is simple: read each line and know what it does, what it costs, and what breaks if you remove it. That is difference between using framework and understanding it.

## Recall
1. What happens to the computation graph after `.backward()`, and why must you call `zero_grad()`?
2. Why is a plain Python list of layers a trap inside `nn.Module`?
3. What is the asymmetry of `.to(device)` between modules and tensors?
4. Which two independent switches does correct inference need?
5. What does GradScaler do, and why is it often not needed with bfloat16?

<details><summary>Answers</summary>

1. The graph is destroyed and its memory is freed (a second `.backward()` raises an error without `retain_graph=True`). Gradients accumulate by default, so without `zero_grad()` each step adds onto earlier gradients.
2. `nn.Module` registers layers through `__setattr__`; a plain list bypasses it, so `model.parameters()` does not see those layers and the optimizer never updates them. Use `nn.ModuleList`.
3. For modules, `.to(device)` moves parameters and buffers in place and returns `self`. For tensors, it returns a new tensor; without reassignment the original stays where it was.
4. `model.eval()` (changes dropout and BatchNorm behavior) and `torch.inference_mode()` (disables gradient tracking).
5. It multiplies the loss by a large factor before backward so small float16 gradients do not underflow, unscales before the step, and skips the step on inf/NaN. bfloat16 has the same exponent range as float32, so underflow is much less likely.

</details>

## Related on BackpropBytes
- [087 — PyTorch DataLoader — How Your Training Loop Actually Loads Data](../topics/087-pytorch-dataloader-how-your-training-loop-actually-loads-data.html)
- [Applied: feeding the training loop](../learn/19-applied-feeding-the-training-loop.html)
- [045 — Context Managers — PyTorch's Train, Eval, and No-Grad](../topics/045-context-managers-pytorchs-train-eval-and-no-grad.html)
- [054 — Inheritance: When the Framework Says So](../topics/054-inheritance-when-the-framework-says-so.html)
- [076 — Multiprocessing and separate GILs](../topics/076-multiprocessing-and-separate-gils.html)
- [126 — FP32 → FP16 mixed precision (2017) — loss scaling needed for FP16's narrow range](../topics/126-fp16-mixed-precision-loss-scaling.html)
