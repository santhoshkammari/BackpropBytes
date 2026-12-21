# Training Debugging & Stability

*Production-Critical Interview Favorite*

## Idea
Most training failures are bugs, not bad hyperparameters. Follow a system (data, loss, gradients, architecture) and use simple checks like the single-batch overfit test before you tune anything.

## Picture
```mermaid
flowchart TD
    accTitle: Training Debugging & Stability
    accDescr: Flowchart: Training goes bad; Single-batch overfit test; Step 1: inspect data pipeline; Step 2: initial loss = log(C)?; Step 3: LR finder; Step 4: gradient health checks; ...
  A["Training goes bad"] --> B["Single-batch overfit test"]
  B -->|"fails"| C["Step 1: inspect data pipeline"]
  C --> D["Step 2: initial loss = log(C)?"]
  D --> E["Step 3: LR finder"]
  E --> F["Step 4: gradient health checks"]
  F --> G["Step 5: architecture bugs<br/>double softmax"]
  G --> H["Step 6: detect_anomaly()"]
  B -->|"passes"| I["Monitor: loss per batch,<br/>grad norm, LR"]
  I --> J["Read loss curves"]
  I --> K["NaN: epsilon guards, GradScaler, clipping"]
```

Deep network training = 10% architecture, 90% debugging insane loss. Section covers toolkit for training failures: loss landscape geometry for *why* optimization hurts, single-batch overfit test catching 80% of bugs, debugging flow from data to gradients, NaN fights, reading loss curves like EKGs, reproducibility rituals, monitoring, silent bugs that throw no errors but wreck model, gradient clipping, and weight initialization. We use sentiment classifier on movie reviews, break it many ways, then fix it.

## The Landscape You're Navigating

Before debugging, understand terrain. Training neural network means searching good parameters — weights and biases — that minimize loss function. Loss function defines surface over parameter space. For network with *n* parameters, surface lives in *n+1* dimensions: *n* for parameters, one for loss. Our sentiment classifier might have 5 million parameters. So we navigate 5,000,001-dimensional space. Spatial intuition dies fast.

Big trap for me: imagining loss landscapes as bumpy 2D mountains. That picture breaks in high-dimensional space. In two dimensions, saddle point is rare mountain pass. In millions of dimensions, saddle points are *everywhere*. They vastly outnumber local minima.

### Saddle Points Dominate (And That's Good News)

Dauphin et al. (2014) formalized suspicion many practitioners had: in high-dimensional non-convex optimization, critical points are mostly **saddle points**, not local minima. Critical point means gradient is zero. Local minimum curves upward in *every* direction. Saddle point curves up in some directions, down in others.

Probabilistic view helps. At random critical point in *n*-dimensional space, each direction has roughly 50% chance of curving up or down. True local minimum needs *all n* directions curving up. Chance is roughly 2^(-n). For 5-million-parameter network, chance is astronomically small. So critical points almost always have escape routes where loss drops.

Good news. SGD rarely gets "trapped" in local minima like early neural-net fear said. Real problem at saddle points: gradients get small, training slows. Momentum optimizers like Adam help because velocity carries through low-gradient saddle region.

### Sharp vs Flat Minima: Not All Solutions Are Equal

Low-loss regions do not generalize equally. Keskar et al. (2017) showed **sharp minima** — regions where loss changes fast when weights move — usually generalize poorly. **Flat minima** — regions where weights can wiggle and loss barely moves — usually generalize well. Intuition: sharp minimum is fragile. Training data lines up in one specific way, then small distribution shift throws solution out of valley. Flat minimum is robust. Small perturbations do little, so solution captures something more fundamental in data.

Batch size connects here. Small-batch SGD adds noise to gradient estimates. Noise acts like implicit regularizer: pushes optimizer away from sharp minima, because noisy updates overshoot and escape, and toward flat minima, because noise cannot kick model out. Large-batch training gives more precise gradients, so optimizer settles into narrow valley it finds. Reason naive large-batch scaling often hurts generalization: gradient-noise regularization disappears.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="A loss curve with a narrow sharp valley and a wide flat valley. The test loss curve is the same curve shifted a little. At the sharp minimum the test loss is high; at the flat minimum it barely changes."><title>A loss curve with a narrow sharp valley and a wide flat valley. The test loss curve is the same curve shifted a little. At the sharp minimum the test loss is high; at the flat minimum it barely changes.</title><desc>The same small shift in the data moves the sharp minimum far up the wall but leaves the flat minimum low.</desc>
<path class="ln" d="M40,26 V210 H460"/>
<text class="s m" x="46" y="22">loss</text>
<text class="s m" x="460" y="228" text-anchor="end">weights →</text>
<path class="ln dash" d="M50.0,70.0 L52.0,70.0 L54.0,70.0 L56.0,70.0 L58.0,70.0 L60.0,70.0 L62.0,70.0 L64.0,70.0 L66.0,70.0 L68.0,70.0 L70.0,70.0 L72.0,70.0 L74.0,70.0 L76.0,70.0 L78.0,70.0 L80.0,70.0 L82.0,70.0 L84.0,70.0 L86.0,70.0 L88.0,70.0 L90.0,70.0 L92.0,70.0 L94.0,70.0 L96.0,70.0 L98.0,70.0 L100.0,70.0 L102.0,70.0 L104.0,70.0 L106.0,70.0 L108.0,70.0 L110.0,70.0 L112.0,70.0 L114.0,70.0 L116.0,70.1 L118.0,70.2 L120.0,70.5 L122.0,71.1 L124.0,72.2 L126.0,74.2 L128.0,77.5 L130.0,82.6 L132.0,90.3 L134.0,100.8 L136.0,114.1 L138.0,129.9 L140.0,146.9 L142.0,163.5 L144.0,177.4 L146.0,186.7 L148.0,190.0 L150.0,186.7 L152.0,177.4 L154.0,163.5 L156.0,146.9 L158.0,129.9 L160.0,114.1 L162.0,100.8 L164.0,90.3 L166.0,82.6 L168.0,77.5 L170.0,74.2 L172.0,72.2 L174.0,71.1 L176.0,70.5 L178.0,70.2 L180.0,70.1 L182.0,70.0 L184.0,70.0 L186.0,70.0 L188.0,70.0 L190.0,70.0 L192.0,70.0 L194.0,70.0 L196.0,70.0 L198.0,70.0 L200.0,70.0 L202.0,70.0 L204.0,70.0 L206.0,70.0 L208.0,70.0 L210.0,70.0 L212.0,70.0 L214.0,70.0 L216.0,70.0 L218.0,70.0 L220.0,70.0 L222.0,70.0 L224.0,70.0 L226.0,70.0 L228.0,70.0 L230.0,70.0 L232.0,70.0 L234.0,70.0 L236.0,70.0 L238.0,70.0 L240.0,70.0 L242.0,70.0 L244.0,70.0 L246.0,70.0 L248.0,70.0 L250.0,70.0 L252.0,70.0 L254.0,70.0 L256.0,70.0 L258.0,70.0 L260.0,70.0 L262.0,70.0 L264.0,70.0 L266.0,70.0 L268.0,70.1 L270.0,70.2 L272.0,70.3 L274.0,70.5 L276.0,70.9 L278.0,71.4 L280.0,72.1 L282.0,73.1 L284.0,74.5 L286.0,76.4 L288.0,78.7 L290.0,81.6 L292.0,85.1 L294.0,89.2 L296.0,93.9 L298.0,99.1 L300.0,104.8 L302.0,111.0 L304.0,117.4 L306.0,124.0 L308.0,130.6 L310.0,137.2 L312.0,143.6 L314.0,149.7 L316.0,155.4 L318.0,160.7 L320.0,165.5 L322.0,169.9 L324.0,173.7 L326.0,177.0 L328.0,179.8 L330.0,182.2 L332.0,184.2 L334.0,185.7 L336.0,187.0 L338.0,187.9 L340.0,188.6 L342.0,189.1 L344.0,189.5 L346.0,189.7 L348.0,189.9 L350.0,189.9 L352.0,190.0 L354.0,190.0 L356.0,190.0 L358.0,190.0 L360.0,190.0 L362.0,190.0 L364.0,190.0 L366.0,189.9 L368.0,189.9 L370.0,189.7 L372.0,189.5 L374.0,189.1 L376.0,188.6 L378.0,187.9 L380.0,187.0 L382.0,185.7 L384.0,184.2 L386.0,182.2 L388.0,179.8 L390.0,177.0 L392.0,173.7 L394.0,169.9 L396.0,165.5 L398.0,160.7 L400.0,155.4 L402.0,149.7 L404.0,143.6 L406.0,137.2 L408.0,130.6 L410.0,124.0 L412.0,117.4 L414.0,111.0 L416.0,104.8 L418.0,99.1 L420.0,93.9 L422.0,89.2 L424.0,85.1 L426.0,81.6 L428.0,78.7 L430.0,76.4 L432.0,74.5 L434.0,73.1 L436.0,72.1 L438.0,71.4 L440.0,70.9 L442.0,70.5 L444.0,70.3 L446.0,70.2 L448.0,70.1 L450.0,70.0"/>
<path class="la" d="M50.0,70.0 L52.0,70.0 L54.0,70.0 L56.0,70.0 L58.0,70.0 L60.0,70.0 L62.0,70.0 L64.0,70.0 L66.0,70.0 L68.0,70.0 L70.0,70.0 L72.0,70.0 L74.0,70.0 L76.0,70.0 L78.0,70.0 L80.0,70.0 L82.0,70.0 L84.0,70.0 L86.0,70.0 L88.0,70.0 L90.0,70.0 L92.0,70.0 L94.0,70.0 L96.0,70.0 L98.0,70.1 L100.0,70.2 L102.0,70.5 L104.0,71.1 L106.0,72.2 L108.0,74.2 L110.0,77.5 L112.0,82.6 L114.0,90.3 L116.0,100.8 L118.0,114.1 L120.0,129.9 L122.0,146.9 L124.0,163.5 L126.0,177.4 L128.0,186.7 L130.0,190.0 L132.0,186.7 L134.0,177.4 L136.0,163.5 L138.0,146.9 L140.0,129.9 L142.0,114.1 L144.0,100.8 L146.0,90.3 L148.0,82.6 L150.0,77.5 L152.0,74.2 L154.0,72.2 L156.0,71.1 L158.0,70.5 L160.0,70.2 L162.0,70.1 L164.0,70.0 L166.0,70.0 L168.0,70.0 L170.0,70.0 L172.0,70.0 L174.0,70.0 L176.0,70.0 L178.0,70.0 L180.0,70.0 L182.0,70.0 L184.0,70.0 L186.0,70.0 L188.0,70.0 L190.0,70.0 L192.0,70.0 L194.0,70.0 L196.0,70.0 L198.0,70.0 L200.0,70.0 L202.0,70.0 L204.0,70.0 L206.0,70.0 L208.0,70.0 L210.0,70.0 L212.0,70.0 L214.0,70.0 L216.0,70.0 L218.0,70.0 L220.0,70.0 L222.0,70.0 L224.0,70.0 L226.0,70.0 L228.0,70.0 L230.0,70.0 L232.0,70.0 L234.0,70.0 L236.0,70.0 L238.0,70.0 L240.0,70.0 L242.0,70.0 L244.0,70.0 L246.0,70.0 L248.0,70.0 L250.0,70.1 L252.0,70.2 L254.0,70.3 L256.0,70.5 L258.0,70.9 L260.0,71.4 L262.0,72.1 L264.0,73.1 L266.0,74.5 L268.0,76.4 L270.0,78.7 L272.0,81.6 L274.0,85.1 L276.0,89.2 L278.0,93.9 L280.0,99.1 L282.0,104.8 L284.0,111.0 L286.0,117.4 L288.0,124.0 L290.0,130.6 L292.0,137.2 L294.0,143.6 L296.0,149.7 L298.0,155.4 L300.0,160.7 L302.0,165.5 L304.0,169.9 L306.0,173.7 L308.0,177.0 L310.0,179.8 L312.0,182.2 L314.0,184.2 L316.0,185.7 L318.0,187.0 L320.0,187.9 L322.0,188.6 L324.0,189.1 L326.0,189.5 L328.0,189.7 L330.0,189.9 L332.0,189.9 L334.0,190.0 L336.0,190.0 L338.0,190.0 L340.0,190.0 L342.0,190.0 L344.0,190.0 L346.0,190.0 L348.0,189.9 L350.0,189.9 L352.0,189.7 L354.0,189.5 L356.0,189.1 L358.0,188.6 L360.0,187.9 L362.0,187.0 L364.0,185.7 L366.0,184.2 L368.0,182.2 L370.0,179.8 L372.0,177.0 L374.0,173.7 L376.0,169.9 L378.0,165.5 L380.0,160.7 L382.0,155.4 L384.0,149.7 L386.0,143.6 L388.0,137.2 L390.0,130.6 L392.0,124.0 L394.0,117.4 L396.0,111.0 L398.0,104.8 L400.0,99.1 L402.0,93.9 L404.0,89.2 L406.0,85.1 L408.0,81.6 L410.0,78.7 L412.0,76.4 L414.0,74.5 L416.0,73.1 L418.0,72.1 L420.0,71.4 L422.0,70.9 L424.0,70.5 L426.0,70.3 L428.0,70.2 L430.0,70.1 L432.0,70.0 L434.0,70.0 L436.0,70.0 L438.0,70.0 L440.0,70.0 L442.0,70.0 L444.0,70.0 L446.0,70.0 L448.0,70.0 L450.0,70.0"/>
<circle class="fa" cx="130" cy="190" r="4"/><circle class="fa" cx="340" cy="190" r="4"/>
<path class="lw" d="M130,186 V88"/>
<circle class="fw" cx="130" cy="84" r="4"/>
<text class="s wa" x="130" y="50" text-anchor="middle">sharp: test loss jumps</text>
<text class="s ok" x="340" y="50" text-anchor="middle">flat: barely moves</text>
<path class="la" d="M40,246 H70"/><text class="s" x="76" y="250">train loss</text>
<path class="ln dash" d="M200,246 H230"/><text class="s" x="236" y="250">test loss (shifted data)</text>
</svg>
<figcaption>The same small shift in the data moves the sharp minimum far up the wall but leaves the flat minimum low.</figcaption>
</figure>

### Skip Connections Reshape the Landscape

Li et al. (2018) visualized loss landscapes and got striking result. Plain deep network like VGG has chaotic surface — sharp peaks, narrow valleys, big flat regions with useless gradients. Add skip connections, as in ResNet, and landscape gets much smoother. Almost convex-looking. Broad smooth valleys lead to good minima.

Reason ResNets train easier than similar-depth VGGs. Skip connections not merely "better" architecture in abstract sense. They reshape optimization problem and make landscape easier. If deep network will not train, adding skip connections is not hack. It is fundamental improvement to loss-surface geometry.

### Mode Connectivity

Wild result. Garipov et al. (2018) showed independently trained neural networks — same architecture, same data, different random seeds — reach solutions connected by simple low-loss paths in parameter space. Train model A and model B from different initializations, then find smooth curve connecting them while loss stays low. Good solutions are not isolated pockets. More like connected manifold. Debugging takeaway: many good solutions exist, and optimizer can find them from many starts.

### SAM: Explicitly Seeking Flat Minima

If flat minima generalize better, optimize flatness directly. **Sharpness-Aware Minimization** (SAM), from Foret et al. (2021), does that. Instead of minimizing loss at current point, SAM minimizes worst-case loss in small neighborhood around current point. Two steps: compute gradient, step in direction that *maximizes* loss to find worst neighbor, then compute gradient *at worst neighbor* and step to minimize it. Effect: SAM avoids parameters with low loss at exact point but high loss nearby — definition of sharp minimum.

```python
# SAM optimizer — simplified core logic
# Standard optimizers minimize L(w). SAM minimizes max_{||e||<=rho} L(w + e)

class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05):
        defaults = dict(rho=rho)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups)

    @torch.no_grad()
    def first_step(self):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                # Save current weights, then perturb toward steepest ascent
                self.state[p]["old_p"] = p.data.clone()
                e_w = p.grad * scale
                p.add_(e_w)  # climb to worst neighbor

    @torch.no_grad()
    def second_step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]  # restore original weights
        self.base_optimizer.step()  # step using gradient at perturbed point

    def _grad_norm(self):
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2)
                for group in self.param_groups
                for p in group["params"] if p.grad is not None
            ]),
            p=2
        )
        return norm
```

Cost: roughly 2x standard training, because each step needs two forward-backward passes. Benefit: better generalization, especially near overfitting edge. For our sentiment classifier, SAM might add 0.5-1% test accuracy. Not revolution. Still useful in competitive settings.

### Learning Rate Warmup: Why Starting High Is Dangerous

At initialization, weights are random. Loss landscape at random point is chaotic — gradients large, directions mostly arbitrary. Start with high learning rate, and those noisy gradients fling model into worse regions. Loss spikes. Gradients grow more. Death spiral. Often ends in NaN. **Learning rate warmup** starts tiny and increases over first few hundred or thousand steps. Network gets time to reach more structured region where gradients carry real signal before steps get large. Especially critical for transformers and architectures without skip connections.

#### 💡 Key Insight

Loss landscape not fixed fate. Architecture choices like skip connections, optimizer choices like SAM or momentum, and hyperparameters like small batch or warmup all reshape effective landscape. Debugging stubborn network often means making landscape easier, not searching bad landscape harder.

## The Single-Batch Overfit Test: Your First Debugging Move

Andrej Karpathy called this "most important debugging test in deep learning." Fair. It is like segfault check in systems programming. Before tuning hyperparameters, regularization, or data augmentation, verify model can memorize one batch. If it cannot, problem is fundamental *bug* — not hyperparameters, not capacity.

Test is simple. Grab one batch from training set. Feed same batch to model for 500-1000 steps with reasonable learning rate; 1e-3 for Adam usually works. Loss should drop steadily toward zero or near-zero, depending on task. For 2-class sentiment classifier, initial loss should be about -log(1/2) = 0.693. After 500 steps on one batch of 32 samples, loss should be below 0.01. If not, stop. Do not touch learning rate. Do not add layers. Fix bug.

```python
import torch
import torch.nn as nn

# Our baby sentiment classifier
class SentimentModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        embeds = self.embedding(x)
        _, (hidden, _) = self.lstm(embeds)
        return self.classifier(hidden.squeeze(0))

# The overfit test
model = SentimentModel(vocab_size=10000)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
# Grab ONE batch and freeze it
train_loader_iter = iter(train_loader)
fixed_batch = next(train_loader_iter)
inputs, labels = fixed_batch

model.train()
for step in range(500):
    optimizer.zero_grad()
    logits = model(inputs)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        acc = (logits.argmax(dim=1) == labels).float().mean()
        print(f"Step {step}: loss={loss.item():.4f}, acc={acc.item():.3f}")

# After 500 steps: loss should be < 0.01, accuracy should be 1.0
# If not: YOU HAVE A BUG
```

### What Failure Tells You

Failure mode tells much:

**Loss stuck at initial value (e.g., 0.693 for binary classification).** Model learns nothing. Common causes: gradients not flowing, maybe detached tensors, wrong dtype, or frozen parameters; optimizer not connected to model parameters; or loss function mismatched with model output format.

**Loss decreases but plateaus well above zero.** Model gets some gradient signal but cannot fit batch. Maybe capacity is too low for 32 examples, though that is uncommon unless architecture is tiny. More often reason is data preprocessing bug — labels shuffled against inputs, or tokenization destroys information.

**Loss immediately goes to NaN or infinity.** Numerical instability from first step. Check division by zero in custom layers, `log(0)` in losses, or absurdly high learning rate. NaN debugging comes soon.

**Loss oscillates wildly without converging.** Learning rate is too high for this architecture and data. Try 10x lower. If oscillation stays, likely data-label mismatch — wrong labels or shuffled labels.

<figure class="dg">
<svg viewBox="0 0 480 352" role="img" aria-label="Five small loss curves for the single-batch test: healthy falls to near zero; stuck stays at 0.693; plateau stops above zero; NaN shoots up and breaks; oscillating jumps up and down."><title>Five small loss curves for the single-batch test: healthy falls to near zero; stuck stays at 0.693; plateau stops above zero; NaN shoots up and breaks; oscillating jumps up and down.</title><desc>Read the shape of the one-batch loss curve: only the first shape passes, each other shape points to a kind of bug.</desc>
<text class="h ok" x="20" y="26">Healthy</text><path class="ln" d="M28,38 V94 H232"/><line class="gr dash" x1="28" y1="46" x2="232" y2="46"/><path class="lo" d="M30.0,46.0 L33.2,49.7 L36.5,53.1 L39.8,56.2 L43.0,59.0 L46.2,61.7 L49.5,64.1 L52.8,66.3 L56.0,68.4 L59.2,70.3 L62.5,72.0 L65.8,73.6 L69.0,75.1 L72.2,76.4 L75.5,77.7 L78.8,78.8 L82.0,79.9 L85.2,80.8 L88.5,81.7 L91.8,82.6 L95.0,83.3 L98.2,84.0 L101.5,84.6 L104.8,85.2 L108.0,85.8 L111.2,86.3 L114.5,86.7 L117.8,87.2 L121.0,87.5 L124.2,87.9 L127.5,88.2 L130.8,88.5 L134.0,88.8 L137.2,89.1 L140.5,89.3 L143.8,89.5 L147.0,89.7 L150.2,89.9 L153.5,90.1 L156.8,90.2 L160.0,90.4 L163.2,90.5 L166.5,90.6 L169.8,90.7 L173.0,90.8 L176.2,90.9 L179.5,91.0 L182.8,91.1 L186.0,91.2 L189.2,91.2 L192.5,91.3 L195.8,91.3 L199.0,91.4 L202.2,91.4 L205.5,91.5 L208.8,91.5 L212.0,91.6 L215.2,91.6 L218.5,91.6 L221.8,91.7 L225.0,91.7"/><text class="s ok" x="20" y="112">loss &lt; 0.01 after 500 steps</text>
<text class="s m" x="232" y="32" text-anchor="end">0.693</text>
<text class="h wa" x="250" y="26">Stuck at 0.693</text><path class="ln" d="M258,38 V94 H462"/><line class="gr dash" x1="258" y1="46" x2="462" y2="46"/><path class="lw" d="M260.0,46.0 L263.2,46.9 L266.5,47.5 L269.8,47.4 L273.0,46.7 L276.2,45.7 L279.5,44.9 L282.8,44.5 L286.0,44.8 L289.2,45.6 L292.5,46.6 L295.8,47.3 L299.0,47.5 L302.2,47.0 L305.5,46.1 L308.8,45.2 L312.0,44.6 L315.2,44.6 L318.5,45.2 L321.8,46.2 L325.0,47.0 L328.2,47.5 L331.5,47.3 L334.8,46.5 L338.0,45.6 L341.2,44.8 L344.5,44.5 L347.8,44.9 L351.0,45.7 L354.2,46.7 L357.5,47.4 L360.8,47.5 L364.0,46.9 L367.2,46.0 L370.5,45.1 L373.8,44.5 L377.0,44.6 L380.2,45.3 L383.5,46.3 L386.8,47.1 L390.0,47.5 L393.2,47.2 L396.5,46.4 L399.8,45.4 L403.0,44.7 L406.2,44.5 L409.5,45.0 L412.8,45.9 L416.0,46.8 L419.2,47.4 L422.5,47.4 L425.8,46.8 L429.0,45.8 L432.2,44.9 L435.5,44.5 L438.8,44.7 L442.0,45.5 L445.2,46.4 L448.5,47.2 L451.8,47.5 L455.0,47.1"/><text class="s wa" x="250" y="112">no gradient flow, wrong loss</text>
<text class="h wa" x="20" y="141">Plateau above 0</text><path class="ln" d="M28,153 V209 H232"/><line class="gr dash" x1="28" y1="161" x2="232" y2="161"/><path class="lw" d="M30.0,161.0 L33.2,163.1 L36.5,165.0 L39.8,166.7 L43.0,168.3 L46.2,169.7 L49.5,170.9 L52.8,172.1 L56.0,173.1 L59.2,174.1 L62.5,174.9 L65.8,175.7 L69.0,176.4 L72.2,177.0 L75.5,177.6 L78.8,178.1 L82.0,178.6 L85.2,179.0 L88.5,179.4 L91.8,179.7 L95.0,180.0 L98.2,180.3 L101.5,180.6 L104.8,180.8 L108.0,181.0 L111.2,181.2 L114.5,181.4 L117.8,181.5 L121.0,181.7 L124.2,181.8 L127.5,181.9 L130.8,182.0 L134.0,182.1 L137.2,182.2 L140.5,182.3 L143.8,182.3 L147.0,182.4 L150.2,182.5 L153.5,182.5 L156.8,182.6 L160.0,182.6 L163.2,182.6 L166.5,182.7 L169.8,182.7 L173.0,182.7 L176.2,182.8 L179.5,182.8 L182.8,182.8 L186.0,182.8 L189.2,182.8 L192.5,182.9 L195.8,182.9 L199.0,182.9 L202.2,182.9 L205.5,182.9 L208.8,182.9 L212.0,182.9 L215.2,182.9 L218.5,182.9 L221.8,182.9 L225.0,182.9"/><text class="s wa" x="20" y="227">data or label bug</text>
<text class="h wa" x="250" y="141">Goes to NaN</text><path class="ln" d="M258,153 V209 H462"/><line class="gr dash" x1="258" y1="161" x2="462" y2="161"/><path class="lw" d="M260.0,161.0 L263.2,161.4 L266.5,161.8 L269.8,162.2 L273.0,162.7 L276.2,163.1 L279.5,163.5 L282.8,163.9 L286.0,164.3 L289.2,164.8 L292.5,165.2 L295.8,165.6 L299.0,166.0 L302.2,166.4 L305.5,166.8 L308.8,167.2 L312.0,167.7 L315.2,168.1 L318.5,168.5 L321.8,168.9 L325.0,169.3 L328.2,169.8 L331.5,170.2 L334.8,170.6 L338.0,171.0 L341.2,168.7 L344.5,166.3 L347.8,164.0 L351.0,161.7 L354.2,159.3 L357.5,157.0 L360.8,154.7 L364.0,152.3 L367.2,150.0 L370.5,147.7 L373.8,145.3"/><text class="s wa" x="250" y="227">log(0), divide by 0, high LR</text>
<text class="s wa" x="381.75" y="155">NaN</text>
<text class="h wa" x="20" y="256">Oscillates</text><path class="ln" d="M28,268 V324 H232"/><line class="gr dash" x1="28" y1="276" x2="232" y2="276"/><path class="lw" d="M30.0,278.0 L46.2,302.0 L62.5,278.0 L78.8,302.0 L95.0,278.0 L111.2,302.0 L127.5,278.0 L143.8,302.0 L160.0,278.0 L176.2,302.0 L192.5,278.0 L208.8,302.0 L225.0,278.0"/><text class="s wa" x="20" y="342">LR too high, or bad labels</text>
<text class="h" x="250" y="256">Rule</text>
<text class="s" x="250" y="282">Only 'healthy' passes.</text>
<text class="s" x="250" y="302">Any other shape is a bug:</text>
<text class="s" x="250" y="322">fix it before tuning.</text>
</svg>
<figcaption>Read the shape of the one-batch loss curve: only the first shape passes, each other shape points to a kind of bug.</figcaption>
</figure>

#### 🔥 Hard-Won Lesson

I once wasted two days tuning hyperparameters for non-converging model. Grid search on learning rates, architectures, batch sizes. Nothing worked. Then single-batch overfit test showed loss stuck at 2.303 — exactly -log(1/10) for 10-class classification. Model guessed randomly. Real bug: DataLoader had `shuffle=True` but labels tensor was not shuffled with inputs. Two days lost. Overfit test would have caught it in 30 seconds.

## A Systematic Debugging Flow

Once overfit test passes — or while figuring out why it fails — use system, not guessing. Random hyperparameter changes are gambling. Flow below follows rough order of most likely bugs.

### Step 1: Inspect the Data Pipeline

Most "model bugs" are data bugs. Literal truth. Print what model sees. Not what you think it sees. Not what docs say it should see. Print tensor values entering forward pass.

```python
# ALWAYS do this before anything else
batch = next(iter(train_loader))
inputs, labels = batch

print(f"Input shape: {inputs.shape}")        # Expected: (batch_size, seq_len)
print(f"Input dtype: {inputs.dtype}")         # Should be torch.long for embeddings
print(f"Label shape: {labels.shape}")         # Expected: (batch_size,)
print(f"Label dtype: {labels.dtype}")         # Should be torch.long for CrossEntropyLoss
print(f"Label values: {labels[:10]}")         # Are these in [0, num_classes-1]?
print(f"Input range: [{inputs.min()}, {inputs.max()}]")  # Within vocab size?

# For text: decode back to words and visually inspect
# (assumes you have a tokenizer from your preprocessing pipeline)
for i in range(3):
    tokens = inputs[i].tolist()
    text = tokenizer.decode(tokens)
    label = labels[i].item()
    print(f"Label={label}: {text[:200]}")
    # Does the sentiment match the label? You'd be surprised how often it doesn't.
```

For our sentiment classifier, this check caught: tokenizer using wrong vocabulary so every word became UNK; padding token not ignored in LSTM, polluting hidden state; labels starting at 1 instead of 0, which makes CrossEntropyLoss throw index error with 2 classes or silently go off by one with 3+ classes; and sequences truncated to 10 tokens when average review had 200.

### Step 2: Verify the Expected Initial Loss

Before training, weights are random, so predictions should be roughly uniform over classes. For classification with *C* classes, expected initial loss under CrossEntropyLoss is:

`expected_initial_loss = -log(1/C) = log(C)`

| **Number of Classes (C)** | **Expected Initial Loss** |
|---|---|
| 2 (binary) | 0.693 |
| 10 (CIFAR-10) | 2.303 |
| 100 (CIFAR-100) | 4.605 |
| 1000 (ImageNet) | 6.908 |
| 30,000 (language model vocab) | 10.31 |

If initial loss is far from this, something is wrong. Much lower? Model has class bias before training — maybe information leak, maybe bad last-layer bias initialization. Much higher? Loss function computes something unexpected. I once saw 47.0 initial loss on 10-class problem. Cause: model output went through softmax before CrossEntropyLoss, which already applies log-softmax internally. Double softmax compressed probabilities and made log-probability far more negative than expected.

```python
# Sanity check: initial loss
model.eval()
with torch.no_grad():
    logits = model(inputs)
    loss = criterion(logits, labels)
    print(f"Initial loss: {loss.item():.4f}")
    print(f"Expected for {num_classes} classes: {torch.log(torch.tensor(num_classes, dtype=torch.float)).item():.4f}")
    print(f"Logit stats: mean={logits.mean():.4f}, std={logits.std():.4f}")
    # Logits should have mean near 0 and moderate std if initialization is reasonable
```

### Step 3: The Learning Rate Finder

Leslie Smith (2017) proposed strong technique: stop guessing learning rate. Sweep wide range and let data answer. Start tiny, like 1e-7. Increase exponentially each batch until large value, like 1.0 or 10.0. Record loss each step. Plot loss vs learning rate on log scale. Good learning rate is roughly 10x below point where loss is lowest before divergence starts.

```python
import math

def lr_finder(model, train_loader, criterion, start_lr=1e-7, end_lr=1.0, num_steps=200):
    """Sweep learning rate from start_lr to end_lr, record loss at each step."""
    optimizer = torch.optim.SGD(model.parameters(), lr=start_lr)
    lr_mult = (end_lr / start_lr) ** (1 / num_steps)

    lrs, losses = [], []
    best_loss = float('inf')
    avg_loss = 0.0
    beta = 0.98  # smoothing factor

    model.train()
    data_iter = iter(train_loader)

    for step in range(num_steps):
        try:
            inputs, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            inputs, labels = next(data_iter)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        # Exponential smoothing
        avg_loss = beta * avg_loss + (1 - beta) * loss.item()
        smoothed_loss = avg_loss / (1 - beta ** (step + 1))

        # Stop if loss is diverging
        if step > 10 and smoothed_loss > 4 * best_loss:
            break

        if smoothed_loss < best_loss:
            best_loss = smoothed_loss

        current_lr = start_lr * (lr_mult ** step)
        lrs.append(current_lr)
        losses.append(smoothed_loss)

        # Update LR for next step
        for param_group in optimizer.param_groups:
            param_group['lr'] *= lr_mult

    return lrs, losses
    # Plot lrs (log scale) vs losses
    # Pick LR about 10x below the minimum loss point
```

For our sentiment classifier with Adam, learning rate finder usually shows loss falling around 1e-5, bottoming near 1e-3 to 3e-3, then blowing up above 1e-2. So pick around 1e-3 to 3e-4. Not final word — optimal LR still depends on batch size, model size, and warmup — but this gets you near right range fast instead of wasting runs on LR=0.1 or LR=1e-6.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="LR finder curve: loss is flat at tiny learning rates, falls from about 1e-5, is lowest near 1e-3 to 3e-3, and blows up above 1e-2. The picked range 3e-4 to 1e-3 is highlighted."><title>LR finder curve: loss is flat at tiny learning rates, falls from about 1e-5, is lowest near 1e-3 to 3e-3, and blows up above 1e-2. The picked range 3e-4 to 1e-3 is highlighted.</title><desc>Sweep the learning rate up, find the lowest loss, and pick a value about ten times below it.</desc>
<rect class="bxo" x="241" y="30" width="29" height="180" rx="0"/>
<path class="ln" d="M50,26 V210 H440"/><path class="ln" d="M50,210 v5"/><path class="ln" d="M105,210 v5"/><path class="ln" d="M160,210 v5"/><path class="ln" d="M215,210 v5"/><path class="ln" d="M270,210 v5"/><path class="ln" d="M325,210 v5"/><path class="ln" d="M380,210 v5"/><path class="ln" d="M435,210 v5"/><text class="s m" x="50" y="230" text-anchor="middle">1e-7</text><text class="s m" x="160" y="230" text-anchor="middle">1e-5</text><text class="s m" x="270" y="230" text-anchor="middle">1e-3</text><text class="s m" x="380" y="230" text-anchor="middle">1e-1</text>
<text class="s m" x="56" y="22">loss</text>
<text class="s ok" x="255" y="22" text-anchor="middle">pick 3e-4 to 1e-3</text>
<path class="la" d="M50.0,70.0 L100.0,71.0 L150.0,72.0 L170.0,78.0 L200.0,100.0 L230.0,135.0 L255.0,160.0 L270.0,168.0 L283.0,171.0 L296.0,169.0 L310.0,160.0 L325.0,135.0 L338.0,95.0 L348.0,50.0"/>
<circle class="fa" cx="283" cy="171" r="4"/>
<text class="s m" x="292" y="194">lowest</text>
<text class="s m" x="60" y="58">too small: no change</text>
<text class="s wa" x="356" y="84">blows up</text><text class="s wa" x="356" y="102">above 1e-2</text>
<text class="s m" x="245" y="256" text-anchor="middle">learning rate (log scale) →</text>
</svg>
<figcaption>Sweep the learning rate up, find the lowest loss, and pick a value about ten times below it.</figcaption>
</figure>

### Step 4: Gradient Health Checks

If model trains but something feels wrong — stagnant loss, painfully slow convergence, or missing feature learning — inspect gradients directly.

```python
def check_gradient_health(model):
    """Print gradient statistics per layer — the training vital signs."""
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad
            print(f"{name:40s} | "
                  f"grad mean={grad.mean().item():+.2e}, "
                  f"grad std={grad.std().item():.2e}, "
                  f"grad norm={grad.norm().item():.2e}, "
                  f"param norm={param.norm().item():.2e}")
        else:
            print(f"{name:40s} | NO GRADIENT")
# Call after loss.backward() but before optimizer.step()
loss.backward()
check_gradient_health(model)
optimizer.step()
```

Watch for this: **NO GRADIENT** on any parameter means that parameter is disconnected from loss. Maybe frozen with `requires_grad=False`, or graph broke because you called `.detach()`, `.item()`, or `.numpy()` on intermediate tensor. **Gradient norms near zero** in early layers but healthy later means vanishing gradients — signal dies on backprop path. **Wildly different gradient norms** across layers, like 1e-8 early and 1e+3 late, suggest need for better initialization, normalization, or gradient clipping.

### Step 5: Architecture Bugs — The Double Softmax Trap

Own subsection needed. Bug catches many people, including experienced practitioners. Me too.

PyTorch's `nn.CrossEntropyLoss` expects **raw logits** — unnormalized scores. It applies `log_softmax` and then `nll_loss` internally. If model ends with `nn.Softmax()` or `F.softmax()`, softmax happens twice. First softmax squashes logits into [0, 1]. Second softmax inside CrossEntropyLoss applies log-softmax to already squashed values. Loss is mathematically valid, gradients still flow, but optimization landscape gets distorted and training becomes badly crippled.

```python
# BUG: Double softmax — the model applies softmax, then CrossEntropyLoss applies it again
class BrokenModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)
        self.softmax = nn.Softmax(dim=1)  # <-- THIS IS THE BUG

    def forward(self, x):
        return self.softmax(self.fc(x))  # Returns probabilities, not logits

# CrossEntropyLoss internally does log_softmax(input), so this computes:
# loss = nll_loss(log_softmax(softmax(logits)))  <-- double softmax!

# FIX: Return raw logits from the model
class FixedModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)  # Raw logits — let the loss function handle normalization
```

<figure class="dg">
<svg viewBox="0 0 480 346" role="img" aria-label="Same logits 2 and 0. Fixed model: CrossEntropyLoss gives probability 0.88 and loss 0.13. Buggy model: Softmax first gives 0.88 and 0.12, then the loss applies softmax again, giving probability 0.68 and loss 0.38."><title>Same logits 2 and 0. Fixed model: CrossEntropyLoss gives probability 0.88 and loss 0.13. Buggy model: Softmax first gives 0.88 and 0.12, then the loss applies softmax again, giving probability 0.68 and loss 0.38.</title><desc>A second softmax squashes the scores, so the true class can never get a high probability and the loss can never get low.</desc>
<defs><marker id="b0805a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h ok" x="120" y="24" text-anchor="middle">Fixed</text><text class="s m" x="120" y="42" text-anchor="middle">model returns logits</text>
<text class="h wa" x="360" y="24" text-anchor="middle">Bug</text><text class="s m" x="360" y="42" text-anchor="middle">model ends in Softmax</text>
<rect class="bx" x="20" y="52" width="200" height="40" rx="6"/><text class="mono" x="120" y="77" text-anchor="middle">logits [2, 0]</text>
<rect class="bxa" x="20" y="146" width="200" height="46" rx="6"/><text x="120" y="165" text-anchor="middle">CrossEntropyLoss</text><text class="s m" x="120" y="183" text-anchor="middle">log_softmax + nll</text>
<rect class="bxo" x="20" y="248" width="200" height="40" rx="6"/><text x="120" y="273" text-anchor="middle">p = 0.88, loss 0.13</text>
<path class="ln" d="M120,92 V144" marker-end="url(#b0805a)"/><path class="ln" d="M120,192 V246" marker-end="url(#b0805a)"/>
<rect class="bx" x="260" y="52" width="200" height="40" rx="6"/><text class="mono" x="360" y="77" text-anchor="middle">logits [2, 0]</text>
<rect class="bxw" x="260" y="112" width="200" height="46" rx="6"/><text x="360" y="131" text-anchor="middle">nn.Softmax</text><text class="s" x="360" y="149" text-anchor="middle">→ [0.88, 0.12]</text>
<rect class="bxa" x="260" y="180" width="200" height="46" rx="6"/><text x="360" y="199" text-anchor="middle">CrossEntropyLoss</text><text class="s wa" x="360" y="217" text-anchor="middle">softmax again</text>
<rect class="bxw" x="260" y="248" width="200" height="40" rx="6"/><text x="360" y="273" text-anchor="middle">p = 0.68, loss 0.38</text>
<path class="ln" d="M360,92 V110" marker-end="url(#b0805a)"/><path class="ln" d="M360,158 V178" marker-end="url(#b0805a)"/><path class="ln" d="M360,226 V246" marker-end="url(#b0805a)"/>
<text class="s wa" x="240" y="316" text-anchor="middle">Bug cap: even logits [100, 0] give p ≤ 0.73, loss ≥ 0.31</text>
<text class="s m" x="240" y="336" text-anchor="middle">(p = probability of the true class, the first one)</text>
</svg>
<figcaption>A second softmax squashes the scores, so the true class can never get a high probability and the loss can never get low.</figcaption>
</figure>

Sneaky bug. No crash. No NaN. Model still learns, sort of. Maybe stops around 70% accuracy on task that should reach 90%. Easy mistake: blame model size or hyperparameters and waste days. Real problem is wrong loss setup.

### Step 6: torch.autograd.detect\_anomaly()

When manual checks fail and NaN or strange values remain, PyTorch has nuclear option: `torch.autograd.detect_anomaly()`. It instruments every autograd op, checks forward and backward for NaN and Inf, and gives traceback to exact bad op.

```python
# ONLY use for debugging — this makes training 5-10x slower
with torch.autograd.detect_anomaly():
    logits = model(inputs)
    loss = criterion(logits, labels)
    loss.backward()
    # If any operation produces NaN/Inf, you'll get a RuntimeError
    # with the exact traceback showing which operation is the culprit
```

Never leave this on in production training. Overhead is huge. Find bug. Fix bug. Remove it.

#### 💡 Key Insight

Debugging flow has hierarchy: data first, loss second, gradients third, architecture fourth. Most bugs live in first two. Jumping to architecture or hyperparameters before data integrity checks means debugging blind.

## NaN Loss: Causes, Mechanisms, and Fixes

NaN loss is training version of kernel panic. Everything looks fine, then every number in model becomes NaN and run is dead. I have seen this at hour 47 of 48-hour training. Brutal. Need understand how NaN spreads and how to stop it.

### The Chain Reaction

NaN rarely starts everywhere. It starts in one op, one layer, one parameter. Then it spreads through computation graph like infection. One NaN gradient makes one weight NaN. That weight makes NaN activations next forward pass. Those activations make NaN gradients for other weights. In one or two steps, whole model is NaN. Recovery needs checkpoint.

Typical chain: bad batch — outlier inputs or mislabeled samples — makes unusually large loss. Large loss makes large gradients. Large gradients make huge weight update. Updated weight becomes extreme. Next forward pass turns that extreme weight into activation overflow, then infinity. Infinity times anything stays infinity. Infinity minus infinity becomes NaN. NaN times anything stays NaN. Game over.

### Float16 Overflow

If you train in mixed precision, float16 max value is about 65,504. Sounds large. Not large. Square 256 and you already hit 65,536 — overflow. Softmax computes `exp(x)`, which overflows float16 for x > 11.09. Large hidden-dimension matrix multiplies can easily make pre-activations bigger than that.

```python
# Float16 range demonstration
import torch
print(torch.finfo(torch.float16).max)   # 65504.0
print(torch.finfo(torch.float16).min)   # -65504.0
print(torch.finfo(torch.float16).tiny)  # 6.1035e-05 (smallest positive normal)

# This overflows in float16:
x = torch.tensor([256.0], dtype=torch.float16)
print(x ** 2)  # tensor([inf], dtype=torch.float16)

# This is why softmax needs to be computed in float32 even in mixed precision
logits_fp16 = torch.tensor([12.0, 13.0, 14.0], dtype=torch.float16)
print(torch.exp(logits_fp16))  # tensor([inf, inf, inf]) in float16!

logits_fp32 = logits_fp16.float()
print(torch.exp(logits_fp32))  # tensor([162755., 442413., 1202604.]) — fine in fp32
```

### Common Numerical Instability Sources

**log(0):** If model outputs exact 0.0 and you take log, result is -inf. Arithmetic on -inf can become NaN. Fix: add epsilon guard. Use `torch.log(x + 1e-8)` instead of `torch.log(x)` in custom losses. Built-in `CrossEntropyLoss` already handles this through `log_softmax`.

**sqrt(0) with gradients:** Derivative of `sqrt(x)` is `1/(2*sqrt(x))`. At x=0, that is infinity. Forward pass may survive. Backward pass explodes. Fix: `torch.sqrt(x + 1e-8)`.

**exp(large):** `exp(x)` overflows above about 88 in float32, or 11 in float16. Common places: softmax, Gaussian mixture models, probability calculations. Standard fix is log-sum-exp trick: instead of `exp(x_i) / sum(exp(x_j))`, compute `exp(x_i - max(x)) / sum(exp(x_j - max(x)))`. PyTorch's built-in softmax already does this.

**Division by zero:** Common in custom normalization, attention with zero denominator, or any division by computed quantity that might hit zero. Add epsilon to denominators. Always.

```python
# Common epsilon guards for numerical stability

# BAD: log(0) = -inf, then -inf * weight = NaN
log_prob = torch.log(predicted_prob)

# GOOD: epsilon guard prevents log(0)
log_prob = torch.log(predicted_prob + 1e-8)

# BAD: sqrt gradient is inf at 0
norm = torch.sqrt(sum_of_squares)

# GOOD: epsilon inside the sqrt
norm = torch.sqrt(sum_of_squares + 1e-8)

# BAD: division by potentially zero norm
normalized = x / x.norm(dim=-1, keepdim=True)

# GOOD: clamp the denominator
normalized = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)

# BAD: custom attention without numerical stability
attn_weights = torch.exp(scores) / torch.exp(scores).sum(dim=-1, keepdim=True)
# GOOD: use the numerically stable built-in softmax
attn_weights = torch.softmax(scores, dim=-1)
```

### GradScaler for Mixed Precision

PyTorch's `GradScaler` is front-line defense against NaN in mixed-precision training. Core idea: float16 has limited dynamic range, so small gradients underflow to zero and large gradients overflow to inf. GradScaler scales loss *up* before backward pass, which scales gradients into float16's representable range. Before optimizer step, it scales gradients back *down*. If any gradient is inf or NaN, meaning overflow still happened, GradScaler skips optimizer step and lowers scale factor for next iteration.

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler()
model = SentimentModel(vocab_size=10000).cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
criterion = nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    for inputs, labels in train_loader:
        inputs, labels = inputs.cuda(), labels.cuda()
        optimizer.zero_grad()

        # Forward pass in mixed precision (float16 where safe, float32 where needed)
        with autocast(device_type='cuda'):
            logits = model(inputs)
            loss = criterion(logits, labels)

        # Backward pass: scale loss up, compute gradients in float16
        scaler.scale(loss).backward()

        # Unscale gradients back to float32 range
        # If any gradients are inf/NaN, skip this update
        scaler.unscale_(optimizer)

        # Optional: clip gradients AFTER unscaling, BEFORE step
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Step: skips if inf/NaN detected, adjusts scale factor
        scaler.step(optimizer)
        scaler.update()
        # To monitor: check if steps are being skipped
        # scaler.get_scale() will decrease when inf is detected
```

`scaler.update()` adjusts scale factor dynamically. Successful step with no inf/NaN may increase scale to use more of float16 range. Skipped step decreases scale. Self-tuning behavior means you rarely need to touch initial scale. Default 2^16 = 65536 works for most runs.

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="Top: the FP16 number line. Values below 6.1e-5 are too small and values above 65504 become inf. A gradient of 1e-8 rounds to 0, but times 65536 it becomes 6.6e-4 and is kept. Bottom: GradScaler loop: loss times scale, backward, unscale, then if inf or NaN skip the step and lower the scale, else step."><title>Top: the FP16 number line. Values below 6.1e-5 are too small and values above 65504 become inf. A gradient of 1e-8 rounds to 0, but times 65536 it becomes 6.6e-4 and is kept. Bottom: GradScaler loop: loss times scale, backward, unscale, then if inf or NaN skip the step and lower the scale, else step.</title><desc>Scaling the loss lifts tiny gradients into the range FP16 can hold; any step that still overflows is skipped and the scale goes down.</desc>
<defs><marker id="b0805b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0805c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0805d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0805e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="18">FP16 range (log scale)</text>
<rect class="bxw" x="40" y="62" width="129.20390554529072" height="24" rx="0"/>
<rect class="bxo" x="169.20390554529072" y="62" width="243.83532562123438" height="24" rx="0"/>
<rect class="bxw" x="413.0392311665251" y="62" width="31.9607688334749" height="24" rx="0"/>
<text class="s" x="125" y="79" text-anchor="middle">too small</text><text class="s" x="291" y="79" text-anchor="middle">normal range</text><text class="s" x="429" y="79" text-anchor="middle">inf</text>
<circle class="fw" cx="67" cy="74" r="4"/><circle class="fo" cx="197" cy="74" r="4"/>
<path class="la" d="M67,66 C95,36 167,36 195,62" marker-end="url(#b0805c)"/>
<text class="s ac" x="131" y="38" text-anchor="middle">× 2^16 = 65536</text>
<text class="s ok" x="210" y="50">6.6e-4: kept</text>
<text class="s wa" x="67" y="104" text-anchor="middle">1e-8 → 0</text><text class="s m" x="169" y="104" text-anchor="middle">6.1e-5</text><text class="s m" x="413" y="104" text-anchor="middle">65504</text>
<line class="gr" x1="20" y1="120" x2="460" y2="120"/>
<rect class="bx" x="20" y="134" width="60" height="44" rx="6"/><text x="50" y="161" text-anchor="middle">loss</text>
<rect class="bxa" x="100" y="134" width="90" height="44" rx="6"/><text x="145" y="161" text-anchor="middle">× scale</text>
<rect class="bx" x="210" y="134" width="90" height="44" rx="6"/><text x="255" y="161" text-anchor="middle">backward</text>
<rect class="bxa" x="320" y="134" width="140" height="44" rx="6"/><text x="390" y="152" text-anchor="middle">unscale_()</text><text class="s" x="390" y="170" text-anchor="middle">÷ scale</text>
<path class="ln" d="M80,156 H98" marker-end="url(#b0805b)"/><path class="ln" d="M190,156 H208" marker-end="url(#b0805b)"/><path class="ln" d="M300,156 H318" marker-end="url(#b0805b)"/>
<path class="ln" d="M390,178 V194" marker-end="url(#b0805b)"/>
<polygon class="bx" points="390,196 450,218 390,240 330,218"/><text class="s" x="390" y="222" text-anchor="middle">inf or NaN?</text>
<path class="lw" d="M330,218 H302" marker-end="url(#b0805d)"/><text class="s wa" x="316" y="210" text-anchor="middle">yes</text>
<rect class="bxw" x="140" y="198" width="160" height="40" rx="6"/><text class="s" x="220" y="222" text-anchor="middle">skip step, scale ↓</text>
<path class="lo" d="M390,240 V260" marker-end="url(#b0805e)"/><text class="s ok" x="398" y="254">no</text>
<rect class="bxo" x="270" y="262" width="200" height="40" rx="6"/><text class="s" x="370" y="286" text-anchor="middle">optimizer step, scale ↑</text>
<text class="s m" x="20" y="324">scaler.update() moves the scale after every step</text>
</svg>
<figcaption>Scaling the loss lifts tiny gradients into the range FP16 can hold; any step that still overflows is skipped and the scale goes down.</figcaption>
</figure>

### Using detect\_anomaly() to Find the Source

When NaN appears and source is unknown, `detect_anomaly` becomes debugger. Use it surgically. Wrap a few suspicious batches, not whole training loop.

```python
# Strategy: run normally, switch to anomaly detection only when NaN detected
for step, (inputs, labels) in enumerate(train_loader):
    optimizer.zero_grad()
    logits = model(inputs)
    loss = criterion(logits, labels)

    if torch.isnan(loss) or torch.isinf(loss):
        print(f"NaN/Inf detected at step {step}!")
        print(f"Input stats: min={inputs.min()}, max={inputs.max()}")
        print(f"Logit stats: min={logits.min()}, max={logits.max()}")

        # Reload last good checkpoint and re-run this batch with anomaly detection
        model.load_state_dict(last_good_checkpoint)
        with torch.autograd.detect_anomaly():
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()  # This will raise with traceback to the exact bad op
    else:
        loss.backward()
        optimizer.step()
        # Save checkpoint periodically
        if step % 100 == 0:
            last_good_checkpoint = {k: v.clone() for k, v in model.state_dict().items()}
```

#### ⚠️ Warning

Common mixed-precision mistake: calling `.item()` on scaled loss for logging instead of real unscaled loss. Scaled loss may be 65536x larger than truth. Always log `loss.item()` from loss computed *inside* autocast context, not scaled version sent to `backward()`.

## Reading Loss Curves Like a Cardiologist Reads EKGs

Loss curve is model's EKG. Learn to read it, not glance and shrug. Each pathology leaves signature. Catalog time.

### The Healthy Training Curve

Healthy curve for our sentiment classifier looks like this: training loss drops steeply in early epochs, then levels off. Validation loss follows same path, a bit higher. Gap stays small and fairly constant. Both curves eventually flatten. That gap is generalization gap — how much model memorized training-specific patterns instead of learning reusable features. Small stable gap means regularization is working.

### Overfitting: The Crossover

Classic overfitting pattern is clear. Training loss keeps falling smoothly. At some epoch — crossover point — validation loss stops falling and starts rising. Model used up generalizable patterns and now memorizes noise in training set. Each extra epoch after crossover hurts unseen data.

Fix depends on severity. Mild overfitting, where validation loss rises slowly: add dropout, more weight decay, or early stopping. Severe overfitting, where validation loss climbs fast while train loss nears zero: get more data, add data augmentation, or shrink model. For our sentiment classifier, changing 3-layer LSTM to 1-layer LSTM, or adding dropout=0.5 between layers, often helps without killing too much capacity.

### Underfitting: Both Curves High and Flat

If both training and validation loss stay high and barely move, model is underfitting. Maybe capacity is too low. Maybe training time is too short. Maybe learning rate is too low. Check learning rate first. Tiny LR can look exactly like low-capacity underfitting, and one fix takes 5 seconds while other needs architecture changes.

### Double Descent: When More Capacity Gets Worse, Then Better

This phenomenon is deeply counterintuitive and breaks classical bias-variance story many ML students learned. **Double descent** works like this: as model capacity grows, test error first follows classical U-curve — down in underfitting region, then up in overfitting region. But keep increasing capacity *past interpolation threshold*, where model can fit training data perfectly, and test error starts falling *again*. Classical view says overparameterized models should be terrible. Practice says they are often best.

Interpolation threshold is point where model has enough parameters for zero training loss. There, model gets forced into one specific and often brittle solution — effectively *only* weight configuration that fits perfectly. Add more parameters and many zero-training-loss solutions appear. SGD, with implicit regularization from noise, tends to find smooth and generalizable ones. Polynomial analogy helps: with exactly as many coefficients as data points, fit is forced and wild. With many more coefficients, infinitely many perfect fits exist, and regularization can pick smooth one.

Double descent also appears across epochs. For fixed-size model, test error may rise during training, then fall again if you keep training long enough. Unsettling if you learned "stop early to avoid overfitting," but repeatedly observed across architectures and datasets.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Four sketches of loss against time. Healthy: train and validation fall with a small gap. Overfitting: train keeps falling, validation turns up. Underfitting: both stay high and flat. Double descent: test error goes down, peaks at the size where train error reaches zero, then goes down again for bigger models."><title>Four sketches of loss against time. Healthy: train and validation fall with a small gap. Overfitting: train keeps falling, validation turns up. Underfitting: both stay high and flat. Double descent: test error goes down, peaks at the size where train error reaches zero, then goes down again for bigger models.</title><desc>Each problem leaves its own shape: watch where validation turns up, whether both curves stay high, and the second drop past the threshold.</desc>
<text class="h ok" x="20" y="26">Healthy</text><path class="ln" d="M30,36 V132 H232"/><text class="s m" x="232" y="150" text-anchor="end">epochs →</text>
<path class="la" d="M34.0,42.0 L37.8,47.8 L41.7,53.2 L45.5,58.2 L49.4,62.8 L53.2,67.1 L57.0,71.0 L60.9,74.6 L64.7,77.9 L68.6,81.0 L72.4,83.9 L76.2,86.5 L80.1,88.9 L83.9,91.1 L87.8,93.2 L91.6,95.1 L95.4,96.9 L99.3,98.5 L103.1,100.0 L107.0,101.4 L110.8,102.7 L114.6,103.8 L118.5,104.9 L122.3,105.9 L126.2,106.9 L130.0,107.7 L133.8,108.5 L137.7,109.2 L141.5,109.9 L145.4,110.5 L149.2,111.1 L153.0,111.6 L156.9,112.1 L160.7,112.6 L164.6,113.0 L168.4,113.4 L172.2,113.7 L176.1,114.1 L179.9,114.4 L183.8,114.6 L187.6,114.9 L191.4,115.1 L195.3,115.4 L199.1,115.6 L203.0,115.8 L206.8,115.9 L210.6,116.1 L214.5,116.2 L218.3,116.4 L222.2,116.5 L226.0,116.6"/>
<path class="ln dash" d="M34.0,42.0 L37.8,46.9 L41.7,51.5 L45.5,55.7 L49.4,59.5 L53.2,63.1 L57.0,66.4 L60.9,69.4 L64.7,72.3 L68.6,74.8 L72.4,77.2 L76.2,79.5 L80.1,81.5 L83.9,83.4 L87.8,85.1 L91.6,86.7 L95.4,88.2 L99.3,89.6 L103.1,90.8 L107.0,92.0 L110.8,93.1 L114.6,94.1 L118.5,95.0 L122.3,95.8 L126.2,96.6 L130.0,97.3 L133.8,98.0 L137.7,98.6 L141.5,99.2 L145.4,99.7 L149.2,100.2 L153.0,100.6 L156.9,101.1 L160.7,101.4 L164.6,101.8 L168.4,102.1 L172.2,102.4 L176.1,102.7 L179.9,102.9 L183.8,103.2 L187.6,103.4 L191.4,103.6 L195.3,103.8 L199.1,103.9 L203.0,104.1 L206.8,104.3 L210.6,104.4 L214.5,104.5 L218.3,104.6 L222.2,104.7 L226.0,104.8"/>
<text class="s m" x="150" y="62" text-anchor="middle">small, steady gap</text>
<text class="h wa" x="250" y="26">Overfitting</text><path class="ln" d="M260,36 V132 H462"/><text class="s m" x="462" y="150" text-anchor="end">epochs →</text>
<path class="la" d="M264.0,42.0 L267.8,48.2 L271.7,53.8 L275.5,59.1 L279.4,63.9 L283.2,68.4 L287.0,72.5 L290.9,76.3 L294.7,79.8 L298.6,83.1 L302.4,86.1 L306.2,88.8 L310.1,91.4 L313.9,93.7 L317.8,95.9 L321.6,97.9 L325.4,99.8 L329.3,101.5 L333.1,103.0 L337.0,104.5 L340.8,105.8 L344.6,107.1 L348.5,108.2 L352.3,109.3 L356.2,110.3 L360.0,111.2 L363.8,112.0 L367.7,112.8 L371.5,113.5 L375.4,114.1 L379.2,114.7 L383.0,115.3 L386.9,115.8 L390.7,116.3 L394.6,116.7 L398.4,117.1 L402.2,117.5 L406.1,117.9 L409.9,118.2 L413.8,118.5 L417.6,118.7 L421.4,119.0 L425.3,119.2 L429.1,119.4 L433.0,119.6 L436.8,119.8 L440.6,120.0 L444.5,120.1 L448.3,120.3 L452.2,120.4 L456.0,120.5"/>
<path class="ln dash" d="M264.0,42.0 L267.8,46.5 L271.7,50.6 L275.5,54.4 L279.4,57.9 L283.2,61.1 L287.0,64.1 L290.9,66.9 L294.7,69.4 L298.6,71.8 L302.4,73.9 L306.2,75.9 L310.1,77.8 L313.9,79.5 L317.8,81.1 L321.6,82.5 L325.4,83.9 L329.3,85.1 L333.1,86.3 L337.0,87.3 L340.8,88.3 L344.6,88.9 L348.5,89.2 L352.3,89.4 L356.2,89.5 L360.0,89.4 L363.8,89.2 L367.7,88.8 L371.5,88.4 L375.4,88.0 L379.2,87.4 L383.0,86.7 L386.9,86.0 L390.7,85.2 L394.6,84.4 L398.4,83.5 L402.2,82.5 L406.1,81.5 L409.9,80.5 L413.8,79.4 L417.6,78.2 L421.4,77.0 L425.3,75.8 L429.1,74.5 L433.0,73.2 L436.8,71.9 L440.6,70.5 L444.5,69.1 L448.3,67.7 L452.2,66.2 L456.0,64.7"/>
<circle class="fw" cx="356" cy="89" r="4"/>
<text class="s wa" x="386" y="66" text-anchor="middle">val turns up</text>
<text class="h wa" x="20" y="186">Underfitting</text><path class="ln" d="M30,196 V292 H232"/><text class="s m" x="232" y="310" text-anchor="end">epochs →</text>
<path class="la" d="M34.0,210.0 L37.8,210.9 L41.7,211.8 L45.5,212.6 L49.4,213.4 L53.2,214.1 L57.0,214.8 L60.9,215.5 L64.7,216.1 L68.6,216.7 L72.4,217.2 L76.2,217.7 L80.1,218.2 L83.9,218.7 L87.8,219.1 L91.6,219.5 L95.4,219.9 L99.3,220.2 L103.1,220.6 L107.0,220.9 L110.8,221.2 L114.6,221.5 L118.5,221.7 L122.3,222.0 L126.2,222.2 L130.0,222.4 L133.8,222.6 L137.7,222.8 L141.5,223.0 L145.4,223.2 L149.2,223.4 L153.0,223.5 L156.9,223.7 L160.7,223.8 L164.6,223.9 L168.4,224.0 L172.2,224.2 L176.1,224.3 L179.9,224.4 L183.8,224.5 L187.6,224.5 L191.4,224.6 L195.3,224.7 L199.1,224.8 L203.0,224.9 L206.8,224.9 L210.6,225.0 L214.5,225.0 L218.3,225.1 L222.2,225.2 L226.0,225.2"/>
<path class="ln dash" d="M34.0,206.0 L37.8,206.8 L41.7,207.6 L45.5,208.3 L49.4,209.0 L53.2,209.6 L57.0,210.2 L60.9,210.8 L64.7,211.3 L68.6,211.8 L72.4,212.3 L76.2,212.8 L80.1,213.2 L83.9,213.6 L87.8,214.0 L91.6,214.3 L95.4,214.6 L99.3,215.0 L103.1,215.2 L107.0,215.5 L110.8,215.8 L114.6,216.0 L118.5,216.3 L122.3,216.5 L126.2,216.7 L130.0,216.9 L133.8,217.1 L137.7,217.2 L141.5,217.4 L145.4,217.5 L149.2,217.7 L153.0,217.8 L156.9,217.9 L160.7,218.1 L164.6,218.2 L168.4,218.3 L172.2,218.4 L176.1,218.5 L179.9,218.6 L183.8,218.7 L187.6,218.7 L191.4,218.8 L195.3,218.9 L199.1,218.9 L203.0,219.0 L206.8,219.1 L210.6,219.1 L214.5,219.2 L218.3,219.2 L222.2,219.3 L226.0,219.3"/>
<text class="s wa" x="131" y="266" text-anchor="middle">both high and flat</text>
<text class="h ac" x="250" y="186">Double descent</text>
<path class="ln" d="M260,196 V292 H462"/>
<line class="gr dash" x1="360" y1="196" x2="360" y2="292"/>
<text class="s m" x="360" y="310" text-anchor="middle">threshold</text>
<text class="s m" x="462" y="310" text-anchor="end">size →</text>
<path class="ln dash" d="M264,214 C290,260 320,256 360,208 C390,230 420,266 456,270"/>
<path class="la" d="M264,220 C300,260 330,282 360,287 H456"/>
<path class="la" d="M60,326 H90"/><text class="s" x="96" y="330">train</text>
<path class="ln dash" d="M180,326 H210"/><text class="s" x="216" y="330">validation / test</text>
</svg>
<figcaption>Each problem leaves its own shape: watch where validation turns up, whether both curves stay high, and the second drop past the threshold.</figcaption>
</figure>

### Grokking: The Surprise Generalization

Power et al. (2022) described stranger thing: **grokking**, or delayed generalization. Model memorizes training set fast — training loss hits zero, training accuracy hits 100%. Validation stays near random. Then nothing happens for thousands of extra steps. Then validation accuracy suddenly jumps from chance to near-perfect. Model generalizes long after it memorizes.

Grokking shows strongest on small algorithmic tasks like modular arithmetic, but similar behavior appears elsewhere. Mechanism seems tied to weight decay. During memorization phase, model uses large weights to encode specific input-output mappings. As training continues, weight decay slowly shrinks weights until model "discovers" simpler, more generalizable solution with same training loss and smaller weights. Then phase transition happens: memorization solution becomes generalization solution.

Practical lesson is uncomfortable. Early stopping is not always trustworthy. Sometimes model needs much longer training to reach generalizable solution. If curves look like grokking — perfect training, flat validation — try more weight decay and more patience.

### Loss Spikes

Watch loss curve and sudden sharp spike appears — from 0.3 to 2.5 in one step — then maybe recovers. Common causes: bad batch with outliers, corrupted samples, or wrong labels causing unusually large loss; or sudden effective learning-rate change, maybe from scheduler with warmup restarts.

With gradient clipping, spike often recovers because clipping limits damage from anomalous gradient. Without clipping, one spike can poison optimizer momentum and recovery takes many steps — or never comes. Reason gradient clipping is near-mandatory for long training runs.

#### 💡 Key Insight

Log loss per batch, not per epoch. Epoch averages hide spikes and anomalies that matter for diagnosis. One batch that spikes loss 100x disappears inside epoch average but can still destabilize training. Per-batch logs expose it.

## Reproducibility: Fighting Nondeterminism

Reproducibility in deep learning is harder than it should be. Set one random seed and expect same results? Nope. Typical PyTorch training pipeline has at least six sources of nondeterminism. Miss one and runs differ even with same seed.

### The Sources of Chaos

**Random number generators:** Python `random`, NumPy `numpy.random`, and PyTorch `torch.random` are separate RNGs. Seeding one does nothing to others. Data augmentation might use NumPy, dropout uses PyTorch, shuffling uses Python. Seed all three.

**CUDA atomics:** Ops like `scatter_add`, `index_add`, and embedding lookups with duplicate indices use atomic GPU ops. Atomic ordering on CUDA depends on thread scheduling, so order changes between runs. Exact math says result is same. Floating-point math says different summation order gives different bits, because addition is not associative.

**cuDNN benchmark mode:** By default, PyTorch benchmarks several convolution algorithms on first call and keeps fastest. Chosen algorithm can change between runs because hardware state changes, and different algorithms produce slightly different floating-point results. Some cuDNN algorithms are also intrinsically non-deterministic.

**DataLoader workers:** With `num_workers > 0`, each worker is separate process with own dataset copy and own random state. Default seed depends on base seed plus worker ID, but worker initialization still needs care or worker randomness becomes unpredictable.

**Python hash randomization:** Python 3 randomizes hash seed at startup for security. That changes dictionary iteration and set order. If data pipeline depends on dict or set order, results change.

### The Seeding Ceremony

```python
import random
import numpy as np
import torch
import os

def seed_everything(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU
    os.environ['PYTHONHASHSEED'] = str(seed)

    # Force cuDNN to use deterministic algorithms (slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)
```

`torch.backends.cudnn.deterministic = True` forces deterministic cuDNN convolution algorithms. Cost: performance hit, sometimes 10-20%, because fastest algorithms may be non-deterministic. `benchmark = False` disables algorithm search, saving first-iteration time and removing another nondeterminism source.

### Worker Initialization

DataLoader workers need extra care. Each worker has separate Python, NumPy, and PyTorch random states. If you do not seed workers explicitly, they get unpredictable seeds.

```python
def worker_init_fn(worker_id):
    """Ensure each DataLoader worker has a unique but deterministic seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    worker_init_fn=worker_init_fn,
    generator=torch.Generator().manual_seed(42)  # Seed the shuffling RNG too
)
```

`generator` seeds RNG used for shuffling. Without it, shuffle order depends on global PyTorch RNG state, which model initialization or other ops may have changed between global seeding and DataLoader shuffle start.

### The Strictest Mode

PyTorch has nuclear option: `torch.use_deterministic_algorithms(True)`. Stricter than `cudnn.deterministic`. It forces *every* PyTorch op to use deterministic implementation. If op has none, PyTorch raises `RuntimeError` instead of silently accepting nondeterminism. Good for finding nondeterministic ops in pipeline. Can also break training if you use GPU ops without deterministic versions, like some scatter ops.

```python
# Strictest reproducibility — will error on any non-deterministic op
torch.use_deterministic_algorithms(True)

# Some ops (like scatter_add on CUDA) will raise RuntimeError.
# You can set a fallback for those:
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
# This controls the workspace size for cuBLAS, which affects determinism of matmuls
```

### The Uncomfortable Truth

Even after seeding everything, enabling deterministic flags, and initializing workers carefully, results can still differ across PyTorch versions, CUDA versions, GPU architectures — V100 vs A100 — and even different physical GPUs of same model because floating-point units vary slightly. If conclusions depend on exact 4th decimal place across machines, experiment is fragile. Document exact software and hardware stack. Report confidence intervals across multiple seeds. Accept that bitwise reproducibility across environments is losing battle.

#### 🔥 Hard-Won Lesson

I once spent a week trying to reproduce paper results. My numbers stayed 0.3% lower. Cause was simple: paper used PyTorch 1.9, I used 1.13. Default initialization for `nn.MultiheadAttention` changed between versions, and that alone shifted results. Code matched. Seeds matched. Library versions did not.

## Training Monitoring: Your Early Warning System

Training deep network without monitoring is like flying plane without instruments. Maybe you land. When something breaks, you learn only after crash. Set up instruments first.

### What to Log and Why

**Loss per batch:** Not per epoch. Per batch. Epoch averages hide critical signal — catastrophic batch, slow drift, oscillations tied to data order. Batch-level losses show real training dynamics.

**Gradient norms:** Global gradient norm across all parameters is best early warning signal. If it creeps upward over time, instability is coming. Sudden spike means bad batch or learning-rate change. Near-zero norm means model stopped learning — maybe vanishing gradients, maybe convergence.

**Parameter norms:** Track L2 norm of each layer's weights over time. Unbounded growth usually means trouble — missing weight decay or architectural feedback loop. Collapse toward zero means learning signal is absent or regularization is too aggressive.

**Learning rate:** Always log actual LR, especially with schedulers. Easy bug: thinking scheduler is doing cosine annealing while it is stuck at initial LR because `scheduler.step()` never runs.

```python
import torch
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/sentiment_v1')

global_step = 0
for epoch in range(num_epochs):
    model.train()
    for batch_idx, (inputs, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()

        # ---- MONITORING BLOCK ----
        # 1. Log the loss (use .item() to detach from graph!)
        writer.add_scalar('train/loss_batch', loss.item(), global_step)

        # 2. Gradient norm — the most important health metric
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += p.grad.data.norm(2).item() ** 2
        total_norm = total_norm ** 0.5
        writer.add_scalar('train/grad_norm', total_norm, global_step)

        # 3. Per-layer gradient norms (find where gradients vanish/explode)
        for name, p in model.named_parameters():
            if p.grad is not None:
                writer.add_scalar(f'grad_norm/{name}', p.grad.norm().item(), global_step)

        # 4. Learning rate
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('train/lr', current_lr, global_step)

        # 5. Alert conditions
        if total_norm > 100:
            print(f"WARNING: grad norm {total_norm:.1f} at step {global_step}")
        if torch.isnan(loss):
            print(f"FATAL: NaN loss at step {global_step}")
            break
        # ---- END MONITORING BLOCK ----

        # Clip gradients before stepping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        global_step += 1

writer.close()
```

### The Memory Leak Trap: loss vs loss.item()

Common and nasty bug. Compute `loss = criterion(logits, labels)`, and `loss` tensor carries entire computation graph — every intermediate tensor, weight reference, everything needed for `.backward()`. Store `loss` in list like `losses.append(loss)`, and you keep whole graph alive. After 10,000 batches, you keep 10,000 graphs. GPU runs out of memory. Error says CUDA out of memory, but not why.

```python
# BUG: This stores the entire computation graph for every batch
all_losses = []
for inputs, labels in train_loader:
    loss = criterion(model(inputs), labels)
    loss.backward()
    all_losses.append(loss)  # MEMORY LEAK! Keeps the graph alive
    optimizer.step()
    optimizer.zero_grad()

# FIX: Use .item() to extract the Python float, releasing the graph
all_losses = []
for inputs, labels in train_loader:
    loss = criterion(model(inputs), labels)
    loss.backward()
    all_losses.append(loss.item())  # Just a float — graph is freed
    optimizer.step()
    optimizer.zero_grad()
```

Same trap hits logging. `writer.add_scalar('loss', loss, step)` is fine because TensorBoard extracts value, but `wandb.log({"loss": loss})` may keep reference depending on library version. Use `loss.item()` whenever extracting scalar for logging or accumulation.

### Per-Layer Gradient Monitoring

Global gradient norm shows overall health. Per-layer norms show *where* trouble lives. In our sentiment classifier, healthy profile looks like: classifier head has largest gradients, LSTM layers have medium gradients, embedding layer has smallest. If embedding gradients are zero while rest look healthy, embeddings are frozen — maybe on purpose, maybe bug. If LSTM gradients are orders of magnitude larger than classifier gradients, recurrent computation likely has instability.

```python
# Periodic detailed gradient check — run every N steps
def log_gradient_histogram(model, writer, step):
    """Log gradient histograms to TensorBoard for visual inspection."""
    for name, param in model.named_parameters():
        if param.grad is not None:
            writer.add_histogram(f'gradients/{name}', param.grad, step)
            writer.add_histogram(f'weights/{name}', param.data, step)

            # Also check for concerning patterns
            grad = param.grad
            if torch.any(torch.isnan(grad)):
                print(f"NaN gradient in {name} at step {step}")
            if torch.any(torch.isinf(grad)):
                print(f"Inf gradient in {name} at step {step}")
            if grad.abs().max().item() < 1e-10:
                print(f"Vanishing gradient in {name} at step {step}: max={grad.abs().max().item():.2e}")
```

#### 💡 Key Insight

Ratio of gradient norm to parameter norm tells more than either alone. If `||grad|| / ||param|| > 1`, update is larger than parameters themselves — instability warning. Healthy ratio is usually 1e-4 to 1e-1. Track ratio per layer and catch trouble early.

## The Silent Bugs: No Error, No Warning, Quietly Broken

These bugs are worst. No crash. No NaN. No warning. They sit quietly and make model 5-15% worse than it should be. Then you compensate with hyperparameter tuning, bigger models, or more data, and none fully fixes training-loop bug. List below comes from personal pain and many colleagues hitting same traps.

### Forgetting model.eval() During Validation

Probably most common silent bug in PyTorch training code. During training, `model.train()` enables dropout and makes BatchNorm use batch statistics. During validation, `model.eval()` disables dropout and makes BatchNorm use running statistics from training.

Forget `model.eval()` during validation and two things break. First, dropout still zeros neurons during inference, so validation predictions get noisier and worse. Second, BatchNorm uses current validation batch mean and variance instead of stable running stats. Small validation batches make those stats noisy and performance worse. Result: validation loss looks artificially high and noisy, model appears to generalize worse than it does, and you may add more regularization and make model *even* worse.

```python
# THE BUG: No model.eval() during validation
for epoch in range(num_epochs):
    # Training
    model.train()
    for inputs, labels in train_loader:
        # ... training loop ...
        pass

    # Validation — BUG: model is still in train mode!
    val_loss = 0
    for inputs, labels in val_loader:
        with torch.no_grad():
            logits = model(inputs)  # Dropout is active! BatchNorm uses batch stats!
            val_loss += criterion(logits, labels).item()

# THE FIX: Explicitly set eval mode and restore train mode after
for epoch in range(num_epochs):
    model.train()
    for inputs, labels in train_loader:
        # ... training loop ...
        pass
    model.eval()  # <-- Critical: disables dropout, uses running stats for BN
    val_loss = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            logits = model(inputs)
            val_loss += criterion(logits, labels).item()
    model.train()  # <-- Restore train mode for next epoch
```

### The Inverse: Forgetting model.train() After Evaluation

Mirror bug: you call `model.eval()` for validation, but forget `model.train()` before next training epoch. Now dropout stays off during training. Model trains without dropout regularization and often overfits. Validation loss, computed correctly in eval mode, shows overfitting, and you wonder why regularization fails. Reason: you accidentally turned it off.

### The Double Softmax Trap (Revisited)

We covered this earlier, but repeat it because it is common silent bug. If model ends with `nn.Softmax(dim=1)` and you use `nn.CrossEntropyLoss`, softmax runs twice. Model still trains. Model still learns. Predictions are not random. But accuracy ceiling drops — maybe 82% instead of 91%. Double softmax compresses probability distribution, dampens gradients, and flattens loss surface in wrong way.

### Gradient Accumulation + Scheduler Misalignment

Gradient accumulation simulates larger batch sizes when full batch does not fit in GPU memory. You accumulate gradients across N mini-batches, then do one optimizer step. Effective batch size is N × mini\_batch\_size. Bug appears when learning-rate scheduler steps every mini-batch instead of every optimizer step.

```python
# BUG: Scheduler steps every mini-batch, not every optimizer step
accumulation_steps = 4
for step, (inputs, labels) in enumerate(train_loader):
    logits = model(inputs)
    loss = criterion(logits, labels) / accumulation_steps
    loss.backward()

    if (step + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
    scheduler.step()  # BUG: steps 4x too often!

# FIX: Step the scheduler only on optimizer steps
accumulation_steps = 4
for step, (inputs, labels) in enumerate(train_loader):
    logits = model(inputs)
    loss = criterion(logits, labels) / accumulation_steps
    loss.backward()

    if (step + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()  # Only step when the optimizer steps
```

If cosine annealing scheduler expects 1000 optimizer steps but steps 4000 times, it finishes full cycle in first quarter of training and spends remaining 75% at minimum LR. Effective learning-rate schedule is completely wrong.

### Wrong Dtype: Integer Inputs to Floating-Point Operations

If you pass `torch.int64` where `torch.float32` is expected, PyTorch often handles it silently — but gradients do not flow through integer ops. For our sentiment classifier, token IDs should be `torch.long` for embedding lookup, but if you cast embedding output or another intermediate value to int, gradients die silently.

```python
# Subtle dtype bug example
x = torch.tensor([1.5, 2.7, 3.2], requires_grad=True)
y = x.int()  # Casts to integer — NO GRADIENTS through this!
z = y.float() * 2.0  # Back to float, but grad chain is broken
z.sum().backward()
print(x.grad)  # None! The int() cast severed the gradient chain.
```

### Augmentation on Validation Data

Random data augmentation — flips, crops, color jitter, and similar — belongs only on training data. Apply random augmentation to validation data and validation metrics gain useless variance. Some samples get easy augmentations and pass. Some get hard augmentations and fail. Metric jumps around between epochs, so real model improvement is hard to see. Validation should use deterministic preprocessing like center crop and fixed resize.

```python
# Correct: separate transforms for train and val
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(224),
    transforms.ColorJitter(brightness=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

val_transform = transforms.Compose([
    transforms.CenterCrop(224),       # Deterministic — no randomness
    transforms.ToTensor(),
    transforms.Normalize(mean, std),  # Same normalization as training
])
```

### Preprocessing Leakage

Computing normalization statistics — mean and standard deviation — on whole dataset, including validation and test, is subtle data leakage. Preprocessing has now "seen" validation distribution. Effect is often small because mean and std change little when you add 10-20% more data. But on small datasets or competitive settings, metrics can inflate measurably. Correct move: compute mean and std on training set only, then use same values for both training and validation.

### Frozen Pretrained Layers You Forgot About

When fine-tuning pretrained model, like BERT for our sentiment classifier, common pattern is freezing pretrained layers first and training only classifier head. Bug comes later: forgetting to unfreeze pretrained layers when full fine-tuning should start.

```python
# Phase 1: Freeze BERT, train only the classifier head
for param in model.bert.parameters():
    param.requires_grad = False

# ... train for a few epochs on just the head ...

# Phase 2: Full fine-tuning — BUG if you forget this!
for param in model.bert.parameters():
    param.requires_grad = True  # Unfreeze BERT layers

# Also: you probably want a smaller learning rate for fine-tuning
optimizer = torch.optim.AdamW([
    {'params': model.bert.parameters(), 'lr': 2e-5},       # Small LR for pretrained
    {'params': model.classifier.parameters(), 'lr': 1e-3},  # Larger LR for head
])
```

Forget to unfreeze and model gets only whatever accuracy randomly initialized head can squeeze from fixed BERT features — maybe 85% instead of 93%. Easy wrong conclusion: BERT is not helping. Real problem: fine-tuning stayed frozen.

#### 🔥 Hard-Won Lesson

Run parameter audit before training starts. Print every parameter name, shape, whether `requires_grad` is True, and optimizer group. Takes five lines. Catches frozen parameters, missing parameters, and optimizer misconfiguration in one pass.

```python
# Parameter audit — run this before every training job
print("=" * 80)
print(f"{'Parameter':<50} {'Shape':<20} {'Grad':>5} {'#Params':>10}")
print("=" * 80)
total_params = 0
trainable_params = 0
for name, param in model.named_parameters():
    n = param.numel()
    total_params += n
    if param.requires_grad:
        trainable_params += n
    print(f"{name:<50} {str(list(param.shape)):<20} {str(param.requires_grad):>5} {n:>10,}")
print("=" * 80)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Frozen parameters: {total_params - trainable_params:,}")
```

## Gradient Clipping: The Safety Net

Gradient clipping is technique you almost always want. Real question is not "should I clip?" but "what threshold?" Idea is simple: if one batch produces unusually large gradient — outlier input, numerical edge case, or unlucky sample mix — cap gradient magnitude before applying update. Direction stays same. Step size gets limited.

### How clip\_grad\_norm\_ Works

PyTorch's `torch.nn.utils.clip_grad_norm_` computes **global gradient norm** — L2 norm of vector made by concatenating all parameter gradients. If norm exceeds `max_norm`, every gradient gets scaled by same factor until total norm becomes `max_norm`. Formula:

Given total gradient norm `||g||` and clipping threshold `max_norm`:

If `||g|| > max_norm`: scale every gradient by `max_norm / ||g||`

If `||g|| <= max_norm`: do nothing

This is global operation — all parameters together, not each parameter alone. Important reason: relative gradient magnitudes across layers stay preserved. If layer A has norm 5 and layer B has norm 3, total norm is 5.83, and you clip to 1.0, both get scaled by 1.0/5.83 ≈ 0.17. Layer A becomes 0.86, layer B 0.51 — same ratio as before. Per-parameter clipping would distort those ratios.

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="A gradient vector g equal to 5 and 3, length 5.83, drawn from the origin. A dashed circle of radius 1 marks max_norm. The clipped vector 0.86 and 0.51 points the same way but ends on the circle."><title>A gradient vector g equal to 5 and 3, length 5.83, drawn from the origin. A dashed circle of radius 1 marks max_norm. The clipped vector 0.86 and 0.51 points the same way but ends on the circle.</title><desc>Clipping shrinks the whole gradient to length 1 along the same direction, so layer A and layer B keep their 5 to 3 ratio.</desc>
<defs><marker id="b0805f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0805g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M80,250 V40"/><path class="ln" d="M70,240 H300"/>
<text class="s m" x="88" y="46">layer B grad</text>
<text class="s m" x="300" y="272" text-anchor="end">layer A grad →</text>
<line class="gr dash" x1="280" y1="120" x2="280" y2="240"/><line class="gr dash" x1="80" y1="120" x2="280" y2="120"/>
<text class="s m" x="280" y="256" text-anchor="middle">5</text><text class="s m" x="120" y="256" text-anchor="middle">1</text><text class="s m" x="72" y="124" text-anchor="end">3</text>
<path class="ln dash" d="M120,240 A40,40 0 0,0 80,200"/>
<text class="s m" x="74" y="198" text-anchor="end">radius 1</text>
<path class="la" d="M80,240 L278.3,121" marker-end="url(#b0805f)"/>
<path class="lo" d="M80,240 L112.6,220.4" marker-end="url(#b0805g)"/>
<text class="s ac" x="286" y="118">g = (5, 3)</text><text class="s ac" x="286" y="136">‖g‖ = 5.83</text>
<text class="s ok" x="128" y="232">clipped (0.86, 0.51)</text>
<text class="s" x="326" y="176">max_norm = 1.0</text>
<text class="s" x="326" y="196">scale = 1/5.83</text>
<text class="s" x="326" y="214">      ≈ 0.17</text>
<text class="s ok" x="326" y="238">A: 5 → 0.86</text>
<text class="s ok" x="326" y="256">B: 3 → 0.51</text>
</svg>
<figcaption>Clipping shrinks the whole gradient to length 1 along the same direction, so layer A and layer B keep their 5 to 3 ratio.</figcaption>
</figure>

```python
# The standard gradient clipping pattern
optimizer.zero_grad()
logits = model(inputs)
loss = criterion(logits, labels)
loss.backward()

# AFTER backward, BEFORE step — order matters!
grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# grad_norm is the ORIGINAL norm before clipping — useful for logging

optimizer.step()

# Log the pre-clip gradient norm to monitor training health
writer.add_scalar('train/grad_norm_preclip', grad_norm.item(), global_step)
```

### Choosing the Clipping Threshold

No universal best value, but good defaults and tuning method exist. HuggingFace Transformers uses `max_norm=1.0` for BERT-style models, and that works for most transformers. RNNs and LSTMs often use 0.5 to 5.0. CNNs with BatchNorm may not need clipping because BatchNorm already stabilizes gradient magnitudes.

Practical method: start without clipping, log gradient norms for first hundred steps, inspect distribution, then set threshold around 90th or 95th percentile. That clips truly anomalous batches while leaving normal training alone.

| **Architecture** | **Typical max\_norm** | **Notes** |
|---|---|---|
| BERT / Transformers | 1.0 | HuggingFace default |
| GPT / Large LMs | 1.0 | Critical for training stability |
| LSTM / GRU | 1.0 – 5.0 | RNNs are prone to gradient spikes |
| ResNet / CNN | 5.0 or none | BatchNorm provides natural stability |
| GAN discriminator | 0.5 – 1.0 | Very unstable training dynamics |

### Monitoring the Clip Rate

If gradients get clipped every step, red flag. Gradient magnitudes are consistently too large, so clipping keeps interfering with optimizer updates. Common causes: learning rate too high, batch size too small so gradients are noisy, or architecture structurally amplifies gradients. If gradients are never clipped, threshold is either well chosen or clipping is unnecessary. Healthy clip rate sits between those extremes: most steps normal, occasional outlier batch tamed.

```python
# Track clip statistics over training
clip_count = 0
total_steps = 0

for inputs, labels in train_loader:
    optimizer.zero_grad()
    loss = criterion(model(inputs), labels)
    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    total_steps += 1
    if grad_norm.item() > 1.0:
        clip_count += 1

    optimizer.step()

    if total_steps % 100 == 0:
        clip_rate = clip_count / total_steps
        print(f"Clip rate: {clip_rate:.1%} over {total_steps} steps")
        # Healthy: 1-10%. Concerning: >50%. Investigate: 100%.
```

#### ⚠️ Warning

`clip_grad_value_` also exists. It clips each gradient element independently into [-value, value]. That is different from norm clipping and usually less useful because it distorts gradient direction. Norm clipping preserves direction and only scales magnitude, which is usually what you want. Use `clip_grad_norm_` unless you have specific reason not to.

## Weight Initialization: Where It All Begins

Initial weight values choose optimizer's starting point. Get them wrong and model may not learn at all — activations saturate, gradients vanish, loss stays at initial value. Get them right and gradient flow stays healthy from first step. Initialization theory is one of deep learning's cleaner mathematical pieces.

### The Core Problem

Consider layer `y = Wx` where `x` has *n* inputs and `W` is weight matrix. Each element of `y` is sum of *n* terms: `y_j = sum(W_ji * x_i)`. If each weight `W_ji` has variance `Var(w)` and each input `x_i` has variance `Var(x)`, with independence, then variance of `y_j` is:

`Var(y) = n × Var(w) × Var(x)`

If `Var(w)` is too large, `Var(y)` greatly exceeds `Var(x)`. Each layer amplifies signal. After 10 layers, activations scale by `(n × Var(w))^10`. If `n × Var(w) = 2`, that is 2^10 = 1024× amplification. Activations explode. If `Var(w)` is too small, each layer attenuates signal, and after 10 layers activations and gradients become tiny.

Goal: choose `Var(w)` so `n × Var(w) ≈ 1`, meaning `Var(w) = 1/n`. Then activation variance stays roughly constant across layers. Core idea. Exact details depend on activation function.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Activation variance over 10 layers on a log scale. With n times Var(w) equal to 2 it grows to 1024 times. Equal to 1 it stays flat. Equal to 0.5, as with Xavier plus ReLU, it falls to about 0.001 times."><title>Activation variance over 10 layers on a log scale. With n times Var(w) equal to 2 it grows to 1024 times. Equal to 1 it stays flat. Equal to 0.5, as with Xavier plus ReLU, it falls to about 0.001 times.</title><desc>Each layer multiplies the signal size by n·Var(w), so after 10 layers a factor of 2 or 0.5 becomes 1024× or 0.001×.</desc>
<path class="ln" d="M60,30 V240 H404"/>
<line class="gr dash" x1="60" y1="40" x2="400" y2="40"/>
<line class="gr dash" x1="60" y1="140" x2="400" y2="140"/>
<line class="gr dash" x1="60" y1="240" x2="400" y2="240"/>
<text class="s m" x="54" y="44" text-anchor="end">1024×</text>
<text class="s m" x="54" y="144" text-anchor="end">1×</text>
<text class="s m" x="54" y="244" text-anchor="end">0.001×</text>
<path class="lw" d="M60,140 L400,40"/>
<path class="lo" d="M60,140 L400,140"/>
<path class="lw" d="M60,140 L400,240"/>
<text class="s wa" x="406" y="44">explodes</text>
<text class="s ok" x="406" y="144">stable</text>
<text class="s wa" x="406" y="244">vanishes</text>
<text class="s wa" x="236" y="112">n·Var(w) = 2</text>
<text class="s ok" x="230" y="134">n·Var(w) = 1: the goal</text>
<text class="s wa" x="150" y="162">n·Var(w) = 0.5 (Xavier + ReLU)</text>
<text class="s m" x="60" y="258" text-anchor="middle">0</text>
<text class="s m" x="230" y="258" text-anchor="middle">5</text>
<text class="s m" x="400" y="258" text-anchor="middle">10</text>
<text class="s m" x="400" y="280" text-anchor="end">layer →</text>
<text class="s m" x="66" y="24">activation variance (log scale)</text>
</svg>
<figcaption>Each layer multiplies the signal size by n·Var(w), so after 10 layers a factor of 2 or 0.5 becomes 1024× or 0.001×.</figcaption>
</figure>

### Xavier / Glorot Initialization (2010)

Xavier Glorot and Yoshua Bengio proposed initializing weights with variance `2 / (fan_in + fan_out)`, where `fan_in` is number of input neurons and `fan_out` is number of output neurons. Averaging fan\_in and fan\_out keeps both forward-pass activations and backward-pass gradients at stable variance. Derivation assumes linear activations or tanh, which is near-linear around zero.

```python
# Xavier/Glorot initialization — designed for tanh or sigmoid
import torch.nn.init as init

linear = nn.Linear(256, 128)
init.xavier_uniform_(linear.weight)   # Uniform distribution variant
# or
init.xavier_normal_(linear.weight)    # Normal distribution variant

# The uniform variant samples from:
# U(-sqrt(6 / (fan_in + fan_out)), sqrt(6 / (fan_in + fan_out)))
# For fan_in=256, fan_out=128: U(-0.125, 0.125)

# The normal variant samples from:
# N(0, 2 / (fan_in + fan_out))
# For fan_in=256, fan_out=128: N(0, 0.0052) i.e., std ≈ 0.072
```

### Kaiming / He Initialization (2015)

Xavier initialization assumes activation is roughly linear near zero. ReLU breaks that. ReLU zeros all negative activations, effectively killing half signal. Use Xavier with ReLU and activation variance halves each layer because half neurons output zero. After 10 layers, activations shrink by 2^(-10) ≈ 0.001×. Gradients suffer same fate.

Kaiming He et al. (2015) fixed this by doubling variance to offset ReLU's 50% kill rate: `Var(w) = 2 / fan_in`. Factor 2 compensates for half the neurons going dead. For Leaky ReLU with negative slope `a`, formula generalizes to `Var(w) = 2 / ((1 + a²) × fan_in)`.

```python
# Kaiming/He initialization — designed for ReLU
linear = nn.Linear(256, 128)
init.kaiming_uniform_(linear.weight, nonlinearity='relu')
# or
init.kaiming_normal_(linear.weight, nonlinearity='relu')

# For Leaky ReLU with negative slope 0.01:
init.kaiming_normal_(linear.weight, a=0.01, nonlinearity='leaky_relu')

# PyTorch's default for nn.Linear is actually Kaiming Uniform
# So if you're using ReLU, you rarely need to change initialization manually
```

### PyTorch Defaults

PyTorch defaults: `nn.Linear` uses Kaiming Uniform, He variant. Good default for ReLU networks. `nn.Conv2d` also uses Kaiming Uniform. `nn.Embedding` initializes from N(0, 1). `nn.LSTM` initializes weights from U(-1/sqrt(hidden\_size), 1/sqrt(hidden\_size)). In practice these defaults work for most architectures. Manual initialization is usually needed only when symptoms appear, like vanishing activations in deep nets or instability in first few steps.

### BatchNorm Makes Initialization Matter Less

One underappreciated BatchNorm benefit: it makes weight initialization less critical. BatchNorm normalizes each layer's activations to zero mean and unit variance during training. So even if weights start badly and activations have wild scales, BatchNorm resets scale each layer. Initialization still matters for very first forward pass before BatchNorm has good statistics, but overall impact drops a lot.

Reason modern BatchNorm architectures like ResNets train so easily. They survive initialization choices that would kill unnormalized networks.

### Transformer Initialization

Transformers use different initialization convention. Standard approach from original GPT and BERT initializes weights from N(0, 0.02). Small standard deviation keeps pre-LayerNorm activations from growing too large early in training. Some implementations also scale residual-path weights by `1/sqrt(N)`, where `N` is number of residual layers, following GPT-2. Goal: keep residual stream output from growing with depth at initialization.

```python
# Transformer-style initialization
def init_transformer_weights(module):
    """Initialize weights following GPT-2 / BERT convention."""
    if isinstance(module, nn.Linear):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        torch.nn.init.ones_(module.weight)
        torch.nn.init.zeros_(module.bias)

model.apply(init_transformer_weights)
```

#### 💡 Key Insight

Rule of thumb: ReLU without BatchNorm needs Kaiming initialization. BatchNorm makes initialization less critical. Transformers usually want small-std convention, 0.02, and sometimes residual scaling. If unsure, PyTorch defaults are reasonable. But verify by printing first-batch activation stats. If some layer output has mean far from zero or variance far from one, initialization is likely culprit.

## Putting It All Together: A Debugging Checklist

Turn whole discussion into checklist. If sentiment classifier — or any model — trains badly, work list in order. Each step either fixes problem or rules out one bug class.

### Before Training Starts

**1. Data sanity check.** Print a few samples. Decode token IDs back to text. Verify labels match content. Check shapes, dtypes, and value ranges. Two minutes. Catches most bugs.

**2. Parameter audit.** Print parameter names, shapes, `requires_grad` status, and total counts. Verify nothing froze by accident and optimizer sees all trainable parameters.

**3. Initial loss check.** Run one batch forward, compute loss, compare with random-guess baseline `-log(1/C)`. If value is far off, investigate before training.

**4. Single-batch overfit test.** Train one fixed batch for 500 steps. Loss must reach near-zero. If not, fundamental bug exists. Fix it first.

### During Training

**5. Monitor loss per batch**, not per epoch. Look for spikes, plateaus, and divergence.

**6. Monitor gradient norms.** Track global norm each step and per-layer norms periodically. Alert when norm crosses threshold.

**7. Gradient clipping enabled.** `max_norm=1.0` is safe default. Log clip rate.

**8. model.eval() for validation, model.train() for training.** Every time. No exceptions.

**9. loss.item() for logging.** Never store loss tensor itself in list.

**10. Separate transforms for train and val.** Random augmentation only on training data.

### When Things Go Wrong

**11. NaN loss?** Check numerical instability: `log(0)`, `sqrt(0)`, `exp(large)`. Add epsilon guards. If using mixed precision, verify GradScaler setup. Use `detect_anomaly()` to find exact op.

**12. Loss plateaus?** Run learning-rate finder. Check optimizer is stepping; scheduler may have driven LR to zero. Verify all layers have non-zero gradients.

**13. Val loss diverges while train loss drops?** Overfitting. Add dropout, weight decay, data augmentation, or more data.

**14. Both losses high?** Underfitting. Increase model capacity, raise learning rate, or train longer.

**15. Results differ between runs?** Seed all RNGs, set deterministic flags, use `worker_init_fn`. Accept that cross-machine reproducibility is approximate.

```python
# The complete, battle-tested training loop for our sentiment classifier
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
import random
import numpy as np

# ---- REPRODUCIBILITY ----
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
seed_everything(42)

# ---- MODEL ----
model = SentimentModel(vocab_size=10000).cuda()

# ---- PARAMETER AUDIT ----
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Parameters: {total:,} total, {trainable:,} trainable")

# ---- OPTIMIZER AND SCHEDULER ----
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
criterion = nn.CrossEntropyLoss()
scaler = GradScaler()

# ---- INITIAL LOSS CHECK ----
model.eval()
with torch.no_grad():
    sample_batch = next(iter(train_loader))
    init_loss = criterion(model(sample_batch[0].cuda()), sample_batch[1].cuda())
    expected = torch.log(torch.tensor(2.0))  # 2-class: 0.693
    print(f"Initial loss: {init_loss.item():.4f} (expected: {expected.item():.4f})")
model.train()

# ---- TRAINING LOOP ----
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    clip_count = 0

    for step, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.cuda(), labels.cuda()
        optimizer.zero_grad()

        with autocast(device_type='cuda'):
            logits = model(inputs)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        # Gradient clipping — log the pre-clip norm
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if grad_norm.item() > 1.0:
            clip_count += 1

        scaler.step(optimizer)
        scaler.update()

        # Safe logging — .item() detaches from graph
        batch_loss = loss.item()
        epoch_loss += batch_loss

        if torch.isnan(loss):
            print(f"NaN at epoch {epoch}, step {step}. Stopping.")
            break

    scheduler.step()

    # ---- VALIDATION (eval mode!) ----
    model.eval()
    val_loss = 0.0
    correct = 0
    total_samples = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.cuda(), labels.cuda()
            logits = model(inputs)
            val_loss += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total_samples += labels.size(0)

    val_loss /= total_samples
    val_acc = correct / total_samples
    avg_train_loss = epoch_loss / len(train_loader)

    print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, "
          f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}, "
          f"clip_rate={clip_count/len(train_loader):.1%}, "
          f"lr={optimizer.param_groups[0]['lr']:.2e}")

    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model.pt')
    else:
        patience_counter += 1
        if patience_counter >= 5:
            print("Early stopping triggered.")
            break
```

That is training loop I use for every new project, sentiment classifier or not. Not shortest loop. It includes monitoring, clipping, mixed precision, reproducibility, and early stopping. Each feature has saved me debugging hours at least once. Extra 20 lines pay for themselves when first training run goes bad.

#### 💡 Key Insight

Debugging deep learning training is not about memorizing every failure mode. It is about following system — data, loss, gradients, architecture — and working methodically. Bugs here cover about 95% of failures I see in practice. Remaining 5% are novel, and by then you have enough evidence to diagnose them.

## Recall
1. What is the single-batch overfit test, and what result should you expect?
2. What initial loss do you expect for a 10-class classifier, and what does it mean if the loss is far from it?
3. Why does the double softmax bug not crash, and how do you fix it?
4. Name four sources of nondeterminism in a PyTorch training pipeline.
5. How does `clip_grad_norm_` scale gradients, and why is it a global operation?

<details><summary>Answers</summary>

1. Train on one fixed batch for 500-1000 steps. Loss should drop near zero (for the 2-class example, below 0.01 after 500 steps) and accuracy should reach 1.0. If not, you have a bug.
2. `-log(1/10) = log(10) ≈ 2.303`. Much lower means class bias before training (maybe a leak or bad last-layer bias); much higher means the loss computes something unexpected, such as a double softmax.
3. `nn.CrossEntropyLoss` already applies log-softmax, so the loss is still valid and gradients still flow; only the landscape is distorted and accuracy drops. Return raw logits from the model.
4. Any four of: separate Python, NumPy and PyTorch RNGs; CUDA atomic ops; cuDNN benchmark mode and non-deterministic algorithms; DataLoader worker random states; Python hash randomization.
5. If total norm `||g||` is above `max_norm`, every gradient is scaled by `max_norm / ||g||`; otherwise nothing changes. It uses all parameters together so relative gradient sizes across layers stay the same.

</details>

## Related on BackpropBytes
- [124 — Training loop stability](../topics/124-training-loop-stability.html)
- [051 — Gradient checking](../topics/051-gradient-checking.html)
- [123 — Epsilon selection](../topics/123-epsilon-selection.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [126 — FP32 → FP16 mixed precision (2017) — loss scaling needed for FP16's narrow range](../topics/126-fp16-mixed-precision-loss-scaling.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
