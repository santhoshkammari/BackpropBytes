# Nice to Know

## Idea

Eleven short ideas you do not need to ship a model, but you need for reading papers, senior interviews and debugging strange training behavior. Each one is self-contained — skip around.

## Picture

```mermaid
flowchart LR
    accTitle: Nice to Know
    accDescr: Flowchart: Nice to Know; Capacity: Universal Approximation, Neural Tangent Kernel; Overparameterization: Lottery Ticket, Double Descent; Training surprises: Grokking, Loss ...
  N["Nice to Know"] --> A["Capacity: Universal Approximation, Neural Tangent Kernel"]
  N --> B["Overparameterization: Lottery Ticket, Double Descent"]
  N --> C["Training surprises: Grokking, Loss Landscape"]
  N --> D["Small models: Knowledge Distillation"]
  N --> E["Automation: Neural Architecture Search"]
  N --> F["History: Hopfield networks to attention"]
  N --> G["Recurrence: Backprop Through Time"]
  N --> H["Hard examples: Focal Loss"]
```

Category of deep learning knowledge in frustrating middle ground. Don't need it to build models or ship products. But reading papers, senior interviews, debugging bizarre training behavior — lack hits like wall. Some: theoretical curiosities that turned out to matter. Some: phenomena that broke old intuitions. All: knowing name and core idea saves hours of confusion.

Ordered roughly from most practical to most theoretical. Each self-contained — skip around freely.

### Universal Approximation Theorem — The Most Misquoted Result in Deep Learning

Statement you hear everywhere: "Neural networks are universal function approximators." True. Almost completely useless on its own.

Cybenko (1989) and Hornik (1991) proved: neural network with *single* hidden layer and sufficient neurons can approximate any continuous function on compact set to arbitrary precision. Sounds like mic drop. It's not.

Theorem is existence proof — says network *can* represent any function. Says nothing about whether gradient descent will *find* right weights, how many neurons "sufficient" means (could be astronomical), how much data needed, or whether result generalizes. Like saying "somewhere in Library of Babel, book contains cure for cancer." True. Not helpful.

Follow-up question matters more: if single wide layer suffices, why use deep networks? Depth exponentially more parameter-efficient than width. Telgarsky (2016) showed functions that k-layer network represents compactly would require exponentially many neurons in shallower network. Deep networks build hierarchical representations — edges → textures → parts → objects. Single-layer network would need to memorize every combination flat.

Theorem matters for conversation it opens: expressiveness was never bottleneck. Optimization and generalization were, still are. Interview follow-up to "networks approximate any function": "So can high-degree polynomial. What makes neural nets *actually* work?" Answer leads to loss landscape, SGD dynamics, implicit regularization — real story of deep learning success.

### The Lottery Ticket Hypothesis — Why Overparameterization Isn't Waste

Frankle and Carlin (2019) asked: does large network succeed because it *needs* all parameters, or because somewhere inside, buried among millions of weights, much smaller network could do job alone?

Answer: latter. Through iterative magnitude pruning — train, remove smallest weights, rewind survivors to original random initialization, repeat — they found sparse subnetworks matching full network accuracy. Often less than 10% of original size. Called them **winning tickets**.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Iterative magnitude pruning: train, prune the smallest weights, rewind the survivors to their original initialization, and repeat. The result is a winning ticket under 10 percent of the weights with the same accuracy. Re-initializing it randomly makes accuracy collapse."><title>Iterative magnitude pruning: train, prune the smallest weights, rewind the survivors to their original initialization, and repeat. The result is a winning ticket under 10 percent of the weights with the same accuracy. Re-initializing it randomly makes accuracy collapse.</title><desc>Train, prune, rewind, repeat: what is left is a small subnetwork that trains as well as the full one, but only from its original start.</desc>
<defs><marker id="b0705b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0705b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="36" width="140" height="40" rx="5"/>
<text x="90" y="59.9" text-anchor="middle">1 train</text>
<rect class="bxa" x="200" y="36" width="170" height="40" rx="5"/>
<text x="285" y="59.9" text-anchor="middle">2 prune smallest</text>
<rect class="bxa" x="200" y="110" width="170" height="44" rx="5"/>
<text x="285" y="135.9" text-anchor="middle">3 rewind to init</text>
<path class="la" d="M160,56 H198" marker-end="url(#b0705b1)"/>
<path class="la" d="M285,76 V108" marker-end="url(#b0705b1)"/>
<path class="la" d="M200,132 H90 V78" marker-end="url(#b0705b1)"/>
<text class="s m" x="100" y="150">repeat</text>
<path class="ln dash" d="M285,154 V184" marker-end="url(#b0705b2)"/>
<rect class="bxo" x="20" y="186" width="450" height="36" rx="5"/>
<text x="245" y="207.9" text-anchor="middle">winning ticket: &lt; 10% of weights, same accuracy</text>
<text class="s wa" x="20" y="244">same structure, random re-init: accuracy collapses</text>
</svg>
<figcaption>Train, prune, rewind, repeat: what is left is a small subnetwork that trains as well as the full one, but only from its original start.</figcaption>
</figure>

Analogy: lottery. Training large network = buying thousand tickets. Don't need all to win — more tickets increases odds of holding winner. Large network succeeds not because every parameter pulls weight. Succeeds because within vast random initialization, at least one subnetwork landed on initialization that makes training converge.

Critical catch: magic is in *initialization*, not structure. Find winning ticket's architecture but reinitialize randomly → performance collapses. Specific random starting values matter enormously. Shook assumptions about what makes training work.

Practical value: model compression and edge deployment — prune 90%+ weights without meaningful loss. Deeper answer: why overparameterized models easier to train than small ones? Not because they need capacity. Extra parameters increase probability of containing trainable subnetwork. Larger haystack doesn't make needle bigger — means more needles.

Limitation: circular and expensive. Must train full network to find winning ticket. "Late rewinding" (reset to early training rather than initialization) improved scalability. Core insight — most trained network parameters deletable without consequence — reshaped thinking about model efficiency.

### Double Descent — The Bias-Variance Curve Was Incomplete

Every ML textbook has U-shaped curve: too few parameters → underfitting, too many → overfitting. Sweet spot in middle. Clean, elegant, and incomplete.

Belkin et al. (2019) documented what practitioners quietly noticed: keep adding parameters *past* overfitting peak, test error drops again. Curve isn't U-shaped. More like rollercoaster — error falls, rises to peak at **interpolation threshold** (model has exactly enough capacity to fit every training point), then falls again into second valley.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Test error against number of parameters. Error first falls, then rises to a peak at the interpolation threshold where training error reaches zero, then falls again into a second, lower valley."><title>Test error against number of parameters. Error first falls, then rises to a peak at the interpolation threshold where training error reaches zero, then falls again into a second, lower valley.</title><desc>Test error peaks right where the model can just barely fit every training point, then falls again with more parameters.</desc>
<line class="gr" x1="50" y1="200" x2="450" y2="200"/>
<line class="gr" x1="50" y1="206" x2="50" y2="36"/>
<line class="gr dash" x1="210" y1="200" x2="210" y2="46"/>
<path class="la" d="M50.0,104.0 L52.0,106.1 L54.0,108.1 L56.0,110.1 L58.0,111.9 L60.0,113.7 L62.0,115.4 L64.0,117.0 L66.0,118.5 L68.0,120.0 L70.0,121.4 L72.0,122.7 L74.0,124.0 L76.0,125.3 L78.0,126.4 L80.0,127.6 L82.0,128.6 L84.0,129.7 L86.0,130.7 L88.0,131.6 L90.0,132.5 L92.0,133.4 L94.0,134.2 L96.0,135.0 L98.0,135.7 L100.0,136.4 L102.0,137.1 L104.0,137.8 L106.0,138.4 L108.0,139.0 L110.0,139.6 L112.0,140.1 L114.0,140.7 L116.0,141.2 L118.0,141.7 L120.0,142.1 L122.0,142.6 L124.0,143.0 L126.0,143.4 L128.0,143.8 L130.0,144.1 L132.0,144.5 L134.0,144.8 L136.0,145.1 L138.0,145.4 L140.0,145.6 L142.0,145.8 L144.0,146.0 L146.0,146.2 L148.0,146.2 L150.0,146.3 L152.0,146.2 L154.0,146.0 L156.0,145.7 L158.0,145.3 L160.0,144.7 L162.0,143.8 L164.0,142.8 L166.0,141.5 L168.0,139.8 L170.0,137.9 L172.0,135.5 L174.0,132.8 L176.0,129.7 L178.0,126.2 L180.0,122.3 L182.0,118.0 L184.0,113.4 L186.0,108.6 L188.0,103.5 L190.0,98.3 L192.0,93.1 L194.0,88.1 L196.0,83.2 L198.0,78.7 L200.0,74.7 L202.0,71.3 L204.0,68.6 L206.0,66.7 L208.0,65.6 L210.0,65.4 L212.0,66.1 L214.0,67.8 L216.0,70.2 L218.0,73.5 L220.0,77.4 L222.0,82.0 L224.0,87.1 L226.0,92.5 L228.0,98.1 L230.0,103.9 L232.0,109.6 L234.0,115.3 L236.0,120.8 L238.0,126.0 L240.0,130.9 L242.0,135.4 L244.0,139.6 L246.0,143.3 L248.0,146.7 L250.0,149.6 L252.0,152.2 L254.0,154.5 L256.0,156.5 L258.0,158.2 L260.0,159.7 L262.0,160.9 L264.0,162.0 L266.0,162.9 L268.0,163.7 L270.0,164.4 L272.0,165.0 L274.0,165.5 L276.0,166.0 L278.0,166.4 L280.0,166.8 L282.0,167.1 L284.0,167.5 L286.0,167.7 L288.0,168.0 L290.0,168.2 L292.0,168.5 L294.0,168.7 L296.0,168.9 L298.0,169.0 L300.0,169.2 L302.0,169.3 L304.0,169.5 L306.0,169.6 L308.0,169.7 L310.0,169.9 L312.0,170.0 L314.0,170.1 L316.0,170.1 L318.0,170.2 L320.0,170.3 L322.0,170.4 L324.0,170.4 L326.0,170.5 L328.0,170.6 L330.0,170.6 L332.0,170.6 L334.0,170.7 L336.0,170.7 L338.0,170.8 L340.0,170.8 L342.0,170.8 L344.0,170.9 L346.0,170.9 L348.0,170.9 L350.0,170.9 L352.0,171.0 L354.0,171.0 L356.0,171.0 L358.0,171.0 L360.0,171.0 L362.0,171.0 L364.0,171.0 L366.0,171.1 L368.0,171.1 L370.0,171.1 L372.0,171.1 L374.0,171.1 L376.0,171.1 L378.0,171.1 L380.0,171.1 L382.0,171.1 L384.0,171.1 L386.0,171.1 L388.0,171.1 L390.0,171.1 L392.0,171.1 L394.0,171.1 L396.0,171.2 L398.0,171.2 L400.0,171.2 L402.0,171.2 L404.0,171.2 L406.0,171.2 L408.0,171.2 L410.0,171.2 L412.0,171.2 L414.0,171.2 L416.0,171.2 L418.0,171.2 L420.0,171.2 L422.0,171.2 L424.0,171.2 L426.0,171.2 L428.0,171.2 L430.0,171.2 L432.0,171.2 L434.0,171.2 L436.0,171.2 L438.0,171.2 L440.0,171.2 L442.0,171.2 L444.0,171.2 L446.0,171.2 L448.0,171.2 L450.0,171.2"/>
<path class="ln dash" d="M50.0,138.5 L52.0,139.7 L54.0,141.0 L56.0,142.2 L58.0,143.4 L60.0,144.6 L62.0,145.7 L64.0,146.9 L66.0,148.1 L68.0,149.2 L70.0,150.4 L72.0,151.5 L74.0,152.6 L76.0,153.7 L78.0,154.8 L80.0,155.9 L82.0,157.0 L84.0,158.1 L86.0,159.1 L88.0,160.2 L90.0,161.2 L92.0,162.2 L94.0,163.3 L96.0,164.3 L98.0,165.3 L100.0,166.2 L102.0,167.2 L104.0,168.2 L106.0,169.1 L108.0,170.1 L110.0,171.0 L112.0,171.9 L114.0,172.9 L116.0,173.8 L118.0,174.6 L120.0,175.5 L122.0,176.4 L124.0,177.2 L126.0,178.1 L128.0,178.9 L130.0,179.7 L132.0,180.5 L134.0,181.3 L136.0,182.1 L138.0,182.9 L140.0,183.6 L142.0,184.4 L144.0,185.1 L146.0,185.8 L148.0,186.5 L150.0,187.2 L152.0,187.9 L154.0,188.5 L156.0,189.2 L158.0,189.8 L160.0,190.4 L162.0,191.0 L164.0,191.6 L166.0,192.2 L168.0,192.8 L170.0,193.3 L172.0,193.8 L174.0,194.3 L176.0,194.8 L178.0,195.3 L180.0,195.8 L182.0,196.2 L184.0,196.6 L186.0,197.0 L188.0,197.4 L190.0,197.8 L192.0,198.1 L194.0,198.5 L196.0,198.8 L198.0,199.0 L200.0,199.3 L202.0,199.5 L204.0,199.7 L206.0,199.8 L208.0,199.9 L210.0,200.0 L212.0,200.0 L214.0,200.0 L216.0,200.0 L218.0,200.0 L220.0,200.0 L222.0,200.0 L224.0,200.0 L226.0,200.0 L228.0,200.0 L230.0,200.0 L232.0,200.0 L234.0,200.0 L236.0,200.0 L238.0,200.0 L240.0,200.0 L242.0,200.0 L244.0,200.0 L246.0,200.0 L248.0,200.0 L250.0,200.0 L252.0,200.0 L254.0,200.0 L256.0,200.0 L258.0,200.0 L260.0,200.0 L262.0,200.0 L264.0,200.0 L266.0,200.0 L268.0,200.0 L270.0,200.0 L272.0,200.0 L274.0,200.0 L276.0,200.0 L278.0,200.0 L280.0,200.0 L282.0,200.0 L284.0,200.0 L286.0,200.0 L288.0,200.0 L290.0,200.0 L292.0,200.0 L294.0,200.0 L296.0,200.0 L298.0,200.0 L300.0,200.0 L302.0,200.0 L304.0,200.0 L306.0,200.0 L308.0,200.0 L310.0,200.0 L312.0,200.0 L314.0,200.0 L316.0,200.0 L318.0,200.0 L320.0,200.0 L322.0,200.0 L324.0,200.0 L326.0,200.0 L328.0,200.0 L330.0,200.0 L332.0,200.0 L334.0,200.0 L336.0,200.0 L338.0,200.0 L340.0,200.0 L342.0,200.0 L344.0,200.0 L346.0,200.0 L348.0,200.0 L350.0,200.0 L352.0,200.0 L354.0,200.0 L356.0,200.0 L358.0,200.0 L360.0,200.0 L362.0,200.0 L364.0,200.0 L366.0,200.0 L368.0,200.0 L370.0,200.0 L372.0,200.0 L374.0,200.0 L376.0,200.0 L378.0,200.0 L380.0,200.0 L382.0,200.0 L384.0,200.0 L386.0,200.0 L388.0,200.0 L390.0,200.0 L392.0,200.0 L394.0,200.0 L396.0,200.0 L398.0,200.0 L400.0,200.0 L402.0,200.0 L404.0,200.0 L406.0,200.0 L408.0,200.0 L410.0,200.0 L412.0,200.0 L414.0,200.0 L416.0,200.0 L418.0,200.0 L420.0,200.0 L422.0,200.0 L424.0,200.0 L426.0,200.0 L428.0,200.0 L430.0,200.0 L432.0,200.0 L434.0,200.0 L436.0,200.0 L438.0,200.0 L440.0,200.0 L442.0,200.0 L444.0,200.0 L446.0,200.0 L448.0,200.0 L450.0,200.0"/>
<text class="s" x="210" y="34" text-anchor="middle">interpolation threshold</text>
<text class="s m" x="62" y="66">classic U</text>
<text class="s ok" x="298" y="120">second descent</text>
<text class="s m" x="298" y="190">train error = 0</text>
<text class="s m" x="450" y="218" text-anchor="end">parameters →</text>
<path class="la" d="M60,236 H86"/>
<text class="s ac" x="94" y="240">test error</text>
<path class="ln dash" d="M250,236 H276"/>
<text class="s m" x="284" y="240">train error</text>
</svg>
<figcaption>Test error peaks right where the model can just barely fit every training point, then falls again with more parameters.</figcaption>
</figure>

Interpolation threshold = worst place to be. Model forced to thread needle — pass through every training point with no room to spare, resulting function wildly jagged. Give more parameters than strictly needed → counterintuitive: among many functions fitting data perfectly, SGD's implicit regularization gravitates toward simpler ones. Extra capacity doesn't cause more overfitting — enables optimizer to find smoother solutions.

Shows up on three axes. Model-wise: wider/deeper networks past threshold generalize better. Epoch-wise: training longer shows same pattern — worsens then improves. Sample-wise (most surprising): near threshold, *adding more training data* can temporarily make things worse before better.

Double descent ≠ "always make models bigger." Means classical bias-variance tradeoff is local picture, not full landscape. Regularization smooths out peak. Scaling laws more reliable guide than U-curve. But understanding interpolation threshold — why it's dangerous — separates hyperparameter tuners from people who understand *why* configurations fail.

### Grokking — When Training Loss Lies to You

Once training loss converges, model learned what it's going to learn. Early stopping, checkpoint, move on. Power et al. (2022) showed scenario where that intuition is dead wrong.

On small algorithmic tasks — modular arithmetic, permutation groups — networks memorized training data instantly. Near-perfect training accuracy, near-chance test accuracy. Classic overfitting. Every instinct says stop. They kept training. Thousands of epochs later, no changes to LR/data/architecture, test accuracy suddenly jumped near-zero → near-perfect. Network had **grokked** — term from Robert Heinlein meaning "understand completely."

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Accuracy against training steps on a log scale. Training accuracy reaches near 100 percent almost at once. Test accuracy stays near chance for thousands of epochs, then suddenly jumps to near perfect."><title>Accuracy against training steps on a log scale. Training accuracy reaches near 100 percent almost at once. Test accuracy stays near chance for thousands of epochs, then suddenly jumps to near perfect.</title><desc>Train accuracy is perfect early; test accuracy sits near chance for a long time, then jumps: the network grokked.</desc>
<defs><marker id="b0705d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="gr" x1="50" y1="190" x2="450" y2="190"/>
<line class="gr" x1="50" y1="194" x2="50" y2="40"/>
<text class="s m" x="56" y="42">100%</text>
<path class="ln dash" d="M50.0,184.7 L52.0,184.3 L54.0,183.8 L56.0,183.1 L58.0,182.2 L60.0,181.0 L62.0,179.4 L64.0,177.3 L66.0,174.6 L68.0,171.1 L70.0,166.7 L72.0,161.3 L74.0,154.7 L76.0,147.0 L78.0,138.2 L80.0,128.6 L82.0,118.6 L84.0,108.6 L86.0,99.0 L88.0,90.2 L90.0,82.5 L92.0,75.9 L94.0,70.5 L96.0,66.1 L98.0,62.6 L100.0,59.9 L102.0,57.8 L104.0,56.2 L106.0,55.0 L108.0,54.1 L110.0,53.4 L112.0,52.9 L114.0,52.5 L116.0,52.2 L118.0,52.0 L120.0,51.8 L122.0,51.7 L124.0,51.6 L126.0,51.6 L128.0,51.5 L130.0,51.5 L132.0,51.5 L134.0,51.5 L136.0,51.4 L138.0,51.4 L140.0,51.4 L142.0,51.4 L144.0,51.4 L146.0,51.4 L148.0,51.4 L150.0,51.4 L152.0,51.4 L154.0,51.4 L156.0,51.4 L158.0,51.4 L160.0,51.4 L162.0,51.4 L164.0,51.4 L166.0,51.4 L168.0,51.4 L170.0,51.4 L172.0,51.4 L174.0,51.4 L176.0,51.4 L178.0,51.4 L180.0,51.4 L182.0,51.4 L184.0,51.4 L186.0,51.4 L188.0,51.4 L190.0,51.4 L192.0,51.4 L194.0,51.4 L196.0,51.4 L198.0,51.4 L200.0,51.4 L202.0,51.4 L204.0,51.4 L206.0,51.4 L208.0,51.4 L210.0,51.4 L212.0,51.4 L214.0,51.4 L216.0,51.4 L218.0,51.4 L220.0,51.4 L222.0,51.4 L224.0,51.4 L226.0,51.4 L228.0,51.4 L230.0,51.4 L232.0,51.4 L234.0,51.4 L236.0,51.4 L238.0,51.4 L240.0,51.4 L242.0,51.4 L244.0,51.4 L246.0,51.4 L248.0,51.4 L250.0,51.4 L252.0,51.4 L254.0,51.4 L256.0,51.4 L258.0,51.4 L260.0,51.4 L262.0,51.4 L264.0,51.4 L266.0,51.4 L268.0,51.4 L270.0,51.4 L272.0,51.4 L274.0,51.4 L276.0,51.4 L278.0,51.4 L280.0,51.4 L282.0,51.4 L284.0,51.4 L286.0,51.4 L288.0,51.4 L290.0,51.4 L292.0,51.4 L294.0,51.4 L296.0,51.4 L298.0,51.4 L300.0,51.4 L302.0,51.4 L304.0,51.4 L306.0,51.4 L308.0,51.4 L310.0,51.4 L312.0,51.4 L314.0,51.4 L316.0,51.4 L318.0,51.4 L320.0,51.4 L322.0,51.4 L324.0,51.4 L326.0,51.4 L328.0,51.4 L330.0,51.4 L332.0,51.4 L334.0,51.4 L336.0,51.4 L338.0,51.4 L340.0,51.4 L342.0,51.4 L344.0,51.4 L346.0,51.4 L348.0,51.4 L350.0,51.4 L352.0,51.4 L354.0,51.4 L356.0,51.4 L358.0,51.4 L360.0,51.4 L362.0,51.4 L364.0,51.4 L366.0,51.4 L368.0,51.4 L370.0,51.4 L372.0,51.4 L374.0,51.4 L376.0,51.4 L378.0,51.4 L380.0,51.4 L382.0,51.4 L384.0,51.4 L386.0,51.4 L388.0,51.4 L390.0,51.4 L392.0,51.4 L394.0,51.4 L396.0,51.4 L398.0,51.4 L400.0,51.4 L402.0,51.4 L404.0,51.4 L406.0,51.4 L408.0,51.4 L410.0,51.4 L412.0,51.4 L414.0,51.4 L416.0,51.4 L418.0,51.4 L420.0,51.4 L422.0,51.4 L424.0,51.4 L426.0,51.4 L428.0,51.4 L430.0,51.4 L432.0,51.4 L434.0,51.4 L436.0,51.4 L438.0,51.4 L440.0,51.4 L442.0,51.4 L444.0,51.4 L446.0,51.4 L448.0,51.4 L450.0,51.4"/>
<path class="la" d="M50.0,184.4 L52.0,184.4 L54.0,184.4 L56.0,184.4 L58.0,184.4 L60.0,184.4 L62.0,184.4 L64.0,184.4 L66.0,184.4 L68.0,184.4 L70.0,184.4 L72.0,184.4 L74.0,184.4 L76.0,184.4 L78.0,184.4 L80.0,184.4 L82.0,184.4 L84.0,184.4 L86.0,184.4 L88.0,184.4 L90.0,184.4 L92.0,184.4 L94.0,184.4 L96.0,184.4 L98.0,184.4 L100.0,184.4 L102.0,184.4 L104.0,184.4 L106.0,184.4 L108.0,184.4 L110.0,184.4 L112.0,184.4 L114.0,184.4 L116.0,184.4 L118.0,184.4 L120.0,184.4 L122.0,184.4 L124.0,184.4 L126.0,184.4 L128.0,184.4 L130.0,184.4 L132.0,184.4 L134.0,184.4 L136.0,184.4 L138.0,184.4 L140.0,184.4 L142.0,184.4 L144.0,184.4 L146.0,184.4 L148.0,184.4 L150.0,184.4 L152.0,184.4 L154.0,184.4 L156.0,184.4 L158.0,184.4 L160.0,184.4 L162.0,184.4 L164.0,184.4 L166.0,184.4 L168.0,184.4 L170.0,184.4 L172.0,184.4 L174.0,184.4 L176.0,184.4 L178.0,184.4 L180.0,184.4 L182.0,184.4 L184.0,184.4 L186.0,184.4 L188.0,184.4 L190.0,184.4 L192.0,184.4 L194.0,184.4 L196.0,184.4 L198.0,184.4 L200.0,184.4 L202.0,184.4 L204.0,184.4 L206.0,184.4 L208.0,184.4 L210.0,184.4 L212.0,184.4 L214.0,184.4 L216.0,184.4 L218.0,184.4 L220.0,184.4 L222.0,184.4 L224.0,184.4 L226.0,184.4 L228.0,184.4 L230.0,184.4 L232.0,184.4 L234.0,184.4 L236.0,184.4 L238.0,184.4 L240.0,184.4 L242.0,184.4 L244.0,184.4 L246.0,184.4 L248.0,184.4 L250.0,184.4 L252.0,184.4 L254.0,184.4 L256.0,184.4 L258.0,184.4 L260.0,184.3 L262.0,184.3 L264.0,184.3 L266.0,184.3 L268.0,184.3 L270.0,184.3 L272.0,184.2 L274.0,184.2 L276.0,184.1 L278.0,184.1 L280.0,184.0 L282.0,183.9 L284.0,183.8 L286.0,183.7 L288.0,183.5 L290.0,183.3 L292.0,183.1 L294.0,182.8 L296.0,182.5 L298.0,182.0 L300.0,181.5 L302.0,180.9 L304.0,180.1 L306.0,179.2 L308.0,178.2 L310.0,176.9 L312.0,175.3 L314.0,173.5 L316.0,171.3 L318.0,168.7 L320.0,165.7 L322.0,162.3 L324.0,158.4 L326.0,153.9 L328.0,149.0 L330.0,143.6 L332.0,137.8 L334.0,131.6 L336.0,125.2 L338.0,118.6 L340.0,112.0 L342.0,105.6 L344.0,99.4 L346.0,93.6 L348.0,88.2 L350.0,83.3 L352.0,78.8 L354.0,74.9 L356.0,71.5 L358.0,68.5 L360.0,65.9 L362.0,63.7 L364.0,61.9 L366.0,60.3 L368.0,59.0 L370.0,58.0 L372.0,57.1 L374.0,56.3 L376.0,55.7 L378.0,55.2 L380.0,54.7 L382.0,54.4 L384.0,54.1 L386.0,53.9 L388.0,53.7 L390.0,53.5 L392.0,53.4 L394.0,53.3 L396.0,53.2 L398.0,53.1 L400.0,53.1 L402.0,53.0 L404.0,53.0 L406.0,52.9 L408.0,52.9 L410.0,52.9 L412.0,52.9 L414.0,52.9 L416.0,52.9 L418.0,52.8 L420.0,52.8 L422.0,52.8 L424.0,52.8 L426.0,52.8 L428.0,52.8 L430.0,52.8 L432.0,52.8 L434.0,52.8 L436.0,52.8 L438.0,52.8 L440.0,52.8 L442.0,52.8 L444.0,52.8 L446.0,52.8 L448.0,52.8 L450.0,52.8"/>
<text class="s m" x="100" y="78">train: memorized fast</text>
<text class="s ac" x="110" y="172">test: stuck near chance</text>
<text class="s ok" x="316" y="100" text-anchor="end">grokked: sudden jump</text>
<path class="lo" d="M318,104 L328,146" marker-end="url(#b0705d1)"/>
<text class="s m" x="450" y="208" text-anchor="end">training steps (log) →</text>
<text class="s m" x="50" y="228">weight decay makes the jump come sooner</text>
</svg>
<figcaption>Train accuracy is perfect early; test accuracy sits near chance for a long time, then jumps: the network grokked.</figcaption>
</figure>

What happened inside? Mechanistic interpretability (Neel Nanda et al.) revealed: during long memorization plateau, network slowly growing second internal circuit capturing actual algorithmic structure. Memorization circuit dominated (head start). Generalizing circuit, once strong enough, took over abruptly. Transition = phase change, not gradual improvement.

Weight decay accelerates grokking dramatically. Makes sense — regularization penalizes complex memorization circuit more than simpler generalizing one, giving latter competitive advantage. Broader theme: regularization doesn't prevent learning, steers *which* solution network converges to.

Practical limitation: grokking demonstrated mostly on small structured datasets with clear algorithmic patterns. Whether it occurs in large-scale training remains open. Core insight worth internalizing: converged training loss ≠ model finished discovering useful structure. Small dataset, test metrics stuck? Maybe answer isn't "more data" or "different architecture." Maybe patience and weight decay.

### Knowledge Distillation — The Teacher's Mistakes Are the Lesson

Hinton, Vinyals, and Dean (2015) asked backwards-sounding question: can small network learn better from large network's *wrong* answers than from ground truth labels?

Yes. When teacher model outputs "80% cat, 15% tiger, 3% lion, 2% dog," that distribution carries far richer information than hard label "cat." Teacher says: this cat looks somewhat like tiger, bit like lion, barely like dog. Relationships between classes — what Hinton called **dark knowledge** — invisible in one-hot label but encoded in soft output.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Left: the hard label is 1 for cat and 0 for tiger, lion and dog. Right: the teacher outputs 0.80 cat, 0.15 tiger, 0.03 lion, 0.02 dog, which also says the cat looks a bit like a tiger."><title>Left: the hard label is 1 for cat and 0 for tiger, lion and dog. Right: the teacher outputs 0.80 cat, 0.15 tiger, 0.03 lion, 0.02 dog, which also says the cat looks a bit like a tiger.</title><desc>The soft output keeps how classes relate (cat is closer to tiger than to dog); the hard label throws that away.</desc>
<text class="h" x="30" y="24">hard label</text>
<text class="h" x="260" y="24">teacher output</text>
<line class="gr" x1="20" y1="170" x2="460" y2="170"/>
<rect class="bx" x="30" y="50" width="40" height="120" rx="2"/>
<text class="s" x="50" y="44" text-anchor="middle">1</text>
<text class="s m" x="50" y="186" text-anchor="middle">cat</text>
<text class="s" x="102" y="164" text-anchor="middle">0</text>
<text class="s m" x="102" y="186" text-anchor="middle">tiger</text>
<text class="s" x="154" y="164" text-anchor="middle">0</text>
<text class="s m" x="154" y="186" text-anchor="middle">lion</text>
<text class="s" x="206" y="164" text-anchor="middle">0</text>
<text class="s m" x="206" y="186" text-anchor="middle">dog</text>
<rect class="bxa" x="260" y="74" width="40" height="96" rx="2"/>
<text class="s" x="280" y="68" text-anchor="middle">0.80</text>
<text class="s m" x="280" y="186" text-anchor="middle">cat</text>
<rect class="bxa" x="312" y="152" width="40" height="18" rx="2"/>
<text class="s" x="332" y="146" text-anchor="middle">0.15</text>
<text class="s m" x="332" y="186" text-anchor="middle">tiger</text>
<rect class="bxa" x="364" y="166.4" width="40" height="3.6" rx="2"/>
<text class="s" x="384" y="160.4" text-anchor="middle">0.03</text>
<text class="s m" x="384" y="186" text-anchor="middle">lion</text>
<rect class="bxa" x="416" y="167.6" width="40" height="2.4" rx="2"/>
<text class="s" x="436" y="161.6" text-anchor="middle">0.02</text>
<text class="s m" x="436" y="186" text-anchor="middle">dog</text>
<text class="s m" x="30" y="212">only says: cat</text>
<text class="s ac" x="260" y="212">cat looks a bit like tiger</text>
<text class="s ok" x="260" y="230">= dark knowledge</text>
</svg>
<figcaption>The soft output keeps how classes relate (cat is closer to tiger than to dog); the hard label throws that away.</figcaption>
</figure>

Mechanics: **temperature scaling**. Soften teacher's output by dividing logits by temperature T before softmax. T=1 → normal output. T=3 or T=5 → distribution spreads, revealing relative rankings hidden in peaked probabilities. Student trains on weighted combination of soft targets (teacher) and original hard labels.

Result: student with fraction of teacher's parameters achieves surprisingly close accuracy. DistilBERT (2019) — 40% smaller than BERT, 60% faster inference, retains 97% performance. Gap far smaller than training small model from scratch, because scratch training doesn't benefit from dark knowledge in soft targets.

Huge for production deployment. Train expensive model once, distill, deploy lightweight version. Teacher can be model ensemble, compressing collective knowledge into single student. One of most reliably useful techniques for bridging research-grade to production-grade models.

### The Loss Landscape — Flat Valleys, Sharp Pits, and Hidden Paths

Neural network's loss function defines surface over parameter space. Millions of dimensions, can't visualize, but *topology* profoundly shapes what SGD finds and whether result generalizes.

Key distinction: **flat minima** vs **sharp minima**. Flat minimum = broad basin — wiggle weights, loss barely changes. Sharp minimum = narrow pit — slightest perturbation spikes loss. Hochreiter & Schmidhuber (1997), Keskar et al. (2017) showed flat minima generalize better. Intuition: broad minimum stable to noise from new test data. Sharp = brittle, overfit to exact training distribution.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="A loss curve with a narrow sharp minimum and a wide flat minimum of the same depth. The same small shift in the weights makes the loss jump at the sharp minimum but barely change at the flat one."><title>A loss curve with a narrow sharp minimum and a wide flat minimum of the same depth. The same small shift in the weights makes the loss jump at the sharp minimum but barely change at the flat one.</title><desc>Move the weights a little: a sharp pit loses a lot, a flat basin hardly notices, which is why flat minima generalize better.</desc>
<defs><marker id="b0705f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="la" d="M20.0,50.0 L22.0,50.0 L24.0,50.0 L26.0,50.0 L28.0,50.0 L30.0,50.0 L32.0,50.0 L34.0,50.0 L36.0,50.0 L38.0,50.0 L40.0,50.0 L42.0,50.0 L44.0,50.0 L46.0,50.0 L48.0,50.0 L50.0,50.0 L52.0,50.0 L54.0,50.0 L56.0,50.0 L58.0,50.0 L60.0,50.0 L62.0,50.0 L64.0,50.0 L66.0,50.0 L68.0,50.0 L70.0,50.0 L72.0,50.0 L74.0,50.0 L76.0,50.0 L78.0,50.0 L80.0,50.0 L82.0,50.0 L84.0,50.0 L86.0,50.0 L88.0,50.0 L90.0,50.0 L92.0,50.0 L94.0,50.0 L96.0,50.0 L98.0,50.0 L100.0,50.0 L102.0,50.1 L104.0,50.2 L106.0,50.3 L108.0,50.6 L110.0,51.2 L112.0,52.2 L114.0,53.8 L116.0,56.4 L118.0,60.2 L120.0,65.6 L122.0,73.0 L124.0,82.5 L126.0,94.1 L128.0,107.6 L130.0,122.0 L132.0,136.6 L134.0,149.9 L136.0,160.6 L138.0,167.6 L140.0,170.0 L142.0,167.6 L144.0,160.6 L146.0,149.9 L148.0,136.6 L150.0,122.0 L152.0,107.6 L154.0,94.1 L156.0,82.5 L158.0,73.0 L160.0,65.6 L162.0,60.2 L164.0,56.4 L166.0,53.8 L168.0,52.2 L170.0,51.2 L172.0,50.7 L174.0,50.3 L176.0,50.2 L178.0,50.1 L180.0,50.1 L182.0,50.0 L184.0,50.0 L186.0,50.0 L188.0,50.1 L190.0,50.1 L192.0,50.1 L194.0,50.1 L196.0,50.1 L198.0,50.2 L200.0,50.2 L202.0,50.2 L204.0,50.3 L206.0,50.3 L208.0,50.4 L210.0,50.4 L212.0,50.5 L214.0,50.6 L216.0,50.7 L218.0,50.9 L220.0,51.0 L222.0,51.2 L224.0,51.4 L226.0,51.6 L228.0,51.9 L230.0,52.2 L232.0,52.5 L234.0,52.9 L236.0,53.4 L238.0,53.9 L240.0,54.4 L242.0,55.0 L244.0,55.7 L246.0,56.5 L248.0,57.3 L250.0,58.2 L252.0,59.3 L254.0,60.4 L256.0,61.6 L258.0,63.0 L260.0,64.5 L262.0,66.1 L264.0,67.8 L266.0,69.6 L268.0,71.6 L270.0,73.8 L272.0,76.0 L274.0,78.4 L276.0,81.0 L278.0,83.7 L280.0,86.5 L282.0,89.5 L284.0,92.6 L286.0,95.8 L288.0,99.1 L290.0,102.5 L292.0,106.0 L294.0,109.6 L296.0,113.3 L298.0,117.0 L300.0,120.7 L302.0,124.5 L304.0,128.2 L306.0,131.9 L308.0,135.5 L310.0,139.1 L312.0,142.6 L314.0,146.0 L316.0,149.2 L318.0,152.3 L320.0,155.1 L322.0,157.8 L324.0,160.3 L326.0,162.5 L328.0,164.4 L330.0,166.1 L332.0,167.5 L334.0,168.6 L336.0,169.4 L338.0,169.8 L340.0,170.0 L342.0,169.8 L344.0,169.4 L346.0,168.6 L348.0,167.5 L350.0,166.1 L352.0,164.4 L354.0,162.5 L356.0,160.3 L358.0,157.8 L360.0,155.1 L362.0,152.3 L364.0,149.2 L366.0,146.0 L368.0,142.6 L370.0,139.1 L372.0,135.5 L374.0,131.9 L376.0,128.2 L378.0,124.5 L380.0,120.7 L382.0,117.0 L384.0,113.3 L386.0,109.6 L388.0,106.0 L390.0,102.5 L392.0,99.1 L394.0,95.8 L396.0,92.6 L398.0,89.5 L400.0,86.5 L402.0,83.7 L404.0,81.0 L406.0,78.4 L408.0,76.0 L410.0,73.8 L412.0,71.6 L414.0,69.6 L416.0,67.8 L418.0,66.1 L420.0,64.5 L422.0,63.0 L424.0,61.6 L426.0,60.4 L428.0,59.3 L430.0,58.2 L432.0,57.3 L434.0,56.5 L436.0,55.7 L438.0,55.0 L440.0,54.4 L442.0,53.9 L444.0,53.4 L446.0,52.9 L448.0,52.5 L450.0,52.2 L452.0,51.9 L454.0,51.6 L456.0,51.4 L458.0,51.2 L460.0,51.0"/>
<text class="h" x="140" y="22" text-anchor="middle">sharp minimum</text>
<text class="h" x="340" y="22" text-anchor="middle">flat minimum</text>
<circle class="fm" cx="140" cy="170" r="4"/>
<circle class="fw" cx="160" cy="65.5934" r="4"/>
<path class="ln" d="M140,192 H158" marker-end="url(#b0705f1)"/>
<text class="s wa" x="170" y="121.797">big jump</text>
<circle class="fm" cx="340" cy="170" r="4"/>
<circle class="fo" cx="360" cy="155.137" r="4"/>
<path class="ln" d="M340,192 H358" marker-end="url(#b0705f1)"/>
<text class="s ok" x="370" y="166.568">small rise</text>
<text class="s m" x="240" y="222" text-anchor="middle">same shift (new data) at both</text>
</svg>
<figcaption>Move the weights a little: a sharp pit loses a lot, a flat basin hardly notices, which is why flat minima generalize better.</figcaption>
</figure>

Direct practical consequences. Large batch sizes push SGD toward sharp minima — gradient estimates too accurate, reducing noise that helps escape narrow pits. Small batches maintain enough noise to bounce out of sharp regions, settle in flat ones. Why large-batch training often generalizes worse despite same training loss. Learning rate warmup helps — keeps optimizer exploring broadly before decaying into minimum.

Surprising finding: **mode connectivity**. Draxler et al. (2018), Garipov et al. (2018) showed different trained networks (different minima, different initializations) connected by low-loss curved paths through parameter space. Not straight lines (those pass through high-loss). Landscape isn't isolated valleys — more like mountain range where valleys connect through passes.

Explains why Stochastic Weight Averaging (SWA) and "model soups" (averaging weights of models at different training points) work. Two weight sets in same connected basin → average lands in flatter, more generalizable region. SAM (Sharpness-Aware Minimization) goes further: explicitly optimizes for flat minima by minimizing worst loss in neighborhood of current weights instead of point estimate.

### Hopfield Networks — From 1982 Associative Memory to 2017 Attention

Hopfield (1982) introduced network as model of **associative memory** — given partial/noisy input, retrieves closest stored pattern. Content-addressable: don't ask "give me memory #47," give something *like* pattern #47, network settles into full pattern. Mechanism: energy function minimized by iterative neuron updates. Each stored pattern = local minimum of energy landscape.

Classic Hopfield network stored ~0.14N patterns for N neurons — disappointingly small. For decades, lived in textbooks as historical curiosity: important for pioneering energy-based models, practically superseded by everything after.

Ramsauer et al. (2020) published "Hopfield Networks is All You Need" — title deliberately echoing "Attention is All You Need." Showed modern continuous Hopfield networks with exponential energy function store exponentially many patterns (e^(cN) instead of 0.14N). Punchline: update rule of modern Hopfield network *mathematically identical* to transformer attention mechanism.

Attention — query matches keys, softmax over similarity, weighted sum of values — is one step of energy minimization in associative memory network. Transformer isn't doing something fundamentally new. Doing what was formalized in 1982, with modern energy function that massively increases storage. Self-attention layer is, formally, memory retrieval operation.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="A noisy query is compared with each stored pattern. Softmax turns the similarities into weights that put almost all weight on the closest pattern, and the weighted sum returns that pattern. This is the attention step: query, keys, softmax, weighted sum of values."><title>A noisy query is compared with each stored pattern. Softmax turns the similarities into weights that put almost all weight on the closest pattern, and the weighted sum returns that pattern. This is the attention step: query, keys, softmax, weighted sum of values.</title><desc>One attention step is one memory lookup: compare the query with stored patterns, softmax, take the weighted sum.</desc>
<defs><marker id="b0705g1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="10" y="90" width="110" height="48" rx="5"/>
<text x="65" y="109.4" text-anchor="middle">query</text>
<text class="s m" x="65" y="126.9" text-anchor="middle">noisy input</text>
<rect class="bx" x="160" y="40" width="120" height="36" rx="5"/>
<text class="s" x="220" y="61.4" text-anchor="middle">pattern 1</text>
<path class="la" d="M120,114 L158,58" marker-end="url(#b0705g1)"/>
<rect class="bx" x="292" y="51" width="8" height="14" rx="1"/>
<rect class="bxo" x="160" y="92" width="120" height="36" rx="5"/>
<text class="s" x="220" y="113.4" text-anchor="middle">pattern 2</text>
<path class="la" d="M120,114 L158,110" marker-end="url(#b0705g1)"/>
<rect class="bxa" x="292" y="103" width="56" height="14" rx="1"/>
<rect class="bx" x="160" y="144" width="120" height="36" rx="5"/>
<text class="s" x="220" y="165.4" text-anchor="middle">pattern 3</text>
<path class="la" d="M120,114 L158,162" marker-end="url(#b0705g1)"/>
<rect class="bx" x="292" y="155" width="8" height="14" rx="1"/>
<path class="la" d="M352,110 H374" marker-end="url(#b0705g1)"/>
<rect class="bxo" x="376" y="88" width="96" height="44" rx="5"/>
<text class="s m" x="424" y="104.9" text-anchor="middle">output</text>
<text class="s" x="424" y="121.9" text-anchor="middle">≈ pattern 2</text>
<text class="s m" x="220" y="206" text-anchor="middle">stored patterns</text>
<text class="s m" x="320" y="206" text-anchor="middle">softmax</text>
<text class="s mono" x="10" y="234">query → keys → softmax → sum of values</text>
<text class="s ac" x="10" y="254">one attention step = one memory lookup</text>
</svg>
<figcaption>One attention step is one memory lookup: compare the query with stored patterns, softmax, take the weighted sum.</figcaption>
</figure>

Matters beyond historical neatness. Provides theoretical tools for understanding attention behavior — when retrieval is clean, when it blurs between patterns, how capacity scales. Connects transformer era back to energy-based models (Boltzmann machines, RBMs, deep belief networks). Arc from Hopfield (1982) → Boltzmann machines (1985) → modern Hopfield (2020) reveals attention didn't appear from nowhere — latest expression of decades-old idea about how networks store and retrieve information.

### Neural Tangent Kernel — What Happens When Width Goes to Infinity

Jacot, Gabriel, and Hongler (2018) asked: what happens to neural network as each layer goes infinitely wide? Answer surprisingly clean and surprisingly limiting.

In infinite-width limit, training with gradient descent becomes mathematically equivalent to **kernel regression** with **Neural Tangent Kernel** (NTK). NTK defined by inner products of network gradients: K(x, x') = ∇_θ f(x; θ) · ∇_θ f(x'; θ). Remarkable: kernel stays constant during training. Weights barely move from initialization. Network learns but in fundamentally limited way — effectively linear in parameters. Called **lazy training**.

Upside: math becomes beautiful. Convergence proofs possible. Generalization bounds derivable. Downside (big one): real networks don't operate in this regime — that's precisely why they're powerful. Deep learning magic = **feature learning** — network transforms internal representations during training, discovering features initialization didn't contain. NTK regime: features fixed at initialization. Can learn which features to weight, can't create new ones. That's gap between kernel methods and deep learning.

NTK valuable as limiting case — tells what happens in simplest regime, useful for understanding deviations. "Lazy training" or "rich regime" in papers references this framework. Rich regime = representations change, features get learned, deep learning does what kernels can't. Harder to analyze mathematically — why NTK exists, and why it doesn't tell whole story.

### Neural Architecture Search — Automating the Architect

Most of deep learning history: architecture design was craft. Skip connection worked → ResNet. Depth-wise separable convolutions efficient → MobileNet. NAS asks: can we automate this?

Zoph and Le (2017) used RL to search architectures: agent proposed candidates, trained and evaluated, reward guided toward better designs. Result: NASNet, competitive with hand-designed architectures. Cost: 1,800 GPU days (~$100K+ compute). Effective but comically expensive.

Breakthrough: **DARTS** (Differentiable Architecture Search, Liu et al. 2019). Instead of discrete choice (convolution OR pooling), relaxes to continuous mixture: weighted combination of all possible operations, weights learned by gradient descent alongside normal parameters. After training, discretize by keeping highest-weight operations. Reduced search from thousands of GPU days to few GPU days on single card.

Sober reality: NAS-discovered architectures only marginally better than careful hand-designed ones. Search cost (even DARTS) can exceed benefit. Biggest practical impact was indirect — inspiring EfficientNet family (NAS for baseline, then systematic scaling). Real lesson: architecture matters less than you think once you have right scaling recipe.

Interview context: know DARTS (differentiable relaxation of search space), know why original NAS impractical (compute cost), know search space design matters more than search algorithm. If search space doesn't contain good architectures, no algorithm finds them.

### Backpropagation Through Time — When Recurrence Meets the Chain Rule

BPTT isn't different algorithm from backpropagation — what happens when you apply standard backprop to recurrent network. RNN processing 200-step sequence gets "unrolled" into 200-layer feedforward network with shared weights. Chain rule applied through all 200 layers, multiplying gradients at each step.

Where vanishing gradient becomes visceral. Each multiplication by recurrent weight matrix either shrinks or grows gradient. Over 200 steps, slight shrinkage compounds exponentially — gradients from early steps reach weight update as effectively zero. Can't learn long-range dependencies because gradient signal from distant past annihilated by time it arrives.

LSTMs and GRUs mitigate via **additive** gradient paths alongside multiplicative ones. Cell state flows through network with gates adding/removing information, but gradient along cell state path doesn't pass through same squashing nonlinearity every step. Like highway bypassing winding mountain road — signal travels long distances without attenuation.

**Truncated BPTT**: pragmatic approach — limit how far back gradients flow. Process 200 steps forward, backpropagate only through recent 50. Sacrifice learning dependencies beyond 50 steps, gain training stability and memory efficiency. One reason transformers replaced recurrence for long sequences — self-attention connects any two positions directly without gradient flow through intermediate steps.

<figure class="dg">
<svg viewBox="0 0 480 228" role="img" aria-label="An RNN unrolled over 200 steps with the same W at every step. The forward pass runs all 200 steps. Truncated BPTT sends gradients back through only the last 50 steps, so steps 1 to 150 get no gradient from the end."><title>An RNN unrolled over 200 steps with the same W at every step. The forward pass runs all 200 steps. Truncated BPTT sends gradients back through only the last 50 steps, so steps 1 to 150 get no gradient from the end.</title><desc>Unrolled, an RNN is a 200-layer net with one shared W; truncated BPTT only backpropagates the last 50 steps.</desc>
<defs><marker id="b0705h1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0705h2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">RNN unrolled: same W every step</text>
<rect class="bx" x="20" y="40" width="56" height="36" rx="5"/>
<text class="s" x="48" y="61.4" text-anchor="middle">h₁</text>
<rect class="bx" x="92" y="40" width="56" height="36" rx="5"/>
<text class="s" x="120" y="61.4" text-anchor="middle">h₂</text>
<rect class="bx" x="164" y="40" width="56" height="36" rx="5"/>
<text class="s" x="192" y="61.4" text-anchor="middle">h₃</text>
<rect class="bx" x="300" y="40" width="56" height="36" rx="5"/>
<text class="s" x="328" y="61.4" text-anchor="middle">h₁₉₉</text>
<rect class="bx" x="372" y="40" width="56" height="36" rx="5"/>
<text class="s" x="400" y="61.4" text-anchor="middle">h₂₀₀</text>
<path class="ln" d="M76,58 H90" marker-end="url(#b0705h1)"/>
<path class="ln" d="M148,58 H162" marker-end="url(#b0705h1)"/>
<path class="ln" d="M220,58 H238" marker-end="url(#b0705h1)"/>
<text x="258" y="63" text-anchor="middle">…</text>
<path class="ln" d="M278,58 H298" marker-end="url(#b0705h1)"/>
<path class="ln" d="M356,58 H370" marker-end="url(#b0705h1)"/>
<text class="s m" x="10" y="98">each arrow multiplies by the same W</text>
<rect class="bx" x="20" y="120" width="330" height="22" rx="0"/>
<rect class="bxa" x="350" y="120" width="110" height="22" rx="0"/>
<text class="s" x="185" y="136" text-anchor="middle">steps 1 … 150</text>
<text class="s" x="405" y="136" text-anchor="middle">151 … 200</text>
<path class="ln" d="M20,160 H458" marker-end="url(#b0705h1)"/>
<text class="s m" x="20" y="178">forward: all 200 steps</text>
<path class="la dash" d="M460,194 H352" marker-end="url(#b0705h2)"/>
<text class="s wa" x="20" y="218">no gradient past 50 steps</text>
<text class="s ac" x="460" y="218" text-anchor="end">backward: last 50</text>
</svg>
<figcaption>Unrolled, an RNN is a 200-layer net with one shared W; truncated BPTT only backpropagates the last 50 steps.</figcaption>
</figure>

### Focal Loss — Cross-Entropy That Pays Attention to Hard Cases

Standard cross-entropy treats all correctly classified examples equally — 51% confident or 99.9% confident. With extreme class imbalance (object detection canonical case: background outnumbers foreground 1000:1), volume of easy negatives drowns gradient signal from rare hard positives.

Lin et al. (2017) introduced **focal loss** in RetinaNet paper: multiply cross-entropy by modulating factor (1 − pₜ)^γ, where pₜ = model's predicted probability for correct class. Model confident and correct (pₜ near 1) → factor goes to zero, example contributes almost nothing. Model struggling (pₜ near 0) → factor near 1, full loss contribution.

γ controls how aggressively easy examples downweighted. γ = 0 → identical to standard cross-entropy. γ = 2 (common default) → example classified at 0.9 probability has loss reduced 100× vs standard CE. Loss automatically focuses learning on cases that need improvement.

What makes focal loss more than class-imbalance trick: underlying principle that not all training examples equally informative. Same intuition drives curriculum learning, hard negative mining, OHEM (Online Hard Example Mining). Focal loss = smoothest version — no explicit sorting, no threshold tuning, continuous reweighting from one extra term in loss function.

## Recall

1. Why is the Universal Approximation Theorem less useful than it sounds?
2. In the Lottery Ticket Hypothesis, what matters for a winning ticket: its structure or its initialization?
3. What is the interpolation threshold in double descent, and why is it the worst place to be?
4. What speeds up grokking, and why?
5. What did "Hopfield Networks is All You Need" show about transformer attention?
6. Why do flat minima generalize better, and how does batch size push SGD toward flat or sharp minima?

<details><summary>Answers</summary>

1. It is an existence proof: a single wide hidden layer can represent any continuous function on a compact set, but it says nothing about whether gradient descent finds the weights, how many neurons are needed, how much data, or whether it generalizes. Depth is exponentially more parameter-efficient than width.
2. Initialization. Keep the winning ticket's architecture but reinitialize randomly and performance collapses; the specific random starting values matter.
3. The point where the model has exactly enough capacity to fit every training point. It must thread every point with no room to spare, so the function is wildly jagged and test error peaks; adding more parameters past it lets SGD find smoother solutions.
4. Weight decay. It penalizes the complex memorization circuit more than the simpler generalizing circuit, giving the generalizing circuit the advantage.
5. The update rule of a modern continuous Hopfield network is mathematically identical to transformer attention — self-attention is, formally, a memory retrieval (energy minimization) step.
6. A flat minimum is a broad basin, stable to the noise of new test data; a sharp minimum is brittle. Large batches give too-accurate gradients and push SGD toward sharp minima; small batches keep enough noise to escape sharp pits and settle in flat ones.

</details>

## Related on BackpropBytes

- [05 Deep Learning](../parts/05-deep-learning.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [05 Deep Learning · Full syllabus](../syllabus/05-deep-learning.html)
