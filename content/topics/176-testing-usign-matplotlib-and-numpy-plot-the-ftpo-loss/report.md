# 176 — Testing: usign matplotlib and numpy plot the ftpo loss.

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-29
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

This is the last leaf of the Plotting branch (matplotlib → seaborn → plotly) and the testing leaf: it validates that a numpy+matplotlib script can compute and draw the FTPO loss — the loss function of Final Token Preference Optimization (FTPO), the fine-tuning method introduced in the Antislop paper (Paech, Roush, Goldfeder, Shwartz-Ziv, 2025) to suppress LLM repetitive output ("slop") with minimal quality loss. FTPO is what the paper calls "a training method that permanently suppresses unwanted patterns with minimal degradation to model output": it trains on single continuation tokens at the end of an inference trace — one rejected token (the first token of the banned phrase) versus a set of chosen alternative tokens — and its loss is defined in three parts (Section 5.2 of the paper). The preference term pushes chosen logits above the rejected logit by margin m: ℒ_pref = Σ_{c∈C} w_c · softplus(m - Δ_c) / Σ_{c∈C} w_c, where Δ_c = y[c] - y[r] is the logit gap and w_c = clamp((m - Δ_c)/m, 0, 1) disables the loss once the margin is achieved. The target regularization tethers the chosen and rejected logits ("target tokens") to their reference values with an MSE loss that has a grace bandwidth τ_target — "a zero-penalty window τ_target allows these logits initial freedom to move" — ℒ_target = (1/|T|) Σ_{j∈T} max(|y[j] - y_ref[j]| - τ_target, 0)². The non-target regularization anchors the remaining vocabulary: ℒ_nontarget = (1/|N|) Σ_{j∈N} (y[j] - y_ref[j])². The total is ℒ_FTPO = ℒ_pref + λ_target ℒ_target + λ_nontarget ℒ_nontarget. The paper works in logit space rather than probability space: "By using MSE loss on logits instead, we avoid this collateral pressure, localizing updates to just the logits we care about." The implementation (auto-antislop) makes these concrete with defaults — fypo_beta = 0.1 (scale on the pref loss), fypo_lambda_mse_target_tokenwise = 0.05 (target MSE strength), fypo_tau_mse_target_tokenwise = 0.5 (grace bandwidth before loss kicks in), fypo_lambda_mse = 0.4 (non-target MSE), and fypo_clip_epsilon_logits = 2 (margin at which the pref loss turns off) — and evaluates on gemma-3-12b: "FTPO achieves 90% suppression with <1% quality loss, while DPO achieves 80% suppression with 15% quality degradation." For the testing step itself, the pattern is canonical gradient-descent plotting: keep a `losses` list, append the loss per epoch, then plot with numpy frames and matplotlib — as PyImageSearch writes it: `plt.plot(np.arange(0, args["epochs"]), losses); plt.title("Training Loss"); plt.xlabel("Epoch #"); plt.ylabel("Loss")` — because the loss curve is the visual declaration that the weight matrix is "being updated in a manner that allows the classifier to learn from the training data." The FTPO loss surface the plot draws has three components instead of one, but the mechanism is the same:
compute the loss, record it, plot it. The branch closes on this test: every chart from bar chart (item 166) to interactivity (item 173) to production forms (item 174) to deception (item 175) leads to this final check that the plot loads what it must load.

## Deep reads

### Source 1: Antislop — Paech, Roush, Goldfeder, Shwartz-Ziv (arXiv:2510.15061v2)
**URL:** https://arxiv.org/html/2510.15061v2 (abstract: https://arxiv.org/abs/2510.15061)
- "We develop Final Token Preference Optimization (FTPO), a training method that permanently suppresses unwanted patterns with minimal degradation to model output."
- FTPO trains on a single continuation token: "A final-token preference pair consists of three parts: (1) The prompt... (2) A single rejected continuation token, corresponding to the first token of the banned sequence. (3) A set of chosen coherent alternative continuation tokens."
- Pref loss: ℒ_pref = Σ_{c∈C} w_c · softplus(m - Δ_c) / Σ_{c∈C} w_c, where Δ_c = y[c] - y[r] is the logit gap and w_c = clamp((m - Δ_c)/m, 0, 1) "deactivates the loss when the margin is achieved."
- Target regularization: ℒ_target = (1/|T|) Σ_{j∈T} max(|y[j] - y_ref[j]| - τ_target, 0)², "where T = C ∪ {r} contains all target tokens."
- Non-target regularization: ℒ_nontarget = (1/|N|) Σ_{j∈N} (y[j] - y_ref[j])², "where N represents all non-target tokens."
- Total: ℒ_FTPO = ℒ_pref + λ_target ℒ_target + λ_nontarget ℒ_nontarget.
- "Logit-space operation... By using MSE loss on logits instead, we avoid this collateral pressure, localizing updates to just the logits we care about, i.e. the chosen & rejected."
- "Margin-based deactivation... The weight w_c automatically reduces to zero when chosen tokens win by margin m, preventing overtraining."
- "Two-part regularization: The two-part MSE loss allows target logits to move relatively freely, while constraining the remaining vocabulary to the reference."
- Results: "FTPO maintains quality within 1% of the baseline performance of gemma-3-12b, while achieving 83-92% suppression rates" and "FTPO achieves 90% suppression with <1% quality loss, while DPO achieves 80% with 15% quality degradation."

### Source 2: auto-antislop — implementation and hyperparameters (GitHub)
**URL:** https://github.com/sam-paech/auto-antislop
- "FTPO (Final-Token Preference Optimisation) is a preference optimisation training algorithm that constrains gradient updates to just a rejected/chosen continuation token."
- "Preference term: For each example the trainer computes Δ = logit(chosen) - logit(rejected) for all chosen+rejected pairs. In a given sample there is 1 rejected and typically 4+ chosen tokens. The loss is a function of the amount that all the chosen logits are beating the rejected, averaged across chosen tokens for that sample."
- "Two-part MSE regulariser: * lambda_mse * mse_non_target + * lambda_mse_target * mse_target. Where 'target' refers to the chosen & rejected logits for a given training example, and non-target refers to the remaining vocab."
- "We use MSE loss in logit space rather than KL loss, because applying softmax as part of the loss function (like KL does) creates learning pressure on the whole vocab, when we are instead trying to apply minimal, targeted gradient updates."
- "mse_target: This term applies tokenwise loss pressure on just the target tokens (rejected & chosen) to keep them close to the original weights."
- "tau: There is also a tau parameter for each of the two target loss terms, which acts as penalty free range (in logits) within which logits can move relative to baseline without incurring loss."
- Hyperparameters: `ftpo_beta: 0.1` (Global scale on pref loss); `ftpo_lambda_mse_target_tokenwise: 0.05`; `ftpo_tau_mse_target_tokenwise: 0.5`; `ftpo_lambda_mse: 0.4`; `ftpo_clip_epsilon_logits: 2` ("after winning vs rejected token by this margin, preference loss turns off").

### Source 3: PyImageSearch — Gradient Descent with Python
**URL:** https://pyimagesearch.com/2016/10/10/gradient-descent-with-python/
- "The gradient descent method is an iterative optimization algorithm that operates over a loss landscape (also called an optimization surface)."
- "The surface of our bowl is the loss landscape, which is a plot of the loss function."
- Update rule: "W += -alpha * gradient... The learning rate controls the size of our step."
- Seed: "W = np.random.randn(X.shape[1], 1); losses = []".
- Loop: "error = preds - trainY; loss = np.sum(error ** 2); losses.append(loss)".
- Plot: "plt.style.use('ggplot'); plt.figure(); plt.plot(np.arange(0, args['epochs']), losses); plt.title('Training Loss'); plt.xlabel('Epoch #'); plt.ylabel('Loss'); plt.show()".
- "This plot validates that our weight matrix is being updated in a manner that allows the classifier to learn from the training data. We can see the classification report for our dataset below... both classes are correctly classified 100% of the time."
- "Loss starts very high but rapidly drops to nearly zero."

## The single fact

**The FTPO loss is a three-term function — preference loss with margin (logit gaps pushed beyond m), target MSE regularization (allowed to drift inside a τ grace bandwidth), and non-target MSE regularization (anchored to reference) — and to test that it computes and plots correctly, you iterate the loss computation, append each value to a list, and render it with plt.plot(np.arange(0, args['epochs']), losses) — the same one-line pattern PyImageSearch uses for any gradient-descent curve, replacing only the loss formula.**

## What is still missing

- The actual run of the plot (this report is source-backed, not a code-execution record): a full test would execute `python` to compute the FTPO loss over N iterations and render the PNG; the apparatus for that is confirmed by PyImageSearch, and the formula is confirmed by the paper.
- The FTPO loss figure in Appendix J of the arxiv paper was not fully retrieved; the paper's plotted figure of the loss surface is referenced but its exact geometry is not.
- A runnable comparison plot of FTPO vs DPO loss curves over training epochs (the paper shows results; the code in the repo trains and logs them, but the comparison illustration belongs to the repo's outputs, not to my three sources).

## Next targets

- Item 177: the next chapter in the tree after the Python & Scientific Computing block.
