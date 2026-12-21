# 14. Experimental trainers: CPO, ORPO, Online DPO, GMPO, GOLD, BEMA

> Scope: `trl/experimental/` (cpo, orpo, online_dpo, gmpo, gold, bema_for_ref_model, openreward). Source: huggingface/trl commit f7f69ad.

## In one picture

```mermaid
flowchart TD
    subgraph PAIR["offline preference (pairwise, no reward model)"]
        CPO["CPO: sigmoid / hinge / ipo / simpo on chosen - rejected, plus NLL (alpha)"]
        ORPO["ORPO: NLL(chosen) - beta * logsigmoid(log odds ratio)"]
    end
    subgraph ONLINE["online preference (generate, then score)"]
        ODPO["Online DPO: sample 2 completions, reward, pick best/worst, DPO loss"]
        GMPO["GMPO: GRPO with a geometric-mean token ratio and log-space one-sided clip"]
    end
    subgraph OTHER["other"]
        GOLD["GOLD: universal logit distillation (ULDLoss) across tokenizers"]
        BEMA["BEMA callback: bias-corrected EMA of the reference model"]
        ORE["OpenReward: environment adapter"]
    end
    PREF["preference dataset"] --> CPO
    PREF --> ORPO
    PROMPT["prompt dataset + reward"] --> ODPO
    PROMPT --> GMPO
    TEACH["teacher + student, different tokenizers"] --> GOLD
    REF["reference weights"] --> BEMA
```

The experimental folder holds trainers that either predate their stable counterparts (CPO, ORPO, Online DPO), extend one (GMPO on GRPO), or serve a special setup (GOLD for cross-tokenizer distillation, BEMA for reference-weight averaging, OpenReward for environments). They are marked experimental: their APIs may change or disappear.

## What this part does

| Trainer | Family | Core idea |
| - | - | - |
| `CPOTrainer` | Offline preference | Contrastive preference optimization: a DPO-like pairwise loss plus a supervised NLL term on the chosen answer (`cpo_alpha`). Supports `sigmoid`, `hinge`, `ipo`, `simpo` and AlphaPO reward transformation (`alpha`). |
| `ORPOTrainer` | Offline preference | Odds-ratio preference optimization: no reference model. `loss = NLL(chosen) - beta * logsigmoid(log_odds)`. |
| `OnlineDPOTrainer` | Online preference | Generates two completions per prompt, scores them, orders them best/worst, then applies the DPO sigmoid or IPO loss against a reference. |
| `GMPOTrainer` | Online RL (GRPO) | Geometric-mean policy optimization: token ratios are clipped in log space with sign-aware one-sided clipping, then averaged geometrically over the sequence. |
| `GOLDTrainer` | Distillation | Generalized logit distillation with a universal loss that aligns a student and a teacher with different tokenizers. |
| `BEMACallback` | Utility | Bias-corrected EMA for the reference model; a callback, not a trainer. |
| OpenReward environment | Utility | Adapts the OpenReward spec to TRL's environment protocol. |

## File map

| Path | Lines | What it is |
| - | - | - |
| `trl/experimental/cpo/cpo_trainer.py` + `cpo_config.py` | 1,303 | `CPOTrainer`, `CPOConfig`. |
| `trl/experimental/orpo/orpo_trainer.py` + `orpo_config.py` | 1,225 | `ORPOTrainer`, `ORPOConfig`. |
| `trl/experimental/online_dpo/online_dpo_trainer.py` + config | 1,831 | `OnlineDPOTrainer`, `OnlineDPOConfig`. |
| `trl/experimental/gmpo/gmpo_trainer.py` + config | 219 | `GMPOTrainer(GRPOTrainer)`, `GMPOConfig(GRPOConfig)`. |
| `trl/experimental/gold/` | 4,360 | `GOLDTrainer`, `ULDLoss`, `_Fp32SparseMM`. |
| `trl/experimental/bema_for_ref_model/callback.py` + `dpo_trainer.py` | 269 | `BEMACallback`, `CallbackHandlerWithRefModel`, a `DPOTrainer` that wires them. |
| `trl/experimental/openreward/` | 783 | `OpenRewardSpec`, `_RolloutEnvironment`. |

## How it works, step by step

### 1. CPO

The forward pass concatenates chosen and rejected sequences and runs the model once. `cpo_loss` computes:

```python
logits = chosen_logps - rejected_logps                    # alpha == 0
# or, alpha != 0 (AlphaPO), on probabilities:
logits = (1 - p_chosen^-alpha)/alpha - (1 - p_rejected^-alpha)/alpha

sigmoid: losses = -logsigmoid(beta*logits)*(1-ls) - logsigmoid(-beta*logits)*ls
hinge:   losses = relu(1 - beta*logits)
ipo:     losses = (logits - 1/(2*beta))**2
simpo:   logits -= simpo_gamma/beta; then the sigmoid form
total = losses.mean() + cpo_alpha * nll_loss(chosen)
```

No reference model is needed: the pair itself is the anchor, and the NLL term keeps the chosen answer likely. `average_log_prob=True` for `ipo` and `simpo` (length-normalized log-probs).

### 2. ORPO

```python
log_odds = (chosen_logps - rejected_logps) - (log1mexp(chosen_logps) - log1mexp(rejected_logps))
loss = nll_loss(chosen) - beta * logsigmoid(log_odds).mean()
```

The odds ratio compares `P(chosen) / (1 - P(chosen))` with the rejected one. One forward pass, no reference model, no separate reward: the same loss both supervises the chosen answer and pushes the pair apart.

### 3. Online DPO

For each prompt:

1. generate two completions (vLLM optional);
2. compute their log-probs and the reference log-probs (or the adapter-disabled log-probs);
3. score with reward functions, and order the two completions by reward;
4. `logits = (chosen - rejected) - (ref_chosen - ref_rejected)`;
5. `loss = -logsigmoid(beta * logits)` or the IPO square.

So it is DPO on fresh, self-generated pairs, with the reward functions acting as the labeler. It also logs the reward margin, KL, non-score reward and implicit RLHF reward.

```mermaid
flowchart TD
    P["prompt"] --> G["generate 2 completions"]
    G --> S["score with the reward functions"]
    S --> O["order the pair: best becomes chosen, worst becomes rejected"]
    O --> L["logits = (chosen - rejected) - (ref_chosen - ref_rejected)"]
    L --> D{"loss_type"}
    D -->|"sigmoid"| SL["-logsigmoid(beta * logits)"]
    D -->|"ipo"| IL["(logits - 1/(2 beta)) squared"]
```

### 4. GMPO

`GMPOTrainer` subclasses `GRPOTrainer` and only overrides `_compute_loss`:

- `log_ratio = per_token_logps - old_per_token_logps`;
- `clamped = clamp(log_ratio, -epsilon_low, epsilon_high)` (log space);
- sign-aware one-sided clip: for a positive advantage keep `min(log_ratio, clamped)`, for a negative one `max(...)`;
- geometric mean over valid tokens: `coef = exp(sum(clipped * mask) / sum(mask))`;
- `per_sequence_loss = -coef * advantage`, plus an optional sequence-averaged KL.

The paper recommends a clip around `exp(±0.4)`, wider than GRPO's 0.2, to encourage exploration. Everything else (sampling, rewards, advantages, logging) comes from GRPO.

### 5. GOLD

`GOLDTrainer` distills a teacher into a student when their tokenizers differ. `ULDLoss`:

- aligns the student and teacher token sequences by byte offsets (or a token-merge strategy);
- computes a cross-entropy term and a distillation term, each with its own weight and temperature (`uld_crossentropy_weight`, `uld_distillation_weight`, `uld_student_temperature`, `uld_teacher_temperature`);
- supports skipping EOS on either side, an extended mode, and a hybrid loss that uses JSD on matched tokens and a separate weight on unmatched ones.

`_Fp32SparseMM` is a custom autograd function for a sparse matrix multiply in fp32, used by the alignment.

### 6. BEMA

`BEMACallback` maintains `theta' = alpha_t * (theta_t - theta_0) + EMA_t`, with `alpha_t = (rho + gamma * t)^-eta`. The bias correction removes the initial-weights bias of a plain EMA, so the averaged weights stay close to the trajectory mean early in training instead of hugging `theta_0`. It is wired into DPO through a `CallbackHandlerWithRefModel` that passes `ref_model` to every callback.

## Key data structures

| Structure | File | Main fields |
| - | - | - |
| `CPOConfig` | `cpo_config.py` | `beta`, `cpo_alpha`, `loss_type`, `label_smoothing`, `simpo_gamma`, `alpha`, `max_length` |
| `ORPOConfig` | `orpo_config.py` | `beta`, `max_length`, `max_prompt_length` |
| `OnlineDPOConfig` | `online_dpo_config.py` | `beta`, `loss_type`, `num_generations` (2), `max_new_tokens`, reward and vLLM options |
| `GMPOConfig(GRPOConfig)` | `gmpo_config.py` | `epsilon`, `epsilon_high`, `beta`, plus all GRPO fields |
| `GOLDConfig(SFTConfig)` | `gold_config.py` | `uld_*` weights, temperatures and merge strategy |
| `BEMACallback` | `callback.py` | EMA state, `update_after`, `rho`, `gamma`, `eta` |

## Pseudocode

```python
# CPO
loss = cpo_loss(chosen_logps, rejected_logps).mean() + cpo_alpha * ce(chosen_logits, chosen_labels)

# ORPO
loss = ce(chosen_logits, chosen_labels) - beta * logsigmoid(log_odds(chosen_logps, rejected_logps)).mean()

# Online DPO
a, b = generate(prompt, n=2)
best, worst = order_by_reward(a, b)
loss = -logsigmoid(beta * ((best - worst) - (ref_best - ref_worst))).mean()

# GMPO
ratio_log = logps - old_logps
clipped = where(adv > 0, minimum(ratio_log, clamp(ratio_log, -eps_low, eps_high)),
                            maximum(ratio_log, clamp(ratio_log, -eps_low, eps_high)))
coef = exp((clipped * mask).sum(-1) / mask.sum(-1))
loss = (-coef * adv).mean()
```

## Knobs

| Knob | Meaning |
| - | - |
| `beta` | Temperature of the pairwise loss (CPO, ORPO, Online DPO) or KL strength (GMPO). |
| `cpo_alpha` | Weight of the NLL term in CPO (0 = pure preference). |
| `loss_type` | CPO: `sigmoid`, `hinge`, `ipo`, `simpo`. Online DPO: `sigmoid`, `ipo`. |
| `label_smoothing`, `simpo_gamma`, `alpha` | CPO variants (conservative DPO, SimPO margin, AlphaPO). |
| `epsilon`, `epsilon_high` | GMPO clip range. |
| `uld_crossentropy_weight`, `uld_distillation_weight`, `uld_*_temperature`, `uld_token_merge_strategy` | GOLD loss mix and alignment. |
| `update_after`, `rho`, `gamma`, `eta` | BEMA schedule. |

## How it connects

- **From §02:** `_BaseTrainer`, `_BaseConfig`.
- **From §05:** CPO, ORPO and Online DPO are the older siblings of DPO's pairwise loss; Online DPO reuses the reference/adapter logic.
- **From §07:** GMPO is a loss variant of GRPO and inherits all its machinery.
- **From §09:** Online DPO and GMPO use reward functions.
- **From §12:** GOLD is a distillation trainer with a cross-tokenizer alignment layer.
- **From §15:** `_Fp32SparseMM` is a custom kernel inside GOLD.

## Not confirmed

- (not confirmed) Which of these experimental trainers will be promoted to the stable API. Only the folder note ("experimental, may change or be removed") is authoritative.
- (not confirmed) The exact alignment algorithm of GOLD's extended ULD beyond byte offsets and the merge strategies. The loss is 4,360 lines of dense tensor code; this guide read its interface and configuration, not every branch.
- (not confirmed) The recommended BEMA hyperparameters (`rho`, `gamma`, `eta`) for typical runs. The callback exposes them; the code does not pick them.
