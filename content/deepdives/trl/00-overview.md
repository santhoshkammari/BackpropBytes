# TRL, the whole system: a deep dive from the code

> Source: TRL `main` at commit f7f69ad (`f7f69ad915067dacfea602d3ae0772b3919d85c2`, 20 Dec 2026), version 1.21.0.dev0. Every claim in this guide comes from reading that code. Where a writer could not confirm something, the text says "(not confirmed)".

## How this guide was made

1. We cloned the TRL repo and measured every folder: 129 Python files, 67,613 lines in `trl/`.
2. We cut the code into 15 subsystems, each one a clear question.
3. One writer took each subsystem. It read the code in depth and wrote one section.
4. A last writer built the full source tree from the finished sections.
5. The sections are stitched here **whole**. Nothing is summarized or merged. Each keeps its own diagrams, file map, pseudocode, knobs and open questions.

Read this page first for the whole picture, then go to any section. Subsystem sections have the same shape:
**In one picture → What this part does → File map → How it works → Key data structures → Pseudocode → Knobs → How it connects → Not confirmed.**

## What TRL is, in one line

TRL is a library of post-training trainers: it takes a base language model and a dataset (or a reward function), and produces a fine-tuned, preference-aligned or RL-trained model.

Input: a model (or its name), a dataset, and a config. Output: a trained model, checkpoints, and logged metrics. Everything between those is the subject of this guide.

## The 6 big ideas

| Idea | What it means in plain words | Section |
| - | - | - |
| **One core, many trainers** | `_BaseTrainer` and `_BaseConfig` wrap the Hugging Face `Trainer` and `TrainingArguments`. Each trainer adds its algorithm by overriding `compute_loss`. | §02 |
| **One data path** | `data_utils` and `chat_template_utils` turn any dataset (plain text or chat) into tokenized, optionally packed batches. Every trainer shares it. | §03 |
| **Each alignment family is a loss** | SFT is cross-entropy. DPO is a pairwise loss against a reference. KTO is unpaired. GRPO and RLOO are policy gradients with different baselines. | §04–§08 |
| **Generation is outsourced** | Online trainers sample with vLLM (or `model.generate`), and the updated weights are sent back to the server. Async GRPO overlaps generation with training. | §10, §11 |
| **Rewards are plain functions** | A reward function is any Python callable that scores completions. A learned reward model is just another trainer (the ORM). | §09 |
| **The low level is shared** | Custom kernels (fused log-prob head, tree attention), activation offloading and selective checkpointing serve every trainer. | §15 |

```mermaid
flowchart TD
    USER["user: trl CLI or a Python script"] --> SCRIPT["scripts: parse args, load dataset"]
    SCRIPT --> CONFIG["_BaseConfig: TrainingArguments + TRL fields"]
    CONFIG --> TRAINER["trainer: the chosen trainer"]
    SCRIPT --> DATA["data_utils: chat template, tokenize, pack"]
    DATA --> TRAINER
    subgraph FAM["trainer families"]
        SFT["SFT"]
        PREF["DPO / KTO / CPO / ORPO"]
        RL["GRPO / RLOO / GMPO / AsyncGRPO"]
        DST["Distillation / GKD / SDPO / SDFT"]
        RM["RewardTrainer"]
    end
    TRAINER --> FAM
    RL --> GEN["generation: vLLM client and weight transfer"]
    RL --> REW["rewards: reward functions"]
    DST --> GEN
    TRAINER --> CORE["_BaseTrainer: accelerate, optimizer, logging"]
    TRAINER --> KERN["kernels: fused logprob, tree attention"]
    TRAINER --> MEM["models: offloading, selective checkpointing"]
    CORE --> OUT["checkpoints and Hub push"]
```

**How to read it.** The user starts a recipe. The recipe reads the config and the dataset. The trainer pulls batches through the shared data path, computes its own loss (sometimes after generating completions and scoring them), and lets the core handle the optimizer, the accelerator and the logging. The kernels and memory helpers sit under all of it.

## The trainer families at a glance

| Family | Trainers | The loss in one line | Sections |
| - | - | - | - |
| Supervised | `SFTTrainer` | Cross-entropy on the completion tokens, optional packing and assistant-only masking. | §04 |
| Offline preference, pairwise | `DPOTrainer`, `CPOTrainer`, `ORPOTrainer` | Push the chosen answer above the rejected one; DPO does it against a reference, CPO and ORPO add an NLL term instead. | §05, §14 |
| Offline preference, unpaired | `KTOTrainer` | Logistic loss on desirable and undesirable examples, measured against a KL baseline. | §06 |
| Online RL | `GRPOTrainer`, `RLOOTrainer`, `GMPOTrainer`, `AsyncGRPOTrainer` | Sample completions, score them, turn scores into advantages, then a clipped policy gradient. | §07, §08, §11, §14 |
| Reward modeling | `RewardTrainer` | Bradley-Terry on preference pairs: the chosen answer must score higher. | §09 |
| Distillation | `DistillationTrainer`, `GOLDTrainer`, server and async variants, SDPO, SDFT, IW-OPD | Match a teacher's next-token distribution, on-policy or offline. | §12, §13 |

## The life of one training step

```mermaid
sequenceDiagram
    participant S as Script
    participant T as Trainer
    participant D as DataLoader
    participant M as Model
    participant R as Reference or reward
    participant O as Optimizer
    S->>T: build config, dataset and trainer
    T->>D: get_train_dataloader()
    loop each optimizer step
        D-->>T: batch
        T->>T: _prepare_inputs (family hook)
        opt online RL
            T->>M: generate completions
            T->>R: score rewards
            T->>T: advantages
        end
        T->>M: forward()
        M-->>T: logits or hidden states
        T->>R: reference log-probs (if beta)
        R-->>T: ref log-probs
        T->>T: compute_loss (family hook)
        T->>O: backward and step
        O-->>T: updated weights
        T->>T: log metrics, save checkpoint
    end
```

The two hooks are the whole design. `_prepare_inputs` is where GRPO generates and scores completions, where KTO rotates completions for its KL estimate, and where most trainers do nothing beyond moving the batch to the device. `compute_loss` is where each family writes its loss. Everything else (accelerator, gradient accumulation, optimizer, scheduler, checkpointing, logging) comes from the shared core.

## One training step, as pseudocode

```python
# Simplified. One optimizer step, the shared shape of every TRL trainer.
def training_step(trainer, batch):
    inputs = trainer._prepare_inputs(batch)             # family hook: tokenize, generate, score
    loss = trainer.compute_loss(trainer.model, inputs)  # family hook: the loss
    loss.backward()                                    # scaled by 1/accum steps, or by the loss itself
    trainer.accelerator.clip_grad_norm_(trainer.model.parameters(), trainer.args.max_grad_norm)
    trainer.optimizer.step()
    trainer.lr_scheduler.step()
    trainer.optimizer.zero_grad()
    return loss.detach()
```

The comment on `backward()` is the subtle part: the Hugging Face `Trainer` normally divides the loss by the number of gradient accumulation steps. Some TRL losses already do their own normalization, so TRL declares `loss_is_scaled_for_ga` and the core adapts its behavior (§02, §08).

## Section map

| Section | What it covers |
| - | - |
| §01 Entry points, CLI and training scripts | `trl` command, `TrlParser`, one script per recipe. |
| §02 Trainer core | `_BaseTrainer`, `_BaseConfig`, `ModelConfig`, callbacks, shared utilities. |
| §03 Data pipeline | Dataset loading, chat templates, tokenization, packing. |
| §04 SFT | Supervised fine-tuning: masking, packing, loss. |
| §05 DPO | Direct preference optimization: pairs, reference, loss variants. |
| §06 KTO | Unpaired preference: desirable/undesirable, KL estimate. |
| §07 GRPO | Group sampling, reward aggregation, advantages, the loss-type family. |
| §08 RLOO | Leave-one-out baseline, sequence-level loss, KL as a reward penalty. |
| §09 Rewards | Reward functions and `RewardTrainer` (the ORM). |
| §10 Generation | vLLM client, sync and async sampling, weight transfer. |
| §11 Async GRPO | Rollout workers, tree packing, environments, tool loop. |
| §12 Distillation | On-policy JSD, GKD, server and async distillation. |
| §13 Self-distillation | SDPO, SDFT and IW-OPD. |
| §14 Experimental trainers | CPO, ORPO, Online DPO, GMPO, GOLD, BEMA, OpenReward. |
| §15 Kernels, models and memory | Fused log-prob, chunked divergence, tree attention, offloading, checkpointing, profiling. |
| §16 Source tree | Every folder and file, with counts, in one map. |

## Facts older posts get wrong

- **"GRPO uses the GRPO loss."** In this code the default is `loss_type="dapo"`. GRPO today is a family of losses selected by a config field (§07).
- **"RLOO and GRPO share defaults."** RLOO defaults to `beta=0.05`; GRPO defaults to `beta=0` (§07, §08).
- **"Gradient accumulation is always the Trainer's job."** TRL sets `loss_is_scaled_for_ga`: `True` for GRPO, Async GRPO and distillation, `False` for RLOO, DPO, KTO and the reward trainer (§02, §08).
- **"DPO always holds two full models in memory."** With PEFT, the reference is the policy with the adapter disabled. With `precompute_ref_log_probs` (and no FSDP), no reference model is kept during training (§05).
- **"Experimental means dead code."** `trl/experimental` is 53 files and 24,266 lines, nearly as much as `trl/trainer` (§14, §16).
- **"TRL is only SFT and DPO."** It ships SFT, DPO, KTO, GRPO, RLOO, Reward, Distillation and Async GRPO, plus a large experimental family (§16).
- **"The chat template is whatever the tokenizer has."** TRL can find, clone and adapt a training template (`get_training_chat_template`, `clone_chat_template`) instead of trusting the default (§03).
- **"Online RL is synchronous."** `AsyncGRPOTrainer` runs rollouts in workers while training continues, and tree attention keeps a packed batch correct (§11).

## Glossary

| Term | Meaning here |
| - | - |
| **Policy** | The model being trained. |
| **Reference model** | A frozen copy of the starting model (or the policy with its adapter disabled), used as the anchor of the KL penalty and the DPO ratio. |
| **Reward model (ORM)** | A model that scores a completion. `RewardTrainer` trains one on preference pairs. |
| **Reward function** | Any Python callable that takes prompts and completions and returns scores. |
| **Logprob** | Log probability of a token under a model. Most losses are written in logprobs, not probabilities. |
| **Advantage** | Reward minus a baseline (the group mean in GRPO, the mean of the others in RLOO). |
| **Group** | The `num_generations` completions sampled from one prompt. Their rewards are compared with each other. |
| **KL penalty** | A term that keeps the policy near the reference. In GRPO it is added to the loss; in RLOO it is subtracted from the reward. |
| **Rollout / generation** | Sampling completions from the current policy. |
| **Packing** | Joining several short sequences into one long row, with attention that never crosses sequence boundaries. |
| **PEFT / LoRA** | Small trainable adapters on a frozen model. Many trainers reuse them as the reference. |
| **Distillation** | A student model learns from a teacher's output distribution. |
| **Chat template** | A Jinja template that turns a list of messages into the prompt text. |
| **Gradient accumulation** | Several micro-batches summed before one optimizer step. |
| **Fused LM head** | Computing the target log-prob without materializing the full `[tokens, vocabulary]` logits. |
