# Preference tuning beyond RLHF: DPO, IPO, KTO, ORPO, SimPO

**Part:** Large Language Models > Post-Training — From Base Model to Aligned Assistant > Preference tuning beyond RLHF
**Status:** done
**Method:** primary papers -> common loss frame -> one section per method -> data needs -> a small DPO run

## Where this sits

After supervised finetuning (SFT), a model can follow instructions but still has no notion of which of two plausible answers a person would prefer. Preference tuning is the next stage: learn from comparisons, or from a cheaper binary signal, so the model's outputs move toward what people rate as better.

Classical RLHF does this in two stages. It first fits a reward model r(x, y) to human comparisons with a Bradley-Terry loss, then runs PPO against that reward while penalizing drift from a reference policy:

```
max_pi  E_pi[r(x, y)] - beta * KL(pi || pi_ref)
```

That works, but it is a long pipeline: collect comparisons, train a reward model, sample from the policy, score with the reward model, run PPO, tune the KL coefficient. The DPO family asks whether the reward model and the RL loop can be collapsed into one supervised-style loss on preference data.

The answer comes from the closed form of the KL-regularized problem. For a fixed reward r, the optimal policy is

```
pi*(y|x) = (1/Z(x)) * pi_ref(y|x) * exp(r(x, y) / beta)
```

so the reward can be written in terms of the policy itself:

```
r(x, y) = beta * log(pi(y|x) / pi_ref(y|x)) + beta * log Z(x)
```

The prompt-only term beta log Z(x) cancels when two responses to the same prompt are compared. That is the whole trick: the language model is secretly a reward model, and a preference loss can be written directly on its log-probabilities.

## The common frame

All five methods in this topic are offline preference methods. They learn from a fixed dataset; none of them samples new responses during training. They differ along three axes:

1. **What the data looks like.** A paired preference `(prompt, chosen, rejected)`, or an unpaired example `(prompt, completion, desirable?)`.
2. **Whether a reference model is needed.** DPO, IPO and KTO keep a frozen reference policy; ORPO and SimPO do not.
3. **What shape the loss has.** Logistic on a margin (DPO), squared around a target (IPO), prospect-theory value (KTO), SFT plus an odds-ratio penalty (ORPO), or a length-normalized logistic margin (SimPO).

Write the policy's log-probability ratio as

```
r_theta(x, y) = log(pi_theta(y|x) / pi_ref(y|x))
```

and the chosen-minus-rejected margin as

```
Delta = r_theta(x, y_w) - r_theta(x, y_l)
```

DPO and IPO are both functions of Delta. SimPO uses a related margin without a reference model. KTO is different: it scores each completion on its own, against a KL reference point. ORPO adds a preference penalty to the ordinary SFT loss.

## DPO: the reference-anchored logistic loss

**Paper:** Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, arXiv:2305.18290.

Substitute the reward expression above into the Bradley-Terry model:

```
P(y_w > y_l | x) = sigma(r(x, y_w) - r(x, y_l))
```

The intractable log Z term cancels. The negative log-likelihood of the pair is the DPO loss:

```
L_DPO = -E[ log sigma( beta * ( log(pi_theta(y_w|x)/pi_ref(y_w|x))
                             - log(pi_theta(y_l|x)/pi_ref(y_l|x)) ) ) ]
```

In words: raise the chosen response's probability relative to the reference, and lower the rejected response's probability relative to the reference. The reference is the anchor. Without it, the loss can be driven to zero by making the chosen response arbitrarily likely and the rejected one arbitrarily unlikely.

The gradient has a useful shape:

```
grad L_DPO = -beta * sigma(-z) * ( grad log pi(y_w|x) - grad log pi(y_l|x) )
```

where z is the margin inside the sigmoid. When the model already separates the pair well, sigma(-z) is small and the example stops pushing. When it is wrong, the weight is near one. In practice, TRL notes that DPO often improves the preference margin by suppressing the rejected completion more than by raising the chosen one, which is one reason length and style biases matter.

**Data.** Paired preference data: `prompt`, `chosen`, `rejected`. Standard examples are HH-RLHF (arXiv:2204.05862) and UltraFeedback (arXiv:2310.01377), usually binarized into chosen/rejected pairs.

**Practical settings.** TRL's `DPOConfig` defaults are `beta=0.1`, `learning_rate=1e-6`, `max_length=1024`, and `num_train_epochs=3.0`. Beta controls how far the policy may move from the reference: a larger beta is a stronger anchor. Full finetuning holds two models in memory (policy and reference); PEFT can share the base model and disable the adapter for the reference pass, and `precompute_ref_log_probs=True` trades memory for a preprocessing pass.

**Pitfalls.**
- Noisy or intransitive preference labels get fit as if they were truth.
- Longer chosen responses can teach "be longer" instead of "be better"; R-DPO (arXiv:2403.19159) adds an explicit length penalty for this reason.
- DPO is simpler than PPO, but not universally better. Xu et al., *Is DPO Superior to PPO for LLM Alignment?* (arXiv:2404.10719), find PPO can win when tuned carefully, especially on some reasoning and out-of-distribution settings. The honest statement is that DPO is cheaper and more stable to start, not that it dominates RLHF.

## IPO: a squared loss that keeps the anchor

**Paper:** Azar et al., *A General Theoretical Paradigm to Understand Learning from Human Preferences*, arXiv:2310.12036.

IPO starts from a criticism of DPO. The logistic loss `-log sigma(Delta)` is unbounded below: if preferences are deterministic, it can keep increasing the margin forever, and the KL regularization becomes weak relative to the preference fit. The paper calls this overfitting to the preference data and proposes replacing the log-sigmoid link with the identity mapping.

The resulting loss regresses the log-ratio gap to a target:

```
h_theta = log( pi_theta(y_w|x) * pi_ref(y_l|x) / (pi_theta(y_l|x) * pi_ref(y_w|x)) )

L_IPO = E[ ( h_theta - 1/(2*tau) )^2 ]
```

Equivalently, with `Delta_ref` the reference log-ratio difference:

```
L_IPO = E[ ( (log pi_w - log pi_l) - (log pi_ref_w - log pi_ref_l) - 1/(2*tau) )^2 ]
```

The target `1/(2*tau)` comes from the KL-regularized objective with regularization strength tau. A larger tau means a smaller target gap, so the policy stays closer to the reference. In TRL, IPO is `loss_type="ipo"` and the `beta` argument plays the role of tau.

**Why it helps.** The squared loss is bounded below by zero and has a finite minimizer. It always pulls the log-ratio gap toward a finite target instead of pushing it to infinity. The paper demonstrates the difference on simple bandit examples with deterministic preferences, where DPO keeps sharpening and IPO converges.

**Data.** Same paired preference format as DPO, and still needs a reference model.

**Trade-off.** The finite target can underfit when the true preference signal is strong and the data is clean. DPO's unbounded loss can fit such data more aggressively. IPO is the safer choice when labels are near-deterministic or when DPO's margins explode.

## KTO: binary labels and prospect theory

**Paper:** Ethayarajh et al., *KTO: Model Alignment as Prospect Theoretic Optimization*, arXiv:2402.01306.

KTO drops the requirement that feedback comes in pairs. Each example is `(prompt, completion, label)`, where the label says desirable or undesirable. That is a much cheaper signal to collect: a thumbs-up or thumbs-down, a pass/fail, a safety flag.

The loss is motivated by Kahneman and Tversky's prospect theory. People evaluate outcomes relative to a reference point, and losses loom larger than equivalent gains. KTO writes a human-aware loss (HALO) with a value function v and a reference point z0:

```
r_theta(x, y) = log( pi_theta(y|x) / pi_ref(y|x) )

v(x, y) = sigma( beta * (r_theta - z0) )   if y is desirable
          sigma( beta * (z0 - r_theta) )   if y is undesirable

L_KTO = E[ w(y) * (1 - v(x, y)) ]
```

Here z0 is the reference point, estimated as the KL divergence between the policy and the reference. The weights w(y) are `lambda_D` for desirable examples and `lambda_U` for undesirable ones. The paper's default is `lambda_D = lambda_U = 1`; TRL exposes them as `desirable_weight` and `undesirable_weight`. With loss aversion, an undesirable completion that is too likely gets a larger push than a desirable one that is too unlikely.

**Data.** Unpaired binary data. TRL's `KTOTrainer` expects `prompt`, `completion`, `label` (True/False). It can also take a paired preference dataset and split it into chosen=True and rejected=False examples.

**Practical settings.** TRL defaults: `beta=0.1`, learning rate `1e-6`, `max_length=1024`. The KL estimate pairs each prompt with a mismatched completion from the batch, so it needs a per-device batch size greater than one and sequential sampling. For imbalanced data, the recommended effective desirable:undesirable ratio is between 1:1 and 4:3 after weighting.

**When to use it.** KTO is a good fit when you have binary feedback at scale, or a very imbalanced mix. The paper reports it matches or exceeds DPO at 1B to 30B parameters and can tolerate up to 90% fewer desirable examples in some imbalanced settings. When clean paired preferences are available, DPO or IPO may still be more sample-efficient.

## ORPO: one stage, no reference model

**Paper:** Hong et al., *ORPO: Monolithic Preference Optimization without Reference Model*, arXiv:2403.07691.

ORPO observes that preference alignment is usually bolted on after SFT, and asks whether the two can be one stage. It keeps the ordinary SFT negative log-likelihood on the chosen response and adds a penalty on the odds ratio between chosen and rejected:

```
odds(y|x) = pi_theta(y|x) / (1 - pi_theta(y|x))
log_odds(y|x) = log pi_theta(y|x) - log(1 - pi_theta(y|x))

L_ORPO = -log pi_theta(y_w|x)  -  lambda * log sigma( log_odds(y_w|x) - log_odds(y_l|x) )
```

The first term is SFT; the second is the odds-ratio preference penalty. There is no reference model and no separate alignment phase. Lambda is the weight of the preference term; the paper uses values around 0.1 to 0.25, and TRL's `ORPOConfig` calls it `beta` with default 0.1.

**Why odds instead of probabilities?** The odds ratio compares the relative chance of the two completions without requiring the absolute probabilities to be calibrated. The paper argues that a small penalty on the disfavored style is enough, and that this is more efficient than a full RLHF-style stage.

**Data.** Paired preference data, `(prompt, chosen, rejected)`. Because the SFT term is included, the chosen responses also teach the model what to say, not only what to avoid.

**Reported results.** The ORPO paper reports Mistral-ORPO-beta at 12.20% on AlpacaEval 2.0, 7.32 on MT-Bench, and 66.19% on IFEval (instruction-level loose). Those are paper numbers on their setups, not guarantees for a different base model.

**Trade-off.** One stage and one model save memory and complexity. The odds-ratio term is also a blunt instrument compared with a full KL-regularized objective; if the preference data is narrow, the model can drift in directions the SFT term does not cover.

## SimPO: reference-free and length-normalized

**Paper:** Meng et al., *SimPO: Simple Preference Optimization with a Reference-Free Reward*, arXiv:2405.14734.

SimPO makes two changes to DPO. First, it drops the reference model. Second, it uses the average log-likelihood as the implicit reward instead of the summed log-likelihood:

```
r_SimPO(x, y) = (beta / |y|) * log pi_theta(y|x)
```

Why average? A longer response has more tokens, so its summed log-probability is mechanically lower. If the reward is the sum, the model is pushed to inflate probabilities on long responses to keep the chosen reward above the rejected one. The paper shows this mismatch: DPO's reward can rank the chosen response above the rejected one while the average likelihood ranks them the other way. Length normalization aligns the reward with how the model actually generates, one token at a time.

The Bradley-Terry model gets a target margin gamma:

```
P(y_w > y_l | x) = sigma( r_SimPO(x, y_w) - r_SimPO(x, y_l) - gamma )

L_SimPO = -E[ log sigma( (beta/|y_w|) log pi(y_w|x)
                       - (beta/|y_l|) log pi(y_l|x) - gamma ) ]
```

Gamma is the target reward margin: the winning response should beat the losing one by at least gamma. In the paper, beta between 2.0 and 2.5 and gamma between 0.5 and 1.5 work well across settings; the ablation grid includes gamma from 0.3 to 1.6.

**Data.** Paired preference data, same as DPO.

**Reported results.** The paper's Gemma-2-9B-it model reaches 72.4% length-controlled win rate on AlpacaEval 2 and 59.1% on Arena-Hard, and SimPO beats DPO by up to 6.4 points on AlpacaEval 2 and 7.5 on Arena-Hard across its setups.

**Trade-off.** No reference model means less memory and no reference forward pass. It also means no explicit KL anchor: SimPO can drift from the SFT model. The paper finds its empirical KL is often reasonably small, and adding an SFT term to the objective is a simple way to keep the model grounded. Beta is on a different scale from DPO's (2.0 to 2.5 rather than 0.1), so do not copy hyperparameters between the two.

## Side by side

| Method | Data | Reference model? | Loss core | Main knobs | Best fit |
|---|---|---|---|---|---|
| DPO | paired `(prompt, chosen, rejected)` | yes | `-log sigma(beta * Delta)` | `beta=0.1`, lr `1e-6` | clean paired preferences, baseline |
| IPO | paired | yes | `(h - 1/(2 tau))^2` | `tau` via `beta` | near-deterministic or noisy preferences |
| KTO | unpaired `(prompt, completion, label)` | yes | `w(y) * (1 - v(x, y))` | `beta`, `lambda_D`, `lambda_U`, KL estimate | binary or imbalanced feedback |
| ORPO | paired | no | SFT `+ lambda *` odds-ratio penalty | `lambda` (TRL `beta`) = 0.1 | one-stage SFT + alignment, low memory |
| SimPO | paired | no | `-log sigma(beta * avg-Delta - gamma)` | `beta` 2.0-2.5, `gamma` 0.5-1.5 | simple reference-free tuning, length control |

## A small DPO run

The dataset needs three columns. A minimal JSONL row:

```json
{"prompt": "Explain a refund.", "chosen": "A refund returns your money for a returned item.", "rejected": "Refunds are complicated; ask again later."}
```

With TRL, the reference model defaults to the initial policy, so the script stays short:

```python
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer

data = load_dataset("trl-lib/ultrafeedback_binarized", split="train")
trainer = DPOTrainer(
    model="Qwen/Qwen3-0.6B",
    args=DPOConfig(beta=0.1, learning_rate=1e-6, num_train_epochs=1),
    train_dataset=data,
)
trainer.train()
```

What to watch:
- `rewards/accuracies`: how often the implicit reward ranks chosen above rejected on the training batch.
- `rewards/margins`: the size of that gap. It should rise, but a margin that rises while held-out accuracy falls is overfitting.
- Response length and KL to the reference. A rising win rate with a doubling length is usually a length artifact, not a better model.

For a quick sanity check of the loss itself, this one-step example prints the loss and gradient:

```python
import torch, torch.nn.functional as F

policy = torch.tensor([[-8.0, -12.0]], requires_grad=True)  # (B, 2): chosen, rejected
ref = torch.tensor([[-9.0, -11.0]])
margin = 0.1 * ((policy[:, 0] - ref[:, 0]) - (policy[:, 1] - ref[:, 1]))
loss = -F.logsigmoid(margin).mean()
loss.backward()
print(loss.item(), policy.grad.tolist())
# 0.5981388688087463 [[-0.04501659795641899, 0.04501659795641899]]
```

The gradient is negative on the chosen log-prob and positive on the rejected one, so gradient descent raises the chosen score and lowers the rejected score. The two magnitudes are equal because the margin enters as a difference.

## Choosing one

- Start with **DPO** if you have paired preferences and want the most studied baseline. Tune beta and the learning rate before changing the algorithm.
- Try **IPO** if DPO's margins keep growing, or if your preference labels are close to deterministic and you see overfitting.
- Use **KTO** if your feedback is binary, unpaired, or heavily imbalanced. Budget for the KL estimate and a sensible desirable:undesirable mix.
- Use **ORPO** if you want one stage and one model, and you are already doing SFT on the chosen responses.
- Use **SimPO** if you want a reference-free objective with length normalization, and you are willing to treat beta on its own scale.

None of these methods creates preference signal that is not in the data. They change how the signal is shaped, how much memory the shaping costs, and which failure modes are likely. Evaluate on held-out prompts with a judge you trust, and check length, diversity, and regressions on tasks the preference data did not cover.

## Primary sources

- DPO: https://arxiv.org/abs/2305.18290
- IPO: https://arxiv.org/abs/2310.12036
- KTO: https://arxiv.org/abs/2402.01306
- ORPO: https://arxiv.org/abs/2403.07691
- SimPO: https://arxiv.org/abs/2405.14734
- R-DPO (length): https://arxiv.org/abs/2403.19159
- DPO vs PPO: https://arxiv.org/abs/2404.10719
- UltraFeedback: https://arxiv.org/abs/2310.01377
- HH-RLHF: https://arxiv.org/abs/2204.05862
- Tulu 3 (post-training recipe): https://arxiv.org/abs/2411.15124
- TRL DPO trainer: https://huggingface.co/docs/trl/dpo_trainer
- TRL KTO trainer: https://huggingface.co/docs/trl/kto_trainer
- TRL ORPO trainer: https://huggingface.co/docs/trl/orpo_trainer
