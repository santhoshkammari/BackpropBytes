"""Post-training: LoRA, supervised fine-tuning, and direct preference optimization."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """A frozen Linear plus a trainable low-rank update B @ A."""

    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)


def apply_lora(model, targets=("q_proj", "v_proj"), r=4, alpha=8):
    """Wrap matching Linear layers, freeze the model, unfreeze only the adapters."""
    for m in model.modules():
        for name, child in list(m.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                setattr(m, name, LoRALinear(child, r, alpha))
    for p in model.parameters():
        p.requires_grad_(False)
    for p in lora_parameters(model):
        p.requires_grad_(True)


def lora_parameters(model):
    params = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            params += [m.A, m.B]
    return params


@torch.no_grad()
def merge_lora(model):
    """Fold every adapter into its base weight and put the plain Linear back."""
    for m in model.modules():
        for name, child in list(m.named_children()):
            if isinstance(child, LoRALinear):
                child.base.weight += child.scale * (child.B @ child.A)
                setattr(m, name, child.base)
    return model


def masked_ce(logits, targets, mask):
    """Cross entropy averaged over positions where mask is 1 (the response only)."""
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
    return (loss * mask.reshape(-1)).sum() / mask.sum().clamp(min=1)


def batch_examples(examples, pad_id=0):
    T = max(len(x) for x, _, _ in examples)
    x = torch.full((len(examples), T), pad_id, dtype=torch.long)
    y = torch.full((len(examples), T), pad_id, dtype=torch.long)
    m = torch.zeros((len(examples), T), dtype=torch.float)
    for i, (xi, yi, mi) in enumerate(examples):
        x[i, :len(xi)] = xi
        y[i, :len(yi)] = yi
        m[i, :len(mi)] = mi
    return x, y, m


def sft_train(model, examples, steps=30, lr=1e-3, batch=4, seed=0):
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    losses = []
    for step in range(steps):
        chunk = examples[(step * batch) % len(examples):][:batch] or examples[:batch]
        x, y, m = batch_examples(chunk)
        logits, _ = model(x, key_mask=x != 0)
        loss = masked_ce(logits, y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def sft_loss(model, examples, batch=4):
    x, y, m = batch_examples(examples[:batch])
    logits, _ = model(x, key_mask=x != 0)
    return masked_ce(logits, y, m).item()


def sequence_logprob(model, prompt, response):
    ids = torch.cat([prompt, response])
    if len(ids) < 2:
        return torch.zeros(())
    logits, _ = model(ids[:-1][None])
    logp = F.log_softmax(logits, -1).gather(-1, ids[1:][None, :, None]).squeeze(-1)
    mask = torch.zeros(len(ids) - 1)
    mask[len(prompt) - 1:] = 1
    return (logp * mask).sum()


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1):
    """DPO with the implicit reward. Returns (loss, mean chosen reward, mean rejected reward)."""
    chosen = beta * (policy_chosen - ref_chosen)
    rejected = beta * (policy_rejected - ref_rejected)
    loss = -F.logsigmoid(chosen - rejected).mean()
    return loss, chosen.mean(), rejected.mean()


def dpo_train(policy, ref, pairs, steps=16, lr=5e-4, beta=0.1, seed=0):
    """pairs: list of (prompt, chosen, rejected) id tensors. The policy is the only trainable model."""
    torch.manual_seed(seed)
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    history = []
    for step in range(steps):
        prompt, chosen, rejected = pairs[step % len(pairs)]
        pc = sequence_logprob(policy, prompt, chosen)
        pr = sequence_logprob(policy, prompt, rejected)
        with torch.no_grad():
            rc = sequence_logprob(ref, prompt, chosen)
            rr = sequence_logprob(ref, prompt, rejected)
        loss, cr, rj = dpo_loss(pc, pr, rc, rr, beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        history.append({"loss": loss.item(), "chosen": cr.item(), "rejected": rj.item()})
    return history
