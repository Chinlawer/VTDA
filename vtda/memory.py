"""TeA memory, per-candidate utility supervision and support updates."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .objectives import cosine_logits, normalized_slot_drift


class ResidualMap(nn.Module):
    def __init__(self, dim, rank):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return F.normalize(x + self.up(self.down(x)), dim=-1, eps=1e-6)


class BenefitMemory(nn.Module):
    def __init__(
        self,
        dim,
        variant,
        slots=64,
        beta=0.2,
        temperature=0.1,
        rank=8,
        hidden=64,
        use_null=True,
        detach_visual=True,
    ):
        super().__init__()
        if variant not in ("similarity", "kv_benefit") or beta <= 0 or temperature <= 0:
            raise ValueError("Invalid memory configuration")
        self.variant, self.beta, self.temperature = variant, beta, temperature
        self.use_null, self.slots = use_null, slots
        self.detach_visual = detach_visual
        self.key_map = ResidualMap(dim, rank)
        self.value_map = ResidualMap(dim, rank)
        self.scorer = nn.Sequential(nn.Linear(4 * dim + 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)
        self.requires_grad_(variant == "kv_benefit")

    def contents(self, memory):
        h = F.normalize(memory, dim=-1, eps=1e-6)
        if self.variant == "similarity":
            return h, h
        return self.key_map(h), self.value_map(h)

    def forward(self, visual, memory, text):
        q = F.normalize(visual.detach() if self.detach_visual else visual, dim=-1, eps=1e-6)
        keys, values = self.contents(memory)
        cosine = q @ keys.t()
        scores = cosine / self.temperature - math.log(len(memory))
        if self.variant == "kv_benefit":
            base = cosine_logits(q, text.detach(), 0.1).softmax(-1)
            top = base.topk(min(2, base.shape[1]), dim=-1).values
            margin = top[:, 0] - top[:, -1]
            entropy = -(base * base.clamp_min(1e-12).log()).sum(-1) / math.log(base.shape[1])
            n, k, d = len(q), len(keys), q.shape[1]
            qe, ke, ve = (
                q[:, None].expand(n, k, d),
                keys[None].expand(n, k, d),
                values[None].expand(n, k, d),
            )
            pair = torch.cat(
                [
                    qe,
                    ke,
                    ve,
                    qe * ve,
                    margin[:, None, None].expand(n, k, 1),
                    entropy[:, None, None].expand(n, k, 1),
                ],
                dim=-1,
            )
            scores = scores + self.scorer(pair).squeeze(-1)
        if self.use_null:
            # Zero logit / zero value is the no-memory option. Subtracting log(N)
            # above removes the automatic advantage of having many real slots.
            weights = torch.cat([scores.new_zeros(len(q), 1), scores], dim=-1).softmax(-1)
            residual = weights[:, 1:] @ values
        else:
            weights = scores.softmax(-1)
            residual = weights @ values
        enhanced = q + self.beta * residual
        return enhanced, weights, values


@torch.no_grad()
def candidate_benefits(visual, values, text, labels, beta=0.2, use_null=True):
    """Label-derived targets only; no teacher network or trainable target graph.

    Each slot is tested at the exact single-option amplitude beta used by the
    model. This is a proxy: the task loss separately evaluates slot mixtures.
    """
    q = F.normalize(visual.detach(), dim=-1, eps=1e-6)
    v = F.normalize(values.detach(), dim=-1, eps=1e-6)
    options = q[:, None] + beta * v[None]
    if use_null:
        options = torch.cat([q[:, None], options], dim=1)
    logits = cosine_logits(options.reshape(-1, q.shape[1]), text.detach(), 0.1)
    target = labels[:, None].expand(-1, options.shape[1]).reshape(-1)
    losses = F.cross_entropy(logits, target, reduction="none").reshape(len(q), -1)
    off = F.cross_entropy(cosine_logits(q, text.detach(), 0.1), labels, reduction="none")
    benefits = off[:, None] - losses
    span = benefits.max(-1).values - benefits.min(-1).values
    positive = span[span > 0]
    temperature = max(float(positive.median()) if len(positive) else 0.0, 0.001)
    return {
        "benefits": benefits,
        "targets": (benefits / temperature).softmax(-1),
        "temperature": temperature,
        "losses": losses,
    }


def weighted_mean(values, labels, history_classes=30):
    # Equal old/new group weight avoids letting 150 history queries overwhelm
    # 25 novel queries. If a group is absent, average the available examples.
    old, new = labels < history_classes, labels >= history_classes
    groups = [values[mask].mean() for mask in (old, new) if bool(mask.any())]
    return torch.stack(groups).mean()


def query_objective(model, visual, memory, text, labels):
    enhanced, weights, values = model(visual, memory.detach(), text)
    ce = F.cross_entropy(cosine_logits(enhanced, text.detach(), 0.1), labels, reduction="none")
    target = candidate_benefits(visual, values, text, labels, model.beta, model.use_null)
    per_item = F.kl_div(weights.clamp_min(1e-12).log(), target["targets"], reduction="none").sum(-1)
    classification = weighted_mean(ce, labels)
    utility_kl = weighted_mean(per_item, labels)
    return (
        classification + utility_kl,
        {"classification": classification, "benefit_kl": utility_kl},
        target,
    )


def update_support_memory(model, initial, visual, labels, text, steps=20, stability=0.5, lr=0.01):
    """Only this explicit support writer can change memory; reader stays fixed.

    autograd.grad requests slot gradients only, so frozen read rules do not
    accumulate gradients during the support adaptation loop.
    """
    memory = nn.Parameter(initial.detach().clone())
    if steps == 0:
        return memory.detach()
    optimizer = torch.optim.Adam([memory], lr=lr)
    for _ in range(steps):
        enhanced, _, _ = model(visual, memory, text)
        ce = F.cross_entropy(cosine_logits(enhanced, text.detach(), 0.1), labels, reduction="none")
        loss = weighted_mean(ce, labels) + stability * normalized_slot_drift(initial, memory)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Non-finite support objective")
        (gradient,) = torch.autograd.grad(loss, memory)
        optimizer.zero_grad()
        memory.grad = gradient
        optimizer.step()
    return memory.detach()
