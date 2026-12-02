"""Fixed per-layer capacity and straight-through sparse connection selection.

Sparse alignment follows Winning SubNetworks (Kang et al., NeurIPS 2022).
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def resolve_keep_fraction(keep_fraction=None, sparsity=None):
    """Legacy sparsity is a prune fraction, never an active fraction."""
    if keep_fraction is not None and sparsity is not None:
        raise ValueError("Use either --keep_fraction or legacy --sparsity, not both")
    value = (
        keep_fraction
        if keep_fraction is not None
        else (1.0 - sparsity if sparsity is not None else 0.5)
    )
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("keep_fraction and sparsity must be finite values in [0, 1]")
    return float(value)


def allocate_counts(sizes, keep_fraction):
    """Allocate round(rho * N) entries proportionally, with exact total.

    Largest-remainder rounding uses layer order to break equal remainders.
    Counts include only the tensors in sizes, not scores or normalization.
    """
    rho = resolve_keep_fraction(keep_fraction=keep_fraction)
    if not sizes or any(not isinstance(n, int) or n < 1 for n in sizes):
        raise ValueError("sizes must be a nonempty sequence of positive integers")
    total = sum(sizes)
    budget = round(rho * total)
    parts = [divmod(budget * size, total) for size in sizes]
    counts = [part[0] for part in parts]
    order = sorted(range(len(sizes)), key=lambda i: (-parts[i][1], i))
    for index in order[: budget - sum(counts)]:
        counts[index] += 1
    return counts


def exact_topk_mask(scores, active_count):
    """Exactly k entries, with flattened index order breaking score ties."""
    active_count = int(active_count)
    if not 0 <= active_count <= scores.numel():
        raise ValueError("active_count must be between zero and the tensor size")
    mask = torch.zeros_like(scores).reshape(-1)
    if active_count == scores.numel():
        return torch.ones_like(scores)
    if active_count:
        # torch 1.11 supports stable sort, but not argsort(stable=True).
        indices = torch.sort(scores.reshape(-1), dim=0, descending=True, stable=True).indices
        mask[indices[:active_count]] = 1
    return mask.reshape_as(scores)


def quota_mask(scores, count, history, minimum_free):
    """Max-score k-mask subject to at least q unprotected entries.

    The requested q is capped by the actual unprotected pool and k; both
    requested and feasible quotas are reported by the controller. Stable
    flattened index order resolves ties exactly as ordinary selection does.
    """
    count = int(count)
    if history.shape != scores.shape:
        raise ValueError("History/score shape mismatch")
    if not bool(((history == 0) | (history == 1)).all()):
        raise ValueError("History must be binary")
    ordinary = exact_topk_mask(scores, count)
    free = ~history.bool()
    q = min(int(minimum_free), count, int(free.sum()))
    if q < 0:
        raise ValueError("Negative quota")
    if int((ordinary.bool() & free).sum()) >= q:
        return ordinary
    flat = scores.reshape(-1)
    candidates = torch.nonzero(free.reshape(-1), as_tuple=False).flatten()
    order = torch.sort(flat[candidates], descending=True, stable=True).indices
    forced = candidates[order[:q]]
    remaining = flat.clone()
    remaining[forced] = -float("inf")
    mask = exact_topk_mask(remaining, count - q).reshape(-1)
    mask[forced] = 1
    return mask.reshape_as(scores)


class QuotaSelection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, count, history, minimum_free):
        return quota_mask(scores, count, history, minimum_free)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None, None, None


class SparseLinear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=False)
        self.w_m = nn.Parameter(torch.empty_like(self.weight))
        nn.init.kaiming_uniform_(self.w_m, a=math.sqrt(5))
        self.register_buffer("weight_active_count", torch.tensor(0))
        self.register_buffer("bias_active_count", torch.tensor(0))
        self.history = None

    def mask(self):
        scores = self.w_m.abs()
        count = int(self.weight_active_count)
        if self.history is None:
            return ExactSelection.apply(scores, count)
        return QuotaSelection.apply(scores, count, self.history, math.ceil(0.1 * count))

    def forward(self, x, mask=None):
        return F.linear(x, self.weight * (self.mask() if mask is None else mask))


class ExactSelection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, count):
        return exact_topk_mask(scores, count)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None
