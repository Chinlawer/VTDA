"""Base visual fitting, utility supervision and protected joint incremental updates."""
import torch
from torch import nn
from torch.nn import functional as F

from .objectives import (
    augment_point_clouds,
    augmentation_targets,
    cosine_logits,
    normalized_slot_drift,
)
from .protection import HistoricalWeightGuard
from .sparse import SparseLinear


def fit_visual(via, front, loader, text, *, depth_only, epochs=10):
    via.requires_grad_(True).train()
    if depth_only:
        via.requires_grad_(False)
        via.adapter2.requires_grad_(True)
    else:
        via.adapter2.requires_grad_(False).eval()
    align, gate, scores = [], [], []
    for name, p in via.named_parameters():
        if p.requires_grad:
            target = (
                gate if name.startswith("F_gate.") else scores if name.endswith(".w_m") else align
            )
            target.append(p)
    opt = torch.optim.AdamW(
        [
            dict(params=align, lr=0.001, weight_decay=0.0001),
            dict(params=scores, lr=0.001, weight_decay=0),
            dict(params=gate, lr=1e-5, weight_decay=0),
        ]
    )
    for epoch in range(epochs):
        via.F_gate.requires_grad_(not depth_only and epoch >= 5)
        losses = []
        for points, labels in loader:
            points, labels = points.cuda(), labels.cuda()
            x = via(*front(points), depth_only=depth_only)
            loss = F.cross_entropy(cosine_logits(x, text, 0.1), labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        print("ViA %s epoch %d/%d, loss %.6f" %
              ("depth" if depth_only else "fusion", epoch + 1, epochs,
               sum(losses) / len(losses)), flush=True)
    via.eval()


def incremental(via, reader, memory, front, batches, text, history, epochs=20):
    """With reader=None the same protected update fits the auxiliary visual model."""
    via.train().requires_grad_(False)
    weights, scores = [], []
    for name, layer in via.named_modules():
        if isinstance(layer, nn.BatchNorm1d):
            layer.eval()
        if isinstance(layer, SparseLinear):
            layer.history = history[name + ".weight"]
            layer.requires_grad_(True)
            weights.append(layer.weight)
            scores.append(layer.w_m)
    groups = [
        dict(params=weights, lr=0.001, weight_decay=0.0001),
        dict(params=scores, lr=0.003, weight_decay=0.0),
    ]
    if memory is not None:
        memory.requires_grad_(True)
        old = memory.detach().clone()
        reader.requires_grad_(False)
        groups.append(dict(params=[memory], lr=0.01, weight_decay=0.0))
    opt = torch.optim.AdamW(groups)
    guard = HistoricalWeightGuard(via, history)

    def logits(points):
        x = via(*front(points))
        if reader is not None:
            x = reader(x, memory, text)[0]
        return cosine_logits(x, text, 0.1)

    for epoch in range(epochs):
        losses = []
        for points, labels in batches:
            points, labels = points.cuda(), labels.cuda()
            classification = F.cross_entropy(logits(points), labels)
            augmented = augment_point_clouds(points, 8).flatten(0, 1)
            loss = classification + F.cross_entropy(
                logits(augmented), augmentation_targets(labels, 8)
            )
            if memory is not None:
                loss = loss + 0.5 * normalized_slot_drift(old, memory)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            guard.step(opt)
            losses.append(float(loss.detach()))
        print("Incremental epoch %d/%d, loss %.6f" %
              (epoch + 1, epochs, sum(losses) / len(losses)), flush=True)
    via.eval()
    if guard.report()["max_abs_change"] != 0:
        raise RuntimeError("Protected weights changed")
    return via.masks()


@torch.no_grad()
def collect_features(front, via, loader, masks):
    via.eval()
    xs, ys = [], []
    for xyz, y in loader:
        xs.append(via(*front(xyz.cuda()), masks=masks).cpu())
        ys.append(y)
    return torch.cat(xs), torch.cat(ys)


def fit_base_memory(reader, x, y, text):
    dim = x.shape[1]
    generator = torch.Generator().manual_seed(42)
    memory = nn.Parameter((torch.randn(64, dim, generator=generator) / dim ** 0.5).cuda())
    reader.requires_grad_(False)
    opt = torch.optim.Adam([memory], lr=0.01)
    generator.manual_seed(42)
    for epoch in range(10):
        losses = []
        for ids in torch.randperm(len(y), generator=generator).split(16):
            z = reader(x[ids].cuda(), memory, text)[0]
            loss = F.cross_entropy(cosine_logits(z, text, 0.1), y[ids].cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        print("Base memory epoch %d/10, loss %.6f" %
              (epoch + 1, sum(losses) / len(losses)), flush=True)
    return memory.detach()


@torch.no_grad()
def session_record(reader, memory, x, y, text, masks, start):
    groups = torch.arange(start, len(text))
    counts = torch.bincount(y, minlength=len(text))[start:]
    if counts.eq(0).any() or y.min().item() < start:
        raise ValueError("Expected current-session support for every new category")
    storage = {"visual": torch.zeros(len(groups), x.shape[1], dtype=torch.float64)}
    storage["enhanced"] = torch.zeros_like(storage["visual"])
    for indices in torch.arange(len(y)).split(128):
        visual = x[indices].cuda()
        enhanced = reader(visual, memory, text)[0]
        for name, value in [("visual", visual), ("enhanced", enhanced)]:
            storage[name].index_add_(
                0, y[indices] - start, F.normalize(value, dim=-1).cpu().double()
            )
    return dict(
        end=len(text),
        mask={k: v.cpu() for k, v in masks.items()},
        memory=memory.detach().cpu(),
        **{k: F.normalize(v / counts[:, None], dim=-1).float() for k, v in storage.items()},
    )


def save_visual(via):
    return {k: v.detach().cpu() for k, v in via.state_dict().items() if k != "projection"}
