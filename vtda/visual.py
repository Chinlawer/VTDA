"""ViA operates on frozen per-view depth embeddings and a point-cloud embedding."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .sparse import SparseLinear, allocate_counts


class ViewNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, x):
        return self.bn(x.flatten(0, 1)).reshape_as(x)


class ViewAlignment(nn.Module):
    def __init__(self, views, dim):
        super().__init__()
        self.fusion_ratio = nn.Parameter(torch.full((views,), 0.5))
        self.global_f_BN1 = ViewNorm(dim)
        self.global_f_1 = SparseLinear(views * dim, dim)
        self.global_f_BN2 = nn.BatchNorm1d(dim)
        self.global_f_2 = SparseLinear(dim, dim)
        self.dropout = nn.Dropout(0.075)

    def forward(self, views, mask1, mask2):
        x = self.global_f_BN1(views * self.fusion_ratio.view(1, -1, 1))
        x = self.global_f_1(self.dropout(x).flatten(1), mask1)
        x = self.dropout(F.relu(self.global_f_BN2(x)))
        return self.global_f_2(x, mask2)


class VisualAdaptation(nn.Module):
    def __init__(self, projection, views=6, retention=0.5):
        super().__init__()
        dim = projection.size(1)
        self.register_buffer("projection", projection.detach().clone())
        self.F_gate = nn.Sequential(nn.Linear(2560, 640), nn.ReLU(), nn.Linear(640, 1))
        self.linear_point_1 = SparseLinear(2048, 512)
        self.linear_point_2 = SparseLinear(512, dim)
        self.linear_point_BN1 = nn.BatchNorm1d(512)
        self.linear_point_BN2 = nn.BatchNorm1d(dim)
        self.adapter1 = ViewAlignment(views, dim)
        self.adapter2 = ViewAlignment(views, dim)
        layers = [m for m in self.modules() if isinstance(m, SparseLinear)]
        for layer, count in zip(
            layers, allocate_counts([m.weight.numel() for m in layers], retention)
        ):
            layer.weight_active_count.fill_(count)
        nn.init.zeros_(self.F_gate[-1].weight)
        nn.init.constant_(self.F_gate[-1].bias, math.log(0.1 / 0.9))

    def masks(self):
        return {
            name + ".weight": layer.mask().detach().bool()
            for name, layer in self.named_modules()
            if isinstance(layer, SparseLinear)
        }

    def forward(self, point, depth, masks=None, depth_only=False):
        """point [B,2048], depth [B,V,512]; supplied masks select an archived session."""

        def mask(name):
            return None if masks is None else masks[name + ".weight"]

        if depth_only:
            return self.adapter2(
                depth @ self.projection, mask("adapter2.global_f_1"), mask("adapter2.global_f_2")
            )
        context = torch.cat(
            (F.normalize(point, dim=-1, eps=1e-6), F.normalize(depth.mean(1), dim=-1, eps=1e-6)),
            dim=-1,
        )
        alpha = self.F_gate(context).sigmoid()
        p = self.linear_point_BN1(self.linear_point_1(point, mask("linear_point_1")))
        p = self.linear_point_BN2(self.linear_point_2(p, mask("linear_point_2")))
        p = self.adapter1(
            p.unsqueeze(1).expand(-1, depth.size(1), -1),
            mask("adapter1.global_f_1"),
            mask("adapter1.global_f_2"),
        )
        d = self.adapter2(
            depth @ self.projection, mask("adapter2.global_f_1"), mask("adapter2.global_f_2")
        )
        return alpha * p + (1.0 - alpha) * d
