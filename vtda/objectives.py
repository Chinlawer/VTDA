"""Explicit cosine classification, augmentations and session objectives."""

import math

import torch
from torch.nn import functional as F


def positive_temperature(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("temperature must be finite and positive")
    return float(value)


def cosine_logits(features, text_features, temperature):
    temperature = positive_temperature(temperature)
    if features.ndim != 2 or text_features.ndim != 2 or features.shape[1] != text_features.shape[1]:
        raise ValueError("Visual and text features must be [batch, dim] and [classes, dim]")
    if text_features.shape[0] < 1:
        raise ValueError("At least one class text feature is required")
    return (
        F.normalize(features, dim=-1, eps=1e-6) @ F.normalize(text_features, dim=-1, eps=1e-6).t()
    ) / temperature


def normalized_slot_drift(old_slots, new_slots):
    if old_slots.shape != new_slots.shape or old_slots.ndim != 2:
        raise ValueError("Old and new memory slots must have the same [slots, dim] shape")
    old = F.normalize(old_slots.detach(), dim=-1, eps=1e-6)
    current = F.normalize(new_slots, dim=-1, eps=1e-6)
    return (current - old).square().sum(-1).mean()


def augment_point_clouds(points, count, rotation_degrees=10.0, jitter_std=0.005, jitter_clip=0.02):
    """Return [B,E,N,3] in sample-major order, without modifying inputs.

    Apply bounded z-axis rotations and coordinate jitter. The resulting
    point cloud is shared by the 3D encoder and its 2D rendering path.
    """
    if points.ndim != 3 or points.shape[-1] != 3 or not points.is_floating_point():
        raise ValueError("points must be a floating tensor [batch, points, 3]")
    if not isinstance(count, int) or count < 1:
        raise ValueError("augmentation count must be a positive integer")
    if any(not math.isfinite(x) or x < 0 for x in (rotation_degrees, jitter_std, jitter_clip)):
        raise ValueError("Augmentation magnitudes must be finite and nonnegative")
    augmented = points[:, None].expand(-1, count, -1, -1).clone()
    if rotation_degrees:
        angle = torch.empty(points.shape[0], count, 1, device=points.device, dtype=points.dtype)
        angle.uniform_(-math.radians(rotation_degrees), math.radians(rotation_degrees))
        x, y = augmented[..., 0].clone(), augmented[..., 1].clone()
        augmented[..., 0] = angle.cos() * x - angle.sin() * y
        augmented[..., 1] = angle.sin() * x + angle.cos() * y
    if jitter_std and jitter_clip:
        noise = (torch.randn_like(augmented) * jitter_std).clamp(-jitter_clip, jitter_clip)
        augmented = augmented + noise
    return augmented


def augmentation_targets(labels, count):
    if labels.ndim != 1 or labels.dtype != torch.long:
        raise ValueError("labels must be a one-dimensional long tensor")
    if not isinstance(count, int) or count < 1:
        raise ValueError("augmentation count must be a positive integer")
    return labels[:, None].expand(-1, count).reshape(-1)
