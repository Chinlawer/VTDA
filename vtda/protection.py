"""Protect historical tensor coordinates across optimizer updates."""

import math

import torch


class HistoricalWeightGuard:
    """Apply updates only outside the supplied historical union mask.

    Keeps an independent reference for protected coordinates. Gradient
    masking and coordinate-wise optimizer-state clearing suppress their
    updates; restoration also excludes decoupled weight decay from them.
    This guard preserves parameter values, not complete model predictions.
    """

    def __init__(self, model, historical_masks=None):
        parameters = dict(model.named_parameters())
        self.entries = []
        for name, mask in (historical_masks or {}).items():
            if mask is None:
                continue
            if name not in parameters:
                raise ValueError("Unknown protected parameter: " + name)
            parameter = parameters[name]
            if tuple(mask.shape) != tuple(parameter.shape):
                raise ValueError("Historical mask shape mismatch: " + name)
            if not bool(((mask == 0) | (mask == 1)).all()):
                raise ValueError("Historical mask must be binary: " + name)
            mask = mask.detach().to(device=parameter.device, dtype=torch.bool).clone()
            if bool(mask.any()):
                reference = parameter.detach()[mask].clone()
                self.entries.append((name, parameter, mask, reference))

    @torch.no_grad()
    def _clear_protected_state(self, optimizer):
        for _, parameter, mask, _ in self.entries:
            for key, value in optimizer.state.get(parameter, {}).items():
                # AdamW moments / AMSGrad maximum / SGD momentum are
                # coordinate-wise. Scalar step counters remain unchanged.
                if (
                    key != "step"
                    and isinstance(value, torch.Tensor)
                    and value.shape == parameter.shape
                ):
                    value.masked_fill_(mask.to(value.device), 0)

    def step(self, optimizer):
        with torch.no_grad():
            for _, parameter, mask, _ in self.entries:
                if parameter.grad is not None:
                    parameter.grad.masked_fill_(mask, 0)
            self._clear_protected_state(optimizer)
        try:
            return optimizer.step()
        finally:
            with torch.no_grad():
                for _, parameter, mask, reference in self.entries:
                    parameter[mask] = reference
                self._clear_protected_state(optimizer)

    @torch.no_grad()
    def report(self):
        maximum = 0.0
        for _, parameter, mask, reference in self.entries:
            difference = float((parameter[mask] - reference).abs().max())
            if not math.isfinite(difference):
                raise RuntimeError("Non-finite protected-weight comparison")
            maximum = max(maximum, difference)
        return {
            "protected_coordinates": sum(reference.numel() for _, _, _, reference in self.entries),
            "protected_tensors": len(self.entries),
            "max_abs_change": maximum,
        }
