"""Paper inference rules. The caller supplies only the input and the session reached."""
import torch
from torch.nn import functional as F
from .memory import BenefitMemory
from .visual import VisualAdaptation
from .objectives import cosine_logits


def move(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move(v, device) for v in obj]
    return obj


class Predictor:
    def __init__(self, bundle, device):
        if bundle["format"] != 1:
            raise ValueError("Unsupported VTDA checkpoint format")
        self.protocol = bundle["protocol"]
        self.rule = bundle["rule"]
        self.groups = move(bundle["sessions"], device)
        self.via = VisualAdaptation(bundle["projection"]).to(device).eval()
        self.via.load_state_dict(dict(bundle["visual"], projection=bundle["projection"]))
        self.reader = (
            BenefitMemory(bundle["projection"].size(1), "kv_benefit", detach_visual=False)
            .to(device)
            .eval()
        )
        self.reader.load_state_dict(bundle["reader"])
        self.text = bundle["text"].to(device) @ self.via.projection
        self.names = bundle["names"]

    @torch.no_grad()
    def scores(self, point, depth, session=None):
        t = len(self.groups) - 1 if session is None else session
        if not 0 <= t < len(self.groups):
            raise ValueError("Session outside the checkpoint")
        states = self.groups[: t + 1]
        text = self.text[: states[-1]["end"]]
        text_parts, proto_parts, margins, expert_logits = [], [], [], []
        start = 0
        for state in states:
            end = state["end"]
            visual = self.via(point, depth, state["mask"])
            enhanced, _, _ = self.reader(visual, state["memory"], text[:end])
            logits = cosine_logits(enhanced, text, 0.1)
            if t == 0:
                return logits
            if self.rule == "expert_margin":
                sim = F.normalize(visual, dim=-1) @ state["visual"].t()
                top = sim.topk(min(2, end - start), dim=1).values
                margins.append(top[:, 0] - top[:, -1])
                expert_logits.append(logits)
            else:
                text_parts.append(logits[:, start:end] * 0.1)
                proto_parts.append(F.normalize(enhanced, dim=-1) @ state["enhanced"].t())
            start = end
        if self.rule == "expert_margin":
            index = torch.stack(margins, dim=1).argmax(1)
            return torch.stack(expert_logits, dim=1)[
                torch.arange(len(point), device=point.device), index
            ]
        text_scores = logits * 0.1 if self.rule == "latest_blend" else torch.cat(text_parts, dim=1)
        if self.rule not in ("latest_blend", "historical_blend"):
            raise ValueError("Unrecognized protocol inference rule")
        return 0.25 * text_scores + 0.75 * torch.cat(proto_parts, dim=1)
