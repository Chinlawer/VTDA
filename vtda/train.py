"""Train ViA + TeA, or start incremental learning from the published common base."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from .data import Objects, batches, protocol, seed_all
from .checkpoint import load_bundle
from .frontend import FrozenFrontEnd, RESOURCES, verify
from .inference import move
from .memory import BenefitMemory
from .training import (
    collect_features,
    fit_base_memory,
    fit_visual,
    incremental,
    save_visual,
    session_record,
)
from .visual import VisualAdaptation


def resource_arguments(p):
    p.add_argument("--filp-root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--depth-weights", type=Path)
    p.add_argument("--point-weights", type=Path)
    p.add_argument("--workers", type=int, default=4)


def text_features(names):
    import clip

    model, _ = clip.load("ViT-B/32", device="cpu")
    with torch.no_grad():
        prompts = clip.tokenize(["image or projection or sketch of a " + name for name in names])
        return F.normalize(model.encode_text(prompts), dim=-1).cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    resource_arguments(p)
    p.add_argument(
        "--protocol", required=True, choices=["S2S", "S2R-Indoor", "S2R-Outdoor", "Ext-S", "Ext-R"]
    )
    start = p.add_mutually_exclusive_group(required=True)
    start.add_argument(
        "--base", type=Path, help="Session-zero adaptation and trained utility reader"
    )
    start.add_argument(
        "--reader", type=Path, help="Fitted utility reader; train the formal visual base and memory"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg, splits = protocol(args.protocol)
    if args.output.exists():
        raise FileExistsError(str(args.output))
    args.output.mkdir(parents=True)
    settings = dict(protocol=args.protocol, seed=42, raw_exemplars_per_old_class=0,
                    source_base=str(args.base) if args.base else None,
                    source_reader=str(args.reader) if args.reader else None,
                    retention=0.5, minimum_free_fraction=0.1, initial_3d_gate=0.1,
                    incremental_epochs=20, memory_slots=64, residual_scale=0.2,
                    stability_weight=0.5, inference_rule=cfg["rule"])
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    front = FrozenFrontEnd(args.filp_root, args.depth_weights, args.point_weights).cuda().eval()
    raw = None
    seed_all(42)
    if args.base:
        base = load_bundle(args.base, args.filp_root)
        if len(base["sessions"]) != 1 or base["names"][:55] != cfg["classes"][:55]:
            raise ValueError("A common session-zero checkpoint is required")
        if "protocol_text" in base:
            raw = base["protocol_text"][args.protocol]
        elif base["names"] == cfg["classes"]:
            raw = base["text"]
        proj = base["projection"]
    else:
        path = args.filp_root / RESOURCES["projection"][0]
        verify(path, RESOURCES["projection"][1])
        proj = torch.load(str(path), map_location="cpu")
    if raw is None:
        raw = text_features(cfg["classes"])
    via = VisualAdaptation(proj).cuda()
    reader = BenefitMemory(proj.size(1), "kv_benefit", detach_visual=False).cuda()
    groups = cfg["sessions"]

    def loader(rows, seed, shuffle=False):
        return batches(Objects(rows, args.data_root, args.filp_root), seed, args.workers, shuffle)

    text = raw.cuda() @ via.projection
    base_text = text[: len(groups[0])]
    if args.base:
        via.load_state_dict(dict(base["visual"], projection=proj))
        reader.load_state_dict(base["reader"])
        sessions = base["sessions"]
    else:
        reader.load_state_dict(torch.load(str(args.reader), map_location="cpu"))
        for depth_only in (True, False):
            seed_all(10042)
            fit_visual(
                via, front, loader(splits[0]["train"], 42, True), base_text, depth_only=depth_only
            )
        masks = via.masks()
        seed_all(900042)
        x, y = collect_features(front, via, loader(splits[0]["train"], 900042), masks)
        m = fit_base_memory(reader, x, y, base_text)
        sessions = [session_record(reader, m, x, y, base_text, masks, 0)]

    def save(t):
        packet = dict(
            format=1,
            protocol=args.protocol,
            rule=cfg["rule"],
            names=cfg["classes"],
            text=raw,
            visual=save_visual(via),
            sessions=sessions,
            reader={k: v.detach().cpu() for k, v in reader.state_dict().items()},
        )
        path = args.output / ("session_%02d.pt" % t)
        temp = path.with_suffix(".tmp")
        torch.save(packet, str(temp))
        temp.replace(path)

    save(0)
    history = move(sessions[0]["mask"], "cuda")
    memory = nn.Parameter(sessions[0]["memory"].cuda().clone())
    for t, ids in enumerate(groups[1:], 1):
        rows = splits[t]["train"]
        text_t = text[: ids[-1] + 1]
        seed_all(10042 + t)
        masks = incremental(
            via, reader, memory, front, loader(rows, 42 + 100 * t, True), text_t, history
        )
        history = {k: history[k] | m for k, m in masks.items()}
        seed_all(390042 + t)
        x, y = collect_features(front, via, loader(rows, 390042 + t), masks)
        sessions.append(session_record(reader, memory, x, y, text_t, masks, ids[0]))
        save(t)
        print("Saved session", t, flush=True)


if __name__ == "__main__":
    main()
