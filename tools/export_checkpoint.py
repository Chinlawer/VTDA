"""Convert a trusted archived VTDA run to a portable, tensor-only adaptation bundle."""
import argparse
import json
from pathlib import Path
import torch


def load(path):
    return torch.load(str(path), map_location="cpu")


def export(run, config, output, base=False):
    location = run / "states/task_00_visual.pt" if base else run / "retained_final/visual.pt"
    visual = load(location)
    # A base-only export also carries the public class prompts for the protocol.
    final_text = load(run / "retained_final/visual.pt")["text_features"]
    head = load(run / "states/task_00_head.pt")
    prefixes = ("linear_point_", "adapter1.", "adapter2.", "F_gate.")
    state = {k: v for k, v in visual["adaptation_state_dict"].items() if k.startswith(prefixes)}
    sessions = []
    for t, ids in enumerate(config["sessions"][:1] if base else config["sessions"]):
        packet = load(run / "routing_prototypes" / ("session_%02d.pt" % t))
        if packet["class_ids"].tolist() != ids or packet["raw_replay"] or packet["smoke_only"]:
            raise ValueError("Unexpected training prototypes for session %d" % t)
        saved = load(run / "states/masks" / ("task_%d_masks.pt" % t))["task_masks"]
        mask = {k: v.bool() for k, v in saved.items() if v is not None}
        memory = load(run / "states" / ("task_%02d_head.pt" % t))["memory"]
        sessions.append(
            dict(
                mask=mask,
                end=ids[-1] + 1,
                memory=memory,
                visual=packet["visual"],
                enhanced=packet["enhanced"],
            )
        )
    bundle = dict(
        format=1,
        protocol=config["name"],
        rule=config["rule"],
        names=config["classes"],
        text=final_text,
        visual=state,
        sessions=sessions,
        reader={k[len("reader.") :]: v for k, v in head.items() if k.startswith("reader.")},
    )
    if output.exists():
        raise FileExistsError(str(output))
    torch.save(bundle, str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    export(args.run, json.loads(args.config.read_text()), args.output, args.base_only)
