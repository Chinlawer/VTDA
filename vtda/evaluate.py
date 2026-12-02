"""Evaluate the saved adaptation on point clouds, without sample task IDs."""
import argparse
import csv
import json
from pathlib import Path

import torch
from .data import Objects, batches, protocol, seed_all
from .checkpoint import load_bundle
from .frontend import FrozenFrontEnd
from .inference import Predictor
from .metrics import percentages, sequence_metrics, session_metrics


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--filp-root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--depth-weights", type=Path)
    p.add_argument("--point-weights", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--session", type=int, help="Evaluate this session only; default: all")
    p.add_argument("--output", type=Path, help="New directory for counts.csv and metrics.json")
    return p


def report(correct, totals, groups):
    return session_metrics(correct.tolist(), totals.tolist(), groups)


@torch.no_grad()
def main():
    args = parser().parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    bundle = load_bundle(args.weights, args.filp_root)
    model = Predictor(bundle, "cuda")
    config, splits = protocol(model.protocol)
    front = FrozenFrontEnd(args.filp_root, args.depth_weights, args.point_weights).cuda().eval()
    history = []
    records = []
    sessions = [args.session] if args.session is not None else range(len(model.groups))
    for t in sessions:
        if not 0 <= t < len(model.groups):
            raise ValueError("Invalid session")
        if t >= len(splits):
            raise ValueError("Checkpoint has more sessions than its protocol")
        rows = [row for split in splits[: t + 1] for row in split["test"]]
        current = splits[t]["test"]
        cached = {}
        if t > 0:
            seed_all(700042 + t)
            points = batches(
                Objects(current, args.data_root, args.filp_root), 700042 + t, args.workers
            )
            offset = 0
            for x, _ in points:
                for cloud, row in zip(x, current[offset : offset + len(x)]):
                    cached[row[0]] = cloud.clone()
                offset += len(x)
        seed_all(800042 + t)
        dataset = Objects(rows, args.data_root, args.filp_root, cached)
        n = model.groups[t]["end"]
        correct, totals = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
        for xyz, y in batches(dataset, 800042 + t, args.workers):
            pred = model.scores(*front(xyz.cuda()), session=t).argmax(1).cpu()
            totals += torch.bincount(y, minlength=n)
            correct += torch.bincount(y[y == pred], minlength=n)
        metrics = report(correct, totals, config["sessions"][: t + 1])
        history.append(metrics)
        records.append(dict(session=t, **metrics))
        if args.output:
            path = args.output / "counts.csv"
            with path.open("a", newline="") as stream:
                writer = csv.writer(stream)
                if len(history) == 1:
                    writer.writerow(["session", "class_id", "correct", "total"])
                writer.writerows((t, label, int(c), int(n))
                                 for label, (c, n) in enumerate(zip(correct, totals)))
        print(json.dumps(dict(session=t, **metrics)), flush=True)
    summary = sequence_metrics(history) if args.session is None else None
    if summary:
        print(json.dumps(summary), flush=True)
    if args.output:
        result = dict(protocol=model.protocol, units="percent / percentage points",
                      sessions=[dict(session=r["session"], **percentages(
                          {k: v for k, v in r.items() if k != "session"})) for r in records],
                      summary=percentages(summary) if summary else None)
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
