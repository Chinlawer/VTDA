"""Fit TeA's reading rule on held-out objects from the ShapeNet base training set."""
import argparse
import copy
import gzip
import json
from pathlib import Path

import torch
from torch.utils.data import TensorDataset
from .data import CONFIG, Objects, batches, protocol, seed_all
from .frontend import FrozenFrontEnd, RESOURCES, verify
from .memory import BenefitMemory, query_objective, update_support_memory
from .train import resource_arguments, text_features
from .training import collect_features, fit_visual, incremental
from .visual import VisualAdaptation

ROLES = ("history_support", "novel_support", "history_query", "novel_query")


def episode_data(spec, base_rows, teacher, front, text, args):
    classes = spec["classes"]
    seed_all(spec["seed"])
    rows = [(base_rows[i][0], classes.index(base_rows[i][1])) for role in ROLES for i in spec[role]]
    loader = batches(Objects(rows, args.data_root, args.filp_root), spec["seed"], args.workers)
    clouds, labels = zip(*loader)
    clouds, labels = torch.cat(clouds), torch.cat(labels)
    bounds, start = {}, 0
    for role in ROLES:
        end = start + len(spec[role])
        bounds[role] = slice(start, end)
        start = end
    support = bounds["novel_support"]
    local = copy.deepcopy(teacher)
    subset = TensorDataset(clouds[support], labels[support])
    candidates = text[classes]
    masks = incremental(
        local,
        None,
        None,
        front,
        batches(subset, spec["seed"] + 100, 0, True),
        candidates,
        teacher.masks(),
    )
    all_features = []
    # Preserve the per-role batch shapes of the original four feature extractions.
    for role in ROLES:
        s = bounds[role]
        block = TensorDataset(clouds[s], labels[s])
        x, y = collect_features(front, local, batches(block, 42, 0), masks)
        keep = torch.tensor(spec[role + "_reader_indices"], dtype=torch.long)
        all_features.append((x[keep].cuda(), y[keep].cuda()))
    return all_features, candidates


def train_reader(episodes):
    torch.manual_seed(42)
    reader = BenefitMemory(episodes[0][1].size(1), "kv_benefit").cuda()
    memories = []
    for index, (blocks, text) in enumerate(episodes):
        # Four held-out episodes precede the development episodes in the reference ordering.
        torch.manual_seed(46 + index)
        history = BenefitMemory(text.size(1), "similarity").cuda()
        initial = torch.randn(64, text.size(1), device=text.device) / text.size(1) ** 0.5
        x, y = blocks[0]
        memories.append(
            update_support_memory(history, initial, x, y, text[:30], steps=150, stability=0.0)
        )
    opt = torch.optim.Adam(reader.parameters(), lr=0.001)
    for epoch in range(60):
        losses = []
        for initial, (blocks, text) in zip(memories, episodes):
            sx, sy = blocks[1]
            m = update_support_memory(reader, initial, sx, sy, text, 20, 0.5)
            x = torch.cat([b[0] for b in blocks[2:]])
            y = torch.cat([b[1] for b in blocks[2:]])
            loss, _, _ = query_objective(reader, x, m, text, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
        print("Utility epoch %d/60, loss %.6f" %
              (epoch + 1, sum(losses) / len(losses)), flush=True)
    return reader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    resource_arguments(p)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(str(args.output))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg, splits = protocol("S2S")
    base = splits[0]["train"]
    with gzip.open(CONFIG / "pseudo_tasks.json.gz", "rt") as f:
        plan = json.load(f)
    front = FrozenFrontEnd(args.filp_root, args.depth_weights, args.point_weights).cuda().eval()
    project = args.filp_root / RESOURCES["projection"][0]
    verify(project, RESOURCES["projection"][1])
    projection = torch.load(str(project), map_location="cpu")
    ids = plan["teacher_classes"]
    text = text_features(cfg["classes"][:55]).cuda() @ projection.cuda()
    seed_all(42)
    teacher = VisualAdaptation(projection).cuda()
    training = [(base[i][0], ids.index(base[i][1])) for i in plan["teacher_train_indices"]]
    objects = Objects(training, args.data_root, args.filp_root)
    for depth_only in (True, False):
        fit_visual(
            teacher,
            front,
            batches(objects, 10042, args.workers, True, drop_last=True),
            text[ids],
            depth_only=depth_only,
        )
    episodes = [
        episode_data(spec, base, teacher, front, text, args)
        for spec in plan["episodes"]
        if spec["phase"] == "development"
    ]
    reader = train_reader(episodes)
    torch.save({k: v.detach().cpu() for k, v in reader.state_dict().items()}, str(args.output))


if __name__ == "__main__":
    main()
