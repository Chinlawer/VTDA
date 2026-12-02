"""Classify one object with the full published VTDA decision rule."""
import argparse
from pathlib import Path
import torch
from .data import Objects, seed_all
from .checkpoint import load_bundle
from .frontend import FrozenFrontEnd
from .inference import Predictor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--filp-root", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help="N x 3 .npy, or aligned ModelNet .off")
    p.add_argument("--depth-weights", type=Path)
    p.add_argument("--point-weights", type=Path)
    p.add_argument("--session", type=int)
    a = p.parse_args()
    model = Predictor(load_bundle(a.weights, a.filp_root), "cuda")
    front = FrozenFrontEnd(a.filp_root, a.depth_weights, a.point_weights).cuda().eval()
    seed_all(42)
    x, _ = Objects([[str(a.input.resolve()), 0]], ".", a.filp_root)[0]
    with torch.no_grad():
        scores = model.scores(*front(x.unsqueeze(0).cuda()), session=a.session)
    for index in scores[0].topk(min(5, scores.size(1))).indices.tolist():
        print("{}\t{}\t{:.5f}".format(index, model.names[index], scores[0, index].item()))


if __name__ == "__main__":
    main()
