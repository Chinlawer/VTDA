"""Check dependencies, pretrained resources and every requested protocol object."""
import argparse
import importlib.util
from pathlib import Path

from .data import protocol
from .frontend import RESOURCES, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filp-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--protocols", nargs="+", default=["S2S"],
                        choices=["S2S", "S2R-Indoor", "S2R-Outdoor", "Ext-S", "Ext-R"])
    parser.add_argument("--depth-weights", type=Path)
    parser.add_argument("--point-weights", type=Path)
    parser.add_argument("--cpu", action="store_true", help="Check files without requiring CUDA")
    args = parser.parse_args()
    errors = []
    for module in ("numpy", "torch", "torchvision", "clip", "pytorch3d", "open3d",
                   "h5py", "plyfile", "ftfy", "matplotlib"):
        if importlib.util.find_spec(module) is None:
            errors.append("Missing Python package: " + module)
    for name, (relative, digest) in RESOURCES.items():
        override = getattr(args, name + "_weights", None)
        path = override or args.filp_root / relative
        try:
            verify(path, digest)
            print("Verified", name, flush=True)
        except (OSError, ValueError) as error:
            errors.append(str(error))
    for relative in ("render/__init__.py", "models/dgcnn_cls.py", "datasets/utils.py"):
        if not (args.filp_root / relative).is_file():
            errors.append("Missing FILP-3D source: " + relative)
    for name in args.protocols:
        cfg, splits = protocol(name)
        missing = {p for split in splits for role in ("train", "test")
                   for p, _ in split[role] if not (args.data_root / p).is_file()}
        if missing:
            errors.append("%s: %d missing objects, e.g. %s" % (name, len(missing), sorted(missing)[:3]))
        else:
            print("Verified %s: %d classes, %d sessions" %
                  (name, len(cfg["classes"]), len(splits)), flush=True)
    if not args.cpu:
        import torch
        if torch.cuda.is_available():
            print("CUDA", torch.cuda.get_device_name(0), flush=True)
        else:
            errors.append("CUDA is unavailable in this Python environment")
    if errors:
        for error in errors:
            print("ERROR", error)
        raise SystemExit(1)
    print("Setup checks passed")


if __name__ == "__main__":
    main()
