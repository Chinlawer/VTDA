"""Convert the original ScanObjectNN and Sydney Urban Objects downloads to protocol paths."""
import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np


def scan(source, root):
    for split in ("training", "test"):
        dest = root / "ScanObjectNN" / split
        dest.mkdir(parents=True, exist_ok=True)
        with h5py.File(str(source / (split + "_objectdataset.h5")), "r") as f:
            for i, points in enumerate(f["data"]):
                np.save(str(dest / ("%06d.npy" % i)), np.asarray(points, dtype=np.float32))


def sydney(source, root):
    dtype = np.dtype(
        [
            ("t", "int64"),
            ("intensity", "uint8"),
            ("id", "uint8"),
            ("x", "float32"),
            ("y", "float32"),
            ("z", "float32"),
            ("azimuth", "float32"),
            ("range", "float32"),
            ("pid", "int32"),
        ]
    )
    for fold in range(4):
        dest = root / "SydneyUrbanObjects" / ("test" if fold == 0 else "train")
        dest.mkdir(parents=True, exist_ok=True)
        for name in (source / "folds" / ("fold%d.txt" % fold)).read_text().splitlines():
            raw = np.fromfile(str(source / "objects" / name), dtype=dtype)
            rng = np.random.RandomState(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
            xyz = np.stack([raw[k] for k in ("x", "y", "z")], axis=1)
            ids = rng.choice(len(xyz), 1024, replace=len(xyz) < 1024)
            np.save(str(dest / (name + ".npy")), xyz[ids].astype(np.float32))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scan-main-split", type=Path)
    p.add_argument("--sydney-root", type=Path)
    p.add_argument("--data-root", type=Path, required=True)
    a = p.parse_args()
    if not a.scan_main_split and not a.sydney_root:
        p.error("Supply at least one source dataset")
    if a.scan_main_split:
        scan(a.scan_main_split, a.data_root)
    if a.sydney_root:
        sydney(a.sydney_root, a.data_root)
