"""Portable seed-42 object lists and the corresponding point sampling."""
import gzip
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .frontend import upstream_module

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def protocol(name):
    with (CONFIG / (name + ".json")).open() as f:
        config = json.load(f)
    with gzip.open(CONFIG / "base.json.gz", "rt") as f:
        base = json.load(f)
    with gzip.open(CONFIG / (name + ".json.gz"), "rt") as f:
        return config, [base] + json.load(f)


def prepare_points(path, mesh=None):
    path = Path(path)
    if path.suffix.lower() == ".off":
        from pytorch3d.transforms import axis_angle_to_matrix

        xyz = torch.as_tensor(mesh(str(path), sampled_pt_num=1024), dtype=torch.float32)
        rx = axis_angle_to_matrix(torch.tensor([0.5 * np.pi, 0.0, 0.0]))
        ry = axis_angle_to_matrix(torch.tensor([0.0, -0.5 * np.pi, 0.0]))
        xyz = (xyz @ rx @ ry).numpy()
    else:
        xyz = np.load(str(path), allow_pickle=False).astype(np.float32)
    if xyz.ndim != 2 or xyz.shape[1] < 3 or not len(xyz):
        raise ValueError("Expected N x 3 point coordinates in " + str(path))
    indices = np.arange(len(xyz))
    np.random.shuffle(indices)
    xyz = xyz[indices[:1024], :3]
    xyz = xyz - xyz.mean(0)
    radius = np.sqrt((xyz ** 2).sum(1)).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid point cloud: " + str(path))
    return torch.from_numpy(xyz / radius)


class Objects(Dataset):
    def __init__(self, rows, root, filp, cached=None):
        self.rows, self.root, self.cached = rows, Path(root), cached or {}
        self.mesh = None
        if any(path.endswith(".off") for path, _ in rows):
            self.mesh = upstream_module(
                "_vtda_mesh_io", Path(filp) / "datasets/utils.py"
            ).offread_uniformed

    def __getitem__(self, i):
        path, label = self.rows[i]
        points = self.cached.get(path)
        if points is None:
            points = prepare_points(self.root / path, self.mesh)
        return points, label

    def __len__(self):
        return len(self.rows)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def batches(dataset, seed, workers=4, shuffle=False, drop_last=False):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=16,
        shuffle=shuffle,
        num_workers=workers,
        drop_last=drop_last,
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
        pin_memory=True,
    )
