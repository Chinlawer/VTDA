"""Load VTDA adaptation tensors and the separately distributed FILP projection."""
from pathlib import Path
import torch

from .frontend import RESOURCES, verify


def load_bundle(path, filp_root):
    packet = torch.load(str(path), map_location="cpu")
    projection_path = Path(filp_root) / RESOURCES["projection"][0]
    verify(projection_path, RESOURCES["projection"][1])
    packet["projection"] = torch.load(str(projection_path), map_location="cpu")
    return packet
