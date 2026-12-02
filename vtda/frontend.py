"""Thin bindings to the original FILP-3D renderer, DGCNN and CLIP2Point weights."""
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch
from torch import nn

RESOURCES = {
    "depth": (
        "pre_builts/vit32/best_eval.pth",
        "0aced6a6acf01e4810c93a4e4f6d643445fcb18bb482c22605d64c71d7a31380",
    ),
    "point": (
        "pre_builts/point/dgcnn_occo_cls.pth",
        "0f91baf5c849712e56f599b7adcd367e593a69bff9594b2bf0da0fb5db7812b5",
    ),
    "projection": (
        "feats_p/feats_p.pth",
        "d1d330d2ce54240d5619516422ae4f341bc446f9fdcf7b5d6b8e0492a08ba599",
    ),
}


def verify(path, digest):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError("Resource differs from the paper checkpoint: " + str(path))


def upstream_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FrozenFrontEnd(nn.Module):
    def __init__(self, root, depth=None, point=None):
        super().__init__()
        import clip

        root = Path(root).resolve()
        depth = depth or root / RESOURCES["depth"][0]
        point = point or root / RESOURCES["point"][0]
        verify(depth, RESOURCES["depth"][1])
        verify(point, RESOURCES["point"][1])
        sys.path.insert(0, str(root))
        from render import Renderer, Selector

        name = "_vtda_filp_point"
        package = ModuleType(name)
        package.__path__ = [str(root / "models")]
        sys.modules[name] = package
        dgcnn = upstream_module(name + ".dgcnn_cls", root / "models/dgcnn_cls.py")
        self.point = dgcnn.get_model(SimpleNamespace(point_k=20, point_emb_dims=1024), 3)
        raw = torch.load(str(point), map_location="cpu")["model_state_dict"]
        state = {k.split("module.", 1)[-1]: v for k, v in raw.items()}
        used = {
            k
            for k in self.point.state_dict()
            if k.startswith(("conv", "bn1.", "bn2.", "bn3.", "bn4.", "bn5."))
        }
        if not used or used - state.keys():
            raise ValueError("Incomplete DGCNN feature extractor")
        self.point.load_state_dict({k: state[k] for k in used}, strict=False)
        clip_model, _ = clip.load("ViT-B/32", device="cpu")
        self.depth = clip_model.visual
        raw = torch.load(str(depth), map_location="cpu")
        raw = {k.replace("module.", ""): v for k, v in raw.items()}
        self.depth.load_state_dict(
            {k[len("point_model.") :]: v for k, v in raw.items() if k.startswith("point_model.")}
        )
        self.selector = Selector(6, 0)
        self.renderer = Renderer(points_radius=0.02)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, points):
        cameras = self.selector(points)
        views = self.renderer(points, *cameras, 6, rot=False)
        depth = self.depth(views.flatten(0, 1)).reshape(len(points), 6, -1)
        return self.point(points.transpose(1, 2)), depth
