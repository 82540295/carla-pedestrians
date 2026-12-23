"""Frozen-descriptor encoders used by the external comparison.

Every encoder returns a ``(N, D)`` float32 array of **unit-norm** global
descriptors, so that cosine similarity is a plain inner product and the metric
code in :mod:`bilm.vpr` applies unchanged.

Two families are supported:

``dinov2s``
    The descriptor this paper ships: DINOv2 ViT-S/14 at 518 x 392, patch tokens
    mean-pooled (:func:`bilm.gates.pool_patch_tokens`).  The patch grid is
    returned alongside so the verification stage can be scored on the same
    frames.

``cosplace`` / ``eigenplaces``
    Learned VPR descriptors, loaded through ``torch.hub`` from the authors'
    repositories.  ResNet50 backbones, 2048-d output, 320 x 320 input (their
    default evaluation geometry).  These are *trained* for place recognition, so
    they are the honest baselines for "why not simply use a VPR network?".
"""

from __future__ import annotations

import os
from typing import Iterable, List, Tuple

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DINOV2_INPUT = (518, 392)  # cv2 (width, height), the geometry of the shipped embeddings
DINOV2_GRID = (28, 37)
DINOV2_DIM = 384


def _load_rgb(path: str, size: Tuple[int, int]) -> np.ndarray:
    """Read one image, resize to ``size`` (width, height), ImageNet-normalise."""
    import cv2

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    rgb = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return (rgb - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]


class DinoV2S:
    """Mean-pooled DINOv2-S descriptor plus its patch grid."""

    name = "dinov2s"
    dim = DINOV2_DIM

    def __init__(self, model_dir: str, threads: int | None = None):
        import torch
        from transformers import AutoModel

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.model = AutoModel.from_pretrained(model_dir).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def encode(self, paths: List[str], batch: int = 8, want_patches: bool = True, log=None):
        torch = self.torch
        n = len(paths)
        pooled = np.empty((n, self.dim), dtype=np.float32)
        patches = np.empty((n, DINOV2_GRID[0] * DINOV2_GRID[1], self.dim), dtype=np.float16) if want_patches else None
        with torch.no_grad():
            for s in range(0, n, batch):
                chunk = paths[s : s + batch]
                x = torch.from_numpy(np.stack([_load_rgb(p, DINOV2_INPUT) for p in chunk]))
                h = self.model(x).last_hidden_state[:, 1:]
                h = h.numpy().reshape(len(chunk), DINOV2_GRID[0] * DINOV2_GRID[1], self.dim)
                if want_patches:
                    patches[s : s + len(chunk)] = h.astype(np.float16)
                mean = h.astype(np.float32).mean(axis=1)
                pooled[s : s + len(chunk)] = mean
                if log and (s // batch) % 25 == 0:
                    log(f"    dinov2s {s + len(chunk)}/{n}")
        return _unit(pooled), patches


def _without_imagenet_weights():
    """Context manager forcing torchvision backbones to build with ``weights=None``.

    CosPlace and EigenPlaces overwrite every parameter from their own checkpoint, so
    the ImageNet initialisation is dead download weight (97.8 MB on this host).
    """
    import contextlib

    import torchvision.models as tvm

    @contextlib.contextmanager
    def cm():
        saved = {}
        names = [n for n in dir(tvm) if n.lower().startswith(("resnet", "vgg"))]

        def forced(orig):
            def wrapper(*a, **k):
                k.pop("pretrained", None)
                k["weights"] = None
                return orig(*a, **k)

            return wrapper

        for n in names:
            saved[n] = getattr(tvm, n)
            setattr(tvm, n, forced(saved[n]))
        try:
            yield
        finally:
            for n, fn in saved.items():
                setattr(tvm, n, fn)

    return cm()


class HubVPR:
    """CosPlace / EigenPlaces through ``torch.hub`` (ResNet50, 2048-d, 320 px)."""

    def __init__(self, name: str, backbone: str = "ResNet50", fc_dim: int = 2048, threads: int | None = None):
        import torch

        repo = {"cosplace": "gmberton/CosPlace", "eigenplaces": "gmberton/EigenPlaces"}[name]
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.name = name
        self.dim = fc_dim
        self.size = (320, 320)
        with _without_imagenet_weights():
            self.model = torch.hub.load(
                repo, "get_trained_model", trust_repo=True, verbose=False, backbone=backbone, fc_output_dim=fc_dim
            ).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def encode(self, paths: List[str], batch: int = 8, want_patches: bool = False, log=None):
        torch = self.torch
        n = len(paths)
        out = np.empty((n, self.dim), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, n, batch):
                chunk = paths[s : s + batch]
                x = torch.from_numpy(np.stack([_load_rgb(p, self.size) for p in chunk]))
                out[s : s + len(chunk)] = self.model(x).numpy()
                if log and (s // batch) % 25 == 0:
                    log(f"    {self.name} {s + len(chunk)}/{n}")
        return _unit(out), None


def _unit(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norm, eps)).astype(np.float32)


def build(name: str, dinov2_dir: str, threads: int | None = None):
    """Instantiate an encoder by short name."""
    if name == "dinov2s":
        return DinoV2S(dinov2_dir, threads=threads)
    if name in {"cosplace", "eigenplaces"}:
        return HubVPR(name, threads=threads)
    raise SystemExit(f"unknown descriptor {name!r}")


def describe(encoders: Iterable[str]) -> str:
    return ", ".join(sorted(encoders))