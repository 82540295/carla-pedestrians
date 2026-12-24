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
from pathlib import Path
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


class LocalCosPlace(HubVPR):
    """CosPlace from a local checkout and a local checkpoint.

    ``torch.hub`` fetches both the repository and the weights over a connection
    that is unreliable on this host, so the same network is built from
    ``third_party/cosplace`` and the ``.pth`` that was downloaded by hand.
    """

    def __init__(self, repo_dir: str, weights: str, fc_dim: int = 2048, threads: int | None = None):
        import sys

        import torch

        sys.path.insert(0, repo_dir)
        if threads:
            torch.set_num_threads(threads)
        from cosplace_model.cosplace_network import GeoLocalizationNet

        self.torch = torch
        self.name = "cosplace"
        self.dim = fc_dim
        self.size = (320, 320)
        with _without_imagenet_weights():
            model = GeoLocalizationNet("ResNet50", fc_dim)
        state = torch.load(weights, map_location="cpu")
        model.load_state_dict(state)
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)


class DinoVlad:
    """AnyLoc-style VLAD over the same DINOv2-S patch tokens.

    The backbone and the geometry are identical to :class:`DinoV2S`; only the
    aggregation changes from mean pooling to a ``k``-cluster VLAD with soft
    assignment and per-cluster normalisation.  The codebook is fitted once on
    the gallery and cached, so gallery and query embeddings stay in one space.
    """

    name = "dinov2vlad"
    dim = 384 * 32

    def __init__(self, model_dir: str, k: int = 32, threads: int | None = None,
                 cache: str = "D:/bilm_tip/cache/vlad_dinov2s_k32.npy"):
        self.backbone = DinoV2S(model_dir, threads=threads)
        self.k = k
        self.cache = Path(cache)
        self.centers: np.ndarray | None = None

    def _fit(self, patches: np.ndarray) -> None:
        rng = np.random.default_rng(0)
        pool = patches.reshape(-1, patches.shape[-1]).astype(np.float32)
        if pool.shape[0] > 120_000:
            pool = pool[rng.choice(pool.shape[0], 120_000, replace=False)]
        pool = _unit(pool)
        centers = pool[rng.choice(pool.shape[0], self.k, replace=False)].copy()
        for _ in range(24):
            d = (pool ** 2).sum(1)[:, None] - 2 * pool @ centers.T + (centers ** 2).sum(1)[None, :]
            assign = d.argmin(1)
            for c in range(self.k):
                members = pool[assign == c]
                if len(members):
                    centers[c] = members.mean(0)
        self.centers = _unit(centers)
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.cache, self.centers)

    def _vlad(self, patches: np.ndarray, alpha: float = 20.0) -> np.ndarray:
        p = _unit(patches)                          # (n, npatch, d)
        d = (p ** 2).sum(-1, keepdims=True) - 2 * p @ self.centers.T + (self.centers ** 2).sum(-1)
        w = np.exp(-alpha * d)
        w /= np.maximum(w.sum(-1, keepdims=True), 1e-12)
        v = np.einsum("npk,npd->nkd", w, p) - w.sum(1)[:, :, None] * self.centers[None]
        v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)   # intra-normalise
        return _unit(v.reshape(v.shape[0], -1))

    def encode(self, paths: List[str], batch: int = 8, want_patches: bool = False, log=None):
        _, patches = self.backbone.encode(paths, batch=batch, want_patches=True, log=log)
        if self.centers is None:
            if self.cache.exists():
                self.centers = np.load(self.cache)
                if log:
                    log(f"    dinov2vlad codebook from {self.cache.name}")
            else:
                if log:
                    log(f"    dinov2vlad fitting k={self.k} codebook")
                self._fit(patches)
        return self._vlad(patches.astype(np.float32)), None


def build(name: str, dinov2_dir: str, threads: int | None = None):
    """Instantiate an encoder by short name."""
    if name == "dinov2s":
        return DinoV2S(dinov2_dir, threads=threads)
    if name == "dinov2vlad":
        return DinoVlad(dinov2_dir, threads=threads)
    if name == "cosplace":
        return LocalCosPlace(
            os.path.join("D:/bilm_tip/third_party/cosplace/CosPlace-main"),
            "D:/NLM_2026/weights/cosplace_ResNet50_2048.pth",
            threads=threads,
        )
    if name == "eigenplaces":
        return HubVPR(name, threads=threads)
    raise SystemExit(f"unknown descriptor {name!r}")


def describe(encoders: Iterable[str]) -> str:
    return ", ".join(sorted(encoders))