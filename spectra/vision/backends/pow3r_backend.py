"""Pow3R back-end (``vision.backend: pow3r``).

Pow3R (Jang et al., CVPR 2025; github.com/naver/pow3r, CC BY-NC-SA 4.0) is a
DUSt3R-like pairwise network that can also take, per pair, the intrinsics of
both cameras (as ray maps) and their relative pose (rotation + direction of
the translation). The released checkpoint (Pow3R_ViTLarge_BaseDecoder_512_linear)
works at 512 px. The repository has no multi-view pipeline: the views are put
together as DUSt3R does, every ordered pair of the scene graph then the global
alignment (``backends/pairwise.py``), with the intrinsics / poses fixed there
too when given.

Code: clone github.com/naver/pow3r --recursive in ``pow3r/`` (README §1.2):
it carries its own dust3r. Environment: the MASt3R one (``.venv``).

Everything it needs is read from ``vision.pow3r``:

- ``conditioning``: ``none`` | ``k`` (calibrated intrinsics -> rays of both
  views) | ``kpose`` (+ relative pose of the pair from the robot poses);
- ``fix_rays``: the authors' demo setting ``full`` (see ``config.py``);
- input, pairs, alignment, thresholds: as DUSt3R (``vision.dust3r``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from ..config import Pow3rConfig, ReconstructionConfig
from .pairwise import run_pairwise
from .types import BackendInputs, RawReconstruction

CHECKPOINT = "Pow3R_ViTLarge_BaseDecoder_512_linear.pth"
CHECKPOINT_URL = f"https://download.europe.naverlabs.com/ComputerVision/Pow3R/{CHECKPOINT}"
CROP_RESOLUTION = (384, 512)        # authors' demo (H, W)
ZOOM_DIR = "inputs_pow3r_zoom"


def code_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "pow3r"


def default_checkpoint() -> Path:
    return code_dir() / "checkpoints" / CHECKPOINT


def _import_pow3r():
    root = code_dir()
    if not (root / "pow3r").is_dir() or not (root / "dust3r" / "dust3r").is_dir():
        raise RuntimeError(f"Pow3R code not found in {root}: git clone --recursive "
                           "https://github.com/naver/pow3r there (README §1.2), then "
                           "bash spectra/scripts/2RunOnMufasa/Setup_env.sh pow3r.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import pow3r.tools.path_to_dust3r  # noqa: F401  (puts pow3r/dust3r first on sys.path)
    from pow3r.model import inference as pow3r_inference

    return pow3r_inference


def _patch_fix_pts3d(supr) -> None:
    """The authors' fix_pts3d_in_other_view without poses (rigid fit of the
    second view's own map onto its map in the first frame) broadcasts the
    scale and translation correctly only for one pair (their demo): run that
    branch pair by pair. With poses it is batched as released."""
    orig = getattr(supr, "_spectra_orig_fix_pts3d", None) or supr.fix_pts3d_in_other_view
    supr._spectra_orig_fix_pts3d = orig

    def fix(preds, K2=None, cam1=None, cam2=None):
        B = len(preds[1]["pts3d2"])
        if cam2 is not None or B == 1:
            return orig(preds, K2=K2, cam1=cam1, cam2=cam2)
        fixed = []
        for b in range(B):
            sub = ({}, {k: v[b:b + 1] for k, v in preds[1].items()})
            orig(sub)
            fixed.append(sub[1]["pts3d_in_other_view"])
        preds[1]["pts3d_in_other_view"] = torch.cat(fixed)

    supr.fix_pts3d_in_other_view = fix


def _collate(batches):
    """dust3r inference dict from the per-batch dicts (view1, view2, pred1, pred2)."""
    from dust3r.utils.device import collate_with_cat

    return collate_with_cat(batches)


def run_pow3r(cfg: ReconstructionConfig, inputs: BackendInputs) -> RawReconstruction:
    pcfg: Pow3rConfig = cfg.pow3r
    supr = _import_pow3r()
    _patch_fix_pts3d(supr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(pcfg.checkpoint).expanduser() if pcfg.checkpoint else default_checkpoint()
    if not ckpt_path.is_file():
        raise RuntimeError(f"Pow3R checkpoint not found: {ckpt_path}. Download it with "
                           f"bash spectra/scripts/2RunOnMufasa/Setup_env.sh pow3r (or from {CHECKPOINT_URL}).")
    fix_rays = {"full": "full", "rays": True, "off": False}[pcfg.fix_rays]

    def infer_pairs(pairs, K_net, T_gt):
        from dust3r.utils.device import to_cpu

        resolver = supr.BaseResolver(CROP_RESOLUTION, fix_rays=fix_rays)
        resolver.load_from_checkpoint(torch.load(str(ckpt_path), map_location="cpu", weights_only=False))
        resolver = resolver.to(device).eval()
        Kt = None if K_net is None else torch.tensor(K_net, dtype=torch.float32, device=device)
        Tt = None if T_gt is None else torch.tensor(np.asarray(T_gt), dtype=torch.float32, device=device)
        batches = []
        bs = int(pcfg.batch_size)
        with torch.no_grad():
            for s in range(0, len(pairs), bs):
                chunk = pairs[s:s + bs]
                v1 = _batch_views([p[0] for p in chunk], device)
                v2 = _batch_views([p[1] for p in chunk], device)
                i1 = torch.tensor([p[0]["idx"] for p in chunk], device=device)
                i2 = torch.tensor([p[1]["idx"] for p in chunk], device=device)
                kw = {}
                if Kt is not None:
                    kw.update(K1=Kt[i1], K2=Kt[i2])
                if Tt is not None:
                    kw.update(cam1=Tt[i1], cam2=Tt[i2])
                pred1, pred2 = resolver.inference_with_info(v1, v2, **kw)
                keep = ("pts3d", "pts3d_in_other_view", "conf")
                batches.append(to_cpu({
                    "view1": {k: v1[k] for k in ("img", "true_shape", "idx", "instance")},
                    "view2": {k: v2[k] for k in ("img", "true_shape", "idx", "instance")},
                    "pred1": {k: v for k, v in pred1.items() if k in keep},
                    "pred2": {k: v for k, v in pred2.items() if k in keep},
                }))
                print(f"  Pow3R pairs {min(s + bs, len(pairs))}/{len(pairs)}", end="\r")
        print()
        del resolver
        return _collate(batches)

    return run_pairwise(
        backend_name="pow3r",
        model_label="Pow3R",
        pcfg=pcfg,
        inputs=inputs,
        image_size=512,
        square=False,
        infer_pairs=infer_pairs,
        variant=None if pcfg.conditioning == "none" else pcfg.conditioning,
        alignment_info={"pipeline_variant": "512_linear", "checkpoint": str(ckpt_path),
                        "fix_rays": pcfg.fix_rays},
        zoom_dir=ZOOM_DIR,
    )


def _batch_views(views, device):
    """One batch of dust3r view dicts (img [B, 3, H, W], true_shape [B, 2])."""
    return {
        "img": torch.cat([v["img"] for v in views]).to(device),
        "true_shape": torch.from_numpy(np.concatenate([v["true_shape"] for v in views])).to(device),
        "idx": [int(v["idx"]) for v in views],
        "instance": [str(v["instance"]) for v in views],
    }


#: entry point used by the registry (backends/registry.py)
run = run_pow3r

__all__ = ["CHECKPOINT", "CHECKPOINT_URL", "code_dir", "default_checkpoint", "run", "run_pow3r"]
