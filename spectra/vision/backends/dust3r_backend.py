"""DUSt3R back-end (``vision.backend: dust3r``).

DUSt3R (Wang et al., CVPR 2024; github.com/naver/dust3r, CC BY-NC-SA 4.0) is
the pairwise model MASt3R grew from: for two images it regresses both point
maps in the first camera's frame. The multi-view reconstruction is the
authors' one: every ordered pair of the scene graph, then the global
alignment (``backends/pairwise.py``).

Code: the dust3r clone that MASt3R carries (``mast3r/dust3r``, README §1.2),
so it runs in the MASt3R environment (``.venv``). Weights: Hugging Face
naver/DUSt3R_ViTLarge_BaseDecoder_<variant>.

Everything it needs is read from ``vision.dust3r``:

- ``variant``: ``512_dpt`` (default: DPT head at 512 x 384 for our 4:3
  images, the authors' best), ``512_linear``, ``224_linear``;
- ``conditioning``: ``none`` | ``k`` (calibrated intrinsics fixed in the
  alignment) | ``kpose`` (+ robot poses fixed). DUSt3R's network takes RGB
  only: the conditioning acts on the global alignment;
- input: zoom window as MASt3R's, centred on the calibrated principal point
  (the alignment starts from a centred one), the authors' resize;
- points: the authors' confidence threshold and depth-map cleaning.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from ..config import Dust3rConfig, ReconstructionConfig
from .common import resolve_hf_or_path
from .pairwise import run_pairwise
from .types import BackendInputs, RawReconstruction

REPOS = {
    "512_dpt": "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt",
    "512_linear": "naver/DUSt3R_ViTLarge_BaseDecoder_512_linear",
    "224_linear": "naver/DUSt3R_ViTLarge_BaseDecoder_224_linear",
}
ZOOM_DIR = "inputs_dust3r_zoom"


def code_dir() -> Path:
    """The dust3r clone inside MASt3R's (git submodule)."""
    return Path(__file__).resolve().parents[3] / "mast3r" / "dust3r"


def _import_dust3r():
    root = code_dir()
    if not (root / "dust3r").is_dir():
        raise RuntimeError(f"DUSt3R code not found in {root}: clone MASt3R with --recursive "
                           "(README §1.2), then bash spectra/scripts/2RunOnMufasa/Setup_env.sh dust3r.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from dust3r.inference import inference
    from dust3r.model import AsymmetricCroCo3DStereo

    return AsymmetricCroCo3DStereo, inference


def run_dust3r(cfg: ReconstructionConfig, inputs: BackendInputs) -> RawReconstruction:
    dcfg: Dust3rConfig = cfg.dust3r
    Model, inference = _import_dust3r()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src = resolve_hf_or_path(dcfg.checkpoint or REPOS[dcfg.variant])

    def infer_pairs(pairs, K_net, T_gt):
        model = Model.from_pretrained(src).to(device).eval()
        with torch.no_grad():
            out = inference(pairs, model, device, batch_size=int(dcfg.batch_size), verbose=True)
        del model
        return out

    return run_pairwise(
        backend_name="dust3r",
        model_label="DUSt3R",
        pcfg=dcfg,
        inputs=inputs,
        image_size=224 if dcfg.variant.startswith("224") else 512,
        square=dcfg.variant.startswith("224"),
        infer_pairs=infer_pairs,
        variant="-".join(x for x in (dcfg.variant, dcfg.conditioning) if x != "none"),
        alignment_info={"pipeline_variant": dcfg.variant, "checkpoint": src},
        zoom_dir=ZOOM_DIR,
    )


#: entry point used by the registry (backends/registry.py)
run = run_dust3r

__all__ = ["REPOS", "code_dir", "run", "run_dust3r"]
