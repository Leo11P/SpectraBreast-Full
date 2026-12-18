"""Learned MVS back-ends on COLMAP's sparse model: GeoMVSNet, MVSFormer++.

Both are cascade MVSNet-style networks: one reference view + its best source
views (MVSNet view selection on the sparse points), known cameras (from
COLMAP, the calibrated K with ``conditioning: k``, the robot poses with
``kpose``) and a depth range -> a depth map + a photometric confidence per
reference view. Flow (same as ``external_mvs.py``):

1. ``colmap_backend.sparse_and_undistort`` (SIFT, matching, mapping or
   triangulation; optional CLAHE copies, which the network then sees);
2. ``write_mvsnet_layout``: view pairs + per-view K, world->camera, depth range;
3. the network, one reference view at a time (bf16 on Ampere), images cropped
   at the bottom/right to a multiple of 64 (K unchanged);
4. confidence > ``conf_threshold`` + the shared multi-view consistency filter;
5. the COLMAP assembly (hole filling with a prior run included).

Code: the authors' repos cloned in ``third_party/`` (Setup_mvs.sh learned),
imported from there (their top-level package is ``models``: one per process).
GPU: one A100 20 GB slice is enough at 1024x768 with <= 10 source views.

- GeoMVSNet (Zhang et al., CVPR 2023; Apache-2.0; github.com/doublez0108/geomvsnet):
  the released DTU checkpoint (Google Drive, downloaded by Setup_mvs.sh).
  Images RGB/255, depth range (min, max) sampled in inverse depth; the final
  depth is the argmax of 4 planes (no regression) at full resolution.
- MVSFormer++ (Cao et al., ICLR 2024; Apache-2.0; github.com/maybeLx/MVSFormerPlusPlus):
  checkpoint from the authors' OneDrive (login needed: download by hand, see
  vision.mvsformerpp.checkpoint). Images ImageNet-normalised; the
  'FLASH2' attention is replaced by torch's scaled_dot_product_attention when
  flash-attn is missing (same maths); the checkpoint's pickled config is read
  without the repo's training modules.
"""

from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import numpy as np

from .colmap_backend import _assemble, sparse_and_undistort
from .external_mvs import _consistent, _resolve, write_mvsnet_layout
from .types import BackendInputs, RawReconstruction

STAGE_SCALES = (0.125, 0.25, 0.5, 1.0)


def _add_repo(repo: Path) -> None:
    if not (repo / "models").is_dir():
        raise RuntimeError(f"{repo}: repo not found (bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh learned)")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def _load_images(mvs_dir: Path, names) -> list[np.ndarray]:
    from PIL import Image

    out = []
    for n in names:
        with Image.open(mvs_dir / "images" / n) as im:
            out.append(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)
    return out


def _proj_stages(cams, ids, device):
    """{stageN: [1, V, 2, 4, 4]}: slot 0 = world->camera, slot 1 = K at that stage."""
    import torch

    out = {}
    for s, scale in enumerate(STAGE_SCALES, start=1):
        P = np.zeros((len(ids), 2, 4, 4), np.float32)
        for k, v in enumerate(ids):
            P[k, 0] = cams[v]["w2c"]
            K = cams[v]["K"].copy()
            K[:2] *= scale
            P[k, 1, :3, :3] = K
        out[f"stage{s}"] = torch.from_numpy(P)[None].to(device)
    return out


def _view_set(pairs, ref: int, num_src: int) -> list[int]:
    src = [j for j, _ in pairs[ref]][:num_src]
    if not src:
        raise RuntimeError(f"view {ref} has no source view")
    while len(src) < num_src:                      # MVSFormer++ pads with the first source
        src.append(src[0])
    return [ref] + src


# ---------------------------------------------------------------- GeoMVSNet --

def _geomvsnet_model(lcfg, device):
    import torch

    _add_repo(_resolve(lcfg.repo_dir))
    from models.geomvsnet import GeoMVSNet

    model = GeoMVSNet(levels=4, hypo_plane_num_stages=[8, 8, 4, 4],
                      depth_interal_ratio_stages=[0.5, 0.5, 0.5, 1.0], feat_base_channel=8,
                      reg_base_channel=8, group_cor_dim_stages=[8, 8, 4, 4])
    ckpt = torch.load(_resolve(lcfg.checkpoint), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval()


def _geomvsnet_infer(model, imgs, cams, ids, device):
    import torch

    x = [torch.from_numpy(imgs[v]).permute(2, 0, 1)[None].to(device) for v in ids]
    proj = _proj_stages(cams, ids, device)
    intr = {k: v[:, 0, 1, :3, :3] for k, v in proj.items()}
    dv = torch.tensor([[cams[ids[0]]["dmin"], cams[ids[0]]["dmax"]]], dtype=torch.float32, device=device)
    out = model(x, proj, intr, dv)
    return out["depth"][0].float(), out["photometric_confidence"][0].float()


# -------------------------------------------------------------- MVSFormer++ --

class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _StubUnpickler(pickle.Unpickler):
    """Unpickles the checkpoint's ConfigParser without the repo's training code."""
    STUB_ROOTS = {"base", "logger", "utils", "trainer"}

    def find_class(self, module, name):
        if module.split(".")[0] in self.STUB_ROOTS:
            return type(name, (_Stub,), {})
        return super().find_class(module, name)


class _StubPickle:
    Unpickler = _StubUnpickler
    load = staticmethod(lambda f, **kw: _StubUnpickler(f, **kw).load())


def _sdpa_cross_attention(self, x, key=None, value=None, **kwargs):
    """CrossFlashAttention2.forward with torch SDPA (flash-attn not installed)."""
    import torch.nn.functional as F

    B, N, C = x.shape
    key = x if key is None else key
    value = x if value is None else value
    M, H = key.shape[1], self.num_heads
    q = self.q_proj(x).reshape(B, N, H, C // H).transpose(1, 2)
    k = self.k_proj(key).reshape(B, M, H, C // H).transpose(1, 2)
    v = self.v_proj(value).reshape(B, M, H, C // H).transpose(1, 2)
    scale = None if self.softmax_scale is None else self.scale * math.log(N, self.train_avg_length)
    y = F.scaled_dot_product_attention(q, k, v, scale=scale)
    return self.proj_drop(self.proj(y.transpose(1, 2).reshape(B, N, C)))


def _mvsformerpp_model(lcfg, device):
    import torch

    _add_repo(_resolve(lcfg.repo_dir))
    import models.dino.layers.attention as att
    from models.networks.DINOv2_mvsformer_model import DINOv2MVSNet

    if not att.FLASH_AVAILABLE:
        att.CrossFlashAttention2.forward = _sdpa_cross_attention
    ck = _resolve(lcfg.checkpoint)
    if not ck.is_file():
        raise RuntimeError(f"mvsformerpp: checkpoint {ck} not found. Download tnt_ckpt (or dtu_ckpt) "
                           "from the authors' OneDrive (README of MVSFormerPlusPlus) and put "
                           "model_best.pth + config.json there.")
    ckpt = torch.load(ck, map_location="cpu", weights_only=False, pickle_module=_StubPickle)
    cfg_json = ck.parent / "config.json"
    if cfg_json.is_file():                         # what the authors' ConfigParser reads (resume.parent)
        import json

        cfg = json.loads(cfg_json.read_text(encoding="utf-8"))
    else:
        cfg = ckpt["config"]
        cfg = cfg.__dict__.get("_config", cfg) if not isinstance(cfg, dict) else cfg
    args = dict(cfg["arch"]["args"])
    args["vit_path"] = "__in_checkpoint__"          # the ViT weights are in the state dict
    model = DINOv2MVSNet(args)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt["state_dict"].items()
          if "pe_dict" not in k}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def _mvsformerpp_infer(model, imgs, cams, ids, device, lcfg):
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
    x = torch.stack([(torch.from_numpy(imgs[v]).permute(2, 0, 1).to(device) - mean) / std for v in ids])[None]
    proj = _proj_stages(cams, ids, device)
    c = cams[ids[0]]
    dv = torch.linspace(c["dmin"], c["dmax"], int(lcfg.num_depths), device=device)[None]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(x, proj, dv, tmp=list(lcfg.tmp))
    return out["refined_depth"][0].float(), out["photometric_confidence"][0].float()


# ------------------------------------------------------------------ common --

def _run_learned(cfg, inputs: BackendInputs, method: str) -> RawReconstruction:
    import torch

    lcfg = getattr(cfg, method)
    sp = sparse_and_undistort(lcfg, inputs, method)
    mvs_dir, names, ws = sp["mvs_dir"], sp["names"], sp["ws"]
    pairs, cams = write_mvsnet_layout(mvs_dir, names, ws / "mvsnet", lcfg.num_neighbors)
    imgs = _load_images(mvs_dir, names)
    H0, W0 = imgs[0].shape[:2]
    H, W = (H0 // 64) * 64, (W0 // 64) * 64         # crop bottom/right: K unchanged
    imgs = [im[:H, :W] for im in imgs]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if method == "geomvsnet":
        model = _geomvsnet_model(lcfg, device)
        infer = lambda ids: _geomvsnet_infer(model, imgs, cams, ids, device)  # noqa: E731
    else:
        model = _mvsformerpp_model(lcfg, device)
        infer = lambda ids: _mvsformerpp_infer(model, imgs, cams, ids, device, lcfg)  # noqa: E731
    print(f"{method}: {len(names)} views at {W}x{H} (from {W0}x{H0}), "
          f"{lcfg.num_src_views} source views each, conf > {lcfg.conf_threshold}")
    depth = np.zeros((len(names), H0, W0), np.float32)
    conf = np.zeros_like(depth)
    with torch.no_grad():
        for i in range(len(names)):
            d, c = infer(_view_set(pairs, i, lcfg.num_src_views))
            if d.shape != (H, W):
                d = torch.nn.functional.interpolate(d[None, None], (H, W), mode="nearest")[0, 0]
                c = torch.nn.functional.interpolate(c[None, None], (H, W), mode="nearest")[0, 0]
            depth[i, :H, :W] = d.cpu().numpy()
            conf[i, :H, :W] = c.cpu().numpy()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    raw_px = int((depth > 0).sum())
    depth = np.where(conf > lcfg.conf_threshold, depth, 0.0).astype(np.float32)
    print(f"{method}: confidence keeps {int((depth > 0).sum()):,} / {raw_px:,} px")
    depth, finfo = _consistent(lcfg, depth, np.stack([c["K"] for c in cams]),
                               np.stack([np.linalg.inv(c["w2c"]) for c in cams]), pairs)
    return _assemble(lcfg, inputs, mvs_dir, names, sp["K_gt"], sp["T_gt"], ws, sp["sparse_info"],
                     backend_name=method, depth_maps=depth,
                     dense_info={"method": method, "checkpoint": str(_resolve(lcfg.checkpoint)),
                                 "num_src_views": lcfg.num_src_views,
                                 "conf_threshold": lcfg.conf_threshold, "network_size": [W, H],
                                 "filter": finfo})


def run_geomvsnet(cfg, inputs: BackendInputs) -> RawReconstruction:
    return _run_learned(cfg, inputs, "geomvsnet")


def run_mvsformerpp(cfg, inputs: BackendInputs) -> RawReconstruction:
    return _run_learned(cfg, inputs, "mvsformerpp")


__all__ = ["run_geomvsnet", "run_mvsformerpp"]
