"""MUSt3R, CUT3R, Fast3R back-ends: multi-view pointmap networks of the DUSt3R family.

All three predict, for every view, a point map in ONE common frame (+ a
confidence); none takes the intrinsics or the poses as input. Here:

- the inputs are prepared like the other feed-forward back-ends (zoom window
  centred on the calibrated principal point, ``prepare_feedforward_images``)
  at the DUSt3R size (long side ``image_size``, sides multiple of 16), then
  normalised as DUSt3R (mean = std = 0.5);
- every view's camera is fitted to ITS OWN predicted points with OpenCV
  PnP-RANSAC and the calibrated K (on the network grid), so the cameras agree
  with the known intrinsics (the models' own focal / pose estimates assume a
  centred principal point); without a calibrated K, a pinhole fit to the
  rays (``intrinsics_from_point_maps``) after the models' own poses;
- points kept above ``conf_threshold`` (model confidence, >= 1 by design).

Each model is a git clone in ``third_party/`` with its OWN modified copy of
dust3r / croco: it is put FIRST on sys.path (before the mast3r/dust3r clone,
which ~/.bashrc may also export in PYTHONPATH) and every already-imported
``dust3r`` / ``croco`` / ``models`` module is dropped. One model per process,
never together with mast3r / dust3r / pow3r (one `spectra full` = one back-end).
Environment: ``.venv`` (MASt3R's), extra packages installed additively by
``bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh must3r|cut3r|fast3r``.

- MUSt3R (Cabon et al., CVPR 2025; NAVER, non-commercial): memory-based
  multi-view network; all views go into memory (retrieval not used: no faiss),
  then every view is rendered against the full memory.
- CUT3R (Wang et al., CVPR 2025; CC BY-NC-SA 4.0): recurrent state; the views
  are read ``revisit`` times without updating the state on the later passes
  (authors' recipe for unordered images), the last pass is kept.
- Fast3R (Yang et al., CVPR 2025; FAIR non-commercial): one forward over all
  views (global attention, bf16 on Ampere).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch

from .common import (
    assemble_feedforward,
    gt_conditioning,
    intrinsics_from_point_maps,
    prepare_feedforward_images,
    zoom_window,
)
from .external_mvs import _resolve
from .types import BackendInputs, RawReconstruction

PATCH = 16


def _isolate(repo_paths: list[Path]) -> None:
    """Put ``repo_paths`` first on sys.path, drop the MASt3R clones and any
    already-imported dust3r / croco / models package."""
    bad = ("mast3r", "pow3r")
    sys.path[:] = [p for p in sys.path if not any(f"/{b}" in p.replace("\\", "/") for b in bad)]
    for p in reversed(repo_paths):
        if not p.is_dir():
            raise RuntimeError(f"{p} not found: bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh")
        sys.path.insert(0, str(p))
    for name in list(sys.modules):
        if name.split(".")[0] in ("dust3r", "croco", "models", "src"):
            del sys.modules[name]


def _target_shape(image_size: int):
    def shape(w: int, h: int):
        s = image_size / max(w, h)
        return max(PATCH, int(round(w * s / PATCH)) * PATCH), max(PATCH, int(round(h * s / PATCH)) * PATCH)
    return shape


def _views(images: np.ndarray) -> list[dict]:
    """DUSt3R-style view dicts: img [1,3,H,W] in [-1, 1], true_shape [[H, W]]."""
    out = []
    for i, im in enumerate(images):
        t = torch.from_numpy(im).float().div(255.0).permute(2, 0, 1)[None] * 2.0 - 1.0
        out.append({"img": t, "true_shape": np.int32([im.shape[:2]]), "idx": i, "instance": str(i)})
    return out


def _poses_pnp(points: np.ndarray, valid: np.ndarray, K: np.ndarray, max_pts: int = 20000,
               reproj_px: float = 2.0) -> np.ndarray:
    """[V,4,4] camera-to-world: PnP-RANSAC of every view's pixels on its own
    predicted world points, with the calibrated K (network grid)."""
    import cv2

    V, H, W, _ = points.shape
    v, u = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(0)
    out = np.repeat(np.eye(4)[None], V, 0)
    for i in range(V):
        m = valid[i]
        idx = np.flatnonzero(m)
        if len(idx) < 50:
            raise RuntimeError(f"view {i}: only {len(idx)} confident points for PnP")
        idx = rng.choice(idx, min(max_pts, len(idx)), replace=False)
        obj = points[i].reshape(-1, 3)[idx].astype(np.float64)
        img = np.stack([u.ravel()[idx], v.ravel()[idx]], 1).astype(np.float64)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K[i].astype(np.float64), None,
                                                 reprojectionError=reproj_px, iterationsCount=1000,
                                                 flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            raise RuntimeError(f"view {i}: PnP failed")
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl[:, 0]], img[inl[:, 0]], K[i].astype(np.float64), None, rvec, tvec)
        R = cv2.Rodrigues(rvec)[0]
        w2c = np.eye(4)
        w2c[:3, :3], w2c[:3, 3] = R, tvec[:, 0]
        out[i] = np.linalg.inv(w2c)
    return out


# ------------------------------------------------------------------ models --

def _run_must3r(mcfg, views, device):
    repo = _resolve(mcfg.repo_dir)
    _isolate([repo, repo / "dust3r"])
    from must3r.engine.inference import inference_multi_ar, postprocess
    from must3r.model import get_dtype, get_pointmaps_activation, load_model

    encoder, decoder = load_model(str(_resolve(mcfg.checkpoint)), device=device, img_size=mcfg.image_size)
    act = get_pointmaps_activation(decoder, verbose=False)
    # MUSt3R's own loader: img [3, H, W] and true_shape [H, W] (no batch dim)
    imgs = [v["img"][0].to(device) for v in views]
    true_shape = [torch.from_numpy(v["true_shape"][0]).to(device) for v in views]
    V = len(views)
    mem_batches = [min(2, V)]
    while sum(mem_batches) < V:
        mem_batches.append(1)
    with torch.no_grad(), torch.autocast("cuda", dtype=get_dtype(mcfg.amp)):
        _x0, x_out = inference_multi_ar(
            encoder, decoder, imgs, [torch.tensor(i) for i in range(V)], true_shape, mem_batches,
            max_bs=1, verbose=False, to_render=None, device=device, preserve_gpu_mem=True,
            post_process_function=lambda x: postprocess(x, pointmaps_activation=act, compute_cam=True),
            num_refinements_iterations=int(mcfg.refinement_iters))
    pts = np.stack([x["pts3d"].float().cpu().numpy().reshape(x["pts3d"].shape[-3:]) for x in x_out])
    conf = np.stack([x["conf"].float().cpu().numpy().reshape(x["conf"].shape[-2:]) for x in x_out])
    c2w = np.stack([x["c2w"].float().cpu().numpy().reshape(4, 4) for x in x_out])
    return pts, conf, c2w


def _rope2d_direct(self, tokens, positions):
    """RoPE2D computed from ``pos * inv_freq`` (as croco's CUDA kernel does)
    instead of the fallback's ``embedding(pos, table)`` lookup, which indexes
    out of bounds for CUT3R's pose token (position -1, -1)."""
    D = tokens.size(3) // 2
    inv_freq = 1.0 / (self.base ** (torch.arange(0, D, 2, device=tokens.device).float() / D))
    out = []
    for t, p in zip(tokens.chunk(2, dim=-1), (positions[:, :, 0], positions[:, :, 1])):
        f = p.float()[..., None] * inv_freq                       # [B, N, D/2]
        f = torch.cat((f, f), dim=-1)[:, None]                    # [B, 1, N, D]
        out.append(t * f.cos().to(t.dtype) + self.rotate_half(t) * f.sin().to(t.dtype))
    return torch.cat(out, dim=-1)


def _patch_cut3r_rope() -> None:
    """Without the compiled curope, CUT3R uses croco's pytorch RoPE2D, whose
    table lookup fails (CUDA device-side assert) on negative positions."""
    pe = sys.modules.get("models.pos_embed")
    rope = getattr(pe, "RoPE2D", None)
    if rope is not None and hasattr(rope, "get_cos_sin"):        # pytorch fallback, not cuRoPE2D
        rope.forward = _rope2d_direct


def _run_cut3r(mcfg, views, device):
    repo = _resolve(mcfg.repo_dir)
    _isolate([repo / "src", repo])
    torch_load = torch.load
    torch.load = lambda *a, **k: torch_load(*a, **{**k, "weights_only": False})  # checkpoint pickles omegaconf
    try:
        from src.dust3r.inference import inference
        from src.dust3r.model import ARCroco3DStereo
        from src.dust3r.utils.camera import pose_encoding_to_camera

        _patch_cut3r_rope()
        model = ARCroco3DStereo.from_pretrained(str(_resolve(mcfg.checkpoint))).to(device).eval()
    finally:
        torch.load = torch_load
    V = len(views)
    seq = []
    for r in range(int(mcfg.revisit)):
        for i, v in enumerate(views):
            H, W = v["img"].shape[-2:]
            seq.append({
                "img": v["img"], "ray_map": torch.full((1, 6, H, W), torch.nan),
                "true_shape": torch.from_numpy(v["true_shape"]), "idx": r * V + i, "instance": str(r * V + i),
                "camera_pose": torch.eye(4)[None], "img_mask": torch.tensor([True]),
                "ray_mask": torch.tensor([False]), "update": torch.tensor([r == 0]),
                "reset": torch.tensor([False]),
            })
    with torch.no_grad():
        outputs, _state = inference(seq, model, device, verbose=False)
    preds = outputs["pred"][-V:]
    pts = np.stack([p["pts3d_in_other_view"][0].float().numpy() for p in preds])
    conf = np.stack([p["conf"][0].float().numpy() for p in preds])
    c2w = np.stack([pose_encoding_to_camera(p["camera_pose"].clone())[0].float().numpy() for p in preds])
    return pts, conf, c2w


def _run_fast3r(mcfg, views, device):
    repo = _resolve(mcfg.repo_dir)
    _isolate([repo])
    # fast3r.utils' __init__ pulls hydra / lightning: register the package
    # without running it (only its pylogger is needed)
    pkg = types.ModuleType("fast3r.utils")
    pkg.__path__ = [str(repo / "fast3r" / "utils")]
    sys.modules["fast3r.utils"] = pkg
    from fast3r.dust3r.inference_multiview import inference
    from fast3r.models.fast3r import Fast3R

    model = Fast3R.from_pretrained(str(_resolve(mcfg.checkpoint))).to(device).eval()
    amp = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    res = inference(views, model, device, dtype=amp, verbose=False)
    preds = res["preds"]
    pts = np.stack([p["pts3d_in_other_view"].float().cpu().numpy().reshape(p["pts3d_in_other_view"].shape[-3:])
                    for p in preds])
    conf = np.stack([p["conf"].float().cpu().numpy().reshape(p["conf"].shape[-2:]) for p in preds])
    return pts, conf, None


RUNNERS = {"must3r": _run_must3r, "cut3r": _run_cut3r, "fast3r": _run_fast3r}


def _run(cfg, inputs: BackendInputs, name: str) -> RawReconstruction:
    mcfg = getattr(cfg, name)
    V = len(inputs.image_paths)
    if V < 2:
        raise RuntimeError(f"{name} needs at least two images.")
    K_gt, _ = gt_conditioning(mcfg.conditioning, inputs, name)
    window, zoom_info = zoom_window(mcfg, inputs, mcfg.image_size, name, name, f"inputs_{name}_zoom")
    images, geometries, originals, input_window = prepare_feedforward_images(
        inputs.image_paths, window, inputs.K_orig_gt, mcfg.center_principal_point,
        _target_shape(mcfg.image_size),
        save_dir=(Path(inputs.work_dir) / f"inputs_{name}_zoom") if (window is not None and inputs.work_dir) else None)
    Hn, Wn = images.shape[1:3]
    print(f"{name} ({mcfg.conditioning}): {V} images -> {Wn}x{Hn}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pts, conf, c2w_model = RUNNERS[name](mcfg, _views(images), device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if pts.shape[1:3] != (Hn, Wn):
        raise RuntimeError(f"{name}: output {pts.shape[1:3]} != input {(Hn, Wn)}")
    # >= : the confidence is 1 + exp(x) and in bf16 (Fast3R) small values round to exactly 1.0
    valid = np.isfinite(pts).all(-1) & np.isfinite(conf) & (conf >= float(mcfg.conf_threshold))
    if mcfg.conf_percentile > 0:                  # per view: the models' confidence scales differ
        for i in range(V):
            ok = valid[i]
            if ok.any():
                valid[i] &= conf[i] >= np.percentile(conf[i][ok], mcfg.conf_percentile)
    if K_gt is not None:
        K_net = np.stack([g.original_to_network_intrinsics(K_gt) for g in geometries])
        T_world_cam = _poses_pnp(pts, valid, K_net)
        pose_src = "pnp_calibrated_K"
    else:
        if c2w_model is None:
            raise RuntimeError(f"{name}: conditioning 'none' needs the model's poses (not available): use 'k'")
        T_world_cam = c2w_model.astype(np.float64)
        K_net = intrinsics_from_point_maps(pts, T_world_cam, valid)
        pose_src = "model"
    depth = np.einsum("vij,vhwj->vhwi", np.linalg.inv(T_world_cam)[:, :3, :3], pts) \
        + np.linalg.inv(T_world_cam)[:, None, None, :3, 3]
    valid &= depth[..., 2] > 0
    return assemble_feedforward(
        backend_name=name,
        variant=None if mcfg.conditioning == "none" else mcfg.conditioning,
        point_maps=pts.astype(np.float32), valid=valid, confidence=conf.astype(np.float32),
        T_world_cam=T_world_cam.astype(np.float32), K_network=K_net,
        geometries=geometries, originals=originals,
        voxel_size_rel=mcfg.voxel_size_rel, max_points=mcfg.max_points,
        confidence_percentile=mcfg.confidence_percentile, metric_frame=False,
        K_orig=None if K_gt is None else np.repeat(K_gt[None], V, 0),
        alignment_info={"pipeline_variant": name, "conditioning": mcfg.conditioning,
                        "checkpoint": str(_resolve(mcfg.checkpoint)), "poses": pose_src,
                        "conf_threshold": mcfg.conf_threshold,
                        "input_window_px": [int(c) for c in input_window], "network_zoom": zoom_info},
    )


def run_must3r(cfg, inputs: BackendInputs) -> RawReconstruction:
    return _run(cfg, inputs, "must3r")


def run_cut3r(cfg, inputs: BackendInputs) -> RawReconstruction:
    return _run(cfg, inputs, "cut3r")


def run_fast3r(cfg, inputs: BackendInputs) -> RawReconstruction:
    return _run(cfg, inputs, "fast3r")


__all__ = ["run_cut3r", "run_fast3r", "run_must3r"]
