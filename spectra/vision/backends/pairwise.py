"""Pairwise models + DUSt3R global alignment, shared by the ``dust3r`` and
``pow3r`` back-ends.

The network sees two images at a time and returns both point maps in the
first camera's frame (``pts3d``, ``pts3d_in_other_view``) with a confidence.
Every ordered pair of the scene graph is run, then the authors' global
alignment (``dust3r.cloud_opt.PointCloudOptimizer``: one depth map + camera
per view, fitted to all the pair maps) puts the views in one frame. With the
calibrated intrinsics / robot poses they are fixed in the alignment (DUSt3R
preset_focal / preset_principal_point / preset_pose).

The ``dust3r`` package imported here is the one the calling back-end put on
``sys.path`` (mast3r/dust3r for DUSt3R, pow3r/dust3r for Pow3R): import this
module's functions only after that.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List

import numpy as np
import torch
from PIL import Image

from .common import (
    assemble_feedforward,
    gt_conditioning,
    prepare_feedforward_images,
    zoom_window,
)
from .types import BackendInputs, RawReconstruction

PATCH = 16


def target_shape(image_size: int, square: bool = False):
    """dust3r's load_images: long side ``image_size``, sides cropped to
    multiples of 16 (``square``: the 224 models, image_size x image_size)."""
    def shape(w: int, h: int):
        if square:
            return image_size, image_size
        s = image_size / float(max(w, h))
        tw, th = (int(round(w * s)) // PATCH) * PATCH, (int(round(h * s)) // PATCH) * PATCH
        return max(PATCH, tw), max(PATCH, th)
    return shape


def network_views(images: np.ndarray) -> List[dict]:
    """dust3r view dicts (load_images format: img in [-1, 1], [1, 3, H, W])."""
    V, H, W = images.shape[:3]
    t = torch.from_numpy(images).float().div(255.0).mul(2.0).sub(1.0).permute(0, 3, 1, 2)
    return [dict(img=t[i:i + 1], true_shape=np.int32([[H, W]]), idx=i, instance=str(i)) for i in range(V)]


def resolve_scene_graph(scene_graph: str, num_views: int, max_complete: int) -> str:
    sg = str(scene_graph).strip().lower()
    if sg != "auto":
        return sg
    return "complete" if num_views <= max_complete else "swin-5"


def make_scene_pairs(views: List[dict], scene_graph: str):
    """Ordered pairs (both directions), as the authors' demo."""
    from dust3r.image_pairs import make_pairs

    pairs = make_pairs(views, scene_graph=scene_graph, prefilter=None, symmetrize=True)
    if not pairs:
        raise RuntimeError(f"scene_graph {scene_graph!r} gave no image pairs.")
    return pairs


def global_alignment(output: dict, device, pcfg, K_net: np.ndarray | None,
                     T_gt: np.ndarray | None) -> dict:
    """DUSt3R PointCloudOptimizer on the pair outputs (authors' demo settings
    from ``pcfg``); intrinsics / poses fixed when given. Returns per-view
    world points, confidence, mask, camera-to-world poses and network K."""
    from dust3r.cloud_opt import GlobalAlignerMode, global_aligner

    # optimize_pp: the principal point becomes a parameter, which
    # preset_principal_point then fixes (otherwise it stays at the centre)
    scene = global_aligner(output, device=device, mode=GlobalAlignerMode.PointCloudOptimizer,
                           verbose=True, min_conf_thr=float(pcfg.min_conf_thr),
                           optimize_pp=K_net is not None)
    if K_net is not None:
        # PointCloudOptimizer has one focal per view: mean of fx, fy (they
        # differ by ~0.1% on the calibrated cameras).
        scene.preset_focal([float((K[0, 0] + K[1, 1]) / 2.0) for K in K_net])
        scene.preset_principal_point([np.asarray(K[:2, 2], dtype=np.float32) for K in K_net])
    if T_gt is not None:
        scene.preset_pose(torch.tensor(np.asarray(T_gt), dtype=torch.float32, device=scene.device))
    init = "known_poses" if T_gt is not None else "mst"
    loss = scene.compute_global_alignment(init=init, niter=int(pcfg.ga_niter),
                                          schedule=pcfg.ga_schedule, lr=float(pcfg.ga_lr))
    if pcfg.clean_depth:
        scene = scene.clean_pointcloud()
    # authors' demo: the threshold of the masks is in the conf_trf space
    scene.min_conf_thr = float(scene.conf_trf(torch.tensor(float(pcfg.min_conf_thr))))
    with torch.no_grad():
        out = {
            "points": np.stack([p.detach().cpu().numpy() for p in scene.get_pts3d()]).astype(np.float32),
            "confidence": np.stack([c.detach().cpu().numpy() for c in scene.im_conf]).astype(np.float32),
            "mask": np.stack([m.detach().cpu().numpy() for m in scene.get_masks()]).astype(bool),
            "T_world_cam": scene.get_im_poses().detach().cpu().numpy().astype(np.float64),
            "K_net": scene.get_intrinsics().detach().cpu().numpy().astype(np.float64),
            "loss": float(loss) if loss is not None else None,
            "init": init,
        }
    del scene
    return out


def run_pairwise(
    *,
    backend_name: str,
    model_label: str,
    pcfg,
    inputs: BackendInputs,
    image_size: int,
    square: bool,
    infer_pairs: Callable[[list, np.ndarray | None, np.ndarray | None], dict],
    variant: str | None,
    alignment_info: dict,
    zoom_dir: str,
) -> RawReconstruction:
    """Inputs -> pairs -> ``infer_pairs(pairs, K_net, T_gt)`` (the model:
    returns the dust3r inference dict view1/view2/pred1/pred2) -> global
    alignment -> RawReconstruction."""
    num_views = len(inputs.image_paths)
    if num_views < 2:
        raise RuntimeError(f"{model_label} back-end needs at least two images.")
    K_gt, T_gt = gt_conditioning(pcfg.conditioning, inputs, backend_name)

    window, zoom_info = zoom_window(pcfg, inputs, image_size, backend_name, model_label, zoom_dir)
    images, geometries, originals, input_window = prepare_feedforward_images(
        inputs.image_paths, window, inputs.K_orig_gt, pcfg.center_principal_point,
        target_shape(image_size, square), resample=Image.Resampling.LANCZOS,
        save_dir=(Path(inputs.work_dir) / zoom_dir) if (window is not None and inputs.work_dir) else None,
    )
    Hn, Wn = images.shape[1:3]
    K_net_gt = None if K_gt is None else np.stack([g.original_to_network_intrinsics(K_gt) for g in geometries])

    scene_graph = resolve_scene_graph(pcfg.scene_graph, num_views, pcfg.auto_complete_max_views)
    pairs = make_scene_pairs(network_views(images), scene_graph)
    print(f"{model_label} ({pcfg.conditioning}): {num_views} images -> {Wn}x{Hn}, "
          f"scene graph {scene_graph}: {len(pairs)} ordered pairs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = infer_pairs(pairs, K_net_gt, T_gt)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ga = global_alignment(output, device, pcfg, K_net_gt, T_gt)
    del output
    if device.type == "cuda":
        torch.cuda.empty_cache()

    valid = ga["mask"] & np.isfinite(ga["points"]).all(-1)
    info = dict(alignment_info)
    info.update({
        "conditioning": pcfg.conditioning,
        "scene_graph": scene_graph,
        "num_pairs": len(pairs),
        "ga_init": ga["init"],
        "ga_final_loss": ga["loss"],
        "gt_poses_used": T_gt is not None,
        "gt_intrinsics_used": K_gt is not None,
        "principal_point_centered": bool(pcfg.center_principal_point and inputs.K_orig_gt is not None),
        "input_window_px": [int(c) for c in input_window],
        "network_zoom": zoom_info,
    })
    return assemble_feedforward(
        backend_name=backend_name,
        variant=variant,
        point_maps=ga["points"], valid=valid, confidence=ga["confidence"],
        T_world_cam=ga["T_world_cam"],
        K_network=K_net_gt if K_net_gt is not None else ga["K_net"],
        geometries=geometries, originals=originals,
        voxel_size_rel=pcfg.voxel_size_rel, max_points=pcfg.max_points,
        confidence_percentile=pcfg.confidence_percentile,
        metric_frame=False,
        K_orig=None if K_gt is None else np.repeat(K_gt[None], num_views, 0),
        frame_description="known-poses" if T_gt is not None else "mst",
        alignment_info=info,
    )


__all__ = ["global_alignment", "make_scene_pairs", "network_views", "resolve_scene_graph",
           "run_pairwise", "target_shape"]
