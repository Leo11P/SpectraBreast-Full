"""MoGe-3 back-end (``vision.backend: moge3``): monocular metric geometry, per view.

MoGe-3 (Wang et al., Microsoft; github.com/microsoft/MoGe, MIT code and
weights Ruicheng/moge-3-vitl | moge-3-vitg) predicts, from ONE image, a metric
depth map (and normals). Its camera is a pinhole with the principal point at
the image centre and square pixels; the only camera input is the horizontal
field of view. Multi-view use here:

1. every view is cropped around the calibrated principal point (zoom window as
   the other feed-forward back-ends, ``center_principal_point``) -> the
   network camera has a centred principal point; ``fov_x`` from the calibrated
   focal, so MoGe only solves the depth;
2. per-view scale: MoGe's metric scale is a monocular guess (biased at
   ~150 mm). With ``scale_from: aruco`` every detected marker is located in
   that single view by PnP (known edge, calibrated K: IPPE square) and
   s_i = median(depth_PnP / depth_MoGe) over the marker corners;
3. points = s_i x depth unprojected with the calibrated K, placed in the world
   with the ROBOT poses (``conditioning: kpose``, required: a monocular model
   gives no relative pose).

Environment: ``.venv-pi3`` + the ``moge`` package installed additively
(bash spectra/scripts/2RunOnMufasa/Setup_extra_models.sh moge3).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .common import assemble_feedforward, gt_conditioning, prepare_feedforward_images, zoom_window
from .external_mvs import _resolve
from .types import BackendInputs, RawReconstruction


def _target_shape(max_side: int):
    def shape(w: int, h: int):
        s = min(1.0, max_side / max(w, h))
        return int(round(w * s)), int(round(h * s))
    return shape


def _aruco_depths(dets, K_orig: np.ndarray, edge_m: float):
    """[(u, v, depth)] of the marker corners of one view (original pixels),
    each marker located alone by PnP (IPPE square) with the calibrated K."""
    import cv2

    h = edge_m / 2.0
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)   # OpenCV IPPE order
    out = []
    for d in dets or []:
        img = np.asarray(d.corners_xy, np.float64).reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K_orig, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        Xc = obj @ cv2.Rodrigues(rvec)[0].T + tvec[:, 0]
        out.extend((u, v, z) for (u, v), z in zip(img, Xc[:, 2]))
    return out


def run_moge3(cfg, inputs: BackendInputs) -> RawReconstruction:
    mcfg = cfg.moge3
    V = len(inputs.image_paths)
    K_gt, T_gt = gt_conditioning(mcfg.conditioning, inputs, "moge3")
    if T_gt is None:
        raise ValueError("vision.moge3.conditioning must be 'kpose': a monocular model needs the robot poses.")
    window, zoom_info = zoom_window(mcfg, inputs, mcfg.max_side, "moge3", "MoGe-3", "inputs_moge3_zoom")
    images, geometries, originals, input_window = prepare_feedforward_images(
        inputs.image_paths, window, K_gt, True, _target_shape(mcfg.max_side), match_aspect=False,
        save_dir=(Path(inputs.work_dir) / "inputs_moge3_zoom") if (window is not None and inputs.work_dir) else None)
    Hn, Wn = images.shape[1:3]
    K_net = np.stack([g.original_to_network_intrinsics(K_gt) for g in geometries]).astype(np.float64)
    fov_x = [math.degrees(2 * math.atan(Wn / (2 * K[0, 0]))) for K in K_net]
    off = [float(np.hypot(K[0, 2] - (Wn - 1) / 2, K[1, 2] - (Hn - 1) / 2)) for K in K_net]
    print(f"MoGe-3 ({mcfg.checkpoint}): {V} views -> {Wn}x{Hn}, fov_x {np.mean(fov_x):.2f} deg, "
          f"principal point off-centre <= {max(off):.1f} px")

    from moge.model.v3 import MoGeModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = mcfg.checkpoint
    src = str(_resolve(ck)) if _resolve(ck).exists() else ck
    model = MoGeModel.from_pretrained(src).to(device).eval()
    depth = np.zeros((V, Hn, Wn), np.float32)
    valid = np.zeros((V, Hn, Wn), bool)
    with torch.no_grad():
        for i in range(V):
            x = torch.from_numpy(images[i]).float().div(255.0).permute(2, 0, 1).to(device)
            out = model.infer(x, resolution_level=int(mcfg.resolution_level), fov_x=fov_x[i],
                              refine_steps=int(mcfg.refine_steps), use_fp16=bool(mcfg.fp16))
            d = out["depth"].float().cpu().numpy()
            m = out["mask"].cpu().numpy().astype(bool) if "mask" in out else np.isfinite(d)
            depth[i], valid[i] = np.where(m & np.isfinite(d), d, 0.0), m & np.isfinite(d) & (d > 0)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    scales, per_view = np.ones(V), []
    if mcfg.scale_from == "aruco":
        edge_m = float(cfg.aruco.marker_edge_length_mm) / 1000.0
        dets = inputs.aruco_detections or [[] for _ in range(V)]
        for i in range(V):
            ratios = []
            for u, v, z in _aruco_depths(dets[i], K_gt.astype(np.float64), edge_m):
                g = geometries[i]
                un, vn = int(round(u * g.scale_x - g.crop_left)), int(round(v * g.scale_y - g.crop_top))
                if 0 <= un < Wn and 0 <= vn < Hn and valid[i, vn, un]:
                    ratios.append(z / depth[i, vn, un])
            if len(ratios) >= 4:
                scales[i] = float(np.median(ratios))
            per_view.append({"view": i, "corners": len(ratios), "scale": float(scales[i])})
        ok = [p["scale"] for p in per_view if p["corners"] >= 4]
        fallback = float(np.median(ok)) if ok else 1.0
        for p in per_view:
            if p["corners"] < 4:
                scales[p["view"]] = p["scale"] = fallback
        print(f"MoGe-3 scale from ArUco: median {fallback:.4f} (views without markers use it)")
    depth *= scales[:, None, None].astype(np.float32)

    from .common import unproject_depth

    T_world_cam = np.asarray(T_gt, np.float64)
    points = unproject_depth(depth, K_net, T_world_cam)
    return assemble_feedforward(
        backend_name="moge3", variant=mcfg.conditioning,
        point_maps=points, valid=valid, confidence=valid.astype(np.float32),
        T_world_cam=T_world_cam.astype(np.float32), K_network=K_net.astype(np.float32),
        geometries=geometries, originals=originals,
        voxel_size_rel=mcfg.voxel_size_rel, max_points=mcfg.max_points,
        confidence_percentile=mcfg.confidence_percentile, metric_frame=False,
        K_orig=np.repeat(K_gt[None], V, 0), frame_description="known-poses",
        alignment_info={"pipeline_variant": "moge3", "conditioning": mcfg.conditioning,
                        "checkpoint": src, "scale_from": mcfg.scale_from, "per_view_scale": per_view,
                        "fov_x_deg": fov_x, "input_window_px": [int(c) for c in input_window],
                        "network_zoom": zoom_info, "gt_poses_used": True, "gt_intrinsics_used": True},
    )


run = run_moge3

__all__ = ["run", "run_moge3"]
