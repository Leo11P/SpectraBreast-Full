"""External MVS back-ends on COLMAP's sparse model: ACMM, ACMMP, OpenMVS.

Every one starts like ``vision.backend: colmap`` (``colmap_backend.sparse_and_undistort``:
SIFT, matching, mapping or triangulation on the robot poses, the calibrated K
fixed with ``conditioning: k``), then the dense step is an external program:

- ``acmm`` / ``acmmp``: ACMM (Xu & Tao, CVPR 2019) / ACMMP (Xu et al., TPAMI
  2022), MIT, CUDA programs built by ``bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh``. Multi-scale
  geometric consistency (+ planar priors in ACMMP) aimed at weakly textured
  surfaces. Input = the MVSNet layout written here (``images/%08d.jpg``,
  ``cams/%08d_cam.txt``, ``pair.txt``); output = ``<method>/2333_%08d/
  depths_geom.dmb`` + ``normals.dmb`` per view.
- ``openmvs``: OpenMVS (AGPL-3.0, conda-forge build in ``.mamba-mvs``):
  InterfaceCOLMAP + DensifyPointCloud; output = ``depth%04d.dmap`` per view.

The raw per-view depth maps are filtered here by multi-view consistency with
ACMM's own fusion test (reprojection < 2 px, relative depth < 1 %, normals
within 10 deg, at least ``consistency_min_views`` neighbours agreeing; normals
are compared in the world frame, ACMM compares its camera-frame normals as
they are), so the
three methods are filtered the same way, then they go through the same
assembly as COLMAP (hole filling with a prior run included).
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

from .colmap_backend import _assemble, _opencv_K, load_dense_model, sparse_and_undistort
from .common import invert_rigid
from .types import BackendInputs, RawReconstruction

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve(path: str) -> Path:
    p = Path(os.path.expanduser(str(path)))
    return p if p.is_absolute() else REPO_ROOT / p


# --------------------------------------------------------------- MVSNet layout --

def _view_pairs(rec, image_ids: list[int], num_neighbors: int, theta0: float = 5.0,
                sigma1: float = 1.0, sigma2: float = 10.0) -> list[list[tuple[int, float]]]:
    """MVSNet view selection: score(i, j) = sum over the sparse points both see
    of a Gaussian of their triangulation angle (peak at theta0 deg)."""
    V = len(image_ids)
    index = {iid: k for k, iid in enumerate(image_ids)}
    centres = np.stack([invert_rigid(np.vstack([np.asarray(rec.images[i].cam_from_world().matrix()),
                                                 [0, 0, 0, 1]]))[:3, 3] for i in image_ids])
    score = np.zeros((V, V))
    for p in rec.points3D.values():
        views = sorted({index[e.image_id] for e in p.track.elements if e.image_id in index})
        if len(views) < 2:
            continue
        X = np.asarray(p.xyz)
        rays = centres[views] - X
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        cosang = np.clip(rays @ rays.T, -1.0, 1.0)
        ang = np.degrees(np.arccos(cosang))
        w = np.where(ang <= theta0, np.exp(-(ang - theta0) ** 2 / (2 * sigma1 ** 2)),
                     np.exp(-(ang - theta0) ** 2 / (2 * sigma2 ** 2)))
        for a, va in enumerate(views):
            for b, vb in enumerate(views):
                if a != b:
                    score[va, vb] += w[a, b]
    pairs = []
    for i in range(V):
        order = [j for j in np.argsort(-score[i]) if j != i and score[i, j] > 0][:num_neighbors]
        pairs.append([(int(j), float(score[i, j])) for j in order])
    return pairs


def write_mvsnet_layout(mvs_dir: Path, names: list[str], out_dir: Path, num_neighbors: int,
                        depth_margin: float = 0.2):
    """ACMM/ACMMP input from the undistorted COLMAP model: images/%08d.jpg
    (PNG data: OpenCV reads it by content, no JPEG loss), cams/%08d_cam.txt
    (world->camera extrinsic, K, depth range from the sparse points), pair.txt.
    Returns (pairs: view index -> [(neighbour, score)], cams: per view
    {"K", "w2c", "dmin", "dmax"})."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(mvs_dir / "sparse"))
    by_name = {im.name: im for im in rec.images.values()}
    image_ids = [by_name[n].image_id for n in names]
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "cams").mkdir(parents=True, exist_ok=True)
    cams = []
    for k, name in enumerate(names):
        im = by_name[name]
        shutil.copyfile(mvs_dir / "images" / name, out_dir / "images" / f"{k:08d}.jpg")
        w2c = np.vstack([np.asarray(im.cam_from_world().matrix()), [0, 0, 0, 1]])
        K = _opencv_K(rec.cameras[im.camera_id])
        depths = []
        for p2d in im.points2D:
            if p2d.has_point3D():
                X = np.asarray(rec.points3D[p2d.point3D_id].xyz)
                depths.append((w2c[:3, :3] @ X + w2c[:3, 3])[2])
        depths = np.asarray(depths)
        depths = depths[depths > 0]
        if len(depths) < 10:
            raise RuntimeError(f"{name}: only {len(depths)} sparse points in front of the camera")
        dmin = float(np.percentile(depths, 1)) * (1 - depth_margin)
        dmax = float(np.percentile(depths, 99)) * (1 + depth_margin)
        cams.append({"K": K, "w2c": w2c, "dmin": dmin, "dmax": dmax})
        with open(out_dir / "cams" / f"{k:08d}_cam.txt", "w", encoding="utf-8") as f:
            f.write("extrinsic\n")
            for r in w2c:
                f.write(" ".join(f"{x:.10f}" for x in r) + "\n")
            f.write("\nintrinsic\n")
            for r in K:
                f.write(" ".join(f"{x:.10f}" for x in r) + "\n")
            f.write(f"\n{dmin:.10f} {(dmax - dmin) / 192:.10f} 192 {dmax:.10f}\n")
    pairs = _view_pairs(rec, image_ids, num_neighbors)
    with open(out_dir / "pair.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(names)}\n")
        for i, nb in enumerate(pairs):
            f.write(f"{i}\n{len(nb)} " + " ".join(f"{j} {s:.4f}" for j, s in nb) + "\n")
    return pairs, cams


def read_dmb(path: Path) -> np.ndarray:
    """ACMM/ACMMP .dmb: int32 type (1), h, w, nb, then float32 data [h, w, nb]."""
    with open(path, "rb") as f:
        typ, h, w, nb = struct.unpack("<4i", f.read(16))
        if typ != 1:
            raise ValueError(f"{path}: dmb type {typ}")
        data = np.fromfile(f, np.float32, count=h * w * nb)
    return data.reshape(h, w, nb)[..., 0] if nb == 1 else data.reshape(h, w, nb)


def read_dmap(path: Path) -> dict:
    """OpenMVS .dmap (HeaderDepthDataRaw, libs/MVS/Interface.h): header, image
    name, view IDs, K / R / C (row-major, image resolution), depth [h, w]
    (+ normals, confidence, views)."""
    with open(path, "rb") as f:
        name, typ, _pad, iw, ih, dw, dh, dmin, dmax = struct.unpack("<HBBIIIIff", f.read(28))
        if name != struct.unpack("<H", b"DR")[0]:
            raise ValueError(f"{path}: not a .dmap file")
        (n,) = struct.unpack("<H", f.read(2))
        image = f.read(n).decode("utf-8", "replace")
        (nid,) = struct.unpack("<I", f.read(4))
        ids = np.frombuffer(f.read(4 * nid), np.uint32)
        K = np.frombuffer(f.read(72), np.float64).reshape(3, 3)
        R = np.frombuffer(f.read(72), np.float64).reshape(3, 3)
        C = np.frombuffer(f.read(24), np.float64)
        depth = np.fromfile(f, np.float32, count=dw * dh).reshape(dh, dw)
        normals = np.fromfile(f, np.float32, count=dw * dh * 3).reshape(dh, dw, 3) if typ & 2 else None
        conf = np.fromfile(f, np.float32, count=dw * dh).reshape(dh, dw) if typ & 4 else None
    return {"image": image, "ids": ids, "image_size": (iw, ih), "depth_size": (dw, dh),
            "dmin": dmin, "dmax": dmax, "K": K, "R": R, "C": C,
            "depth": depth, "normals": normals, "confidence": conf}


# ---------------------------------------------------------- consistency filter --

def consistency_filter(depth: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray, pairs,
                       *, normals: np.ndarray | None = None, reproj_px: float = 2.0,
                       rel_depth: float = 0.01, normal_deg: float = 10.0, min_views: int = 2,
                       min_dynamic: float = 0.0) -> np.ndarray:
    """Mask [V,H,W] of the depths consistent with >= min_views neighbours (ACMM's
    fusion test): a ref pixel is back-projected, projected into the neighbour,
    the neighbour's depth there is back-projected and projected into the ref:
    reprojection < reproj_px, |depth diff| / depth < rel_depth, normals (camera
    frame, if given) within normal_deg. ``min_dynamic`` > 0 adds ACMMP's test
    sum(exp(-(err + 200 rel + 10 angle))) > min_dynamic x count."""
    V, H, W = depth.shape
    v, u = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    w2c = np.stack([np.linalg.inv(T.astype(np.float64)) for T in T_world_cam])
    out = np.zeros((V, H, W), bool)
    cos_thr = np.cos(np.radians(normal_deg))
    for i in range(V):
        d = depth[i].astype(np.float64)
        ok = d > 0
        Xc = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * d, (v - K[i, 1, 2]) / K[i, 1, 1] * d, d], -1)
        Xw = Xc @ T_world_cam[i, :3, :3].T.astype(np.float64) + T_world_cam[i, :3, 3]
        count = np.zeros((H, W), np.int32)
        dyn = np.zeros((H, W))
        nw_i = None if normals is None else normals[i].astype(np.float64) @ T_world_cam[i, :3, :3].T
        for j, _score in pairs[i]:
            Xj = Xw @ w2c[j, :3, :3].T + w2c[j, :3, 3]
            zj = Xj[..., 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                uj = K[j, 0, 0] * Xj[..., 0] / zj + K[j, 0, 2]
                vj = K[j, 1, 1] * Xj[..., 1] / zj + K[j, 1, 2]
            cj, rj = np.floor(uj + 0.5), np.floor(vj + 0.5)
            inside = ok & (zj > 0) & (cj >= 0) & (cj < W) & (rj >= 0) & (rj < H)
            ci, ri = cj[inside].astype(int), rj[inside].astype(int)
            dj = depth[j][ri, ci].astype(np.float64)
            has = dj > 0
            idx = np.flatnonzero(inside)[has]
            ci, ri, dj = ci[has], ri[has], dj[has]
            Xjc = np.stack([(ci - K[j, 0, 2]) / K[j, 0, 0] * dj, (ri - K[j, 1, 2]) / K[j, 1, 1] * dj, dj], -1)
            Xjw = Xjc @ T_world_cam[j, :3, :3].T.astype(np.float64) + T_world_cam[j, :3, 3]
            Xi = Xjw @ w2c[i, :3, :3].T + w2c[i, :3, 3]
            ui = K[i, 0, 0] * Xi[:, 0] / Xi[:, 2] + K[i, 0, 2]
            vi = K[i, 1, 1] * Xi[:, 1] / Xi[:, 2] + K[i, 1, 2]
            err = np.hypot(ui - u.ravel()[idx], vi - v.ravel()[idx])
            rel = np.abs(Xi[:, 2] - d.ravel()[idx]) / d.ravel()[idx]
            good = (err < reproj_px) & (rel < rel_depth)
            ang = np.zeros_like(err)
            if nw_i is not None:
                nj = normals[j][ri, ci].astype(np.float64) @ T_world_cam[j, :3, :3].T
                c = np.einsum("ij,ij->i", nw_i.reshape(-1, 3)[idx], nj)
                c = c / np.maximum(np.linalg.norm(nw_i.reshape(-1, 3)[idx], axis=1)
                                   * np.linalg.norm(nj, axis=1), 1e-12)
                good &= c > cos_thr
                ang = np.arccos(np.clip(c, -1, 1))
            count.ravel()[idx[good]] += 1
            dyn.ravel()[idx[good]] += np.exp(-(err[good] + 200 * rel[good] + 10 * ang[good]))
        keep = count >= min_views
        if min_dynamic > 0:
            keep &= dyn > min_dynamic * count
        out[i] = keep & ok
    return out


# ---------------------------------------------------------------- back-ends --

def _run_tool(cmd: list[str], log_path: Path, timeout_s: float, env: dict | None = None) -> None:
    print(f"$ {' '.join(map(str, cmd))}  (log: {log_path.name})")
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run([str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT,
                              timeout=timeout_s if timeout_s > 0 else None, env=env)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError(f"{cmd[0]} failed (exit {proc.returncode}) after {time.time() - t0:.0f} s:\n"
                           + "\n".join(tail))
    print(f"  done in {time.time() - t0:.0f} s")


def _consistent(ecfg, depth, K, T, pairs, normals=None, min_dynamic: float = 0.0):
    mask = consistency_filter(depth, K, T, pairs, normals=normals,
                              reproj_px=ecfg.consistency_reproj_px, rel_depth=ecfg.consistency_rel_depth,
                              normal_deg=ecfg.consistency_normal_deg,
                              min_views=ecfg.consistency_min_views, min_dynamic=min_dynamic)
    raw_px, kept_px = int((depth > 0).sum()), int(mask.sum())
    print(f"consistency filter: {kept_px:,} / {raw_px:,} depth pixels kept "
          f"(>= {ecfg.consistency_min_views} views)")
    return np.where(mask, depth, 0.0).astype(np.float32), {"raw_px": raw_px, "kept_px": kept_px}


def _run_acm(cfg, inputs: BackendInputs, method: str) -> RawReconstruction:
    ecfg = getattr(cfg, method)
    exe = _resolve(ecfg.executable)
    if not exe.is_file():
        raise RuntimeError(f"{method}: executable {exe} not found: build it with bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh {method}")
    sp = sparse_and_undistort(ecfg, inputs, method)
    mvs_dir, names, ws = sp["mvs_dir"], sp["names"], sp["ws"]
    dense = ws / "acm"
    pairs, _cams = write_mvsnet_layout(mvs_dir, names, dense, ecfg.num_neighbors)
    _run_tool([exe, dense], ws / f"{method}.log", ecfg.timeout_s)
    out_name = "ACMMP" if method == "acmmp" else "ACMM"
    K_net, T_wc, _g, _o, sizes = load_dense_model(mvs_dir, names, inputs.image_paths)
    depth = np.zeros((len(names),) + sizes[0], np.float32)
    normals = np.zeros(depth.shape + (3,), np.float32)
    for k, (H, W) in enumerate(sizes):
        res = dense / out_name / f"2333_{k:08d}"
        d = read_dmb(res / "depths_geom.dmb")
        n = read_dmb(res / "normals.dmb")
        if d.shape != (H, W):
            raise RuntimeError(f"{res}: depth {d.shape[::-1]} != image {W}x{H}")
        depth[k], normals[k] = d, n
    depth, finfo = _consistent(ecfg, depth, K_net, T_wc, pairs, normals=normals,
                               min_dynamic=0.3 if method == "acmmp" else 0.0)
    return _assemble(ecfg, inputs, mvs_dir, names, sp["K_gt"], sp["T_gt"], ws, sp["sparse_info"],
                     backend_name=method, depth_maps=depth,
                     dense_info={"method": method, "executable": str(exe),
                                 "num_neighbors": ecfg.num_neighbors, "filter": finfo})


def run_acmm(cfg, inputs: BackendInputs) -> RawReconstruction:
    return _run_acm(cfg, inputs, "acmm")


def run_acmmp(cfg, inputs: BackendInputs) -> RawReconstruction:
    return _run_acm(cfg, inputs, "acmmp")


def _openmvs_bin(ocfg, tool: str) -> Path:
    base = _resolve(ocfg.bin_dir)
    for cand in (base / tool, base / "OpenMVS" / tool):
        if cand.is_file():
            return cand
    raise RuntimeError(f"openmvs: {tool} not found in {base} (bash spectra/scripts/2RunOnMufasa/Setup_mvs.sh openmvs)")


def run_openmvs(cfg, inputs: BackendInputs) -> RawReconstruction:
    ocfg = cfg.openmvs
    sp = sparse_and_undistort(ocfg, inputs, "openmvs")
    mvs_dir, names, ws = sp["mvs_dir"], sp["names"], sp["ws"]
    work = ws / "openmvs"
    work.mkdir()
    env = dict(os.environ)
    lib = _resolve(ocfg.bin_dir).parent / "lib"
    env["LD_LIBRARY_PATH"] = f"{lib}:{env.get('LD_LIBRARY_PATH', '')}"
    _run_tool([_openmvs_bin(ocfg, "InterfaceCOLMAP"), "-i", mvs_dir, "-o", work / "scene.mvs",
               "--image-folder", mvs_dir / "images", "-w", work],
              ws / "InterfaceCOLMAP.log", ocfg.timeout_s, env)
    _run_tool([_openmvs_bin(ocfg, "DensifyPointCloud"), work / "scene.mvs", "-w", work,
               "--resolution-level", str(ocfg.resolution_level),
               "--number-views", str(ocfg.number_views), *map(str, ocfg.extra_args)],
              ws / "DensifyPointCloud.log", ocfg.timeout_s, env)
    K_net, T_wc, _g, _o, sizes = load_dense_model(mvs_dir, names, inputs.image_paths)
    V = len(names)
    depth = np.zeros((V,) + sizes[0], np.float32)
    normals = np.zeros(depth.shape + (3,), np.float32)
    have_normals = True
    by_image = {}
    for p in sorted(work.glob("depth*.dmap")):
        dm = read_dmap(p)
        by_image[Path(dm["image"]).name] = dm
    if not by_image:
        raise RuntimeError(f"openmvs: no depth*.dmap in {work} (DensifyPointCloud removed them? "
                           "add the option that keeps them to openmvs.extra_args)")
    import cv2

    for k, name in enumerate(names):
        dm = by_image.get(name)
        if dm is None:
            continue
        H, W = sizes[k]
        C_cm = T_wc[k][:3, 3]
        if np.linalg.norm(dm["C"] - C_cm) > 1e-3 * max(1.0, np.linalg.norm(C_cm)):
            raise RuntimeError(f"openmvs: camera of {name} differs from COLMAP's ({dm['C']} vs {C_cm})")
        d = dm["depth"]
        if d.shape != (H, W):            # resolution-level > 0: back to the image grid
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
        depth[k] = d
        if dm["normals"] is None:
            have_normals = False
        else:
            n = dm["normals"]
            normals[k] = n if n.shape[:2] == (H, W) else cv2.resize(n, (W, H), interpolation=cv2.INTER_NEAREST)
    # neighbours for the filter: the views OpenMVS used (IDs[1:]); its IDs are
    # the scene's image indices = COLMAP's model order -> map by image name
    id_of = {}
    for name, dm in by_image.items():
        id_of[int(dm["ids"][0])] = names.index(name) if name in names else None
    pairs = []
    for k, name in enumerate(names):
        dm = by_image.get(name)
        nb = [] if dm is None else [id_of.get(int(i)) for i in dm["ids"][1:]]
        pairs.append([(j, 1.0) for j in nb if j is not None and j != k])
    depth, finfo = _consistent(ocfg, depth, K_net, T_wc, pairs,
                               normals=normals if have_normals else None)
    return _assemble(ocfg, inputs, mvs_dir, names, sp["K_gt"], sp["T_gt"], ws, sp["sparse_info"],
                     backend_name="openmvs", depth_maps=depth,
                     dense_info={"method": "openmvs", "resolution_level": ocfg.resolution_level,
                                 "number_views": ocfg.number_views, "extra_args": list(ocfg.extra_args),
                                 "filter": finfo})


__all__ = ["consistency_filter", "read_dmap", "read_dmb", "run_acmm", "run_acmmp", "run_openmvs",
           "write_mvsnet_layout"]
