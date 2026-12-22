# -*- coding: utf-8 -*-
"""Probe tip (TCP) calibration by pivoting: ``spectra calibrate probe``.

The probe is used as it is, flat tip and no printed fixture: the flat face is
held in a FIXED conical seat (a countersink) and the arm is pivoted by hand in
drag mode. With a flat face of radius r in a cone of half-angle alpha, the point
that stays still while pivoting is on the probe axis, r*tan(alpha) BEHIND the
centre of the face (towards the body). So the pivot is solved first and the face
centre is put back on the axis. With ``--jog`` (TUI: arm = controller) there is
no drag mode: the TUI's controller jogs the arm about the tip (frame cadtip =
this pivot from Probe.stl until tcp.json exists) and "save" / "quit" arrive on
stdin (□ / ○ ○):

    offset   = -r * tan(alpha)                    (along the axis, mm)
    p_face^F = p_pivot^F - offset * a^F = p_pivot^F + r*tan(alpha) * a^F

Pivot: least squares on R_k p_pivot^F + t_k = p_pivot^B over the flange poses
(R_k, t_k), stacked as [R_k  -I] [p_pivot^F; p_pivot^B] = -t_k, with the
iterative outlier rejection of hand_eye.py (median + outlier_sigma * std). Each
acquisition session is one seat placement, so every session has its own
p_pivot^B and shares p_pivot^F.

The flat face does not pivot on a perfect point: rolling on its rim moves the
pivot by about r*(1/tan(alpha) + tan(alpha))*(1 - cos(theta_max)), reported as
the residual expected from the geometry alone.

Axis a^F: the axis of the tip of Probe.stl (CAD, end_effector.cad_to_flange),
oriented from the body to the tip.

Data:
    <data_root>/probe_calibration/
        input/<YYYYmmdd_HHMMSS>/posaXXXX.txt    one folder per acquisition (session):
                                                 flange pose x,y,z mm; rx,ry,rz deg
        output/tcp.json
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import time

import numpy as np

from . import common

KEY_SAVE = (13,)            # ENTER
KEY_QUIT = (ord('q'), 27)   # q / ESC
FAIRINO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "acquisition")
MIN_POSES = 6               # fewer kept poses in a session: the session is not used
TIP_FIT_LENGTH_MM = 15.0    # CAD axis: surface of revolution fitted on this last stretch of the tip
TCP_JSON = "tcp.json"


# ---------------------------------------------------------------- geometry ---
def pivot_offset_mm(tip_radius_mm, cone_half_angle_deg):
    """Offset of the pivot from the face centre along the axis (negative = behind)."""
    return -float(tip_radius_mm) * math.tan(math.radians(float(cone_half_angle_deg)))


def expected_residual_mm(tip_radius_mm, cone_half_angle_deg, theta_max_deg):
    """Pivot motion due to the flat face alone, at the largest tilt used."""
    t = math.tan(math.radians(float(cone_half_angle_deg)))
    return float(tip_radius_mm) * (1.0 / t + t) * (1.0 - math.cos(math.radians(float(theta_max_deg))))


def tip_frame(p_face, axis):
    """T_flange_tip: origin p_face, z = axis, x = flange x projected on the face plane."""
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(ref @ z) > 0.95:          # axis along the flange x: use the flange y
        ref = np.array([0.0, 1.0, 0.0])
    x = ref - (ref @ z) * z
    x /= np.linalg.norm(x)
    return common.to_T(np.stack([x, np.cross(z, x), z], 1), p_face)


def _rotvec(R):
    """Rotation vector (rad) of a rotation matrix."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th > math.pi - 1e-6:          # ~180 deg: axis from the symmetric part
        B = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(B), 0, None))
        k *= np.sign(w + (w == 0))
        return th * k / np.linalg.norm(k)
    return th * w / (2 * math.sin(th))


def coverage(Rs, axis_F, R_cur=None):
    """Angular coverage of flange rotations Rs (base frame).

    span_x / span_y: excursion (max - min, deg) of the rotation relative to the
    mean pose about the two horizontal base axes; tilts: angle (deg) between
    the probe axis of each pose and the mean probe axis; cur_tilt: the same for
    R_cur. Spin about the probe axis does not count as tilt."""
    out = {"span_x": 0.0, "span_y": 0.0, "tilts": np.zeros(len(Rs)), "cur_tilt": None}
    if not len(Rs):
        return out
    a = np.asarray(axis_F, float)
    Rm = common.mean_rotation(list(Rs))
    am = Rm @ a
    w = np.degrees(np.array([_rotvec(R @ Rm.T) for R in Rs]))
    out["span_x"] = float(np.ptp(w[:, 0]))
    out["span_y"] = float(np.ptp(w[:, 1]))
    out["tilts"] = np.degrees(np.arccos(np.clip([(R @ a) @ am for R in Rs], -1, 1)))
    if R_cur is not None:
        out["cur_tilt"] = float(np.degrees(np.arccos(np.clip((R_cur @ a) @ am, -1, 1))))
    return out


# ------------------------------------------------------------------ solver ---
def solve_pivot(Rs, ts, session_ids):
    """Least squares p_pivot^F (shared) and p_pivot^B (one per session).

    Rows [R_k  0 .. -I .. 0] x = -t_k. Returns (pF, {session: pB}, residuals),
    residual_k = |R_k pF + t_k - pB_s| (mm)."""
    sessions = list(dict.fromkeys(session_ids))
    col = {s: 3 + 3 * i for i, s in enumerate(sessions)}
    n = len(Rs)
    A = np.zeros((3 * n, 3 + 3 * len(sessions)))
    b = np.zeros(3 * n)
    for k, (R, t, s) in enumerate(zip(Rs, ts, session_ids)):
        A[3 * k:3 * k + 3, :3] = R
        A[3 * k:3 * k + 3, col[s]:col[s] + 3] = -np.eye(3)
        b[3 * k:3 * k + 3] = -np.asarray(t, float)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    pF = x[:3]
    pB = {s: x[col[s]:col[s] + 3] for s in sessions}
    res = np.array([np.linalg.norm(R @ pF + t - pB[s]) for R, t, s in zip(Rs, ts, session_ids)])
    return pF, pB, res


def solve_with_rejection(Rs, ts, session_ids, outlier_sigma, max_iter=10):
    """solve_pivot + the iterative rejection of hand_eye.py: residuals of ALL
    poses against the solution of the kept ones, kept = residual <= median +
    outlier_sigma * std. Returns (pF, pB, residuals of all poses, mask)."""
    n = len(Rs)
    mask = np.ones(n, bool)
    sid = list(session_ids)

    def fit(m):
        idx = np.flatnonzero(m)
        pF, pB, _ = solve_pivot([Rs[i] for i in idx], [ts[i] for i in idx], [sid[i] for i in idx])
        res = np.array([np.linalg.norm(Rs[i] @ pF + ts[i] - pB[sid[i]]) if sid[i] in pB else np.inf
                        for i in range(n)])
        return pF, pB, res

    pF, pB, res = fit(mask)
    for _ in range(max_iter):
        finite = res[np.isfinite(res)]
        thr = np.median(finite) + outlier_sigma * np.std(finite)
        new = res <= thr
        if new.sum() < 4 or np.array_equal(new, mask):
            break
        mask = new
        pF, pB, res = fit(mask)
    return pF, pB, res, mask


# ----------------------------------------------------------------- CAD axis ---
def _triangles(path):
    import trimesh
    m = trimesh.load(path, process=False, force="mesh")
    return np.asarray(m.triangles, float)


def _kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def _edge_sig(T):
    e = np.stack([np.linalg.norm(T[:, 1] - T[:, 0], axis=1),
                  np.linalg.norm(T[:, 2] - T[:, 1], axis=1),
                  np.linalg.norm(T[:, 0] - T[:, 2], axis=1)], 1)
    return np.sort(e, 1)


def _locate_in(T_probe, T_asm, tol_mm=0.05):
    """(R, t) taking T_probe onto the same triangles inside T_asm (an assembly
    STL that contains the probe, exported in the CAD assembly frame), or None."""
    n = len(T_probe)
    if len(T_asm) < n:
        return None
    sa, sb = _edge_sig(T_probe), _edge_sig(T_asm)
    for k in np.flatnonzero(np.abs(sb[:len(sb) - n + 1] - sa[0]).max(1) < 1e-3):
        if np.abs(sb[k:k + n] - sa).max() > 1e-2:
            continue
        A, B = T_probe.reshape(-1, 3), T_asm[k:k + n].reshape(-1, 3)
        R, t = _kabsch(A, B)
        if np.linalg.norm(A @ R.T + t - B, axis=1).max() < tol_mm:
            return R, t
    return None


def probe_in_cad(ee, stl_dir):
    """Triangles of Probe.stl in the CAD assembly frame, and how they got there.

    Probe.stl may be exported in its own part frame: then it is located (exact
    rigid match of the same triangles) inside the meshes of the mounts that
    carry the probe, which are in the assembly frame."""
    path = os.path.join(stl_dir, "Probe.stl")
    if not os.path.isfile(path):
        raise SystemExit(f"[probe] {path} not found: the probe axis comes from the CAD.")
    T = _triangles(path)
    tip = np.asarray(ee.get("probe_tip_cad_mm"), float).ravel()[:3]
    if np.linalg.norm(T.reshape(-1, 3) - tip, axis=1).min() < 1.0:
        return T, "Probe.stl (assembly frame)"
    files = [f for m in (ee.get("mounts") or {}).values() if (m or {}).get("probe")
             for f in (m.get("meshes") or [])]
    for f in dict.fromkeys(files):
        p = os.path.join(stl_dir, str(f))
        if not os.path.isfile(p):
            continue
        hit = _locate_in(T, _triangles(p))
        if hit is not None:
            R, t = hit
            return T @ R.T + t, f"Probe.stl placed in the assembly frame through {f!r}"
    raise SystemExit("[probe] Probe.stl is not in the CAD assembly frame (it does not reach "
                     "end_effector.probe_tip_cad_mm) and it was not found in the meshes of the "
                     "probe mounts: export it in the assembly frame.")


TIP_FACE_BAND_MM = 0.1   # end face of Probe.stl: vertices this close to its farthest one


def fit_revolution_axis(T, ref_point, length_mm=TIP_FIT_LENGTH_MM, iters=20):
    """Axis of the tip of a mesh (triangles T, any frame), oriented from the
    body to the tip. Start: principal direction of the whole mesh; then the
    axis of revolution of the faces within `length_mm` of the tip end is
    fitted (normals of a surface of revolution meet its axis:
    a.(x x n) + n.c = 0, c = p x a), and the window re-taken, until stable.
    Returns (axis, point on the axis closest to ref_point, info)."""
    P = T.reshape(-1, 3)
    c0 = P.mean(0)
    _, U = np.linalg.eigh(np.cov((P - c0).T))
    a = U[:, -1] * (1 if U[:, -1] @ (ref_point - c0) >= 0 else -1)
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = np.linalg.norm(nrm, axis=1) / 2
    ok = area > 1e-9
    nrm, area, cen = nrm[ok] / (2 * area[ok, None]), area[ok], T[ok].mean(1)
    p = ref_point.copy()
    for _ in range(iters):
        s = (cen - ref_point) @ a
        sel = s >= ((P - ref_point) @ a).max() - length_mm
        x = cen[sel] - ref_point
        M = np.c_[np.cross(x, nrm[sel]), nrm[sel]] * np.sqrt(area[sel])[:, None]
        v = np.linalg.svd(M)[2][-1]
        a_new = v[:3] / np.linalg.norm(v[:3])
        c = v[3:] / np.linalg.norm(v[:3])
        a_new *= 1 if a_new @ (ref_point - c0) >= 0 else -1
        p = ref_point + np.cross(a_new, c)          # axis point closest to ref_point
        done = np.degrees(np.arccos(np.clip(a_new @ a, -1, 1))) < 1e-4
        a = a_new
        if done:
            break
    s = (P - p) @ a
    end = s.max()
    rad = np.linalg.norm((P - p) - np.outer(s, a), axis=1)
    face = s > end - 0.05
    info = {"tip_end": p + end * a,                       # where the axis leaves the mesh
            "face_radius_cad_mm": float(rad[face].max()),
            "ref_off_axis_mm": float(np.linalg.norm(np.cross(ref_point - p, a))),
            "n_faces_fitted": int(sel.sum())}
    return a, p, info


def cad_axis(ee_cfg, data_root):
    """Probe axis and CAD tip in the FLANGE frame: (axis^F, tip^F, info)."""
    from ..acquisition import end_effector
    if not ee_cfg or ee_cfg.get("probe_tip_cad_mm") is None:
        raise SystemExit("[probe] acquisition.end_effector.probe_tip_cad_mm is missing.")
    stl_dir = str(ee_cfg.get("stl_dir", "STLcomponenti"))
    stl_dir = stl_dir if os.path.isabs(stl_dir) else os.path.join(data_root, stl_dir)
    T_cad, how = probe_in_cad(ee_cfg, stl_dir)
    tip_cad = np.asarray(ee_cfg["probe_tip_cad_mm"], float).ravel()[:3]
    a, _, info = fit_revolution_axis(T_cad, tip_cad)
    C = end_effector.cad_to_flange_matrix(ee_cfg.get("cad_to_flange") or {})
    info["source"] = how
    info["tip_end_flange_mm"] = C[:3, :3] @ info.pop("tip_end") + C[:3, 3]
    # the physical end of the mesh: centre of its end face (vertices within
    # TIP_FACE_BAND_MM of the farthest one along the axis). The fitted axis
    # need not pass through it (the tip is not an exact body of revolution).
    P = T_cad.reshape(-1, 3)
    sa = (P - tip_cad) @ a
    info["tip_apex_flange_mm"] = C[:3, :3] @ P[sa > sa.max() - TIP_FACE_BAND_MM].mean(0) + C[:3, 3]
    info["apex_off_axis_mm"] = float(np.linalg.norm(np.cross(
        info["tip_apex_flange_mm"] - info["tip_end_flange_mm"], C[:3, :3] @ a)))
    return C[:3, :3] @ a, C[:3, :3] @ tip_cad + C[:3, 3], info


def stl_tip_frame(ee_cfg, data_root):
    """The probe tip from Probe.stl as a frame in the FLANGE: (T 4x4 mm, info).
    Origin: the centre of the mesh's end face (the physical end of the probe);
    +Z: the fitted tip axis; X: the flange X made orthogonal. (The calibrated one is tcp.json's T_flange_tip.)"""
    axis, cad_point, info = cad_axis(ee_cfg, data_root)
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 1.0, 0.0]) - z[1] * z
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(z, x), z]
    T[:3, 3] = np.asarray(info["tip_apex_flange_mm"], float)
    info["axis_flange"] = z
    info["cad_point_flange_mm"] = np.asarray(cad_point, float)
    return T, info


# --------------------------------------------------------------------- data ---
def list_sessions(in_dir, only=None):
    """{session: [pose files]}: one sub-folder of input/ per acquisition (posa*.txt
    directly in input/ form the session '.')."""
    out = {}
    for d in [in_dir] + sorted(glob.glob(os.path.join(in_dir, "*"))):
        if not os.path.isdir(d):
            continue
        files = sorted(glob.glob(os.path.join(d, "posa*.txt")))
        name = "." if os.path.samefile(d, in_dir) else os.path.basename(d)
        if files and (not only or name in only):
            out[name] = files
    return out


def _phase(key, text="", **info):
    try:
        from ..progress import phase
        phase(key, text, **info)
    except Exception:
        pass


def _paths(cfg):
    P = cfg["_paths"]
    return P["probe_in"], P["probe_out"]


# -------------------------------------------------------------- acquisition ---
def _draw(info_lines, warn_lines):
    import cv2 as cv
    h = 40 + 32 * (len(info_lines) + len(warn_lines))
    img = np.zeros((max(h, 200), 820, 3), np.uint8)
    y = 34
    for txt in info_lines:
        cv.putText(img, txt, (14, y), cv.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
        y += 32
    for txt in warn_lines:
        cv.putText(img, txt, (14, y), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2)
        y += 32
    return img


def _stdin_commands():
    """Commands from the TUI on stdin ("save", "quit"): a queue fed by a daemon
    thread (works on Windows too, no select on a pipe there)."""
    import queue
    import threading
    q = queue.Queue()

    def reader():
        try:
            for line in sys.stdin:
                if line.strip():
                    q.put(line.strip().lower())
        except Exception:
            pass
    threading.Thread(target=reader, daemon=True).start()
    return q


def _moving(robot):
    """The arm is moving (robot state 2 or motion queued); False if unknown."""
    try:
        p = robot.robot_state_pkg
        return int(p.robot_state) == 2 or int(p.mc_queue_len) > 0
    except Exception:
        return False


def acquire(cfg):
    """Drag mode (or, with calibration.probe.jog, the arm jogged from the TUI's
    controller); ENTER - or "save" on stdin - saves the flange pose (tool 0) of a
    pivot pose, q / ESC - or "quit" on stdin - ends."""
    import cv2 as cv
    if FAIRINO_DIR not in sys.path:
        sys.path.insert(0, FAIRINO_DIR)
    from fairino import Robot
    from .acquisition import _HubMirror

    Pc, A = cfg["probe"], cfg["acquisition"]
    order = cfg["hand_eye"]["euler_order"]
    in_dir, _ = _paths(cfg)
    try:
        axis_F, _, _ = cad_axis(cfg["_end_effector"], cfg["_paths"]["data_root"])
    except SystemExit as e:
        print(f"  [WARN] {e}\n  Tilt shown about the flange Z instead of the probe axis.")
        axis_F = np.array([0.0, 0.0, 1.0])
    target = int(Pc["n_poses"])
    min_span, max_tilt = float(Pc["min_tilt_span_deg"]), float(Pc["max_tilt_deg"])
    save_dir = os.path.join(in_dir, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_dir, exist_ok=True)

    # the shared connection (spectra/robot_link.py): the controller streams the
    # state to ONE client, so a plain Robot.RPC reads all-zero poses while the TUI
    # (robot agent / live viewer) holds it
    from .. import robot_link
    try:
        robot = robot_link.connect(A["robot_ip"], robot_module=Robot)
    except robot_link.NoRobotState as e:
        raise SystemExit(f"[probe] no robot state from {A['robot_ip']}: {e}") from None
    # jog: the TUI moves the arm (controller, rotations about the tip of the CAD),
    # this process only reads the poses; drag mode would refuse the servo motion
    jog = bool(Pc.get("jog"))
    time.sleep(0.5)
    robot.RobotEnable(1)
    robot.DragTeachSwitch(0 if jog else 1)
    cmds = _stdin_commands()
    how = ("JOG MODE: move the arm with the controller in the TUI (frame cadtip / probe: "
           "rotations pivot on the tip), □ saves the pose" if jog
           else "DRAG MODE on: move the arm by hand")

    print(f"\n[probe] {how}. Keep the flat face in the conical seat and change the "
          f"orientation.\n  output folder: {save_dir}\n  ENTER = save the pose, q/ESC = quit. "
          f"Target: {target} poses, tilts within {max_tilt:g} deg of the mean, "
          f">= {min_span:g} deg of excursion about both horizontal axes.\n")
    win = "probe pivot (ENTER = save, q/ESC = quit)"
    cv.namedWindow(win, cv.WINDOW_NORMAL)
    mirror = _HubMirror()
    mirror.status(f"probe calibration: {'jog' if jog else 'drag mode ON'}, "
                  f"{'□ / ' if jog else ''}ENTER saves a pivot pose ({target} wanted)")
    _phase("poses", f"pivot in the seat; {'□ / ' if jog else ''}ENTER saves a pose "
           f"(0/{target})", k=0, n=target, steps=["poses", "done"])
    Rs, saved = [], 0
    flash, flash_until = "", 0.0
    try:
        while True:
            res = robot.GetActualToolFlangePose(1)
            cur = res[1] if isinstance(res, tuple) and res[0] == 0 else None
            R_cur = common.pose_to_T(cur, order)[:3, :3] if cur is not None else None
            cov = coverage(Rs, axis_F, R_cur)
            info = [f"poses {saved}/{target}" + ("  - target reached, q to finish"
                                                  if saved >= target else ""),
                    f"excursion about base X {cov['span_x']:5.1f} deg, "
                    f"about base Y {cov['span_y']:5.1f} deg  (min {min_span:g})",
                    "current tilt from the mean: " + ("-" if cov["cur_tilt"] is None
                                                      else f"{cov['cur_tilt']:.1f} deg")]
            warn = []
            if cur is None:
                warn.append("flange pose NOT available")
            if saved >= 2 and min(cov["span_x"], cov["span_y"]) < min_span:
                warn.append(f"excursion below {min_span:g} deg: tilt more about "
                            + ("X" if cov["span_x"] < cov["span_y"] else "Y"))
            if cov["cur_tilt"] is not None and cov["cur_tilt"] > max_tilt:
                warn.append(f"tilt above {max_tilt:g} deg: the probe shoulder may touch the seat")
            if time.time() < flash_until:
                warn.append(flash)
            cv.imshow(win, _draw(info, warn))
            key = cv.waitKey(50) & 0xFF
            cmd = ""
            while not cmds.empty():
                cmd = cmds.get_nowait()
                if cmd == "quit":
                    break
            if (cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1 or key in KEY_QUIT
                    or cmd == "quit"):
                break
            if key not in KEY_SAVE and cmd != "save":
                continue
            if jog and _moving(robot):
                print("  [WAIT] the arm is moving: release the stick, then save -> NOT saved")
                flash, flash_until = "Arm moving: release the stick, then save", time.time() + 1.5
                continue
            if cur is None or not any(abs(v) > 1e-9 for v in cur):
                print(f"  [ERROR] flange pose read failed ({res}) -> NOT saved")
                flash, flash_until = "Pose read ERROR: NOT saved", time.time() + 1.5
                continue
            saved += 1
            tag = f"{saved:04d}"
            with open(os.path.join(save_dir, f"posa{tag}.txt"), "w", encoding="utf-8") as fp:
                fp.write(",".join(f"{v:.6f}" for v in cur))
            Rs.append(R_cur)
            print(f"  [OK] posa{tag}.txt ({saved}/{target})  flange={[round(v, 1) for v in cur]}")
            flash, flash_until = f"Saved {tag}", time.time() + 1.0
            mirror.status(f"probe calibration: saved posa{tag}.txt ({saved}/{target})")
            _phase("poses", f"saved posa{tag}.txt ({saved}/{target})", k=saved, n=target)
    except KeyboardInterrupt:
        print("\n(interrupted)")
    finally:
        print("\n[Closing] drag teach off, closing the robot connection...")
        for name, fn in (("DragTeachSwitch(0)", lambda: robot.DragTeachSwitch(0)),
                         ("CloseRPC", robot.CloseRPC)):
            try:
                fn()
            except Exception as e:
                print(f"  ({name}: {e})")
        cv.destroyAllWindows()
    if saved == 0:
        try:
            os.rmdir(save_dir)
        except OSError:
            pass
    cov = coverage(Rs, axis_F)
    print(f"[probe] {saved} poses saved in {save_dir}; excursion X {cov['span_x']:.1f} / "
          f"Y {cov['span_y']:.1f} deg, max tilt {cov['tilts'].max() if saved else 0:.1f} deg")
    _phase("done", f"{saved} poses in {save_dir}")
    return saved


# --------------------------------------------------------------- calibrate ---
def check_settings(cfg):
    """Fail before acquiring when the calibration could not run anyway."""
    if cfg["probe"].get("tip_radius_mm") is None:
        raise SystemExit("[probe] calibration.probe.tip_radius_mm is not set: measure the "
                         "radius of the flat face of the probe tip and write it in the config.")


def _load(files, order):
    Ts = [common.pose_to_T(common.read_pose(f), order) for f in files]
    return [T[:3, :3] for T in Ts], [T[:3, 3] for T in Ts]


def _face(pF, axis, offset):
    return pF - offset * axis


def calibrate(cfg):
    check_settings(cfg)
    Pc = cfg["probe"]
    order = cfg["hand_eye"]["euler_order"]
    in_dir, out_dir = _paths(cfg)
    r, alpha = float(Pc["tip_radius_mm"]), float(Pc["cone_half_angle_deg"])
    sigma = float(Pc["outlier_sigma"])
    offset = pivot_offset_mm(r, alpha)

    # ---- CAD axis and tip
    axis, tip_cad, cinfo = cad_axis(cfg["_end_effector"], cfg["_paths"]["data_root"])
    print(f"[1] CAD ({cinfo['source']}), flange frame:")
    print(f"    probe axis (body -> tip) = [{axis[0]:+.5f}, {axis[1]:+.5f}, {axis[2]:+.5f}]")
    print(f"    CAD tip (probe_tip_cad_mm) = [{tip_cad[0]:.2f}, {tip_cad[1]:.2f}, {tip_cad[2]:.2f}] mm"
          f"  ({cinfo['ref_off_axis_mm']:.2f} mm off the axis)")
    print(f"    flat face radius in the CAD {cinfo['face_radius_cad_mm']:.2f} mm, "
          f"measured (tip_radius_mm) {r:.2f} mm")
    print(f"    offset = -r*tan(alpha) = -{r:.2f}*tan({alpha:g} deg) = {offset:.3f} mm")

    # ---- poses
    sessions = list_sessions(in_dir, Pc.get("sessions") or None)
    if not sessions:
        raise SystemExit(f"[probe] no poses in {in_dir}: run `spectra calibrate probe acquire`.")
    names, sid, Rs, ts = [], [], [], []
    for s, files in sessions.items():
        if len(files) < MIN_POSES:
            print(f"    [skip] session {s}: {len(files)} poses (< {MIN_POSES})")
            continue
        R, t = _load(files, order)
        names += [f"{s}/{os.path.basename(f)}" for f in files]
        sid += [s] * len(files)
        Rs += R
        ts += t
    if not Rs:
        raise SystemExit(f"[probe] no session in {in_dir} has at least {MIN_POSES} poses.")
    used = list(dict.fromkeys(sid))
    print(f"\n[2] {len(Rs)} poses in {len(used)} session(s): {', '.join(used)}")

    # ---- joint solve (shared p_pivot^F, one p_pivot^B per session)
    pF, pB, res, mask = solve_with_rejection(Rs, ts, sid, sigma)
    kept = np.flatnonzero(mask)
    cov = coverage([Rs[i] for i in kept], axis)
    theta_max = float(cov["tilts"].max())
    exp_res = expected_residual_mm(r, alpha, theta_max)
    rms, rmax = float(np.sqrt(np.mean(res[kept] ** 2))), float(res[kept].max())
    p_face = _face(pF, axis, offset)
    T_ft = tip_frame(p_face, axis)
    diff = p_face - tip_cad
    d_ax = float(diff @ axis)
    d_rad = float(np.linalg.norm(diff - d_ax * axis))

    print(f"\n[3] Pivot: {len(kept)} poses kept, {len(Rs) - len(kept)} discarded "
          f"(median + {sigma:g}*std)")
    for i in np.flatnonzero(~mask):
        print(f"    discarded {names[i]}  residual {res[i]:.3f} mm")
    print(f"    p_pivot^F = [{pF[0]:.3f}, {pF[1]:.3f}, {pF[2]:.3f}] mm")
    for s in used:
        print(f"    p_pivot^B [{s}] = [{pB[s][0]:.2f}, {pB[s][1]:.2f}, {pB[s][2]:.2f}] mm")
    print(f"    residual RMS {rms:.3f} mm, max {rmax:.3f} mm; expected from the flat face "
          f"alone {exp_res:.3f} mm (theta_max {theta_max:.1f} deg)")
    print(f"    excursion about base X {cov['span_x']:.1f} deg, Y {cov['span_y']:.1f} deg")
    warnings = []
    if min(cov["span_x"], cov["span_y"]) < float(Pc["min_tilt_span_deg"]):
        warnings.append(f"excursion below calibration.probe.min_tilt_span_deg "
                        f"({Pc['min_tilt_span_deg']:g} deg): the pivot is weakly constrained")
    if theta_max > float(Pc["max_tilt_deg"]):
        warnings.append(f"tilt up to {theta_max:.1f} deg, above calibration.probe.max_tilt_deg "
                        f"({Pc['max_tilt_deg']:g}): check that the shoulder did not touch the seat")
    if rms > 3 * max(exp_res, 0.05):
        warnings.append(f"residual RMS {rms:.3f} mm is well above the {exp_res:.3f} mm expected "
                        "from the flat face: the face slipped in the seat, or r / alpha are wrong")

    print(f"\n[4] Face centre p_face^F = p_pivot^F + r*tan(alpha)*a = "
          f"[{p_face[0]:.3f}, {p_face[1]:.3f}, {p_face[2]:.3f}] mm")
    print(f"    vs CAD tip: {np.linalg.norm(diff):.2f} mm (along the axis {d_ax:+.2f}, "
          f"radial {d_rad:.2f})")
    if np.linalg.norm(diff) > float(Pc["max_cad_diff_mm"]):
        warnings.append(f"p_face is {np.linalg.norm(diff):.2f} mm from the CAD tip "
                        f"(> calibration.probe.max_cad_diff_mm = {Pc['max_cad_diff_mm']:g})")

    # ---- each session on its own: dispersion of p_face
    per = {}
    if len(used) > 1:
        for s in used:
            idx = [i for i, x in enumerate(sid) if x == s]
            pFs, _, rs, ms = solve_with_rejection([Rs[i] for i in idx], [ts[i] for i in idx],
                                                  [s] * len(idx), sigma)
            per[s] = {"p_face_mm": _face(pFs, axis, offset).tolist(),
                      "n_kept": int(ms.sum()), "n_poses": len(idx),
                      "residual_rms_mm": float(np.sqrt(np.mean(rs[ms] ** 2)))}
        F = np.array([v["p_face_mm"] for v in per.values()])
        disp = {"std_mm": F.std(0, ddof=1).tolist(),
                "max_from_mean_mm": float(np.linalg.norm(F - F.mean(0), axis=1).max())}
        print(f"\n[5] Dispersion of p_face over {len(used)} calibrations: std "
              f"[{disp['std_mm'][0]:.3f}, {disp['std_mm'][1]:.3f}, {disp['std_mm'][2]:.3f}] mm, "
              f"max from the mean {disp['max_from_mean_mm']:.3f} mm")
        for s, v in per.items():
            p = v["p_face_mm"]
            print(f"    {s}: [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}] mm, "
                  f"{v['n_kept']}/{v['n_poses']} kept, RMS {v['residual_rms_mm']:.3f} mm")
    else:
        disp = None

    out = {
        "p_face_flange_mm": p_face.tolist(),
        "axis_flange": axis.tolist(),
        "T_flange_tip": T_ft.tolist(),
        "p_pivot_flange_mm": pF.tolist(),
        "p_pivot_base_mm": {s: v.tolist() for s, v in pB.items()},
        "tip_radius_mm": r,
        "cone_half_angle_deg": alpha,
        "offset_mm": offset,
        "residual_rms_mm": rms,
        "residual_max_mm": rmax,
        "residual_expected_mm": exp_res,
        "outlier_sigma": sigma,
        "poses_kept": [names[i] for i in kept],
        "poses_discarded": [{"pose": names[i], "residual_mm": float(res[i])}
                            for i in np.flatnonzero(~mask)],
        "tilt_span_deg": {"x": cov["span_x"], "y": cov["span_y"]},
        "tilt_max_deg": theta_max,
        "cad": {"tip_flange_mm": tip_cad.tolist(),
                "tip_end_on_axis_flange_mm": cinfo["tip_end_flange_mm"].tolist(),
                "face_radius_mm": cinfo["face_radius_cad_mm"],
                "diff_mm": float(np.linalg.norm(diff)),
                "diff_axial_mm": d_ax, "diff_radial_mm": d_rad,
                "source": cinfo["source"]},
        "sessions": per or None,
        "dispersion": disp,
        "warnings": warnings,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path = os.path.join(out_dir, TCP_JSON)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for w in warnings:
        print(f"  [WARN] {w}")
    print(f"\n[probe] written {path}")
    return out
