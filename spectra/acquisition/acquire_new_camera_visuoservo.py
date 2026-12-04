#!/usr/bin/env python3
# =============================================================================
#  acquire_servo.py  —  acquisizione layered + visual servoing continuo
# -----------------------------------------------------------------------------
#  Combina l'architettura di acquire_2.py (GC1020C/RealSense, pose generate
#  dai layer YAML, salvataggio dataset 1:1 per Vision in DATA/input_vision/)
#  con il visual servoing continuo di visuo_servoing3.py + servo_support3.py:
#    1. Mappa persistente degli ArUco (persistent_target) e centroide del
#       provino come media dei centri dei marker rilevati.
#    2. Durante ogni trasferimento (ServoJ continuo a ~62.5 Hz / 16 ms),
#       la camera punta costantemente al centroide del provino tramite
#       traiettoria look-at + feedback ottico IBVS (pointing_increment).
#    3. Quando il robot si ferma alla posa di scatto, si allinea all'asse
#       ottico e ridetecta con cv.aruco.ArucoDetector almeno 3 ArUco interi
#       nei margini; se mancano, ruota l'inquadratura attorno all'asse ottico
#       (±5°, ±10°, ±15°, ±20°) guidato dalla mappa e riprova lo scatto.
#    4. Salva il dataset completo (rgb/img_NNNN.png, poses/pose_NNNN.txt,
#       camera_parameters/, manifest.json, SHA256SUMS).
# =============================================================================
import argparse
from collections import OrderedDict, deque
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import sys
import threading
import time
import xmlrpc.client
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))              # spectra/acquisition
REPO_ROOT = os.path.dirname(os.path.dirname(ROOT))             # SpectraBreast-Full
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "configs", "default.yaml")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cameras import calibration_dir_name, open_camera, resolve_camera_cfg

# Importa la matematica e lo streaming real-time da servo_support3 (o servo_support)
from servo_support import (
    NominalPath,
    Packet,
    PacketBuffer,
    Quintic,
    StreamFault,
    pointing_increment,
    rotation_exp,
    send_packets,
)


# -----------------------------------------------------------------------------
#  Parametri visual servoing & controllo qualità foto
# -----------------------------------------------------------------------------
MIN_ARUCO_VISIBILI = 3
MARGINE_MARKER_PX = 40.0
FRAME_CONSECUTIVI_OK = 3
PERIOD = 0.016          # 16 ms (compatibile con servo_support3.py)
CHUNK_SAMPLES = 10      # 160 ms per blocco pianificato
MAX_QUEUE = 20
VISION_MAX_AGE = 0.4    # s
PACKET_MAX_AGE = 0.8    # s
VELOCITY = 6.0          # deg/s
ACCELERATION = 10.0     # deg/s^2
JERK = 100.0            # deg/s^3
CAMERA_SPEED = 15.0     # mm/s
CORRECTION_RATE = 0.15  # deg/s
MAX_POINTING_ANGLE_DEG = 8.0
MAX_CORRECTION_ANGLE_DEG = 3.0
SETTLING_TIMEOUT_S = 30.0
CENTER_TOL_PX = 5.0     # tolleranza allineamento centroide sull'asse ottico allo scatto


class PhotoRejected(StreamFault):
    """Foto non ancora valida: consente tentativi limitati di correzione."""
    pass


# -----------------------------------------------------------------------------
#  Matematica di base e convenzioni Euler (da acquire_2.py)
# -----------------------------------------------------------------------------
def _Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def _euler_to_R(rx, ry, rz, order):
    rx, ry, rz = map(math.radians, (rx, ry, rz))
    if order == "XYZ":
        return _Rx(rx) @ _Ry(ry) @ _Rz(rz)
    elif order == "ZYX":
        return _Rz(rz) @ _Ry(ry) @ _Rx(rx)
    raise ValueError(order)


def _R_to_euler(R, order):
    if order == "XYZ":
        ry = math.asin(max(-1.0, min(1.0, R[0, 2])))
        if abs(R[0, 2]) < 0.999999:
            rx = math.atan2(-R[1, 2], R[2, 2])
            rz = math.atan2(-R[0, 1], R[0, 0])
        else:
            rx = math.atan2(R[2, 1], R[1, 1])
            rz = 0.0
    elif order == "ZYX":
        ry = math.asin(max(-1.0, min(1.0, -R[2, 0])))
        if abs(R[2, 0]) < 0.999999:
            rz = math.atan2(R[1, 0], R[0, 0])
            rx = math.atan2(R[2, 1], R[2, 2])
        else:
            rz = 0.0
            rx = math.atan2(-R[1, 2], R[1, 1])
    else:
        raise ValueError(order)
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


_EULER = None


def pose_to_T(pose):
    T = np.eye(4)
    T[:3, :3] = _euler_to_R(pose[3], pose[4], pose[5], _EULER)
    T[:3, 3] = pose[:3]
    return T


def T_to_pose(T):
    rx, ry, rz = _R_to_euler(T[:3, :3], _EULER)
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), rx, ry, rz]


def _cam_pose_xyzrpy_m_rad(T):
    roll, pitch, yaw = _R_to_euler(T[:3, :3], "ZYX")
    return (
        float(T[0, 3]) / 1000.0,
        float(T[1, 3]) / 1000.0,
        float(T[2, 3]) / 1000.0,
        math.radians(roll),
        math.radians(pitch),
        math.radians(yaw),
    )


def look_at_R(cam_pos, target, roll_deg=0.0):
    z = np.asarray(target, float) - np.asarray(cam_pos, float)
    z = z / (np.linalg.norm(z) + 1e-12)
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(z @ world_up)) > 0.95:
        world_up = np.array([0.0, 1.0, 0.0])
    x = np.cross(world_up, z)
    x = x / (np.linalg.norm(x) + 1e-12)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    if abs(roll_deg) > 1e-9:
        R = R @ _Rz(math.radians(roll_deg))
    return R


def look_at_T(position, center, reference_y):
    """Matrice 4x4 camera->base con asse ottico +Z puntato verso `center`."""
    z = np.asarray(center, float) - np.asarray(position, float)
    if np.linalg.norm(z) < 50.0:
        raise RuntimeError("Camera a meno di 50 mm dal centro")
    z = z / np.linalg.norm(z)
    x = np.cross(reference_y, z)
    if np.linalg.norm(x) < 0.1:
        world_up = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
        x = np.cross(world_up, z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    T[:3, 3] = position
    return T


def _pair(r):
    if isinstance(r, (list, tuple)) and len(r) == 2:
        return r[0], r[1]
    return (r if isinstance(r, int) else -1), None


def check(code, name):
    if code != 0:
        raise RuntimeError(f"{name}: codice {code}")


def read_value(reply, name):
    if not isinstance(reply, (tuple, list)) or len(reply) != 2:
        raise RuntimeError(f"{name}: risposta SDK inattesa: {reply!r}")
    err, result = reply
    check(err, name)
    if result is None:
        raise RuntimeError(f"{name}: valore assente")
    return result


def valid_joints(q):
    return q is not None and np.asarray(q).shape == (6,) and np.isfinite(q).all()


# -----------------------------------------------------------------------------
#  RobotIO & canale cinematico separato (da visuo_servoing3.py)
# -----------------------------------------------------------------------------
class RobotIO:
    def __init__(self, ip):
        from fairino import Robot
        print(f"[robot] connecting to {ip} ...")
        self.rpc = Robot.RPC(ip)
        if not Robot.RPC.is_connect:
            raise StreamFault("Connessione principale al robot non riuscita")
        self._Robot = Robot

    def reset_errors(self):
        try:
            self.rpc.ResetAllError()
        except Exception as e:
            print(f"[robot] ResetAllError failed: {e}")

    def safety_code(self):
        try:
            return int(self.rpc.GetSafetyCode())
        except Exception:
            return -1

    def get_joints(self):
        err, j = _pair(self.rpc.GetActualJointPosDegree(0))
        return list(j) if err == 0 and j is not None else None

    def get_tcp_pose(self):
        r = self.rpc.GetActualTCPPose(0)
        if isinstance(r, (list, tuple)) and len(r) == 2 and r[0] == 0:
            return list(r[1])
        return None

    def get_flange_pose(self):
        r = self.rpc.GetActualToolFlangePose(0)
        if isinstance(r, (list, tuple)) and len(r) == 2 and r[0] == 0:
            return list(r[1])
        return None

    def forward_kin(self, joints):
        err, pose = _pair(self.rpc.GetForwardKin(list(map(float, joints))))
        return list(pose) if err == 0 and pose is not None else None

    def inverse_kin_near(self, flange, previous):
        method = getattr(self.rpc, "GetInverseKinRef", None)
        if callable(method):
            reply = method(0, list(map(float, flange)), list(map(float, previous)))
        else:
            reply = self.rpc.GetInverseKin(0, list(map(float, flange)), -1)
        q = read_value(reply, "Cinematica inversa")
        if not valid_joints(q):
            raise RuntimeError("Cinematica inversa: sei giunti finiti richiesti")
        return list(map(float, q))

    def move_j(self, joint_pos, tool, user, vel, desc_pose=None):
        dp = list(map(float, desc_pose)) if desc_pose is not None else [0.0] * 6
        return self.rpc.MoveJ(
            list(map(float, joint_pos)), int(tool), int(user), desc_pos=dp, vel=float(vel)
        )

    def enable_backstop(self, cfg):
        c = cfg.get("collision") or {}
        if not c.get("native_backstop", True):
            raise RuntimeError("collision.native_backstop deve essere true")
        check(self.rpc.SetCollisionDetectionMethod(0, 0), "Metodo anticollisione")
        check(
            self.rpc.SetAnticollision(0, list(map(float, c.get("native_level", [5] * 6))), 0),
            "Livello anticollisione",
        )
        check(
            self.rpc.SetCollisionStrategy(int(c.get("native_strategy", 2))),
            "Strategia anticollisione",
        )

    def assert_ready(self):
        codes = read_value(self.rpc.GetRobotErrorCode(), "Allarmi robot")
        if not isinstance(codes, (list, tuple)) or any(x != 0 for x in codes):
            raise RuntimeError(f"Allarmi robot: {codes}")
        check(self.safety_code(), "Stato sicurezza")

    def done(self):
        state = read_value(self.rpc.GetRobotMotionDone(), "Fine movimento")
        if state not in (0, 1):
            raise RuntimeError(f"Stato movimento inatteso: {state}")
        return state == 1

    def close(self):
        try:
            self.rpc.CloseRPC()
        except Exception:
            pass


def create_planner(sender, ip, timeout=2.0):
    """Canale cinematico separato via XML-RPC senza aprire un secondo CNDE."""
    lock = threading.Lock()
    closed = False
    if getattr(sender.rpc, "MTLS_ENABLE", False):
        raise StreamFault("Planner XML-RPC: mTLS non supportato da questo adattatore")

    def assert_ready():
        if closed:
            raise StreamFault("Canale cinematico chiuso")
        rpc = sender.rpc
        if not getattr(type(rpc), "is_connect", False):
            raise StreamFault("Connessione SDK principale non disponibile")
        if getattr(rpc, "reconnect_flag", False):
            raise StreamFault("SDK principale in riconnessione")
        status = getattr(rpc, "_com_err_flag", None)
        if status is not None and status[0] != 0:
            raise StreamFault(f"CNDE principale non disponibile: codice {status[0]}")
        sender.assert_ready()

    assert_ready()
    transport = xmlrpc.client.Transport()
    original_make_connection = transport.make_connection

    def make_connection(host):
        connection = original_make_connection(host)
        connection.timeout = float(timeout)
        return connection

    transport.make_connection = make_connection
    client = xmlrpc.client.ServerProxy(f"http://{ip}:20003", transport=transport)

    def six(method, *args):
        assert_ready()
        try:
            with lock:
                reply = getattr(client, method)(*args)
        except Exception as exc:
            raise StreamFault(f"Canale cinematico {method}: {exc}") from exc
        assert_ready()
        if not isinstance(reply, (tuple, list)) or not reply:
            raise StreamFault(f"{method}: risposta inattesa {reply!r}")
        check(reply[0], method)
        if len(reply) == 7:
            values = reply[1:]
        elif len(reply) == 2:
            values = reply[1]
        else:
            raise StreamFault(f"{method}: formato risposta inatteso {reply!r}")
        if not valid_joints(values):
            raise StreamFault(f"{method}: richiesti sei valori finiti")
        return list(map(float, values))

    last_robot_stamp = None
    last_change = None

    def get_joints():
        nonlocal last_robot_stamp, last_change
        assert_ready()

        def read_snapshot():
            state = sender.rpc.robot_state_pkg
            if state is None:
                raise StreamFault("Stato CNDE non disponibile")

            def robot_stamp():
                return (
                    int(state.year),
                    int(state.mouth),
                    int(state.day),
                    int(state.hour),
                    int(state.minute),
                    int(state.second),
                    int(state.millisecond),
                )

            for _ in range(3):
                before = robot_stamp()
                joints = [float(v) for v in state.jt_cur_pos]
                after = robot_stamp()
                if before == after:
                    if not valid_joints(joints):
                        raise StreamFault("Giunti CNDE non validi")
                    return after, joints
            raise StreamFault("Lettura CNDE instabile")

        stamp, joints = read_snapshot()
        now = time.perf_counter()
        if last_robot_stamp is None:
            initial_stamp = stamp
            deadline = now + 0.5
            while stamp == initial_stamp:
                if time.perf_counter() >= deadline:
                    raise StreamFault("CNDE: nessun aggiornamento osservato entro 500 ms")
                time.sleep(0.001)
                assert_ready()
                stamp, joints = read_snapshot()
            last_robot_stamp = stamp
            last_change = time.perf_counter()
        elif stamp != last_robot_stamp:
            last_robot_stamp = stamp
            last_change = now
        elif now - last_change > 0.5:
            raise StreamFault("CNDE: tempo robot invariato da oltre 500 ms")
        return joints

    def forward_kin(joints):
        return six("GetForwardKin", list(map(float, joints)))

    def inverse_kin_near(flange, previous):
        return six("GetInverseKinRef", 0, list(map(float, flange)), list(map(float, previous)))

    def close():
        nonlocal closed
        with lock:
            if not closed:
                transport.close()
                closed = True

    return SimpleNamespace(
        get_joints=get_joints,
        forward_kin=forward_kin,
        inverse_kin_near=inverse_kin_near,
        assert_ready=assert_ready,
        close=close,
    )


def detect_euler_convention(robot):
    global _EULER
    joints = robot.get_joints()
    if joints is None:
        raise SystemExit("[euler] cannot read the joints.")
    fk = robot.forward_kin(joints)
    if fk is None:
        raise SystemExit("[euler] GetForwardKin failed.")
    rx, ry, rz = fk[3], fk[4], fk[5]
    resid = {}
    for order in ("XYZ", "ZYX"):
        R = _euler_to_R(rx, ry, rz, order)
        back = _R_to_euler(R, order)
        d = max(abs(((a - b + 180) % 360) - 180) for a, b in zip((rx, ry, rz), back))
        resid[order] = d
    order = min(resid, key=resid.get)
    _EULER = order
    print(f"[euler] chosen convention = {order} (XYZ={resid['XYZ']:.3f} ZYX={resid['ZYX']:.3f} deg)")
    return order


# -----------------------------------------------------------------------------
#  Intrinseche, Hand-Eye & ArUco
# -----------------------------------------------------------------------------
def load_intrinsics(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    def _as_K(mat):
        arr = np.array(mat, float)
        if arr.shape == (9,):
            arr = arr.reshape(3, 3)
        if arr.shape != (3, 3):
            raise ValueError(f"intrinsics matrix with unexpected shape {arr.shape}")
        return arr

    matrix_keys = ["camera_matrix", "K", "mtx", "intrinsic_matrix", "cameraMatrix"]
    dist_keys = ["dist_coeffs", "distortion", "D", "dist", "distCoeffs"]

    for mk in matrix_keys:
        if mk in d:
            K = _as_K(d[mk])
            D = None
            for dk in dist_keys:
                if dk in d:
                    D = np.array(d[dk], float).ravel()
                    break
            if D is None:
                D = np.zeros(5)
            return K, D

    if all(k in d for k in ("fx", "fy", "cx", "cy")):
        K = np.array([[d["fx"], 0, d["cx"]], [0, d["fy"], d["cy"]], [0, 0, 1]], float)
        D = np.array([d.get(k, 0.0) for k in ("k1", "k2", "p1", "p2", "k3")], float)
        return K, D

    raise SystemExit(f"[intrinsics] No known schema found in {path}. Keys: {sorted(d.keys())}")


def resolve_intrinsics(cfg, cam):
    cam_cfg = cfg["camera"]
    kind = cam_cfg["type"]
    override = cam_cfg.get("intrinsics")
    factory = cam.factory_intrinsics()

    if factory is not None:
        K_f, D_f, model = factory
        if not override:
            K, D = K_f, D_f
            src = {"source": f"{kind}_factory", "model": model, "width": cam.w, "height": cam.h}
        else:
            p = os.path.abspath(str(override))
            K, D = load_intrinsics(p)
            src = {"source": "override", "path": p, "width": cam.w, "height": cam.h}
    else:
        if override:
            intr_path = os.path.abspath(str(override))
            source_tag = "override"
        else:
            # Cerca prima in output/calibration/intrinsics_opencv.json, poi output/intrinsics/
            cand1 = os.path.join(cfg["_calib_dir"], "output", "calibration", "intrinsics_opencv.json")
            cand2 = os.path.join(cfg["_calib_dir"], "output", "intrinsics", "intrinsics_opencv.json")
            intr_path = cand1 if os.path.isfile(cand1) else cand2
            source_tag = f"{kind}_calibrated"
            if not os.path.isfile(intr_path):
                raise SystemExit(
                    f"[intrinsics] {kind} has no factory intrinsics and neither {cand1} nor {cand2} exists."
                )
        K, D = load_intrinsics(intr_path)
        if not (0.0 < K[0, 2] < cam.w and 0.0 < K[1, 2] < cam.h):
            raise SystemExit(
                f"[intrinsics] principal point ({K[0,2]:.1f}, {K[1,2]:.1f}) outside {cam.w}x{cam.h}."
            )
        src = {"source": source_tag, "path": intr_path, "width": cam.w, "height": cam.h}

    src["K"] = np.asarray(K, float).tolist()
    src["D"] = np.asarray(D, float).ravel().tolist()
    cfg["_intrinsics_source"] = src
    print(
        f"[intrinsics] {src['source']}: fx={K[0,0]:.2f} fy={K[1,1]:.2f} "
        f"cx={K[0,2]:.2f} cy={K[1,2]:.2f}"
    )
    return K, D


def load_T_cam2gripper(cfg):
    T = (cfg.get("hand_eye") or {}).get("T_cam2gripper")
    if T is None:
        path = os.path.join(cfg["_calib_dir"], "output", "calibration", "cam2gripper.txt")
        if not os.path.isfile(path):
            raise SystemExit(f"[hand-eye] {path} not found.")
        T, src = np.loadtxt(path), path
    else:
        src = "acquisition.hand_eye.T_cam2gripper"
    T = np.array(T, float)
    if T.shape != (4, 4):
        raise SystemExit(f"[hand-eye] T_cam2gripper must be 4x4 ({src}).")
    print(f"[hand-eye] {src}: t(mm) = {np.round(T[:3,3],2).tolist()}")
    return T


def make_aruco_detector(cfg):
    if not hasattr(cv.aruco, "ArucoDetector"):
        raise RuntimeError("Serve OpenCV con cv.aruco.ArucoDetector")
    dict_name = cfg["aruco"]["dictionary"]
    dictionary = cv.aruco.getPredefinedDictionary(getattr(cv.aruco, dict_name))
    params = cv.aruco.DetectorParameters()
    return cv.aruco.ArucoDetector(dictionary, params)


def corners_inside(corners, width, height, margin=MARGINE_MARKER_PX):
    """True solo se tutti i QUATTRO vertici sono finiti e dentro i margini."""
    p = np.asarray(corners, float)
    return bool(
        p.shape == (4, 2)
        and np.isfinite(p).all()
        and np.all(p[:, 0] >= margin)
        and np.all(p[:, 0] < width - margin)
        and np.all(p[:, 1] >= margin)
        and np.all(p[:, 1] < height - margin)
    )


def detect_complete_markers(frame, cfg, detector=None):
    """Rileva nel frame reale solo ArUco interi con tutti e 4 i vertici nei margini."""
    detector = make_aruco_detector(cfg) if detector is None else detector
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    corners, ids, _ = detector.detectMarkers(gray)
    labels = [] if ids is None else np.asarray(ids).reshape(-1).tolist()
    if len(labels) != len(set(labels)):
        raise RuntimeError("ID ArUco duplicati nel frame")
    h, w = gray.shape[:2]
    margin = float((cfg.get("visibility") or {}).get("margin_px", MARGINE_MARKER_PX))
    return {
        int(i): np.asarray(c, float).reshape(4, 2)
        for c, i in zip(corners, labels)
        if corners_inside(np.asarray(c).reshape(4, 2), w, h, margin=margin)
    }


def _marker_object_points(L):
    h = L / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def camera_T_base(robot, T_cam2gripper):
    joints = robot.get_joints()
    if joints is None:
        return None, None
    fk = robot.forward_kin(joints)
    if fk is None:
        return None, None
    return pose_to_T(fk) @ T_cam2gripper, joints


def cam_points_to_base(pts_cam_mm, T_cam2base):
    P = np.asarray(pts_cam_mm, float).reshape(-1, 3)
    Ph = np.hstack([P, np.ones((len(P), 1))])
    return (T_cam2base @ Ph.T).T[:, :3]


def base_points_to_cam(pts_base_mm, T_cam2base):
    P = np.asarray(pts_base_mm, float).reshape(-1, 3)
    Ph = np.hstack([P, np.ones((len(P), 1))])
    return (np.linalg.inv(T_cam2base) @ Ph.T).T[:, :3]


def gripper_pose_from_camera_T(T_cam2base, T_cam2gripper):
    T_f2b = T_cam2base @ np.linalg.inv(T_cam2gripper)
    return T_to_pose(T_f2b)


def checked_camera(robot, cfg):
    q = robot.get_joints()
    if not valid_joints(q):
        raise RuntimeError("Lettura giunti non valida")
    fk = robot.forward_kin(q)
    if not valid_joints(fk):
        raise RuntimeError("FK nativa non valida")
    return pose_to_T(fk) @ cfg["_handeye"], list(map(float, q))


# -----------------------------------------------------------------------------
#  Mappa persistente dei marker ArUco e centroide del provino (da visuo_servoing3)
# -----------------------------------------------------------------------------
def persistent_target(robot, bridge, cfg, H, K, D):
    """Crea la mappa 3D dei marker ArUco nel frame base del robot e calcola il
    centroide del provino come media dei centri 3D degli ArUco rilevati."""
    path = Path(cfg["_map_file"]).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_file():
        raise RuntimeError("Esiste già una cartella col nome del file mappa")
    if path.exists():
        path.unlink()

    detector = make_aruco_detector(cfg)
    size = float(cfg["aruco"]["marker_length_mm"])
    obj = _marker_object_points(size).astype(np.float64)
    n_frames = int(cfg.get("target", {}).get("n_bootstrap_frames", 10))
    min_obs = max(3, int(math.ceil(0.7 * n_frames)))

    q0 = np.asarray(robot.get_joints(), float)
    if not valid_joints(q0):
        raise RuntimeError("Giunti iniziali non validi")
    T_c2b = pose_to_T(robot.forward_kin(q0.tolist())) @ H

    samples = {}
    normals_samples = {}
    allowed = set(cfg.get("marker_ids") or [])

    for _ in range(n_frames):
        if not robot.done() or np.max(np.abs(np.asarray(robot.get_joints()) - q0)) > 0.05:
            raise RuntimeError("Robot mosso durante la creazione della mappa ArUco")
        frame = bridge.grab(n_avg=1)
        detections = detect_complete_markers(frame, cfg, detector)
        for i, pixels in detections.items():
            if allowed and i not in allowed:
                continue
            ok, r, t = cv.solvePnP(obj, pixels, K, D, flags=cv.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            R_m = cv.Rodrigues(r)[0]
            pc = (R_m @ obj.T).T + t.reshape(3)
            if not np.isfinite(pc).all() or np.any(pc[:, 2] <= 0):
                continue
            samples.setdefault(str(i), []).append((T_c2b[:3, :3] @ pc.T).T + T_c2b[:3, 3])
            normals_samples.setdefault(str(i), []).append(T_c2b[:3, :3] @ (R_m @ np.array([0.0, 0.0, 1.0])))

    if not robot.done() or np.max(np.abs(np.asarray(robot.get_joints()) - q0)) > 0.05:
        raise RuntimeError("Robot mosso durante la creazione della mappa ArUco")

    markers = {}
    normals_base = []
    for i, values in samples.items():
        if len(values) < min_obs:
            continue
        markers[i] = np.median(np.asarray(values, float), axis=0).tolist()
        normals_base.append(np.median(np.asarray(normals_samples[i], float), axis=0))

    if len(markers) < MIN_ARUCO_VISIBILI:
        raise RuntimeError(
            f"Mappatura: rilevati solo {len(markers)} ArUco validi (minimo {MIN_ARUCO_VISIBILI})."
        )
    if allowed and not allowed.issubset(set(map(int, markers))):
        raise RuntimeError("Non sono stati mappati tutti gli ID richiesti con --marker-ids")

    centers = {i: np.mean(p, axis=0).tolist() for i, p in markers.items()}
    centroid = np.mean(list(centers.values()), axis=0)
    corners_base = np.vstack([np.asarray(p, float) for p in markers.values()])

    up = np.mean(normals_base, axis=0) if normals_base else np.array([0.0, 0.0, 1.0])
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 0.0, 1.0])
    up = up / np.linalg.norm(up)
    if np.dot(up, T_c2b[:3, 3] - centroid) < 0:
        up = -up

    data = {
        "schema": 2,
        "units": "mm",
        "frame": "robot_base",
        "markers": markers,
        "centers_base_mm": centers,
        "centroid_base_mm": centroid.tolist(),
        "up_base": up.tolist(),
        "marker_count": len(markers),
        "marker_ids": sorted(map(int, markers)),
        "observations_per_id": {i: len(samples[i]) for i in markers},
        "calibration": {
            "K": K.tolist(),
            "D": D.tolist(),
            "handeye": H.tolist(),
            "marker_size_mm": size,
        },
    }
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)

    cfg["_map_snapshot"] = data
    print(
        f"[map] creata mappa con {len(markers)} ArUco -> centroide provino (mm) = "
        f"{np.round(centroid, 1).tolist()}"
    )
    return {
        "centroid": centroid,
        "up": up,
        "corners_base": corners_base,
        "cam_pos": T_c2b[:3, 3],
        "centers_by_id": {int(k): np.asarray(v, float) for k, v in centers.items()},
    }


# -----------------------------------------------------------------------------
#  Generazione pose dai layer YAML (da acquire_2.py)
# -----------------------------------------------------------------------------
def _orthonormal_basis(up):
    up = up / (np.linalg.norm(up) + 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, up)
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(up, u)
    return u, v


def _surface_coverage(surf_pts_base, T_c2b, K, D, W, H, margin):
    P = np.asarray(surf_pts_base, float).reshape(-1, 3)
    if len(P) == 0:
        return 1.0
    pts_cam = base_points_to_cam(P, T_c2b)
    vis = 0
    for p in pts_cam:
        if p[2] <= 1.0:
            continue
        uv, _ = cv.projectPoints(p.reshape(1, 3), np.zeros(3), np.zeros(3), K, D)
        uu, vv = uv.reshape(2)
        if margin <= uu <= W - margin and margin <= vv <= H - margin:
            vis += 1
    return vis / len(P)


def _evaluate_pose(
    centroid, up, u, v, az, tilt, dist, roll, robot, T_c2g, K, D, W, H,
    margin, gimbal_margin, surf_pts=None, min_cov=0.0, q_ref=None, ik_config=-1,
):
    direction = math.cos(tilt) * up + math.sin(tilt) * (math.cos(az) * u + math.sin(az) * v)
    cam_pos = centroid + dist * direction
    R = look_at_R(cam_pos, centroid, roll)
    T_c2b = np.eye(4)
    T_c2b[:3, :3] = R
    T_c2b[:3, 3] = cam_pos
    p_cam = base_points_to_cam(centroid, T_c2b)[0]
    if p_cam[2] <= 1.0:
        return None, "vis"
    uv, _ = cv.projectPoints(p_cam.reshape(1, 3), np.zeros(3), np.zeros(3), K, D)
    uu, vv = uv.reshape(2)
    if not (margin <= uu <= W - margin and margin <= vv <= H - margin):
        return None, "vis"
    if surf_pts is not None and min_cov > 0.0:
        cov = _surface_coverage(surf_pts, T_c2b, K, D, W, H, margin)
        if cov < min_cov:
            return None, "cov"
    flange = gripper_pose_from_camera_T(T_c2b, T_c2g)
    if abs(abs(flange[4]) - 90.0) < gimbal_margin:
        return None, "gimbal"
    try:
        if q_ref is not None:
            joints_sol = robot.inverse_kin_near(flange, q_ref)
        else:
            err, joints_sol = _pair(
                robot.rpc.GetInverseKin(0, list(map(float, flange)), int(ik_config))
            )
            if err != 0 or joints_sol is None:
                return None, "ik"
    except Exception:
        return None, "ik"
    return {
        "flange": flange,
        "joints": list(map(float, joints_sol)),
        "cam_T_base": T_c2b.copy(),
        "view": [az, tilt, dist, roll],
    }, None


def _ik_retry_candidates(az, tilt, dist, roll, r):
    roll_step = float(r.get("roll_step_deg", 15.0))
    az_step = math.radians(float(r.get("az_step_deg", 4.0)))
    tilt_step = math.radians(float(r.get("tilt_step_deg", 4.0)))
    dfrac = float(r.get("dist_frac", 0.06))
    max_att = int(r.get("max_attempts", 24))
    cands = []
    for k in range(1, 7):
        for s in (+1, -1):
            cands.append((az, tilt, dist, roll + s * k * roll_step))
    for daz in (az_step, -az_step, 2 * az_step, -2 * az_step):
        cands.append((az + daz, tilt, dist, roll))
    for dt in (tilt_step, -tilt_step, 2 * tilt_step, -2 * tilt_step):
        cands.append((az, tilt + dt, dist, roll))
    for f in (1 - dfrac, 1 + dfrac, 1 - 2 * dfrac, 1 + 2 * dfrac):
        cands.append((az, tilt, dist * f, roll))
    return cands[:max_att]


def generate_layer_poses(target, cfg, robot, T_c2g, K, D):
    centroid = target["centroid"]
    up = target["up"]
    u, v = _orthonormal_basis(up)
    W = int(cfg["camera"]["width"])
    H = int(cfg["camera"]["height"])
    vis = cfg.get("visibility", {})
    base_margin = float(vis.get("margin_px", MARGINE_MARKER_PX))
    gimbal_margin = float(vis.get("gimbal_lock_margin_deg", 12))
    min_cov = float(vis.get("min_marker_coverage", 0.0))
    surf_pts = target.get("corners_base")
    ik_retry = cfg.get("ik_retry", {}) or {}
    retry_on = bool(ik_retry.get("enable", True))
    global_depth = bool(cfg.get("camera", {}).get("depth", True))

    out = []
    skip = {"vis": 0, "cov": 0, "gimbal": 0, "ik": 0}
    for layer in cfg["layers"]:
        name = layer.get("name", "layer")
        depth_flag = bool(layer.get("depth", global_depth))
        dist = float(layer["distance_mm"])
        tilt = math.radians(float(layer["tilt_deg"]))
        n = int(layer["n_poses"])
        roll = float(layer.get("roll_deg", 0))
        span = math.radians(float(layer.get("azimuth_span_deg", 360)))
        start = math.radians(float(layer.get("azimuth_start_deg", 0)))
        full = abs(span - 2 * math.pi) < 1e-6
        denom = n if full else max(1, n - 1)
        kept = 0
        for i in range(n):
            az = start + span * (i / denom)
            pose, reason = _evaluate_pose(
                centroid, up, u, v, az, tilt, dist, roll, robot, T_c2g, K, D, W, H,
                base_margin, gimbal_margin, surf_pts=surf_pts, min_cov=min_cov,
            )
            az_used = az
            if pose is None and reason == "ik" and retry_on:
                for az2, tilt2, dist2, roll2 in _ik_retry_candidates(az, tilt, dist, roll, ik_retry):
                    pose2, _ = _evaluate_pose(
                        centroid, up, u, v, az2, tilt2, dist2, roll2, robot, T_c2g, K, D, W, H,
                        base_margin, gimbal_margin, surf_pts=surf_pts, min_cov=min_cov,
                    )
                    if pose2 is not None:
                        pose, az_used = pose2, az2
                        break
            if pose is None:
                skip[reason] += 1
                continue
            pose.update({
                "layer": name,
                "azim_deg": round(math.degrees(az_used), 1),
                "depth": depth_flag,
            })
            out.append(pose)
            kept += 1
        print(f"[layer] {name:>14}: {kept}/{n} valid poses (dist {dist:.0f}mm tilt {math.degrees(tilt):.0f}deg)")
    return out


def _reorder_poses_min_travel(poses, q_start):
    if not poses:
        return poses
    groups = OrderedDict()
    for wp in poses:
        groups.setdefault(wp["layer"], []).append(wp)

    def jdist(a, b):
        return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))

    out = []
    prev = list(map(float, q_start)) if q_start is not None else None
    for layer, group in groups.items():
        n = len(group)
        if n <= 1:
            seq = group
        else:
            J = [wp["joints"] for wp in group]
            edges = [jdist(J[i], J[(i + 1) % n]) for i in range(n)]
            cut = int(np.argmax(edges))
            fwd = [(cut + 1 + k) % n for k in range(n)]
            rev = list(reversed(fwd))
            order = rev if (prev is not None and jdist(J[rev[0]], prev) < jdist(J[fwd[0]], prev)) else fwd
            seq = [group[i] for i in order]
        out.extend(seq)
        prev = seq[-1]["joints"]
    return out


# -----------------------------------------------------------------------------
#  Controlli geometrici, Tracking Visivo & Buffer Asincrono (da visuo_servoing3)
# -----------------------------------------------------------------------------
def require_target_in_image(T, cfg, max_angle_deg=None):
    """Durante tutto il moto il centroide del provino resta davanti alla camera e in immagine."""
    P = (np.linalg.inv(T) @ np.r_[cfg["_target"]["centroid"], 1.0])[:3]
    if not np.isfinite(P).all() or P[2] <= 1:
        raise RuntimeError("Target dietro camera")
    if max_angle_deg is not None and math.degrees(math.atan2(np.linalg.norm(P[:2]), P[2])) > max_angle_deg:
        raise RuntimeError(f"Puntamento previsto oltre {max_angle_deg} gradi")
    uv = cv.projectPoints(P.reshape(1, 3), np.zeros(3), np.zeros(3), cfg["_K"], cfg["_D"])[0].reshape(2)
    if not np.isfinite(uv).all() or not (
        0 <= uv[0] < cfg["camera"]["width"] and 0 <= uv[1] < cfg["camera"]["height"]
    ):
        raise RuntimeError("Centro provino fuori immagine")


def marker_projection(T, cfg):
    """Prevede dalla mappa quali ArUco avrebbero tutti e 4 i vertici nei margini."""
    B = np.linalg.inv(T)
    ids = []
    margin = float((cfg.get("visibility") or {}).get("margin_px", MARGINE_MARKER_PX))
    for key, corners in cfg["_map_snapshot"]["markers"].items():
        pc = (B[:3, :3] @ np.asarray(corners, float).T).T + B[:3, 3]
        if not np.isfinite(pc).all() or np.any(pc[:, 2] <= 1):
            continue
        uv = cv.projectPoints(pc, np.zeros(3), np.zeros(3), cfg["_K"], cfg["_D"])[0].reshape(4, 2)
        if corners_inside(uv, cfg["camera"]["width"], cfg["camera"]["height"], margin=margin):
            ids.append(int(key))
    return ids


def framing_candidates(T, cfg):
    """Genera candidati di rotazione attorno all'asse ottico (±5°, ±10°, ±15°, ±20°)
    puntando sempre al centroide del provino, ordinati per numero di ArUco completi previsti."""
    base = look_at_T(T[:3, 3], cfg["_target"]["centroid"], T[:3, 1])
    candidates = []
    for degrees in (0, -5, 5, -10, 10, -15, 15, -20, 20):
        candidate = base.copy()
        candidate[:3, :3] = base[:3, :3] @ rotation_exp(np.array([0.0, 0.0, math.radians(degrees)]))
        count = len(marker_projection(candidate, cfg))
        if count >= MIN_ARUCO_VISIBILI:
            candidates.append((count, abs(degrees), degrees, candidate))
    # Se nessuno raggiunge 3 sulla mappa, prova comunque le rotazioni con più marker previsti
    if not candidates:
        for degrees in (-5, 5, -10, 10, -15, 15, -20, 20):
            candidate = base.copy()
            candidate[:3, :3] = base[:3, :3] @ rotation_exp(np.array([0.0, 0.0, math.radians(degrees)]))
            count = len(marker_projection(candidate, cfg))
            if count > 0:
                candidates.append((count, abs(degrees), degrees, candidate))
    return [T_c for _, _, _, T_c in sorted(candidates, key=lambda v: (-v[0], v[1]))]


def solve_camera_pose(robot, cfg, desired, previous):
    flange = gripper_pose_from_camera_T(desired, cfg["_handeye"])
    if abs(abs(flange[4]) - 90.0) < float(cfg.get("visibility", {}).get("gimbal_lock_margin_deg", 12)):
        raise RuntimeError("Orientamento nella zona Euler esclusa")
    q = robot.inverse_kin_near(flange, previous)
    actual = pose_to_T(robot.forward_kin(q)) @ cfg["_handeye"]
    rotation_error = np.linalg.norm(cv.Rodrigues(actual[:3, :3].T @ desired[:3, :3])[0])
    if np.linalg.norm(actual[:3, 3] - desired[:3, 3]) > 1.5 or rotation_error > math.radians(0.8):
        raise RuntimeError("IK/FK discordanti")
    return q


def correction_nodes(robot, cfg, start, goal, q_start, layer="servo", azim_deg=0.0, depth=False):
    w = cv.Rodrigues(start[:3, :3].T @ goal[:3, :3])[0].reshape(3)
    n = max(
        1,
        math.ceil(math.degrees(np.linalg.norm(w)) / 0.25),
        math.ceil(np.linalg.norm(goal[:3, 3] - start[:3, 3]) / 2.0),
    )
    previous = np.asarray(q_start, float)
    nodes = [{
        "name": "correzione_inquadratura",
        "layer": layer,
        "azim_deg": azim_deg,
        "depth": depth,
        "joints": previous.tolist(),
        "flange": gripper_pose_from_camera_T(start, cfg["_handeye"]),
        "cam_T_base": start.copy(),
        "photo": False,
    }]
    for k in range(1, n + 1):
        T = start.copy()
        T[:3, :3] = start[:3, :3] @ rotation_exp(w * k / n)
        T[:3, 3] = start[:3, 3] + (goal[:3, 3] - start[:3, 3]) * k / n
        q = solve_camera_pose(robot, cfg, T, previous.tolist())
        require_target_in_image(T, cfg)
        nodes.append({
            "name": "correzione_inquadratura",
            "layer": layer,
            "azim_deg": azim_deg,
            "depth": depth,
            "joints": q,
            "flange": gripper_pose_from_camera_T(T, cfg["_handeye"]),
            "cam_T_base": T,
            "photo": k == n,
        })
        previous = np.asarray(q)
    return nodes


def build_servo_waypoints(robot, cfg, target, layer_poses, T_c2g, K, D, stop):
    """Trasforma le pose dei layer in nodi densi lungo archi look-at puntati al centroide."""
    T_start, q_start = camera_T_base(robot, T_c2g)
    if T_start is None or not valid_joints(q_start):
        raise RuntimeError("Posa iniziale non valida")
    cfg.update(_target=target, _K=K, _D=D, _handeye=T_c2g)
    require_target_in_image(T_start, cfg)

    nodes = [{
        "name": "iniziale",
        "layer": "home",
        "azim_deg": 0.0,
        "depth": False,
        "joints": list(q_start),
        "flange": gripper_pose_from_camera_T(T_start, T_c2g),
        "cam_T_base": T_start,
        "photo": False,
    }]

    # Primo allineamento sul posto verso il centroide del provino
    aligned_T = look_at_T(T_start[:3, 3], target["centroid"], T_start[:3, 1])
    alignment_rotvec = cv.Rodrigues(T_start[:3, :3].T @ aligned_T[:3, :3])[0].reshape(3)
    align_steps = max(1, int(math.ceil(math.degrees(np.linalg.norm(alignment_rotvec)) / 0.25)))
    previous = np.array(q_start, float)
    for j in range(1, align_steps + 1):
        if stop.is_set():
            raise RuntimeError("Interruzione richiesta")
        T = T_start.copy()
        T[:3, :3] = T_start[:3, :3] @ cv.Rodrigues(alignment_rotvec * (j / align_steps))[0]
        q = solve_camera_pose(robot, cfg, T, previous.tolist())
        require_target_in_image(T, cfg)
        nodes.append({
            "name": f"allineamento/passo{j}",
            "layer": "home",
            "azim_deg": 0.0,
            "depth": False,
            "joints": list(q),
            "flange": gripper_pose_from_camera_T(T, T_c2g),
            "cam_T_base": T,
            "photo": False,
        })
        previous = np.array(q)

    current_T = aligned_T.copy()
    waypoints_specs = []
    for idx, wp in enumerate(layer_poses, 1):
        waypoints_specs.append((
            f"{wp['layer']}_az{wp['azim_deg']:.0f}",
            wp["layer"],
            wp["azim_deg"],
            wp.get("depth", False),
            wp["cam_T_base"],
            True,
        ))
    # Ritorno alla posa iniziale alla fine
    waypoints_specs.append(("ritorno_iniziale", "home", 0.0, False, T_start, False))

    for wp_name, layer_name, az_deg, depth_flag, goal_T, take_photo in waypoints_specs:
        end_pos = goal_T[:3, 3]
        start_pos = current_T[:3, 3].copy()
        dist_mm = float(np.linalg.norm(end_pos - start_pos))
        rot_diff = float(np.linalg.norm(cv.Rodrigues(current_T[:3, :3].T @ goal_T[:3, :3])[0]))
        count = max(1, int(math.ceil(dist_mm / 2.5)), int(math.ceil(math.degrees(rot_diff) / 0.5)))
        for j in range(1, count + 1):
            if stop.is_set():
                raise RuntimeError("Interruzione richiesta")
            alpha = j / count
            pos_j = start_pos + (end_pos - start_pos) * alpha
            if j == count:
                T_j = goal_T.copy()
            else:
                ref_y = (1.0 - alpha) * current_T[:3, 1] + alpha * goal_T[:3, 1]
                if np.linalg.norm(ref_y) < 1e-6:
                    ref_y = current_T[:3, 1]
                T_j = look_at_T(pos_j, target["centroid"], ref_y)
            q = solve_camera_pose(robot, cfg, T_j, previous.tolist())
            actual_T = pose_to_T(robot.forward_kin(q)) @ T_c2g
            max_ang = MAX_POINTING_ANGLE_DEG if take_photo else None
            require_target_in_image(actual_T, cfg, max_angle_deg=max_ang)
            nodes.append({
                "name": wp_name if j == count else f"{wp_name}/passo{j}",
                "layer": layer_name,
                "azim_deg": az_deg,
                "depth": depth_flag,
                "joints": list(q),
                "flange": gripper_pose_from_camera_T(actual_T, T_c2g),
                "cam_T_base": actual_T,
                "photo": (j == count) and take_photo,
            })
            previous = np.array(q)
        current_T = goal_T.copy()

    return nodes, list(q_start)


def photo_groups(nodes):
    group = [nodes[0]]
    for p in nodes[1:]:
        group.append(p)
        if p["photo"]:
            yield group
            group = [p]
    if len(group) > 1:
        # Ultima tratta (es. ritorno a home senza foto)
        yield group


class VisualTracker:
    """Ridetecta gli ID e i 4 vertici con ArucoDetector su ogni frame e risolve PnP."""

    def __init__(self, frame, cfg, initial_camera_T_base):
        self.cfg = cfg
        self.detector = make_aruco_detector(cfg)
        B = np.linalg.inv(initial_camera_T_base)
        self.rvec = cv.Rodrigues(B[:3, :3])[0]
        self.tvec = B[:3, 3].reshape(3, 1)
        self.state = None
        try:
            self.update(frame)
        except RuntimeError:
            pass

    def update(self, frame):
        found = detect_complete_markers(frame, self.cfg, self.detector)
        known = self.cfg["_map_snapshot"]["markers"]
        ids = sorted(i for i in found if str(i) in known)
        if len(ids) < MIN_ARUCO_VISIBILI:
            raise RuntimeError(f"Rilevati solo {len(ids)}/{MIN_ARUCO_VISIBILI} ArUco completi")
        obj = np.concatenate([known[str(i)] for i in ids]).astype(np.float64)
        pixels = np.concatenate([found[i] for i in ids]).astype(np.float64)
        ok, r, t = cv.solvePnP(
            obj, pixels, self.cfg["_K"], self.cfg["_D"],
            self.rvec.copy(), self.tvec.copy(), True, flags=cv.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            raise RuntimeError("PnP sui vertici rilevati fallita")
        R = cv.Rodrigues(r)[0]
        pc = (R @ obj.T).T + t.reshape(3)
        if not np.isfinite(pc).all() or np.any(pc[:, 2] <= 1):
            raise RuntimeError("PnP: coordinate non valide o vertici dietro camera")
        B = np.eye(4)
        B[:3, :3] = R
        B[:3, 3] = t.reshape(3)
        T = np.linalg.inv(B)
        target = B[:3, :3] @ self.cfg["_target"]["centroid"] + B[:3, 3]
        self.rvec, self.tvec = r, t
        self.state = {
            "T": T,
            "target_camera": target,
            "ids": ids,
            "corners_px": {str(i): found[i].tolist() for i in ids},
            "centers_px": {str(i): found[i].mean(axis=0).tolist() for i in ids},
            "timestamp": time.monotonic(),
        }

    def snapshot(self):
        if self.state is None:
            raise RuntimeError("Nessuna PnP visiva valida")
        return copy.deepcopy(self.state)


class FastFrames:
    """Bridge thread-safe tra camera (VimbaX/RealSense) e controllore ServoJ."""

    def __init__(self, stop):
        self.stop = stop
        self.condition = threading.Condition()
        self.frame = None
        self.number = 0
        self.tracker = None
        self.video_time = time.monotonic()
        self.fast_state = None
        self.pose_data = None
        self.visual_data = None
        self.pose_history = deque(maxlen=100)
        self.pose_lock = threading.Lock()
        self.model_cfg = None
        self.visual_warning = None

    def grab(self, n_avg=1, timeout=10.0):
        images = []
        deadline = time.monotonic() + timeout
        with self.condition:
            previous = self.number
            while len(images) < max(1, n_avg):
                if self.stop.is_set():
                    raise RuntimeError("Interruzione richiesta")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Fotogrammi assenti durante la localizzazione")
                if self.number == previous:
                    self.condition.wait(min(0.1, remaining))
                    continue
                previous = self.number
                images.append(self.frame.copy())
        return np.mean(images, axis=0).astype(np.uint8)

    def grab_measurement(self, timeout=2.0):
        deadline = time.monotonic() + timeout
        with self.condition:
            previous = self.number
            while self.number == previous:
                if self.stop.is_set():
                    raise RuntimeError("Interruzione richiesta")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Timeout frame visivo nuovo")
                self.condition.wait(min(0.1, remaining))
            if self.stop.is_set():
                raise RuntimeError("Interruzione richiesta")
            return self.frame.copy(), self.fast_measurement()

    def update_robot_pose(self, T, timestamp=None):
        T = np.asarray(T, float)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise StreamFault("Posa robot non valida")
        stamp = time.monotonic() if timestamp is None else float(timestamp)
        data = (T.copy(), stamp)
        with self.pose_lock:
            self.pose_data = data
            self.pose_history.append(data)
        self.refresh_state()

    def accept_visual(self, state, frame_time):
        with self.pose_lock:
            history = list(self.pose_history)
        if not history:
            return
        exposure_time = frame_time - self.model_cfg.get("_vision_latency", 0.0)
        robot_T, stamp = min(history, key=lambda pair: abs(pair[1] - exposure_time))
        if abs(stamp - exposure_time) > 0.25:
            self.visual_warning = "Misura visiva senza posa robot vicina: uso previsione"
            return
        correction = state["T"] @ np.linalg.inv(robot_T)
        angle = np.linalg.norm(cv.Rodrigues(correction[:3, :3])[0])
        if np.linalg.norm(state["T"][:3, 3] - robot_T[:3, 3]) > 25 or angle > math.radians(5):
            self.visual_warning = "Misura visiva discordante: uso previsione"
            return
        self.visual_data = (state, correction, frame_time)
        self.visual_warning = None

    def start_tracking(self, cfg, T):
        with self.condition:
            if self.frame is None or time.monotonic() - self.video_time > 1.0:
                raise StreamFault("Nessun video recente per inizializzare il tracking")
            frame = self.frame.copy()
            frame_time = self.video_time
        self.model_cfg = cfg
        self.update_robot_pose(T)
        try:
            tracker = VisualTracker(frame, cfg, T)
            self.tracker = tracker
            if tracker.state is not None:
                self.accept_visual(tracker.snapshot(), frame_time)
        except Exception as exc:
            self.tracker = None
            self.visual_warning = f"Tracking non inizializzato; uso previsione: {exc}"
        self.refresh_state()

    def publish(self, frame):
        acquired = time.monotonic()
        with self.condition:
            self.video_time = acquired
        if self.tracker is not None:
            try:
                if self.pose_data is not None:
                    T, _ = self.pose_data
                    visual = self.visual_data
                    usable = visual is not None and 0 <= time.monotonic() - visual[2] <= VISION_MAX_AGE
                    correction = visual[1] if usable else np.eye(4)
                    B = np.linalg.inv(correction @ T)
                    self.tracker.rvec = cv.Rodrigues(B[:3, :3])[0]
                    self.tracker.tvec = B[:3, 3].reshape(3, 1)
                self.tracker.update(frame)
                self.accept_visual(self.tracker.snapshot(), acquired)
            except Exception as exc:
                self.visual_warning = f"Nessuna nuova correzione visiva: {exc}"
        with self.condition:
            self.frame = frame.copy()
            self.number += 1
            self.refresh_state()
            self.condition.notify_all()

    def refresh_state(self):
        if self.model_cfg is None or self.pose_data is None:
            return
        cfg = self.model_cfg
        robot_T, robot_time = self.pose_data
        visual = self.visual_data
        visual_age = None if visual is None else time.monotonic() - visual[2]
        usable = visual_age is not None and 0 <= visual_age <= VISION_MAX_AGE
        correction = visual[1] if usable else np.eye(4)
        T = correction @ robot_T
        B = np.linalg.inv(T)
        h, w = cfg["camera"]["height"], cfg["camera"]["width"]
        m = float((cfg.get("visibility") or {}).get("margin_px", MARGINE_MARKER_PX))
        predicted = {}
        visible = []
        for key, center in cfg["_map_snapshot"]["centers_base_mm"].items():
            P = B[:3, :3] @ np.asarray(center, float) + B[:3, 3]
            if not np.isfinite(P).all() or P[2] <= 1:
                continue
            uv = cv.projectPoints(P.reshape(1, 3), np.zeros(3), np.zeros(3), cfg["_K"], cfg["_D"])[0].reshape(2)
            if not np.isfinite(uv).all():
                continue
            predicted[str(key)] = uv.tolist()
            if m <= uv[0] < w - m and m <= uv[1] < h - m:
                visible.append(int(key))
        fresh = usable and abs(visual[2] - self.video_time) < 1e-6
        raw = visual[0] if fresh else {}
        observed = sorted(set(raw.get("ids", [])) & set(visible))
        target = B[:3, :3] @ np.asarray(cfg["_target"]["centroid"], float) + B[:3, 3]
        self.fast_state = {
            "T": T.copy(),
            "target_camera": target,
            "ids": sorted(visible),
            "observed_ids": observed,
            "prediction_only_ids": sorted(set(visible) - set(observed)),
            "centers_px": {str(i): raw.get("centers_px", {}).get(str(i)) for i in observed},
            "predicted_centers_px": predicted,
            "visual_feedback_fresh": bool(fresh),
            "last_visual_timestamp": None if visual is None else visual[2],
            "visual_age_s": visual_age,
            "pose_source": "robot_fk_with_last_visual_correction" if usable else "robot_fk_only",
            "visual_warning": self.visual_warning,
            "robot_pose_timestamp": robot_time,
            "robot_T": robot_T.copy(),
            "timestamp": self.video_time,
        }

    def fast_measurement(self):
        state = self.fast_state
        if state is None:
            raise StreamFault("Previsione centri non inizializzata")
        now = time.monotonic()
        if now - state["timestamp"] > VISION_MAX_AGE:
            raise StreamFault("Video non aggiornato entro 400 ms")
        if now - state["robot_pose_timestamp"] > 0.5:
            raise StreamFault("Posa robot non aggiornata entro 500 ms")
        if not np.isfinite(state["target_camera"]).all() or state["target_camera"][2] <= 1:
            raise StreamFault("Target previsto dietro camera")
        return state


class CommandHistory:
    def __init__(self, q0):
        self.values = deque([(time.monotonic(), tuple(q0))], maxlen=1000)

    def sent(self, packet, when):
        self.values.append((when, packet.joints))

    def latest(self):
        return np.array(self.values[-1][1], float)


def require_guard(guard):
    if guard is None or not (guard.enable and guard.available and guard.validated):
        raise RuntimeError("Controllo collisioni assente o modello non validato: niente moto")


class ExactCollisionSegments:
    def __init__(self, guard):
        require_guard(guard)
        self.guard = guard
        self.last_key = self.last_result = None

    def path_safe(self, q0, q1, n=3):
        if n != 3:
            return self.guard.path_safe(q0, q1, n=n)
        q0, q1 = np.asarray(q0, float).ravel(), np.asarray(q1, float).ravel()
        for t in np.linspace(0.0, 1.0, 3):
            q = q0 + t * (q1 - q0)
            key = tuple(q.tolist())
            if key == self.last_key:
                ok, reasons = self.last_result
            else:
                ok, reasons = self.guard.config_safe(q)
                self.last_key = key
                self.last_result = (ok, list(reasons))
            if not ok:
                return False, [f"t={t:.2f}: " + "; ".join(reasons)]
        return True, []


def camera_for(robot, cfg, q):
    flange = robot.forward_kin(list(map(float, q)))
    if not valid_joints(flange):
        raise StreamFault("FK nativa non disponibile")
    return pose_to_T(flange) @ cfg["_handeye"]


def validate_curve(curve, robot, cfg, guard, state, reference_T, previous_q):
    curve.require_limits(VELOCITY, ACCELERATION, JERK)
    count = round(curve.duration / PERIOD)
    joints = [curve.at(k * PERIOD) for k in range(1, count + 1)]
    prev = np.asarray(previous_q, float)
    require_guard(guard)
    correction = state["T"] @ np.linalg.inv(reference_T)
    segments = ExactCollisionSegments(guard)
    for q in joints:
        if np.max(np.abs(q - prev)) > VELOCITY * PERIOD + 1e-6:
            raise StreamFault("Incremento ServoJ oltre il limite di velocita")
        ok, reasons = segments.path_safe(prev.tolist(), q.tolist(), n=3)
        if not ok:
            raise StreamFault(f"Collisione prevista nel blocco servo: {reasons}")
        T = camera_for(robot, cfg, q)
        require_target_in_image(T, cfg)
        measured_prediction = correction @ T
        require_target_in_image(measured_prediction, cfg)
        prev = q
    return joints


def target_error_px(state, cfg):
    P = state["target_camera"]
    uv = cv.projectPoints(P.reshape(1, 3), np.zeros(3), np.zeros(3), cfg["_K"], cfg["_D"])[0].reshape(2)
    return float(np.linalg.norm(uv - cfg["_K"][:2, 2]))


class TrajectoryProducer(threading.Thread):
    """Genera i raccordi ServoJ a 16 ms tenendo la camera puntata al centroide."""

    def __init__(self, robot, cfg, bridge, guard, path, q0, bias, history, buffer, stop, log):
        super().__init__(name="servo-planner", daemon=True)
        self.robot, self.cfg, self.bridge, self.guard = robot, cfg, bridge, guard
        self.path, self.history, self.buffer, self.stop, self.log = path, history, buffer, stop, log
        self.q = np.array(q0, float)
        self.v = np.zeros(6)
        self.a = np.zeros(6)
        self.bias = bias.copy()
        self.final_q = None
        self.telemetry = (time.monotonic(), self.q.copy())
        self.ready = threading.Event()

    def health(self):
        self.bridge.fast_measurement()
        stamp, _ = self.telemetry
        if time.monotonic() - stamp > 0.5:
            raise StreamFault("Telemetria robot non aggiornata entro 500 ms")
        if self.buffer.fault:
            raise StreamFault(self.buffer.fault)

    def run(self):
        try:
            self.produce()
        except BaseException as exc:
            self.buffer.fault = str(exc)
        finally:
            self.ready.set()

    def produce(self):
        dt = CHUNK_SAMPLES * PERIOD
        index = 0
        path_t = 0.0
        stable_since = None
        settled_frames = 0
        last_frame = None
        ended_at = None
        previous_actual = None

        self.robot.assert_ready()
        actual = self.robot.get_joints()
        if not valid_joints(actual):
            raise StreamFault("Giunti non leggibili prima della preparazione del buffer")
        actual_T = camera_for(self.robot, self.cfg, actual)
        self.bridge.update_robot_pose(actual_T)
        state = self.bridge.fast_measurement()
        self.buffer.put(Packet(index, tuple(self.q), state["timestamp"] + PACKET_MAX_AGE))
        index += 1

        while not self.stop.is_set() and not self.buffer.cancel.is_set():
            while self.buffer.queue.qsize() > MAX_QUEUE - CHUNK_SAMPLES:
                if self.stop.wait(0.002) or self.buffer.cancel.is_set():
                    return

            self.robot.assert_ready()
            actual = self.robot.get_joints()
            if not valid_joints(actual):
                raise StreamFault("Giunti effettivi non leggibili durante servo")
            actual = np.array(actual, float)
            if np.max(np.abs(actual - self.history.latest())) > 1.0:
                raise StreamFault("Inseguimento articolare oltre 1 grado")

            self.telemetry = (time.monotonic(), actual.copy())
            self.bridge.update_robot_pose(camera_for(self.robot, self.cfg, actual))
            state = self.bridge.fast_measurement()
            reference_T = state["robot_T"]

            rotation_gap = np.linalg.norm(cv.Rodrigues(reference_T[:3, :3].T @ state["T"][:3, :3])[0])
            position_gap = float(np.linalg.norm(reference_T[:3, 3] - state["T"][:3, 3]))
            if position_gap > 25 or rotation_gap > math.radians(8):
                raise StreamFault(
                    f"Visione e riferimento discordanti ({position_gap:.1f} mm, {math.degrees(rotation_gap):.1f} deg)"
                )

            next_t = min(path_t + dt, self.path.duration)
            nominal_q = self.path.at(next_t)
            nominal_T = camera_for(self.robot, self.cfg, nominal_q)
            desired = nominal_T.copy()
            desired[:3, :3] = nominal_T[:3, :3] @ self.bias

            predicted_visual = state["T"] @ np.linalg.inv(reference_T) @ desired
            P = (np.linalg.inv(predicted_visual) @ np.r_[self.cfg["_target"]["centroid"], 1.0])[:3]
            delta = pointing_increment(P, gain=0.4, max_angle_rad=math.radians(CORRECTION_RATE * dt))
            error = target_error_px(state, self.cfg)
            if not state.get("visual_feedback_fresh", False) or (
                path_t >= self.path.duration and error <= CENTER_TOL_PX
            ):
                delta = np.zeros(3)

            accepted = None
            errors = []
            for scale in (1.0, 0.5, 0.25, 0.0):
                candidate_bias = self.bias @ rotation_exp(delta * scale)
                if np.linalg.norm(cv.Rodrigues(candidate_bias)[0]) > math.radians(MAX_CORRECTION_ANGLE_DEG):
                    raise StreamFault(f"Correzione accumulata oltre {MAX_CORRECTION_ANGLE_DEG:g} gradi")
                desired[:3, :3] = nominal_T[:3, :3] @ candidate_bias
                try:
                    goal = solve_camera_pose(self.robot, self.cfg, desired, self.q.tolist())
                    curve = Quintic(
                        self.q, self.v, self.a, goal,
                        self.path.at(next_t, 1), self.path.at(next_t, 2), dt,
                    )
                    joints = validate_curve(curve, self.robot, self.cfg, self.guard, state, reference_T, self.q)
                    accepted = (candidate_bias, curve, joints, scale)
                    break
                except (RuntimeError, ValueError) as exc:
                    errors.append(str(exc))

            if accepted is None:
                raise StreamFault(f"Nessun raccordo valido: {errors[-1]}")

            candidate_bias, curve, joints, scale = accepted
            if time.monotonic() - state["timestamp"] > VISION_MAX_AGE:
                raise StreamFault("Validazione del blocco troppo lenta rispetto alla visione")

            self.bias = candidate_bias
            self.q, self.v, self.a = curve.at(dt), curve.at(dt, 1), curve.at(dt, 2)
            path_t = next_t
            is_last = False

            if path_t >= self.path.duration:
                ended_at = time.monotonic() if ended_at is None else ended_at
                if time.monotonic() - ended_at > SETTLING_TIMEOUT_S:
                    raise StreamFault(f"Centratura alla tappa non conclusa entro {SETTLING_TIMEOUT_S:g} s")
                stationary = (
                    previous_actual is not None
                    and np.max(np.abs(actual - previous_actual)) <= 0.03
                    and np.max(np.abs(actual - self.q)) <= 0.15
                )
                if (
                    stationary
                    and error <= CENTER_TOL_PX
                    and np.max(np.abs(self.v)) < 1e-6
                    and np.max(np.abs(self.a)) < 1e-6
                ):
                    stable_since = time.monotonic() if stable_since is None else stable_since
                    if state["timestamp"] != last_frame:
                        settled_frames += 1
                        last_frame = state["timestamp"]
                    is_last = (time.monotonic() - stable_since >= 0.6) and (
                        settled_frames >= FRAME_CONSECUTIVI_OK
                    )
                else:
                    stable_since = None
                    settled_frames = 0

            previous_actual = actual.copy()
            self.log.append({
                "time_monotonic": time.monotonic(),
                "nominal_t": path_t,
                "target_error_px": error,
                "observed_ids": state["observed_ids"],
                "visual_feedback_fresh": state["visual_feedback_fresh"],
                "correction_scale": scale,
            })

            if is_last:
                self.final_q = self.q.copy()

            for k, q in enumerate(joints):
                self.buffer.put(
                    Packet(
                        index,
                        tuple(q),
                        state["timestamp"] + PACKET_MAX_AGE,
                        last=is_last and k == len(joints) - 1,
                    )
                )
                index += 1

            if self.buffer.queue.qsize() >= CHUNK_SAMPLES + 1:
                self.ready.set()
            if is_last:
                self.ready.set()
                return


def stream_leg(sender, planner, cfg, bridge, guard, nodes, stop, messages, log):
    q_actual = sender.get_joints()
    if not valid_joints(q_actual):
        raise StreamFault("Giunti iniziali servo non disponibili")
    actual_T = camera_for(planner, cfg, q_actual)
    prefix = correction_nodes(
        planner, cfg, actual_T, nodes[0]["cam_T_base"], q_actual,
        layer=nodes[0].get("layer", "servo"),
        azim_deg=nodes[0].get("azim_deg", 0.0),
        depth=nodes[0].get("depth", False),
    )
    nodes = prefix + nodes[1:]
    bias = np.eye(3)
    path = NominalPath(
        [p["joints"] for p in nodes],
        [p["cam_T_base"][:3, 3] for p in nodes],
        period=PERIOD,
        camera_speed=CAMERA_SPEED,
        velocity=VELOCITY * 0.65,
        acceleration=ACCELERATION * 0.5,
        jerk=JERK * 0.5,
    )
    history = CommandHistory(q_actual)
    buffer = PacketBuffer(MAX_QUEUE)
    producer = TrajectoryProducer(planner, cfg, bridge, guard, path, q_actual, bias, history, buffer, stop, log)
    active = False
    stream_log = []
    producer.start()
    try:
        deadline = time.monotonic() + 10.0
        while not producer.ready.wait(0.02):
            if stop.is_set():
                raise StreamFault("Interruzione richiesta prima della partenza servo")
            if time.monotonic() > deadline:
                raise StreamFault("Preparazione buffer servo troppo lenta")
        if buffer.fault:
            raise StreamFault(buffer.fault)
        producer.health()
        q_now = sender.get_joints()
        if not valid_joints(q_now) or np.max(np.abs(np.array(q_now) - q_actual)) > 0.05:
            raise StreamFault("Robot mosso durante preparazione servo")
        sender.assert_ready()
        if stop.is_set():
            raise StreamFault("Interruzione richiesta")
        active = True
        cfg["_motion_pending"] = True
        check(sender.rpc.ServoMoveStart(), "ServoMoveStart")
        messages.put(f"[servo] trasferimento verso {nodes[-1]['name']} ({1/PERIOD:g} Hz)")
        stream_log = send_packets(
            sender.rpc, buffer, producer.health, stop, period=PERIOD,
            on_sent=history.sent, records=stream_log,
        )
        check(sender.rpc.ServoMoveEnd(), "ServoMoveEnd")
        active = False
        return np.asarray(producer.final_q)
    finally:
        cfg.setdefault("_timing_records", []).extend(stream_log)
        buffer.cancel.set()
        if active:
            try:
                check(sender.rpc.StopMotion(), "StopMotion")
            except BaseException as exc:
                messages.put(f"[SAFETY] STOP NON CONFERMATO: {exc}")
            try:
                check(sender.rpc.ServoMoveEnd(), "ServoMoveEnd dopo errore")
            except BaseException as exc:
                messages.put(f"[SAFETY] Chiusura servo non confermata: {exc}")
        producer.join(timeout=1.0)
        if producer.is_alive():
            cfg["_planner_stuck"] = True
            messages.put("[SAFETY] RPC pianificatore ancora attiva; arresto")


# -----------------------------------------------------------------------------
#  Verifica foto a robot fermo & correzione angolare del puntamento
# -----------------------------------------------------------------------------
def measured_state(robot, bridge, cfg):
    if not robot.done():
        raise RuntimeError("Misura per foto richiesta a robot in moto")
    T, q = checked_camera(robot, cfg)
    bridge.update_robot_pose(T)
    frame, state = bridge.grab_measurement(timeout=2.0)
    T_after, q_after = checked_camera(robot, cfg)
    if not robot.done() or np.max(np.abs(np.array(q_after) - q)) > 0.05:
        raise RuntimeError("Robot mosso durante misura visiva")
    angle = np.linalg.norm(cv.Rodrigues(T[:3, :3].T @ state["T"][:3, :3])[0])
    if np.linalg.norm(T[:3, 3] - state["T"][:3, 3]) > 25 or angle > math.radians(8):
        raise RuntimeError("Stima visiva/FK discordanti oltre 25 mm o 8 gradi")
    robot.assert_ready()
    return frame, state, T_after, q_after


def verify_photo_state(state, cfg):
    """Autorizza lo scatto SOLO se:
      - almeno 3 ArUco interi (tutti e 4 i vertici nei margini) sono stati ridetectati
      - il centroide del provino è allineato all'asse ottico entro CENTER_TOL_PX."""
    margin = float((cfg.get("visibility") or {}).get("margin_px", MARGINE_MARKER_PX))
    corners = state.get("detected_corners_px", {})
    valid = [
        i for i, p in corners.items()
        if str(i) in cfg["_map_snapshot"]["markers"]
        and corners_inside(p, cfg["camera"]["width"], cfg["camera"]["height"], margin=margin)
    ]
    if len(set(valid)) < MIN_ARUCO_VISIBILI:
        raise PhotoRejected(
            f"rilevati solo {len(set(valid))}/{MIN_ARUCO_VISIBILI} ArUco completi nei margini"
        )
    if not state.get("photo_detection_fresh"):
        raise PhotoRejected("manca rilevamento fresco sul frame da salvare")
    error = target_error_px(state, cfg)
    if not math.isfinite(error) or error > CENTER_TOL_PX:
        raise PhotoRejected(f"centro provino fuori asse ottico ({error:.1f} px > {CENTER_TOL_PX} px)")


def photo_when_still(sender, bridge, cfg, expected, stop):
    """Attende che il robot sia fermo, ridetecta con ArucoDetector almeno 3 ArUco
    interi e verifica l'allineamento del centroide sull'asse ottico."""
    deadline = time.monotonic() + 6.0
    stable = None
    while time.monotonic() < deadline:
        if stop.is_set():
            raise StreamFault("Interruzione prima della foto")
        sender.assert_ready()
        actual_T, q = checked_camera(sender, cfg)
        bridge.update_robot_pose(actual_T)
        if sender.done() and np.max(np.abs(np.asarray(q) - expected)) <= 0.15:
            stable = time.monotonic() if stable is None else stable
            if time.monotonic() - stable >= 0.8:
                frame, state, T, actual = measured_state(sender, bridge, cfg)
                try:
                    tracker = VisualTracker(frame, cfg, T)
                    fresh = tracker.snapshot()
                except RuntimeError as exc:
                    raise PhotoRejected(f"ArUco non rilevati: {exc}") from exc
                gap = np.linalg.norm(cv.Rodrigues(T[:3, :3].T @ fresh["T"][:3, :3])[0])
                if np.linalg.norm(T[:3, 3] - fresh["T"][:3, 3]) > 25 or gap > math.radians(5):
                    raise StreamFault("Rilevamento foto discordante da FK")
                state = dict(state)
                state.update(
                    T=fresh["T"],
                    target_camera=fresh["target_camera"],
                    detected_corners_px=fresh["corners_px"],
                    observed_ids=fresh["ids"],
                    centers_px=fresh["centers_px"],
                    photo_detection_fresh=True,
                    visual_feedback_fresh=True,
                    pose_source="fresh_aruco_corners_pnp",
                )
                verify_photo_state(state, cfg)
                sender.assert_ready()
                _, q_after = checked_camera(sender, cfg)
                if not sender.done() or np.max(np.abs(np.asarray(q_after) - actual)) > 0.05:
                    raise StreamFault("Robot mosso durante ridetection della foto")
                return frame, state, q_after
        else:
            stable = None
        stop.wait(0.05)
    raise StreamFault("Robot non fermo entro il tempo previsto per la foto")


def acquire_waypoint(sender, planner, bridge, cfg, guard, expected, wp_meta, stop, messages, log):
    """Scatta alla posa raggiunta; se non ci sono 3 ArUco interi o il centroide non è
    allineato, ruota il puntamento attorno all'asse ottico (±5°..±20°) e riprova."""
    try:
        return photo_when_still(sender, bridge, cfg, expected, stop)
    except PhotoRejected as exc:
        messages.put(f"[photo] primo tentativo rifiutato ({exc}); provo a correggere il puntamento")

    if stop.is_set():
        raise StreamFault("Interruzione richiesta")

    start, _ = checked_camera(sender, cfg)
    goals = framing_candidates(start, cfg)
    if not goals:
        raise PhotoRejected("nessuna rotazione entro ±20° inquadra 3 ArUco completi")

    for attempt, goal in enumerate(goals[:3], 1):
        if stop.is_set():
            raise StreamFault("Interruzione richiesta")
        start, q = checked_camera(sender, cfg)
        nodes = correction_nodes(
            planner, cfg, start, goal, q,
            layer=wp_meta.get("layer", "servo"),
            azim_deg=wp_meta.get("azim_deg", 0.0),
            depth=wp_meta.get("depth", False),
        )
        expected = stream_leg(sender, planner, cfg, bridge, guard, nodes, stop, messages, log)
        try:
            frame, state, q_fin = photo_when_still(sender, bridge, cfg, expected, stop)
            messages.put(f"[photo] inquadratura corretta al tentativo {attempt}")
            return frame, state, q_fin
        except PhotoRejected as exc:
            messages.put(f"[photo] tentativo {attempt}/3 fallito: {exc}")

    raise PhotoRejected("tre tentativi di correzione esauriti: foto saltata")


# -----------------------------------------------------------------------------
#  Salvataggio dataset nel formato standard Vision (DATA/input_vision/<sample>/)
# -----------------------------------------------------------------------------
VISION_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_IMG_RE = re.compile(r"^img_(\d+)$")
_POSE_RE = re.compile(r"^pose_(\d+)$")


def _write_pose_txt(T_mm, path):
    x, y, z, rr_, pp, yy = _cam_pose_xyzrpy_m_rad(T_mm)
    vals = [x, y, z, rr_, pp, yy]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"non-finite pose: {vals}")
    with open(path, "w") as f:
        f.write(" ".join(f"{v:.6f}" for v in vals) + "\n")


def _save_image_pose_pair(img, img_path, T_flange_mm, pose_path):
    try:
        if cv.imwrite(img_path, img):
            _write_pose_txt(T_flange_mm, pose_path)
            return True
    except Exception as e:
        print(f"  [save] error: {e}")
    for p in (img_path, pose_path):
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass
    return False


def _read_pose6(path):
    try:
        with open(path, "r") as f:
            v = [float(t) for t in f.read().split()]
    except (OSError, ValueError):
        return None
    return v if len(v) == 6 and all(math.isfinite(t) for t in v) else None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finalize_dataset(out_dir, manifest):
    rgb_dir = os.path.join(out_dir, "rgb")
    poses_dir = os.path.join(out_dir, "poses")
    disc_dir = os.path.join(out_dir, "_discarded")

    def _index(folder, rx, exts):
        out, other = {}, []
        if not os.path.isdir(folder):
            return out, other
        for fn in sorted(os.listdir(folder)):
            p = os.path.join(folder, fn)
            stem, ext = os.path.splitext(fn)
            if not os.path.isfile(p) or ext.lower() not in exts:
                continue
            m = rx.match(stem)
            if m:
                out[int(m.group(1))] = p
            else:
                other.append(p)
        return out, other

    imgs, img_other = _index(rgb_dir, _IMG_RE, VISION_IMAGE_EXTS)
    poses, pose_other = _index(poses_dir, _POSE_RE, {".txt"})

    def _discard(path, why):
        sub = os.path.join(disc_dir, os.path.basename(os.path.dirname(path)))
        os.makedirs(sub, exist_ok=True)
        dst = os.path.join(sub, os.path.basename(path))
        if os.path.exists(dst):
            dst += f".{int(time.time())}"
        shutil.move(path, dst)
        print(f"  [check] DISCARDED {os.path.relpath(path, out_dir)}: {why}")

    for p in img_other + pose_other:
        _discard(p, "non-conforming name")
    for k in sorted(set(imgs) - set(poses)):
        _discard(imgs.pop(k), "image without pose")
    for k in sorted(set(poses) - set(imgs)):
        _discard(poses.pop(k), "pose without image")
    for k in sorted(poses):
        if _read_pose6(poses[k]) is None:
            _discard(poses.pop(k), "unreadable pose")
            _discard(imgs.pop(k), "its pose is unreadable")

    lines = []
    for k in sorted(imgs):
        for p in (imgs[k], poses[k]):
            rel = os.path.relpath(p, out_dir).replace(os.sep, "/")
            lines.append(f"{_sha256(p)}  {rel}")
    with open(os.path.join(out_dir, "SHA256SUMS"), "w", newline="\n") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    print(f"[check] OK: {len(imgs)} images == {len(poses)} poses; checksums in SHA256SUMS")

    kept = {os.path.basename(p) for p in imgs.values()}
    return [e for e in manifest if os.path.basename(e.get("image", "")) in kept]


def keep_pose_fresh(sender, bridge, cfg, stop, seconds=None, period=0.05):
    end = None if seconds is None else time.monotonic() + seconds
    while not stop.is_set() and (end is None or time.monotonic() < end):
        T_now, _ = checked_camera(sender, cfg)
        bridge.update_robot_pose(T_now)
        stop.wait(period)
    if seconds is not None and stop.is_set():
        raise RuntimeError("Interruzione richiesta")


# -----------------------------------------------------------------------------
#  Configurazione & Main
# -----------------------------------------------------------------------------
def load_config(path, sample=None, camera_type=None):
    with open(path, "r", encoding="utf-8") as f:
        full = yaml.safe_load(f) or {}
    acq = full.get("acquisition")
    if not isinstance(acq, dict):
        raise SystemExit(f"[config] 'acquisition:' section missing in {path}")
    cfg = copy.deepcopy(acq)

    raw_cam = dict(cfg.get("camera") or {})
    if camera_type:
        raw_cam["type"] = camera_type
    cfg["camera"] = resolve_camera_cfg(raw_cam)
    cam_kind = cfg["camera"]["type"]

    vision = full.get("vision") or {}
    va = dict(vision.get("aruco") or {})
    if os.path.abspath(path) != os.path.abspath(DEFAULT_CONFIG):
        if va.get("marker_edge_length_mm") is not None:
            raise SystemExit(f"[config] {path}: marker_edge_length_mm solo in {DEFAULT_CONFIG}")
        with open(DEFAULT_CONFIG, "r", encoding="utf-8") as f:
            dflt = yaml.safe_load(f) or {}
        va["marker_edge_length_mm"] = ((dflt.get("vision") or {}).get("aruco") or {}).get(
            "marker_edge_length_mm"
        )
    if va.get("marker_edge_length_mm") is None:
        raise SystemExit(f"[config] vision.aruco.marker_edge_length_mm missing in {DEFAULT_CONFIG}")
    dict_name = str(va.get("dictionary", "4x4_50")).strip()
    if not dict_name.upper().startswith("DICT_"):
        dict_name = "DICT_" + dict_name.upper()
    cfg["aruco"] = {
        "dictionary": dict_name,
        "marker_length_mm": float(va["marker_edge_length_mm"]),
    }

    sample = sample or full.get("sample_name")
    if not sample:
        raise SystemExit("[config] sample_name missing (config or --sample)")
    data_root = str(full.get("data_root", "DATA"))
    cfg["_sample"] = str(sample)
    cfg["_out_dir"] = os.path.abspath(os.path.join(data_root, "input_vision", str(sample)))
    cfg["_calib_dir"] = os.path.abspath(os.path.join(data_root, calibration_dir_name(cam_kind)))
    print(
        f"[config] {path} | camera={cam_kind} ({cfg['camera']['width']}x{cfg['camera']['height']}) "
        f"| sample={sample} | aruco={dict_name} L={cfg['aruco']['marker_length_mm']}mm"
    )
    return cfg


_OUT_ITEMS = ("rgb", "poses", "depth", "camera_parameters", "_discarded", "manifest.json", "SHA256SUMS")


def prepare_out_dir(out_dir, overwrite=False):
    existing = [n for n in _OUT_ITEMS if os.path.exists(os.path.join(out_dir, n))]
    if not existing:
        return
    if not overwrite:
        raise SystemExit(f"[out] {out_dir} already contains {existing}. Use --sample or --overwrite.")
    for n in existing:
        p = os.path.join(out_dir, n)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)


def acquisition_worker(cfg, bridge, cam, K, D, stop, messages, dry_run=False, plan_only=False):
    sender = planner = None
    log = []
    timing = []
    manifest = []
    out_dir = cfg["_out_dir"]
    cfg.update(_motion_pending=False, _planner_stuck=False, _timing_records=timing)

    try:
        ip = cfg["robot"].get("ip", "192.168.58.2")
        T_c2g = load_T_cam2gripper(cfg)
        sender = RobotIO(ip)
        sender.assert_ready()
        if not sender.done():
            raise StreamFault("Robot già in movimento")

        forced = cfg["robot"].get("euler_order", "AUTO")
        if str(forced).upper() in ("XYZ", "ZYX"):
            global _EULER
            _EULER = str(forced).upper()
        else:
            detect_euler_convention(sender)

        cfg.update(_K=K, _D=D, _handeye=T_c2g)
        messages.put("[map] creazione mappa 3D ArUco e centroide provino...")
        target = persistent_target(sender, bridge, cfg, T_c2g, K, D)
        cfg["_target"] = target

        if plan_only:
            messages.put(f"[plan-only] mappa creata in {Path(cfg['_map_file']).resolve()}. Fine.")
            return

        # Genera e ordina le pose dai layer configurati nel YAML
        layer_poses = generate_layer_poses(target, cfg, sender, T_c2g, K, D)
        q_home = sender.get_joints()
        layer_poses = _reorder_poses_min_travel(layer_poses, q_home)
        if not layer_poses:
            raise StreamFault("Nessuna posa valida generata dai layer YAML")

        # Costruisce i nodi densi con puntamento continuo look-at al centroide
        nodes, q_start = build_servo_waypoints(sender, cfg, target, layer_poses, T_c2g, K, D, stop)

        # Inizializza CollisionGuard (validato contro GetForwardKin)
        from collision_guard import CollisionGuard
        guard = CollisionGuard(cfg, sender, pose_to_T, sender.forward_kin, T_c2g=T_c2g, euler_order=_EULER)
        guard.set_target(target["centroid"])
        guard.validate([wp["joints"] for wp in layer_poses])
        require_guard(guard)

        if dry_run:
            messages.put(
                f"[dry-run] {len(layer_poses)} pose foto e {len(nodes)} nodi servo pianificati. Nessun moto."
            )
            return

        # Prepara cartelle di output Vision
        rgb_dir = os.path.join(out_dir, "rgb")
        depth_dir = os.path.join(out_dir, "depth")
        poses_dir = os.path.join(out_dir, "poses")
        camparam_dir = os.path.join(out_dir, "camera_parameters")
        os.makedirs(rgb_dir, exist_ok=True)
        if cam.depth_enabled:
            os.makedirs(depth_dir, exist_ok=True)
        os.makedirs(poses_dir, exist_ok=True)
        os.makedirs(camparam_dir, exist_ok=True)

        np.save(os.path.join(camparam_dir, "intrinsics.npy"), np.asarray(K, float))
        np.save(os.path.join(camparam_dir, "distortions.npy"), np.asarray(D, float).ravel())
        with open(os.path.join(camparam_dir, "intrinsics_source.json"), "w") as f:
            json.dump(cfg.get("_intrinsics_source", {}), f, indent=2)
        cam2ee = np.asarray(T_c2g, float).copy()
        cam2ee[:3, 3] /= 1000.0
        np.save(os.path.join(camparam_dir, "camera2ee.npy"), cam2ee)
        (Path(out_dir) / "mappa_usata.json").write_text(json.dumps(cfg["_map_snapshot"], indent=2))

        T_now, q = checked_camera(sender, cfg)
        if np.max(np.abs(np.array(q) - q_start)) > 0.05:
            raise StreamFault("Robot mosso durante pianificazione")

        bridge.start_tracking(cfg, T_now)
        measured_state(sender, bridge, cfg)
        planner = create_planner(sender, ip)
        planner.assert_ready()

        messages.put("[servo] partenza tra 3 secondi (Q per interrompere)...")
        keep_pose_fresh(sender, bridge, cfg, stop, 3.0)
        sender.assert_ready()
        sender.enable_backstop(cfg)
        check(sender.rpc.Mode(0), "Modalita automatica")
        check(sender.rpc.RobotEnable(1), "Abilitazione")

        n_saved = 0
        groups = list(photo_groups(nodes))
        for leg_idx, leg_nodes in enumerate(groups, 1):
            if cfg["_planner_stuck"]:
                raise StreamFault("Pianificatore non terminato")
            wp_goal = leg_nodes[-1]
            expected = stream_leg(sender, planner, cfg, bridge, guard, leg_nodes, stop, messages, log)
            cfg["_motion_pending"] = False

            if not wp_goal.get("photo", False):
                messages.put("[home] ritorno alla posa iniziale completato.")
                continue

            try:
                frame, state, q_shot = acquire_waypoint(
                    sender=sender,
                    planner=planner,
                    bridge=bridge,
                    cfg=cfg,
                    guard=guard,
                    expected=expected,
                    wp_meta=wp_goal,
                    stop=stop,
                    messages=messages,
                    log=log,
                )
            except PhotoRejected as exc:
                messages.put(f"[{leg_idx}/{len(groups)}] {wp_goal['name']} -> SCATTO SALTATO: {exc}")
                continue

            T_shot, _ = camera_T_base(sender, T_c2g)
            if T_shot is None:
                messages.put("  FK non disponibile -> scatto scartato")
                continue
            T_flange = T_shot @ np.linalg.inv(T_c2g)

            tag = f"{n_saved + 1:04d}"
            img_name = f"img_{tag}.png"
            txt_name = f"pose_{tag}.txt"
            if not _save_image_pose_pair(
                frame, os.path.join(rgb_dir, img_name), T_flange, os.path.join(poses_dir, txt_name)
            ):
                messages.put(f"  salvataggio {img_name}/{txt_name} fallito -> scatto scartato")
                continue
            n_saved += 1

            depth_rel = None
            if cam.depth_enabled and bool(wp_goal.get("depth", True)):
                depth = cam.grab_depth()
                if depth is not None:
                    depth_name = f"depth{tag}.png"
                    cv.imwrite(os.path.join(depth_dir, depth_name), depth)
                    depth_rel = f"depth/{depth_name}"

            manifest.append({
                "index": leg_idx,
                "image": f"rgb/{img_name}",
                "depth": depth_rel,
                "pose_txt": f"poses/{txt_name}",
                "pose_frame": "flange",
                "layer": wp_goal.get("layer"),
                "azim_deg": wp_goal.get("azim_deg"),
                "detected_marker_count": len(state["observed_ids"]),
                "observed_ids": state["observed_ids"],
                "centering_error_px": round(target_error_px(state, cfg), 2),
                "joints_deg": q_shot,
            })
            messages.put(
                f"[{leg_idx}/{len(groups)}] salvata rgb/{img_name} + poses/{txt_name} "
                f"(ArUco={len(state['observed_ids'])}, err={target_error_px(state, cfg):.1f}px)"
            )

        messages.put(f"[done] acquisizione completata: {n_saved} coppie immagine/posa in {out_dir}")

    except BaseException as exc:
        messages.put(f"[INTERROTTO] {exc}")
    finally:
        if sender is not None:
            if cfg.get("_motion_pending"):
                try:
                    check(sender.rpc.StopMotion(), "StopMotion finale")
                except BaseException as exc:
                    messages.put(f"[SAFETY] STOP NON CONFERMATO: {exc}")
            sender.close()
        if planner is not None and not cfg.get("_planner_stuck"):
            planner.close()
        if os.path.isdir(out_dir) and not (dry_run or plan_only):
            manifest = finalize_dataset(out_dir, manifest)
            with open(os.path.join(out_dir, "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)
            with open(os.path.join(out_dir, "servo_log.json"), "w") as f:
                json.dump(log, f, indent=2, allow_nan=False)
        messages.put(None)


def _poll_camera_frame(cam, last_idx):
    """Legge il frame più recente senza bloccare (supporta VimbaCamera e RealSenseCamera)."""
    if hasattr(cam, "_next"):
        img, idx = cam._next(last_idx, 0.0)
        return (None, last_idx) if img is None else (img.copy(), idx)
    img = cam.latest()
    return (None, last_idx) if img is None else (img.copy(), last_idx + 1)


def main():
    ap = argparse.ArgumentParser(description="Layered acquisition with continuous visual servoing")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="unified pipeline config")
    ap.add_argument("--camera", choices=["realsense", "gc1020c"], default=None, help="override camera type")
    ap.add_argument("--sample", default=None, help="override sample_name")
    ap.add_argument("--overwrite", action="store_true", help="replace existing acquisition")
    ap.add_argument("--ip", default=None, help="robot IP")
    ap.add_argument("--marker-ids", nargs="+", type=int, default=(), help="optional target ArUco IDs")
    ap.add_argument("--map-file", default="mappa_aruco.json", help="3D ArUco map JSON path")
    ap.add_argument("--vision-latency", type=float, default=0.0, help="measured video latency (s)")
    ap.add_argument("--plan-only", action="store_true", help="create 3D ArUco map only, no robot motion")
    ap.add_argument("--dry-run", action="store_true", help="map + plan poses/trajectory, no robot motion")
    ap.add_argument("--no-gui", action="store_true", help="disable OpenCV live window")
    args = ap.parse_args()

    cfg = load_config(args.config, sample=args.sample, camera_type=args.camera)
    if args.ip:
        cfg.setdefault("robot", {})["ip"] = args.ip
    cfg.update(
        _map_file=args.map_file,
        _vision_latency=args.vision_latency,
        marker_ids=list(args.marker_ids),
    )

    if not (args.dry_run or args.plan_only):
        prepare_out_dir(cfg["_out_dir"], overwrite=args.overwrite)

    stop = threading.Event()
    messages = queue.Queue()
    bridge = FastFrames(stop)
    cam = None
    worker_thread = None
    window = "ACQUIRE + VISUO SERVOING - Q interrompe"
    status = "Avvio telecamera..."
    finished = False

    try:
        cam = open_camera(cfg["camera"])
        K, D = resolve_intrinsics(cfg, cam)
        cfg["camera"]["width"], cfg["camera"]["height"] = int(cam.w), int(cam.h)

        if not args.no_gui:
            cv.namedWindow(window, cv.WINDOW_NORMAL)
            cv.resizeWindow(window, 960, int(round(960 * cam.h / cam.w)))

        last_frame_t = time.monotonic()
        frame = None
        frame_idx = 0

        while not finished:
            new_img, frame_idx = _poll_camera_frame(cam, frame_idx)
            if new_img is not None:
                frame = new_img
                last_frame_t = time.monotonic()
                bridge.publish(frame)

            if time.monotonic() - last_frame_t > 3.0:
                raise RuntimeError("Video assente per oltre 3 secondi")

            if frame is not None:
                if worker_thread is None:
                    worker_thread = threading.Thread(
                        target=acquisition_worker,
                        args=(cfg, bridge, cam, K, D, stop, messages, args.dry_run, args.plan_only),
                        daemon=True,
                    )
                    worker_thread.start()

                if not args.no_gui:
                    shown = frame.copy()
                    cv.putText(shown, status[:100], (15, 30), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                    if bridge.fast_state is not None:
                        st = bridge.fast_state
                        mode = "VISIONE + MAPPA" if st["visual_feedback_fresh"] else "SOLO MAPPA"
                        info = f"ArUco completi: {len(st['observed_ids'])} | {mode}"
                        cv.putText(shown, info, (15, 60), cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                        if st.get("visual_warning"):
                            cv.putText(
                                shown, str(st["visual_warning"])[:110], (15, 90),
                                cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2,
                            )
                    cv.imshow(window, shown)

            while not messages.empty():
                msg = messages.get()
                if msg is None:
                    finished = True
                else:
                    status = msg
                    print(msg, flush=True)

            if not args.no_gui:
                if (cv.waitKey(1) & 0xFF) == ord("q"):
                    stop.set()
                    break
                if cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                    stop.set()
                    break
            else:
                time.sleep(0.005)
    finally:
        stop.set()
        if worker_thread is not None:
            worker_thread.join(timeout=2.0)
        if cam is not None:
            cam.stop()
        if not args.no_gui:
            cv.destroyAllWindows()
        while not messages.empty():
            msg = messages.get()
            if msg is not None:
                print(msg, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interruzione richiesta")
    except Exception as exc:
        raise SystemExit(f"ERRORE: {exc}")
