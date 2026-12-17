#!/usr/bin/env python3
# =============================================================================
#  acquire_new_camera_visuoservo.py — acquisizione a layer con trasferimenti
#  ServoJ continui, costruita SOPRA acquire.py (pipeline SpectraBreast-Full)
# -----------------------------------------------------------------------------
#  Cosa viene da acquire.py (invariato, importato, non copiato):
#    - RobotIO (connessione via spectra.robot_link, FK/IK native del controller),
#      convenzione Euler, intrinseche, hand-eye, config unica configs/default.yaml;
#    - bootstrap (centroide + normale del provino, mediana per marker);
#    - generate_poses + _reorder_poses_min_travel + plan_sequence: IK vicina alla
#      posa precedente, roll libero entro planning.roll_range_deg, percorsi in
#      spazio giunti controllati da CollisionGuard, pose "via" sopra il provino
#      per cambiare configurazione del braccio;
#    - CollisionGuard (URDF+FCL validato contro GetForwardKin) + backstop nativo;
#    - recenter (servo closed-loop alla posa, correzioni controllate dal guard);
#    - salvataggio dataset per Vision (rgb/, poses/, camera_parameters/, manifest,
#      SHA256SUMS, _discarded/) e ritorno alla posa iniziale.
#
#  Cosa aggiunge (le idee della versione precedente, rifatte in modo sicuro):
#    1. TRASFERIMENTI CONTINUI con ServoJ (16 ms) lungo il percorso in SPAZIO
#       GIUNTI pianificato: traiettoria quintica a jerk limitato, calcolata e
#       controllata per intero (collisioni ogni servo_transfer.check_step_deg)
#       PRIMA di muovere. Nel ciclo a 16 ms nessuna IK/FK/immagine: solo ServoJ
#       e controlli sullo stato (errori, sicurezza, inseguimento).
#    2. LOOK-AT durante il trasferimento, quando e' fattibile: i nodi della
#       linea in giunti vengono ruotati verso il centroide (rotazione minima,
#       IK vicina al nodo precedente) solo se la soluzione resta entro
#       look_at_max_dev_deg dalla linea pianificata e passa il controllo
#       collisioni; altrimenti quel tratto resta la linea in giunti (come
#       MoveJ). Una IK fallita NON e' piu' un errore fatale.
#    3. GATE FOTO: dopo recenter servono almeno photo_min_markers ArUco INTERI
#       (4 vertici dentro photo_margin_px); se mancano, rotazione attorno
#       all'asse ottico (+-5..+-20 gradi, ordinate con la mappa dei vertici del
#       bootstrap) e nuovo tentativo; altrimenti lo scatto viene saltato.
#    4. Se lo stream ServoJ si interrompe, il robot viene fermato e il tratto
#       viene completato con MoveJ (percorso ricontrollato dal guard).
#
#  PERCHE' LA VERSIONE PRECEDENTE DAVA ERRORE 112 (IK impossibile)
#    Interpolava la posa CAMERA (SLERP attorno al centroide, look-at con y di
#    riferimento fissa) e chiedeva una IK per ogni nodo ogni 2.5 mm. Girando
#    attorno al provino con il roll bloccato rispetto al mondo J6 deve ruotare
#    di ~360 gradi per giro: oltre i +-175 gradi del FR5 GetInverseKinRef non ha
#    soluzione vicina -> 112, e il primo nodo fallito abortiva tutto. Qui il
#    ramo IK lo decide plan_sequence (come in acquire.py) e il look-at e' solo
#    una deviazione limitata attorno a quel percorso.
# -----------------------------------------------------------------------------
#  Uso (dalla ROOT del repo, come `spectra acquire`):
#    uv run python spectra/acquisition/acquire_new_camera_visuoservo.py preview --offline
#    uv run python spectra/acquisition/acquire_new_camera_visuoservo.py preview
#    uv run python spectra/acquisition/acquire_new_camera_visuoservo.py run --sample SB030
#    ... run --transfer movej      (stessa pipeline, trasferimenti MoveJ)
#    verify / live / reset         -> identici a `spectra acquire`
#
#  Parametri: sezione opzionale acquisition.servo_transfer in configs/default.yaml
#  (default in TRANSFER_DEFAULTS qui sotto).
# =============================================================================
import argparse
import json
import math
import os
import sys
import threading
import time

import cv2 as cv
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))              # spectra/acquisition
REPO_ROOT = os.path.dirname(os.path.dirname(ROOT))             # SpectraBreast-Full
for _p in (ROOT, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import acquire as A  # noqa: E402  (la pipeline: unica fonte di verita')
from servo_support import (  # noqa: E402
    NominalPath, StreamFault, check_points, sample_path, stream_servoj)

#: acquisition.servo_transfer: ogni chiave e' sovrascrivibile da YAML.
TRANSFER_DEFAULTS = {
    "mode": "servoj",            # servoj | movej
    "period_s": 0.016,           # periodo ServoJ (62.5 Hz)
    "joint_vel_deg_s": 10.0,     # limiti della traiettoria ServoJ
    "joint_acc_deg_s2": 20.0,
    "joint_jerk_deg_s3": 100.0,
    "camera_speed_mm_s": 40.0,   # velocita' max della camera durante il trasferimento
    "node_step_deg": 5.0,        # nodi della linea in giunti (traiettoria senza look-at)
    "look_at": True,             # look-at al centroide durante i trasferimenti diretti
    "look_at_step_deg": 2.0,     # passo dei nodi look-at (max giunto)
    "look_at_max_dev_deg": 12.0, # deviazione max dalla linea pianificata, per giunto
    "check_step_deg": 1.0,       # controllo collisioni ogni X gradi di moto (max giunto)
    "tracking_tol_deg": 1.5,     # errore inseguimento ammesso (+ velocita' x tracking_lag_s)
    "tracking_lag_s": 0.2,
    "lateness_s": 0.008,         # ritardo max di un invio ServoJ
    "hold_s": 0.1,               # pacchetti fermi sulla posa finale prima di ServoMoveEnd
    "settle_timeout_s": 3.0,     # attesa robot fermo dopo lo stream
    "photo_min_markers": 3,      # ArUco INTERI richiesti per lo scatto (0 = gate off)
    "photo_margin_px": 40,       # i 4 vertici devono stare a >= X px dal bordo
    "framing_roll_deg": [5, 10, 15, 20],
    "framing_attempts": 3,
    "monitor_vision": True,      # log ArUco visti durante i trasferimenti (solo log)
    "monitor_hz": 4.0,
}


def transfer_cfg(cfg):
    tc = dict(TRANSFER_DEFAULTS)
    tc.update(cfg.get("servo_transfer") or {})
    if tc["mode"] not in ("servoj", "movej"):
        raise SystemExit(f"[config] servo_transfer.mode must be servoj|movej, got {tc['mode']!r}")
    return tc


def _jmax(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


# -----------------------------------------------------------------------------
#  FK camera locale (per pianificare i nodi senza una RPC per nodo)
# -----------------------------------------------------------------------------
def make_camera_fk(guard, robot, T_c2g):
    """giunti (deg) -> T camera->base (mm). Con il guard validato usa la catena
    URDF + offset wrist3->flangia misurato da guard.validate (entro
    collision.validate_tol_mm / _deg da GetForwardKin); altrimenti GetForwardKin.
    Serve solo a orientare i nodi look-at e a limitare la velocita' camera: i
    giunti comandati vengono sempre dalla IK del controller o dal planner."""
    T_c2g = np.asarray(T_c2g, float)
    if guard is not None and guard.available and guard.validated:
        model = guard.model

        def fk(q):
            W = model.fk(np.deg2rad(np.asarray(q, float)))["wrist3_link"] @ model.T_flange2tcp
            W = W.copy()
            W[:3, 3] *= 1000.0
            return W @ T_c2g
        return fk

    def fk_rpc(q):
        p = robot.forward_kin(list(map(float, q)))
        if p is None:
            raise RuntimeError("GetForwardKin non disponibile")
        return A.pose_to_T(p) @ T_c2g
    return fk_rpc


# -----------------------------------------------------------------------------
#  Pianificazione di un trasferimento (robot fermo: qui si puo' fare IK)
# -----------------------------------------------------------------------------
def lookat_nodes(robot, fk_cam, q0, q1, centroid, T_c2g, tc, gimbal_margin):
    """Nodi lungo la linea in giunti q0->q1 con l'asse ottico ruotato verso il
    centroide (rotazione minima: il roll segue quello del percorso). Ritorna
    (nodi (N,6), None) oppure (None, motivo): in quel caso si usa la linea."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(2, int(math.ceil(_jmax(q0, q1) / float(tc["look_at_step_deg"]))))
    max_dev = float(tc["look_at_max_dev_deg"])
    max_step = 3.0 * _jmax(q0, q1) / n + 2.0          # continuita' del ramo IK
    nodes, prev = [q0], q0
    for k in range(1, n):
        s = k / n
        q_lin = q0 + s * (q1 - q0)
        T = fk_cam(q_lin)
        to_c = np.asarray(centroid, float) - T[:3, 3]
        if np.linalg.norm(to_c) < 50.0:
            return None, f"camera a <50 mm dal centroide (s={s:.2f})"
        Tn = T.copy()
        Tn[:3, :3] = A._rot_towards(T[:3, 2], to_c, 1.0) @ T[:3, :3]
        flange = A.gripper_pose_from_camera_T(Tn, T_c2g)
        if abs(abs(flange[4]) - 90.0) < gimbal_margin:
            return None, f"zona gimbal lock (s={s:.2f})"
        q = robot.inverse_kin_near(flange, prev.tolist())
        if q is None:
            return None, f"IK senza soluzione (s={s:.2f})"
        q = np.asarray(q, float)
        if _jmax(q, q_lin) > max_dev:
            return None, f"look-at richiede {_jmax(q, q_lin):.0f} deg dalla linea (s={s:.2f})"
        if _jmax(q, prev) > max_step:
            return None, f"salto di ramo IK {_jmax(q, prev):.0f} deg (s={s:.2f})"
        nodes.append(q)
        prev = q
    if _jmax(q1, prev) > max_step:
        return None, "salto di ramo IK sull'ultimo nodo"
    nodes.append(q1)
    return np.array(nodes), None


def line_nodes(q0, q1, step_deg):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    n = max(1, int(math.ceil(_jmax(q0, q1) / float(step_deg))))
    return np.array([q0 + (k / n) * (q1 - q0) for k in range(n + 1)])


def timed_samples(nodes, fk_cam, tc):
    """Traiettoria a jerk limitato attraverso i nodi, campionata a period_s."""
    pos = np.array([fk_cam(q)[:3, 3] for q in nodes]) if tc["camera_speed_mm_s"] else None
    path = NominalPath(nodes, pos, period=float(tc["period_s"]),
                       velocity=float(tc["joint_vel_deg_s"]),
                       acceleration=float(tc["joint_acc_deg_s2"]),
                       jerk=float(tc["joint_jerk_deg_s3"]),
                       camera_speed=tc["camera_speed_mm_s"] or None)
    return sample_path(path, float(tc["period_s"])), path.duration


def check_samples(guard, q0, samples, tc):
    """Controllo collisioni denso della traiettoria campionata (configurazioni
    reali che il robot attraversera', non la sola linea ideale)."""
    if guard is None or not (guard.available and guard.validated):
        return True, "guard non attivo", 0
    vmax = float(tc["joint_vel_deg_s"]) * float(tc["period_s"]) * 1.05 + 1e-6
    steps = np.max(np.abs(np.diff(np.vstack([q0, samples]), axis=0)), axis=1)
    if np.max(steps) > vmax:
        return False, f"incremento ServoJ {np.max(steps):.3f} deg > {vmax:.3f}", 0
    idx = check_points(q0, samples, float(tc["check_step_deg"]))
    for i in idx:
        ok, reasons = guard.config_safe(samples[i])
        if not ok:
            return False, f"t={(i + 1) * tc['period_s']:.2f}s: " + "; ".join(reasons), len(idx)
    return True, "", len(idx)


def plan_leg(robot, guard, fk_cam, q_prev, wp, q_home, target, T_c2g, cfg, tc):
    """Come il loop di esecuzione di acquire.run_acquire: percorso pianificato
    (diretto o via), ricontrollato dalla posizione REALE del robot, altrimenti
    guard.plan_move (IK alternativa, deviazione via home). Poi traiettoria
    temporizzata per ogni tratto, con look-at sul tratto diretto finale se
    fattibile. Ritorna il dict della tratta oppure (None, motivo)."""
    seq = [list(q) for q in wp.get("via", [])] + [list(wp["joints"])]
    pts = [list(q_prev)] + seq
    if wp.get("planned") and all(A._path_ok(guard, pts[k], pts[k + 1]) for k in range(len(seq))):
        mode = "via" if wp.get("via") else "direct"
        info = "pianificato" + (" (via sopra il provino)" if wp.get("via") else "")
    elif guard is not None:
        mode, seq, info = guard.plan_move(q_prev, wp, q_home)
        if mode == "skip":
            return None, info
    else:
        mode, seq, info = "direct", [list(wp["joints"])], ""
    gimbal = float(cfg.get("visibility", {}).get("gimbal_lock_margin_deg", 12))
    segments, a = [], np.asarray(q_prev, float)
    for k, b in enumerate(seq):
        b = np.asarray(b, float)
        seg = {"q0": a, "q1": b, "lookat": False, "why": "", "checks": 0}
        tries = []
        if tc["look_at"] and mode == "direct" and k == len(seq) - 1 and _jmax(a, b) > 1.0:
            nodes, why = lookat_nodes(robot, fk_cam, a, b, target["centroid"], T_c2g, tc, gimbal)
            if nodes is not None:
                tries.append(("lookat", nodes))
            else:
                seg["why"] = why
        tries.append(("line", line_nodes(a, b, tc["node_step_deg"])))
        for kind, nodes in tries:
            samples, dur = timed_samples(nodes, fk_cam, tc)
            ok, why, nchk = check_samples(guard, a, samples, tc)
            if ok:
                seg.update(samples=samples, duration=dur, lookat=(kind == "lookat"), checks=nchk)
                break
            if kind == "lookat":
                seg["why"] = f"look-at in collisione ({why})"
            else:
                return None, f"traiettoria in collisione al controllo fine: {why}"
        segments.append(seg)
        a = b
    return {"mode": mode, "info": info, "segments": segments, "q_final": seq[-1]}, None


# -----------------------------------------------------------------------------
#  Esecuzione: ServoJ (con fallback MoveJ) o MoveJ
# -----------------------------------------------------------------------------
def _state(robot):
    return robot.rpc.robot_state_pkg


def wait_still(robot, q_goal, timeout):
    """Attende robot fermo (motion_done) e vicino a q_goal. Ritorna i giunti."""
    t_end = time.time() + timeout
    q = None
    while time.time() < t_end:
        st = _state(robot)
        q = [float(v) for v in st.jt_cur_pos]
        if int(st.motion_done) == 1 and _jmax(q, q_goal) < 0.1:
            return q
        time.sleep(0.02)
    return robot.get_joints() or q


def stream_segment(robot, seg, tc, stop, rec):
    """Un tratto con ServoJ. Solleva StreamFault (robot gia' fermato)."""
    from spectra import robot_link
    rpc = robot.rpc
    period = float(tc["period_s"])
    st = _state(robot)               # stato CNDE (proprio o condiviso via robot_link)
    q_now = robot.get_joints()
    if q_now is None or _jmax(q_now, seg["q0"]) > 0.1:
        raise StreamFault("Il robot non e' all'inizio del tratto pianificato")
    if int(st.motion_done) != 1:
        raise StreamFault("Robot ancora in moto prima dello stream")
    n_hold = max(1, int(round(float(tc["hold_s"]) / period)))
    packets = [np.asarray(q_now, float)] + list(seg["samples"]) + [seg["samples"][-1]] * n_hold
    tol = float(tc["tracking_tol_deg"]) + float(tc["joint_vel_deg_s"]) * float(tc["tracking_lag_s"])
    worst = [0.0]

    def health(k, q_cmd):
        if robot_link.state_age(rpc) > 0.1:
            raise StreamFault("Stato robot non aggiornato da >100 ms")
        if int(st.main_code) != 0:
            raise StreamFault(f"Errore controller {int(st.main_code)}/{int(st.sub_code)}")
        if int(st.safety_stop0_state) == 1 or int(st.safety_stop1_state) == 1:
            raise StreamFault("Arresto di sicurezza attivo")
        actual = [float(v) for v in st.jt_cur_pos]
        err = _jmax(actual, packets[max(0, k - 1)])
        worst[0] = max(worst[0], err)
        if err > tol:
            raise StreamFault(f"Inseguimento {err:.2f} deg > {tol:.2f} al pacchetto {k}")

    active = False
    records = []
    try:
        err = rpc.ServoMoveStart()
        if err:
            raise StreamFault(f"ServoMoveStart: codice {err}")
        active = True
        stream_servoj(rpc, packets, health, stop, period=period,
                      lateness=float(tc["lateness_s"]), records=records)
        err = rpc.ServoMoveEnd()
        active = False
        if err:
            raise StreamFault(f"ServoMoveEnd: codice {err}")
    except BaseException:
        if active:
            for name, fn in (("StopMotion", rpc.StopMotion), ("ServoMoveEnd", rpc.ServoMoveEnd)):
                try:
                    fn()
                except Exception as exc:
                    print(f"  [SAFETY] {name} non confermato: {exc}")
        raise
    finally:
        if records:
            rec.update(packets=len(records),
                       max_lateness_ms=round(max(r["lateness_ms"] for r in records), 2),
                       max_rpc_ms=round(max(r["rpc_ms"] for r in records), 2),
                       mean_rpc_ms=round(float(np.mean([r["rpc_ms"] for r in records])), 2),
                       rpc_spikes=sum(1 for r in records if r.get("rpc_spike")))
        rec["max_tracking_deg"] = round(worst[0], 3)
    return wait_still(robot, seg["q1"], float(tc["settle_timeout_s"]))


class TransferMonitor:
    """Thread di SOLO LOG durante i trasferimenti: ArUco visti/interi nel frame
    piu' recente (cam.peek, non consuma frame) e dove la FK mette il centroide.
    Non comanda nulla: la camera puntata al provino e' una proprieta' della
    traiettoria pianificata, qui la si misura."""

    def __init__(self, cam, robot, fk_cam, target, K, D, cfg, tc):
        self.cam, self.robot, self.fk_cam, self.target = cam, robot, fk_cam, target
        self.K, self.D, self.tc = K, D, tc
        self.W, self.H = int(cfg["camera"]["width"]), int(cfg["camera"]["height"])
        self.detector = A.make_detector(cfg["aruco"]["dictionary"])
        self.samples, self._stop, self._t = [], threading.Event(), None

    def __enter__(self):
        if self.tc["monitor_vision"] and hasattr(self.cam, "peek"):
            self._t = threading.Thread(target=self._run, name="transfer-monitor", daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=1.0)

    def _run(self):
        dt = 1.0 / max(0.5, float(self.tc["monitor_hz"]))
        while not self._stop.wait(dt):
            try:
                img, age = self.cam.peek()
                if img is None:
                    continue
                q = [float(v) for v in _state(self.robot).jt_cur_pos]
                T = self.fk_cam(q)
                px = A._project_px(self.target["centroid"], T, self.K, self.D)
                full = complete_markers(img, self.detector, None, self.W, self.H,
                                        float(self.tc["photo_margin_px"]))
                gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
                _, ids = A.detect_markers(self.detector, gray)
                self.samples.append({
                    "t": round(time.time(), 3), "frame_age_s": round(float(age), 3),
                    "markers": 0 if ids is None else int(len(ids)), "complete": len(full),
                    "centroid_err_px_fk": None if px is None else round(float(math.hypot(
                        px[0] - self.K[0, 2], px[1] - self.K[1, 2])), 1)})
            except Exception as exc:          # il monitor non deve mai fermare nulla
                self.samples.append({"t": round(time.time(), 3), "error": str(exc)[:120]})


def execute_leg(robot, guard, leg, wp, cfg, tc, stop, rec, monitor_args):
    """Esegue la tratta. ServoJ tratto per tratto; se uno stream si interrompe
    il resto va in MoveJ (dalla posizione reale, percorso ricontrollato).
    Ritorna codice errore MoveJ (0 = ok)."""
    tool, user = int(cfg["robot"]["tool"]), int(cfg["robot"]["user"])
    vel = float(cfg["robot"].get("vel", 20))
    use_servo = tc["mode"] == "servoj"
    rec["segments"] = []
    for k, seg in enumerate(leg["segments"]):
        srec = {"lookat": seg["lookat"], "planned_s": round(seg["duration"], 2),
                "lookat_off_reason": seg["why"] or None, "collision_checks": seg["checks"]}
        rec["segments"].append(srec)
        dp = wp["flange"] if k == len(leg["segments"]) - 1 else None
        t0 = time.time()
        if use_servo:
            try:
                with TransferMonitor(*monitor_args) as mon:
                    stream_segment(robot, seg, tc, stop, srec)
                srec["vision"] = mon.samples
                srec.update(transfer="servoj", actual_s=round(time.time() - t0, 2))
                continue
            except StreamFault as exc:
                print(f"  [servo] stream interrotto ({exc}): completo il tratto con MoveJ")
                srec["fault"] = str(exc)
                if stop.is_set():
                    raise
        # MoveJ: tratto intero (modalita' movej) o resto del tratto dopo un fault
        q_now = robot.get_joints()
        if q_now is None:
            return -1
        if guard is not None and not A._path_ok(guard, q_now, seg["q1"]):
            print("  [servo] MoveJ di completamento non sicuro dal punto raggiunto: tratta abbandonata")
            return -2
        err = robot.move_j(list(seg["q1"]), tool, user, vel, desc_pose=dp)
        srec.update(transfer="movej", actual_s=round(time.time() - t0, 2), movej_err=err)
        if err != 0:
            return err
    return 0


# -----------------------------------------------------------------------------
#  Gate foto: ArUco interi + correzione dell'inquadratura (roll ottico)
# -----------------------------------------------------------------------------
def _inside(px, W, H, m):
    p = np.asarray(px, float).reshape(-1, 2)
    return bool(np.isfinite(p).all() and np.all(p[:, 0] >= m) and np.all(p[:, 0] < W - m)
                and np.all(p[:, 1] >= m) and np.all(p[:, 1] < H - m))


def complete_markers(img, detector, known_ids, W, H, margin):
    """ID degli ArUco con TUTTI e 4 i vertici a >= margin px dal bordo
    (solo ID del bootstrap se known_ids non e' None)."""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img
    corners, ids = A.detect_markers(detector, gray)
    if ids is None:
        return []
    return sorted({int(i) for c, i in zip(corners, np.asarray(ids).ravel())
                   if (known_ids is None or int(i) in known_ids) and _inside(c, W, H, margin)})


def predicted_complete(T_c2b, corners_by_id, K, D, W, H, margin):
    n = 0
    for c in corners_by_id.values():
        pc = A.base_points_to_cam(c, T_c2b)
        if np.any(pc[:, 2] <= 1.0):
            continue
        uv = cv.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
        n += _inside(uv, W, H, margin)
    return n


def photo_gate(robot, cam, cfg, T_c2g, K, D, target, guard, tc, detector):
    """True se ci sono almeno photo_min_markers ArUco interi; altrimenti prova a
    ruotare la camera attorno all'asse ottico (il centroide resta al centro),
    con le rotazioni ordinate per ArUco interi previsti dalla mappa del bootstrap.
    Ogni correzione: IK vicina, salto giunti limitato, percorso controllato dal
    guard, MoveJ lento (servo.vel). Ritorna (ok, ids, gradi applicati)."""
    need = int(tc["photo_min_markers"])
    if need <= 0:
        return True, [], 0.0
    W, H = int(cfg["camera"]["width"]), int(cfg["camera"]["height"])
    m = float(tc["photo_margin_px"])
    known = set((target.get("centers_by_id") or {}).keys()) or None
    n_avg = max(2, int(cfg["camera"].get("n_avg_frames", 5)))

    def look():
        img = cam.grab(n_avg)
        return [] if img is None else complete_markers(img, detector, known, W, H, m)

    ids = look()
    if len(ids) >= need:
        return True, ids, 0.0
    print(f"  [photo] {len(ids)}/{need} ArUco interi: provo a ruotare l'inquadratura")
    T0, q = A.camera_T_base(robot, T_c2g)
    if T0 is None:
        return False, ids, 0.0
    sv = cfg.get("servo", {})
    tool, user = int(cfg["robot"]["tool"]), int(cfg["robot"]["user"])
    gimbal = float(cfg.get("visibility", {}).get("gimbal_lock_margin_deg", 12))
    cands = []
    for d in tc["framing_roll_deg"]:
        for deg in (-float(d), float(d)):
            T = T0.copy()
            T[:3, :3] = T0[:3, :3] @ A._Rz(math.radians(deg))
            n_pred = predicted_complete(T, target.get("corners_by_id") or {}, K, D, W, H, m)
            cands.append((-n_pred, abs(deg), deg, T))
    cands.sort(key=lambda c: (c[0], c[1]))
    for att, (neg, _, deg, T) in enumerate(cands[:int(tc["framing_attempts"])], 1):
        flange = A.gripper_pose_from_camera_T(T, T_c2g)
        if abs(abs(flange[4]) - 90.0) < gimbal:
            continue
        q_now = robot.get_joints()
        q_new = robot.inverse_kin_near(flange, q_now) if q_now is not None else None
        if q_new is None or _jmax(q_new, q_now) > float(sv.get("max_joint_step_deg", 20)):
            continue
        if not A._path_ok(guard, q_now, q_new):
            print(f"  [photo] roll {deg:+.0f} deg in collisione: saltato")
            continue
        if robot.move_j(q_new, tool, user, float(sv.get("vel", 10)), desc_pose=flange) != 0:
            continue
        cam.settle(float(sv.get("settle_before_detect_s", 0.4)))
        ids = look()
        print(f"  [photo] tentativo {att}: roll {deg:+.0f} deg -> {len(ids)} ArUco interi "
              f"(previsti {-neg})")
        if len(ids) >= need:
            return True, ids, deg
    return False, ids, 0.0


# -----------------------------------------------------------------------------
#  Acquisizione
# -----------------------------------------------------------------------------
def run_acquire_servo(cfg, robot, T_c2g, K, D, cam, out_dir, use_viz=True):
    tc = transfer_cfg(cfg)
    tool, user = int(cfg["robot"]["tool"]), int(cfg["robot"]["user"])
    vel = float(cfg["robot"].get("vel", 20))
    dwell = float(cfg["robot"].get("dwell_s", 2.5))
    pt_gate = float(cfg["robot"].get("pointing_gate_deg", 15.0))
    dry = bool(cfg.get("_dry_run"))

    # 1) bootstrap + pose + ordine + guard + plan_sequence: ESATTAMENTE acquire.py
    target = A.bootstrap(robot, cam, cfg, T_c2g, K, D)
    poses = A.generate_poses(target, cfg, robot, T_c2g, K, D)
    q_home = robot.get_joints()
    poses = A._reorder_poses_min_travel(poses, q_home)
    guard = None
    try:
        from collision_guard import CollisionGuard
        guard = CollisionGuard(cfg, robot, A.pose_to_T, robot.forward_kin,
                               T_c2g=T_c2g, euler_order=A._EULER)
        if guard.enable and guard.available:
            guard.set_target(target["centroid"])
            guard.validate([wp["joints"] for wp in poses])
        if not guard.enable:
            guard = None
    except Exception as e:
        print(f"[collision] warning: guard non inizializzato ({e})")
        guard = None
    poses = A.plan_sequence(poses, q_home, target, cfg, robot, T_c2g, K, D, guard)
    guard_ok = guard is not None and guard.available and guard.validated
    if guard is not None and guard.available and not guard.validated:
        print("\n[ABORT] Controllo collisioni attivo ma modello NON validato: stop.")
        return out_dir, 0
    if tc["mode"] == "servoj" and not guard_ok:
        print("[servo] nessun CollisionGuard validato: lo streaming ServoJ richiede il "
              "controllo predittivo -> trasferimenti in MoveJ.")
        tc["mode"] = "movej"
    fk_cam = make_camera_fk(guard, robot, T_c2g)

    # 2) PREVIEW: tutte le tratte calcolate dalle posizioni pianificate
    if dry:
        q_prev, tot, n_look, n_skip = q_home, 0.0, 0, 0
        for i, wp in enumerate(poses, 1):
            leg, why = plan_leg(robot, guard, fk_cam, q_prev, wp, q_home, target, T_c2g, cfg, tc)
            if leg is None:
                n_skip += 1
                print(f"  [{i:2d}] {wp['layer']:>14} az={wp['azim_deg']:>5.0f} -> SALTATA: {why}")
                continue
            d = sum(s["duration"] for s in leg["segments"])
            tot += d
            n_look += any(s["lookat"] for s in leg["segments"])
            reasons = "; ".join(s["why"] for s in leg["segments"] if s["why"])
            print(f"  [{i:2d}] {wp['layer']:>14} az={wp['azim_deg']:>5.0f} {leg['mode']:>6} "
                  f"{len(leg['segments'])} tratti {d:5.1f}s "
                  f"look-at={'si' if any(s['lookat'] for s in leg['segments']) else 'no'}"
                  f"  ctrl={sum(s['checks'] for s in leg['segments'])}"
                  + (f"  ({reasons})" if reasons else ""))
            q_prev = leg["q_final"]
        print(f"\n[preview] {len(poses) - n_skip}/{len(poses)} tratte fattibili, look-at su {n_look}, "
              f"trasferimenti ServoJ ~{tot:.0f} s totali (servo alla posa e dwell esclusi). "
              "Nessun movimento.")
        if use_viz:
            _preview_viz(cfg, K, D, T_c2g, target, poses, q_home, robot, guard, cam)
        return out_dir, 0

    # 3) RUN
    rgb_dir, depth_dir = os.path.join(out_dir, "rgb"), os.path.join(out_dir, "depth")
    poses_dir, camparam_dir = os.path.join(out_dir, "poses"), os.path.join(out_dir, "camera_parameters")
    for d in (out_dir, rgb_dir, depth_dir, poses_dir, camparam_dir):
        os.makedirs(d, exist_ok=True)
    np.save(os.path.join(camparam_dir, "intrinsics.npy"), np.asarray(K, float))
    np.save(os.path.join(camparam_dir, "distortions.npy"), np.asarray(D, float).ravel())
    with open(os.path.join(camparam_dir, "intrinsics_source.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.get("_intrinsics_source", {}), f, indent=2)
    cam2ee = np.asarray(T_c2g, float).copy()
    cam2ee[:3, 3] /= 1000.0
    np.save(os.path.join(camparam_dir, "camera2ee.npy"), cam2ee)

    viz = None
    if use_viz:
        viz = _start_viz(cfg, K, D, T_c2g, target, poses, cam)
    if guard is not None:
        guard.enable_native_backstop()
    live = A.LiveView.create(cam) if cfg["camera"].get("live_view") else None

    detector = A.make_detector(cfg["aruco"]["dictionary"])
    stop = threading.Event()
    manifest, servo_log = [], []
    MAXFAIL, fails, n_saved = 3, 0, 0
    q_prev = q_home
    print("\n" + "=" * 60 + f"\n  ESECUZIONE (trasferimenti {tc['mode']})\n" + "=" * 60)
    try:
        for i, wp in enumerate(poses, 1):
            tag_wp = f"[{i}/{len(poses)}] {wp['layer']} az={wp['azim_deg']:.0f}"
            rec = {"pose": i, "layer": wp["layer"], "azim_deg": wp["azim_deg"]}
            servo_log.append(rec)
            if live is not None:
                live.set(pose=i, total=len(poses), layer=wp["layer"], phase="moving")
            q_now = robot.get_joints() or q_prev
            leg, why = plan_leg(robot, guard, fk_cam, q_now, wp, q_home, target, T_c2g, cfg, tc)
            if leg is None:
                print(f"{tag_wp} -> SALTATA: {why}")
                rec["skipped"] = why
                continue
            look = any(s["lookat"] for s in leg["segments"])
            print(f"{tag_wp} -> {leg['mode']} ({leg['info']}), {tc['mode']}"
                  f"{' + look-at' if look else ''}, "
                  f"{sum(s['duration'] for s in leg['segments']):.1f}s")
            rec.update(route=leg["mode"], info=leg["info"])
            if viz is not None:
                viz.reveal_robot()
            err = execute_leg(robot, guard, leg, wp, cfg, tc, stop, rec,
                              (cam, robot, fk_cam, target, K, D, cfg, tc))
            if err != 0:
                fails += 1
                print(f"  trasferimento fallito (codice {err}, safety={robot.safety_code()}) "
                      f"[{fails}/{MAXFAIL}]")
                rec["failed"] = err
                if fails >= MAXFAIL:
                    print(f"\n[SAFETY] {fails} fallimenti consecutivi: stop. Controllare gli "
                          "allarmi e fare reset prima di ripartire.")
                    break
                q_prev = robot.get_joints() or q_prev
                continue
            fails = 0
            q_prev = robot.get_joints() or leg["q_final"]

            # pointing gate (come acquire.py)
            T_c2b, _ = A.camera_T_base(robot, T_c2g)
            if T_c2b is not None:
                to_c = target["centroid"] - T_c2b[:3, 3]
                to_c = to_c / (np.linalg.norm(to_c) + 1e-9)
                pe = math.degrees(math.acos(max(-1.0, min(1.0, float(T_c2b[:3, 2] @ to_c)))))
                rec["pointing_err_deg"] = round(pe, 2)
                if i == 1 and pe > pt_gate:
                    print(f"\n[ABORT] Prima posa: asse ottico a {pe:.0f} deg dal centroide "
                          f"(>{pt_gate:.0f}). Catena non corretta: `spectra acquire verify`.")
                    break

            # servo closed-loop alla posa (acquire.recenter) + gate foto
            if live is not None:
                live.set(phase="centring (servo)")
            if not A.recenter(robot, cam, cfg, T_c2g, K, D, target, guard=guard):
                print("  provino non in vista -> scatto SALTATO")
                rec["shot"] = "no markers"
                continue
            ok, ids, roll_fix = photo_gate(robot, cam, cfg, T_c2g, K, D, target, guard, tc, detector)
            rec.update(complete_markers=ids, framing_roll_deg=roll_fix)
            if not ok:
                print(f"  solo {len(ids)} ArUco interi (< {tc['photo_min_markers']}) -> scatto SALTATO")
                rec["shot"] = "photo gate"
                q_prev = robot.get_joints() or q_prev
                continue
            q_prev = robot.get_joints() or q_prev

            if live is not None:
                live.set(phase="settling")
            cam.settle(dwell)
            img = cam.grab(int(cfg["camera"].get("n_avg_frames", 5)))
            if img is None:
                print("  nessun frame -> scatto saltato")
                continue
            T_shot, q_shot = A.camera_T_base(robot, T_c2g)
            if T_shot is None:
                print("  FK non disponibile -> scatto SCARTATO (immagine senza posa)")
                continue
            T_flange = T_shot @ np.linalg.inv(T_c2g)
            tag = f"{n_saved + 1:04d}"
            img_name, txt_name = f"img_{tag}.png", f"pose_{tag}.txt"
            if not A._save_image_pose_pair(img, os.path.join(rgb_dir, img_name),
                                           T_flange, os.path.join(poses_dir, txt_name)):
                print(f"  salvataggio {img_name}/{txt_name} fallito -> scatto SCARTATO")
                continue
            n_saved += 1
            rec["shot"] = img_name
            if live is not None:
                live.set(saved=n_saved, phase="saved")
            if viz is not None:
                viz.log_capture(img, tag)
                viz.log_photo_pose(T_shot, tag)
            depth_rel = None
            if bool(wp.get("depth", True)):
                depth = cam.grab_depth()
                if depth is not None:
                    depth_rel = f"depth/depth{tag}.png"
                    cv.imwrite(os.path.join(out_dir, depth_rel), depth)
            manifest.append({"index": i, "image": f"rgb/{img_name}", "depth": depth_rel,
                             "pose_txt": f"poses/{txt_name}", "pose_frame": "flange",
                             "layer": wp["layer"], "azim_deg": wp["azim_deg"],
                             "flange_cmd": wp["flange"], "joints_cmd": wp["joints"],
                             "joints_deg": q_shot, "transfer": tc["mode"],
                             "complete_markers": ids, "framing_roll_deg": roll_fix})
            print(f"  salvata rgb/{img_name} (+ poses/{txt_name}), ArUco interi {len(ids)}")

        _return_home(robot, guard, cfg, target, T_c2g, q_home, tool, user, vel)
    except KeyboardInterrupt:
        stop.set()
        print("\n[INTERROTTO] Ctrl-C")
        raise
    finally:
        stop.set()
        if live is not None:
            live.stop()
        if viz is not None:
            viz.finalize()
        manifest = A.finalize_dataset(out_dir, manifest)
        with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        try:
            with open(os.path.join(out_dir, "servo_log.json"), "w", encoding="utf-8") as f:
                json.dump({"servo_transfer": tc, "poses": servo_log}, f, indent=1, default=str)
        except Exception as exc:
            print(f"[log] servo_log.json non scritto: {exc}")
    print(f"\nFatto. {len(manifest)} coppie immagine/posa in {out_dir}")
    return out_dir, len(manifest)


def _return_home(robot, guard, cfg, target, T_c2g, q_home, tool, user, vel):
    """Ritorno alla posa iniziale: stessa logica di acquire.run_acquire."""
    q_prev = robot.get_joints()
    if q_home is None or q_prev is None:
        return
    safe, reasons = (guard.path_safe(q_prev, q_home) if guard is not None else (True, []))
    if safe:
        print(f"\n[home] ritorno alla posa iniziale: MoveJ {[round(v, 1) for v in q_home]}")
        robot.move_j(q_home, tool, user, vel)
        return
    route = A._via_route(q_prev, [q_home],
                         A._via_configs(target, cfg, robot, T_c2g, guard, None), guard)
    if route is not None:
        print("\n[home] ritorno tramite una posa sopra il provino")
        if robot.move_j(route[0], tool, user, vel) == 0:
            robot.move_j(q_home, tool, user, vel)
    else:
        print(f"\n[home] ritorno NON sicuro ({'; '.join(reasons)}): robot lasciato dov'e'.")


def _preview_viz(cfg, K, D, T_c2g, target, poses, q_home, robot, guard, cam):
    try:
        from pipeline_viz import PipelineViz
        viz = PipelineViz(cfg, K, T_c2g=T_c2g, euler_order=A._EULER)
        viz.start(target["centroid"])
        if viz.ready:
            viz.show_pose_preview(poses)
            viz.show_plan_playback(q_home, poses, robot.forward_kin,
                                   check=guard.config_safe if guard is not None else None)
    except Exception as e:
        print(f"[viz] warning: preview Rerun non avviata ({e})")


def _start_viz(cfg, K, D, T_c2g, target, poses, cam):
    try:
        from pipeline_viz import PipelineViz
        viz = PipelineViz(cfg, K, T_c2g=T_c2g, euler_order=A._EULER)
        viz.start(target["centroid"])
        if not viz.ready:
            return None
        viz.attach_camera(cam, aruco=cfg.get("aruco"), D=D)
        viz.show_pose_preview(poses)
        viz.wait_prelude()
        viz.begin_robot_phase(cfg.get("robot", {}).get("ip", "192.168.58.2"))
        return viz
    except Exception as e:
        print(f"[viz] warning: viz non avviata ({e})")
        return None


# -----------------------------------------------------------------------------
#  Entry point (stesse modalita' di `spectra acquire`)
# -----------------------------------------------------------------------------
def run(config=A.DEFAULT_CONFIG, mode="run", *, sample=None, ip=None, no_viz=False,
        overwrite=False, offline=False, transfer=None):
    if mode in ("verify", "live", "reset"):
        return A.run(config, mode, sample=sample, ip=ip, no_viz=no_viz)
    if mode not in ("run", "preview"):
        raise SystemExit(f"modalita' {mode!r}: run | preview | verify | live | reset")
    if offline and mode != "preview":
        raise SystemExit("--offline funziona solo con preview")
    cfg = A.load_config(str(config), sample=sample)
    cfg["_t_main0"] = time.time()
    if transfer:
        cfg.setdefault("servo_transfer", {})["mode"] = transfer
    transfer_cfg(cfg)                                   # valida subito la sezione
    if mode == "run":
        A.prepare_out_dir(cfg["_out_dir"], overwrite=overwrite)
    ip = ip or cfg["robot"].get("ip", "192.168.58.2")
    cfg["robot"]["ip"] = ip
    ee = cfg.get("_end_effector")
    if ee is not None and ee["camera"] is None:
        raise SystemExit(f"[config] end_effector.mount {ee['mount']!r}: nessuna camera sulla flangia")
    if cfg["camera"]["type"] != "realsense" and not cfg.get("camera_box") \
            and A.end_effector.uses_camera_box(ee):
        raise SystemExit(f"[config] acquisition.camera.{cfg['camera']['type']}.camera_box mancante")
    T_c2g = A.load_T_cam2gripper(cfg)
    if offline:
        from offline_robot import OfflineRobot
        repo = (cfg.get("collision") or {}).get("repo_dir") or ROOT
        robot = OfflineRobot(os.path.join(repo, "fairino_description", "urdf", "fairino5_v6.urdf"),
                             A.pose_to_T, A.T_to_pose,
                             flange_offset_mm=(cfg.get("offline") or {}).get("flange_offset_mm"))
    else:
        robot = A.RobotIO(ip)
    try:
        forced = str(cfg["robot"].get("euler_order", "AUTO")).upper()
        if forced in ("XYZ", "ZYX"):
            A._EULER = forced
        elif offline:
            A._EULER = "ZYX"
        else:
            A.detect_euler_convention(robot)
        print(f"[euler] convenzione = {A._EULER}")
        cam = A._NoCamera(cfg["camera"]) if offline else A.open_camera(cfg["camera"])
        try:
            K, D = A.resolve_intrinsics(cfg, cam)
            cfg["_dry_run"], cfg["_offline"] = mode == "preview", offline
            _, n = run_acquire_servo(cfg, robot, T_c2g, K, D, cam, cfg["_out_dir"],
                                     use_viz=not no_viz)
        finally:
            cam.stop()
    finally:
        robot.close()
    return n


def main():
    ap = argparse.ArgumentParser(description="Acquisizione a layer (acquire.py) con trasferimenti "
                                             "ServoJ continui e gate foto sugli ArUco interi")
    ap.add_argument("mode", nargs="?", default="run",
                    choices=["run", "preview", "verify", "live", "reset"])
    ap.add_argument("--config", default=A.DEFAULT_CONFIG)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--ip", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--offline", action="store_true", help="preview senza robot ne' camera (URDF)")
    ap.add_argument("--no-viz", action="store_true")
    ap.add_argument("--transfer", choices=["servoj", "movej"], default=None,
                    help="sovrascrive acquisition.servo_transfer.mode")
    a = ap.parse_args()
    run(a.config, a.mode, sample=a.sample, ip=a.ip, no_viz=a.no_viz, overwrite=a.overwrite,
        offline=a.offline, transfer=a.transfer)


if __name__ == "__main__":
    main()
