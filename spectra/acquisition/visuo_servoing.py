#!/usr/bin/env python3
import xmlrpc.client
from types import SimpleNamespace
"""Servoing FR5 GC1020C: centro provino durante il moto, 3 ArUco completi ridetectati alle foto.
Richiede servo_support.py e i moduli originali
Default solo nuova mappa; --execute abilita il moto con controllo collisioni a blocchi.
Per controllare eventuali errori di sintassi senza avviare il codice,
scrivere sul terminale: python -m py_compile visuo_servoing.py
"""
import argparse
from collections import deque
import copy
import json
import math
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
import numpy as np
import cv2 as cv
import acquire as ac
from cameras import calibration_dir_name, open_camera, resolve_camera_cfg
from servo_support import (
    Quintic, NominalPath, Packet, PacketBuffer, StreamFault, send_packets,
    pointing_increment, rotation_exp,
)
POSES = [
    [107.2, -140.338, 120.791, -90.847, -99.701, 111.51],
    [104.301, -61.997, 58.383, -48.109, -99.704, 111.509],
    [45.117, -117.472, 144.872, -107.948, -58.329, 51.919],
    [74.398, -126.784, 118.404, -91.587, -85.504, 51.919],
    [62.988, -76.05, 92.915, -72.989, -84.279, 51.919],
]

RITORNO_INIZIALE = True
ID_MARKER_TARGET = ()
MIN_ARUCO_VISIBILI = 3
MARGINE_MARKER_PX = 40.0
FRAME_CONSECUTIVI_OK = 3
PERIOD = .016   # Intervallo nominale 8 ms; 20 campioni formano un blocco da 160 ms.
CHUNK_SAMPLES = 10
MAX_QUEUE = 20
VISION_MAX_AGE = .4 # max tempo dall'arrivo dell'ultimo fotogramma.
PACKET_MAX_AGE = .8
VELOCITY = 6.0  #per ciascun giunti è limitato a 6°/s
#la velocity corrente viene calcolata con ServoJ attraverso quanto cambiano le posizioni dei giunti e in quanto tempo.
ACCELERATION = 10.0 # limite di acc dei giunti
JERK = 100.0    # quanto può cambiare l'accelerazione.
CAMERA_SPEED = 15.0  #mm/s, serve a temporizzare effettivamente il tempo che il robot impiega per andare da una posa all'altra.
CORRECTION_RATE = .15   # Velocita nominale delle correzioni aggiuntive, in gradi/s.

# Limiti di comportamento configurabili; i valori precedenti sono conservati.
MAX_POINTING_ANGLE_DEG = 8.0  # Solo controllo dei nodi nominali; None disattiva questo limite angolare.
MAX_CORRECTION_ANGLE_DEG = 3.0  # Correzione aggiuntiva rispetto al percorso nominale.
SETTLING_TIMEOUT_S = 30.0  # Tempo massimo di assestamento alla fine del trasferimento.


class PhotoRejected(StreamFault):
    """Foto non valida: consente tentativi limitati di nuova inquadratura.
    Errori robot, collisioni e arresti utente NON appartengono a questa classe.
    """
    pass

def make_aruco_detector(cfg):
    """Un vero detector OpenCV: i marker non vengono inventati dalla mappa."""
    if not hasattr(cv.aruco,'ArucoDetector'):
        raise RuntimeError('Serve OpenCV con cv.aruco.ArucoDetector')
    dictionary=cv.aruco.getPredefinedDictionary(getattr(cv.aruco,cfg['waypoint_check']['dictionary']))
    return cv.aruco.ArucoDetector(dictionary)

def corners_inside(corners,width,height):
    """True solo se tutti i QUATTRO vertici sono finiti e nei margini di 40 px."""
    p=np.asarray(corners,float)
    m=MARGINE_MARKER_PX
    return bool(p.shape==(4,2) and np.isfinite(p).all() and
                np.all(p[:,0]>=m) and np.all(p[:,0]<width-m) and
                np.all(p[:,1]>=m) and np.all(p[:,1]<height-m))

def detect_complete_markers(frame,cfg,detector=None):
    """Ridetecta nel frame attuale; un ID deve avere quattro corners dentro.
    Il detector deve decodificare l'ID: un quadrato previsto ma sfocato o
    parzialmente coperto NON viene contato. Non e' una misura metrica di blur.
    Non costruisce il rilevatore(detector): usa quello che le viene passato per
    esaminare un singolo frame e restituire i marker ArUco che risultano validi.
    """
    detector=make_aruco_detector(cfg) if detector is None else detector
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY) if frame.ndim==3 else frame
    corners,ids,_=detector.detectMarkers(gray)  #il metodo detectMarkers è fornito da cv2. l'ultimo output che ignoriamo sarebbero i candidati scartati.
    labels=[] if ids is None else np.asarray(ids).reshape(-1).tolist()
    if len(labels)!=len(set(labels)):
        raise RuntimeError('ID ArUco duplicati nel frame')
    h,w=gray.shape[:2]
    return {int(i):np.asarray(c,float).reshape(4,2) for c,i in zip(corners,labels)
            if corners_inside(np.asarray(c).reshape(4,2),w,h)}

def require_target_in_image(T,cfg, max_angle_deg=None):
    """Durante tutto il moto, il centro del provino deve essere davanti alla camera e dentro all'inquadratura."""
    P=(np.linalg.inv(T)@np.r_[cfg['_target']['centroid'],1.])[:3]
    if not np.isfinite(P).all() or P[2]<=1:
        raise RuntimeError('Target dietro camera')
    if max_angle_deg is not None and math.degrees(math.atan2(np.linalg.norm(P[:2]), P[2])) > max_angle_deg:
        raise RuntimeError(f'Puntamento previsto oltre {max_angle_deg} gradi')
    uv=cv.projectPoints(P.reshape(1,3),np.zeros(3),np.zeros(3),cfg['_K'],cfg['_D'])[0].reshape(2)
    if not np.isfinite(uv).all() or not (0<=uv[0]<cfg['camera']['width'] and 0<=uv[1]<cfg['camera']['height']):
        raise RuntimeError('Centro provino fuori immagine')

def framing_candidates(T,cfg):
    """Correzioni limitate del roll a XYZ fisso, tenendo l'asse sul provino.
    Non arretra e non cerca posizioni arbitrarie: se non bastano +/-20 gradi
    a inquadrare tre quadrati, non è possibile promettere lo scatto.
    La rotazione avviene attorno all'asse z della camera, quindi attorno all'asse
    ottico che punta verso il centro del provino.
    Se la prima foto (0°) viene rifiutata, il programma calcola e valuta tutte e 
    nove le rotazioni (da 0° a ±20°): usa la mappa per stimare quanti marker sarebbero visibili per 
    ciascuna e ordina i candidati. Questa valutazione è geometrica, non uno 
    spostamento del robot né una verifica visiva reale.
    Poi prova a muovere il robot verso al massimo le prime tre pose classificate. 
    Se una foto dopo la correzione viene accettata, si ferma prima.
    """
    base=look_at(T[:3,3],cfg['_target']['centroid'],T[:3,1])
    candidates=[]
    for degrees in (0,-5,5,-10,10,-15,15,-20,20):
        candidate=base.copy()
        candidate[:3,:3]=base[:3,:3]@rotation_exp(np.array([0.,0.,math.radians(degrees)]))
        count=len(marker_projection(candidate,cfg))
        if count>= MIN_ARUCO_VISIBILI:
            candidates.append((count,abs(degrees),candidate))
    return [T for _,_,T in sorted(candidates,key=lambda v:(-v[0],v[1]))]

def correction_nodes(robot,cfg,start,goal,q_start):
    """Piccoli nodi di rotazione (0.25 gradi), con camera nello stesso XYZ.
    Quindi stima il goal dove deve arrivare a puntare la camera e 
    ricava il vettore che descrive la rotazione necessaria per passare dall'orientamento
    iniziale della camera a quello goal, attravreso passi di 0.25° ciascuno.
    """
    w=cv.Rodrigues(start[:3,:3].T@goal[:3,:3])[0].reshape(3)    #Rodrigues converte una rappresentazione di rotazione 3D nell’altra(vettore in matrice e viceversa).
    n=max(1,math.ceil(math.degrees(np.linalg.norm(w))/.25),math.ceil(np.linalg.norm(goal[:3,3]-start[:3,3])/2))
    previous=np.asarray(q_start,float)
    nodes=[{'name':'correzione inquadratura','joints':previous.tolist(),
            'cam_T_base':start.copy(),'photo':False}]
    for k in range(1,n+1):
        T=start.copy(); T[:3,:3]=start[:3,:3]@rotation_exp(w*k/n)
        T[:3,3]=start[:3,3]+(goal[:3,3]-start[:3,3])*k/n
        q=solve_camera_pose(robot,cfg,T,previous.tolist())
        require_target_in_image(T,cfg)
        nodes.append({'name':'correzione inquadratura','joints':q,
                      'cam_T_base':T,'photo':k==n})
        previous=np.asarray(q)
    return nodes

def acquire_waypoint(sender,planner,bridge,cfg,guard,expected,stop,messages,log):
    """Prima prova il vero scatto; se non passa usa la mappa per correggere.
    Massimo tre tentativi geometrici, ciascuno controllato da collision_guard
    a blocchi. Dopo ogni correzione si ferma e RIDETECTA. Nessun successo
    geometrico autorizza da solo una foto. Una sfocatura non viene corretta
    dal roll: se il detector continua a fallire, termina senza foto.
    """
    try:
        frame,state,q=photo_when_still(sender,bridge,cfg,expected,stop)
        return frame,state,q
    except PhotoRejected as exc:
        messages.put(f'Foto non ancora valida: {exc}; provo correzione dalla mappa')
    if stop.is_set():
        raise StreamFault('Interruzione richiesta')
    start,q=checked_camera(sender,cfg)
    goals=framing_candidates(start,cfg)
    if not goals:
        raise StreamFault('Nessuna inquadratura a XYZ fisso entro +/-20 gradi contiene tre ArUco completi')
    for goal in goals[:3]:
        if stop.is_set():
            raise StreamFault('Interruzione richiesta')
        start,q=checked_camera(sender,cfg)
        nodes=correction_nodes(planner,cfg,start,goal,q)
        # Ogni nuovo percorso parte dalla posa reale, senza riapplicare bias vecchi.
        expected=stream_leg(sender,planner,cfg,bridge,guard,nodes,stop,messages,log)
        try:
            frame,state,q=photo_when_still(sender,bridge,cfg,expected,stop)
            return frame,state,q
        except PhotoRejected as exc:
            messages.put(f'Rilevamento dopo correzione fallito: {exc}')
    raise StreamFault('Tre tentativi esauriti: foto non acquisita; verificare fuoco e inquadratura')

def check(code, name):
    """Un codice diverso da zero interrompe la procedura."""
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

class RobotIO(ac.RobotIO):
    """Riusa i metodi originali, ma abilita il robot solo prima del moto."""

    def __init__(self, ip):
        from fairino import Robot
        self.rpc = Robot.RPC(ip)
        if not Robot.RPC.is_connect:
            raise StreamFault("Connessione principale al robot non riuscita")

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

    def enable_backstop(self, cfg):
        c = cfg["collision"]
        if not c.get("native_backstop", True):
            raise RuntimeError("Questo STEP richiede collision.native_backstop=true")
        check(self.rpc.SetCollisionDetectionMethod(0, 0), "Metodo anticollisione")
        check(self.rpc.SetAnticollision(0, list(map(float, c.get("native_level", [5]*6))), 0),
              "Livello anticollisione")
        check(self.rpc.SetCollisionStrategy(int(c.get("native_strategy", 2))),
              "Strategia anticollisione")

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

def create_planner(sender, ip, timeout=2.0):
    """Crea un canale cinematico separato senza un secondo Robot.RPC/CNDE.

    Restituisce un contenitore di funzioni con gli stessi nomi usati dal
    programma: forward_kin, inverse_kin_near, get_joints, assert_ready, close.
    Non richiede classi personalizzate e non modifica l'SDK.
    """
    lock=threading.Lock()
    closed=False
    if getattr(sender.rpc,'MTLS_ENABLE',False):
        raise StreamFault('Planner XML-RPC: mTLS non supportato da questo adattatore')

    def assert_ready():
        if closed:
            raise StreamFault('Canale cinematico chiuso')
        rpc=sender.rpc
        if not getattr(type(rpc),'is_connect',False):
            raise StreamFault('Connessione SDK principale non disponibile')
        if getattr(rpc,'reconnect_flag',False):
            raise StreamFault('SDK principale in riconnessione')
        status=getattr(rpc,'_com_err_flag',None)
        if status is not None and status[0]!=0:
            raise StreamFault(f'CNDE principale non disponibile: codice {status[0]}')
        # Nell'SDK fornito allarmi e sicurezza sono letture dello stato
        # CNDE locale: non utilizzano la ServerProxy del sender ServoJ.
        sender.assert_ready()

    assert_ready()
    transport=xmlrpc.client.Transport()
    original_make_connection=transport.make_connection

    def make_connection(host):
        connection=original_make_connection(host)
        connection.timeout=float(timeout)
        return connection

    # Timeout solo su questo trasporto, non sui socket SDK o della camera.
    transport.make_connection=make_connection
    client=xmlrpc.client.ServerProxy(f'http://{ip}:20003',transport=transport)

    def six(method, *args):
        assert_ready()
        try:
            with lock:
                reply=getattr(client,method)(*args)
        except Exception as exc:
            raise StreamFault(f'Canale cinematico {method}: {exc}') from exc
        assert_ready()
        if not isinstance(reply,(tuple,list)) or not reply:
            raise StreamFault(f'{method}: risposta inattesa {reply!r}')
        check(reply[0],method)
        if len(reply)==7:
            values=reply[1:]
        elif len(reply)==2:
            values=reply[1]
        else:
            raise StreamFault(f'{method}: formato risposta inatteso {reply!r}')
        if not valid_joints(values):
            raise StreamFault(f'{method}: richiesti sei valori finiti')
        return list(map(float,values))

    # Giunti gia ricevuti da CNDE: nessuna RPC aggiuntiva per questa lettura.
    last_robot_stamp = None
    last_change = None

    def get_joints():
        """Legge lo stato CNDE e controlla che il tempo robot si aggiorni.

        La copia non e atomica rispetto al thread SDK: il doppio controllo
        temporale riduce le letture incoerenti, senza fornire tale garanzia.
        Il controllo rileva dati bloccati, non misura la latenza di rete.
        """
        nonlocal last_robot_stamp, last_change
        assert_ready()

        def read_snapshot():
            state = sender.rpc.robot_state_pkg
            if state is None:
                raise StreamFault('Stato CNDE non disponibile')

            def robot_stamp():
                return (int(state.year), int(state.mouth), int(state.day),
                        int(state.hour), int(state.minute), int(state.second),
                        int(state.millisecond))

            for _ in range(3):
                before = robot_stamp()
                joints = [float(v) for v in state.jt_cur_pos]
                after = robot_stamp()
                if before == after:
                    if not valid_joints(joints):
                        raise StreamFault('Giunti CNDE non validi')
                    return after, joints
            raise StreamFault('Lettura CNDE instabile')

        stamp, joints = read_snapshot()
        now = time.perf_counter()
        if last_robot_stamp is None:
            initial_stamp = stamp
            deadline = now + 0.5
            while stamp == initial_stamp:
                if time.perf_counter() >= deadline:
                    raise StreamFault('CNDE: nessun aggiornamento osservato entro 500 ms')
                time.sleep(0.001)
                assert_ready()
                stamp, joints = read_snapshot()
            last_robot_stamp = stamp
            last_change = time.perf_counter()
        elif stamp != last_robot_stamp:
            last_robot_stamp = stamp
            last_change = now
        elif now - last_change > 0.5:
            raise StreamFault('CNDE: tempo robot invariato da oltre 500 ms')
        return joints

    def forward_kin(joints):
        return six('GetForwardKin',list(map(float,joints)))

    def inverse_kin_near(flange, previous):
        return six('GetInverseKinRef',0,list(map(float,flange)),
                   list(map(float,previous)))

    def close():
        nonlocal closed
        # Non chiude CNDE e non chiama CloseRPC del collegamento principale.
        with lock:
            if not closed:
                transport.close()
                closed=True

    return SimpleNamespace(get_joints=get_joints,forward_kin=forward_kin,
                           inverse_kin_near=inverse_kin_near,
                           assert_ready=assert_ready,close=close)


class VideoFrames:
    """Passa copie delle immagini al bootstrap senza aprire due camere.
    La finestra e la GC1020C sono gestite dal programma principale VimbaX.
    Il calcolo del percorso e il robot lavorano SEPARATAMENTE: il video continua.
    """
    def __init__(self, stop):
        self.stop = stop
        self.condition = threading.Condition()
        self.frame = None
        self.number = 0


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

def waypoint_options(acquisition_cfg, marker_ids=()):
    """Gli ID sono un filtro facoltativo; il numero mappato viene dalle immagini.
    Prepara il nome el dizionario aruco e i 6 id da cercare. Non legge immagini e non riconosce marker.
    """
    name=str(acquisition_cfg['aruco']['dictionary']).strip().upper()
    if not name.startswith('DICT_'):
        name='DICT_'+name
    ids=list(marker_ids) if marker_ids else []
    if any(type(i) is not int or i<0 for i in ids) or len(set(ids))!=len(ids):
        raise SystemExit('Gli ID opzionali devono essere interi distinti non negativi')
    if ids and len(ids) != 6:
        raise SystemExit(
            '--marker-ids deve indicare esattamente 6 ID distinti'
        )
    return {'dictionary':name,'marker_ids':ids}

class WaypointPhotos:
    """Salva il frame appena verificato, senza testo sovrapposto.
    Raccolta di foto e metadati(saved in json): NON sostituisce il dataset completo di
    run_acquire (pose TXT, calibrazioni e manifest della pipeline Vision).
    """
    def __init__(self, root, cfg, K, D, T_c2g):
        root = Path(root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(prefix="run_", dir=str(root)))
        self.index = 0
        self.cfg = cfg
        metadata = {
            "description": "Foto con almeno tre ArUco ridetectati completi e target centrato",
            "camera_type": cfg["camera"].get("type"),
            "intrinsics_source": cfg.get("_intrinsics_source", {}),
            "camera_matrix": np.asarray(K).tolist(),
            "distortion": np.asarray(D).tolist(),
            "T_camera_to_gripper_mm": np.asarray(T_c2g).tolist(),
            "euler_order": cfg["robot"]["euler_order"],
            "waypoint_check": cfg["waypoint_check"],
            "margin_px": MARGINE_MARKER_PX,
            "consecutive_frames": FRAME_CONSECUTIVI_OK,
            "minimum_detected_complete_markers_at_photo": MIN_ARUCO_VISIBILI,
            "minimum_markers_during_motion": 0,
            "visibility_criterion": "target_during_motion_three_detected_complete_markers_at_photo",
        }
        (self.folder / "sessione.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")

    def save(self, frame, name, actual_q, requested_q):
        index = self.index + 1
        stem = f"foto_{index:04d}"
        image_path = self.folder / f"{stem}.png"
        metadata_path = self.folder / f"{stem}.json"
        ok, encoded = cv.imencode(".png", frame)
        if not ok:
            raise RuntimeError(f"Codifica foto fallita: {name}")
        metadata = json.dumps({
            "waypoint": name,
            "image": image_path.name,
            "actual_joints_deg": list(actual_q),
            "requested_joints_deg": list(requested_q),
            "image_size_px": [int(frame.shape[1]), int(frame.shape[0])],
            "tracked_centers_verified": bool(self.cfg.get("_last_visual", {}).get("visual_feedback_fresh", False)),
            "predicted_centers_checked": True,
            "view_source": self.cfg.get("_last_visual", {}).get("pose_source", "robot_fk_only"),
            "visual_feedback": self.cfg.get("_last_visual", {}),
        }, indent=2, allow_nan=False)
        with image_path.open("xb") as out:
            out.write(encoded.tobytes())
        with metadata_path.open("x", encoding="utf-8") as out:
            out.write(metadata)
        self.index = index
        return image_path

def require_guard(guard):
    """Verifica che l'oggetto guard(=controllo collisioni) 
    sia contemporaneamente abilitato, disponibile e validato.
    Se anche una sola di queste tre condizioni manca, solleva 
    immediatamente un RuntimeError per bloccare qualsiasi movimento del robot.
    Viene usata come controllo di sicurezza sia in plan_joints sia 
    prima di validare ogni blocco di traiettoria in validate_curve.   
    """
    if not (guard.enable and guard.available and guard.validated):
        raise RuntimeError("Controllo collisioni assente o modello non validato: niente moto")

def look_at(position, center, reference_y):
    """Calcola come orientare la camera per guardare il centro del provino,
    non muove direttamente il robot, ma restituisce la posa desiderata.
    """
    z = np.asarray(center)-position
    if np.linalg.norm(z) < 50:
        raise RuntimeError("Camera a meno di 50 mm dal centro")
    z = z/np.linalg.norm(z)
    x = np.cross(reference_y, z)
    if np.linalg.norm(x) < 0.1:
        raise RuntimeError("Direzione di puntamento singolare")
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    T[:3, 3] = position
    return T

def persistent_target(robot, bridge, cfg, H, K, D):
    """Cancella la vecchia mappa e rimappa i marker realmente osservati da fermo.
    CREA LA MAPPA (nel sistema di rif della base del robot).
    Ogni ID deve essere osservato in almeno 8 dei 10 frame per fare la mappa. Il centro del
    provino e la media dei centri 3D dei marker, non il suo centro anatomico.
    """
    path=Path(cfg['_map_file']).expanduser().resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    # Si cancella SOLO il file esplicitamente selezionato, mai una cartella.
    if path.exists() and not path.is_file():    #perchè sul disco non possono esistere un file e una cartella con lo stesso identico nome.
        raise RuntimeError('Esiste già una cartella chiamata mappa_aruco')
    if path.exists():
        path.unlink()
    detector=make_aruco_detector(cfg)
    size=cfg['_marker_mm']
    obj=np.array([[-size/2,size/2,0],[size/2,size/2,0],
                  [size/2,-size/2,0],[-size/2,-size/2,0]],np.float64)
    q0=np.asarray(robot.get_joints(),float)
    if not valid_joints(q0):
        raise RuntimeError('Giunti iniziali non validi')
    T=ac.pose_to_T(robot.forward_kin(q0.tolist()))@H
    samples={}
    allowed=set(cfg['waypoint_check']['marker_ids'])
    for _ in range(10):
        if not robot.done() or np.max(np.abs(np.asarray(robot.get_joints())-q0))>.05:
            raise RuntimeError('Robot mosso durante mappatura')
        frame=bridge.grab(n_avg=1)
        detections=detect_complete_markers(frame,cfg,detector)
        for i,pixels in detections.items():
            if allowed and i not in allowed:
                continue
            ok,r,t=cv.solvePnP(obj,pixels,K,D,flags=cv.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            pc=(cv.Rodrigues(r)[0]@obj.T).T+t.reshape(3)
            # Mantiene soltanto coordinate finite e vertici davanti alla camera.
            if not np.isfinite(pc).all() or np.any(pc[:, 2] <= 0):
                continue
            samples.setdefault(str(i),[]).append((T[:3,:3]@pc.T).T+T[:3,3])
    if not robot.done() or np.max(np.abs(np.asarray(robot.get_joints())-q0))>.05:
        raise RuntimeError('Robot mosso durante mappatura')
    markers={}
    for i,values in samples.items():
        if len(values)<8:
            continue
        mean=np.mean(values,axis=0)
        markers[i]=mean.tolist()
    if len(markers) != 6:
        raise RuntimeError(
            f'Mappatura: obbligatori esattamente 6 ArUco validamente osservati; '
            f'rilevati {len(markers)}. Nessun moto'
        )
    if allowed and set(map(int,markers))!=allowed:
        raise RuntimeError('Non sono stati mappati tutti gli ID richiesti con --marker-ids')
    centers={i:np.mean(p,axis=0).tolist() for i,p in markers.items()}
    centroid=np.mean(list(centers.values()),axis=0)
    data={'schema':2,'units':'mm','frame':'robot_base','markers':markers,
          'centers_base_mm':centers,'centroid_base_mm':centroid.tolist(),
          'marker_count':len(markers),'marker_ids':sorted(map(int,markers)),
          'observations_per_id':{i:len(samples[i]) for i in markers},
          'calibration':{'K':K.tolist(),'D':D.tolist(),'handeye':H.tolist(),
                         'marker_size_mm':size}}
    # La scrittura esclusiva impedisce sovrascritture concorrenti accidentali.
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,allow_nan=False)
    cfg['_map_snapshot']=data
    cfg['waypoint_check']['marker_ids']=data['marker_ids']
    return {'centroid':centroid}


def plan_joints(robot, cfg, target, T_c2g, K, D, stop):
    T_start, q_start = ac.camera_T_base(robot, T_c2g)
    if T_start is None or not valid_joints(q_start):
        raise RuntimeError("Posa iniziale non valida")
    cfg.update(_target=target, _K=K, _D=D, _handeye=T_c2g)
    require_target_in_image(T_start,cfg)
    poses = [{"name": "iniziale", "joints": list(q_start),
              "cam_T_base": T_start, "photo": False}]
    positions = [(f"P{i}", (ac.pose_to_T(robot.forward_kin(q)) @ T_c2g)[:3, 3])
                 for i, q in enumerate(POSES, 1)]
    alignment_name = "allineamento iniziale"
    aligned_T = look_at(
        T_start[:3, 3], target["centroid"], T_start[:3, 1]
    )
    alignment_rotvec = cv.Rodrigues(
        T_start[:3, :3].T @ aligned_T[:3, :3]
    )[0].reshape(3)
    positions.insert(
        0, (alignment_name, T_start[:3, 3].copy())
    )
    if RITORNO_INIZIALE:
        positions.append(("ritorno iniziale", T_start[:3, 3]))
    previous = np.array(q_start, float)
    current = T_start[:3, 3].copy()
    for name, end in positions:
        count = max(1, int(math.ceil(np.linalg.norm(end-current)/2)))
        aligning = name == alignment_name
        if aligning:
            count = max(
                count,
                int(math.ceil(
                    math.degrees(np.linalg.norm(alignment_rotvec)) / 0.25
                ))
            )
        start = current.copy()
        for j in range(1, count+1):
            if stop.is_set():
                raise RuntimeError("Interruzione richiesta")
            T = look_at(start+(end-start)*j/count, target["centroid"], T_start[:3, 1])
            if aligning:
                T = T_start.copy()
                T[:3, :3] = (
                    T_start[:3, :3]
                    @ cv.Rodrigues(alignment_rotvec * (j / count))[0]
                )
            flange = ac.gripper_pose_from_camera_T(T, T_c2g)
            q = robot.inverse_kin_near(flange, previous)
            actual = ac.pose_to_T(robot.forward_kin(q)) @ T_c2g
            rotation_error = np.linalg.norm(cv.Rodrigues(actual[:3,:3].T @ T[:3,:3])[0])
            if np.linalg.norm(actual[:3,3]-T[:3,3]) > 1 or rotation_error > math.radians(0.5):
                raise RuntimeError("IK/FK discordanti")
            max_angle = None if aligning else MAX_POINTING_ANGLE_DEG
            require_target_in_image(actual, cfg, max_angle_deg=max_angle)
            # Nessun controllo aggiuntivo sulle interpolazioni articolari preliminari.
            # In esecuzione validate_curve controlla ogni campione ServoJ approvato.
            poses.append({"name": name if j==count else f"{name}/passo{j}",
                          "joints": list(q),
                          "cam_T_base": actual, "photo": j==count and not aligning})
            previous = np.array(q)
        current = end
    # Inizializza il modello e confronta la sua FK con quella del controller.
    # validate NON controlla collisioni: serve a posizionare correttamente le geometrie.
    # Infatti, i controlli collisioni sono esclusivamente in validate_curve sui blocchi ServoJ.
    from collision_guard import CollisionGuard
    guard=CollisionGuard(cfg,robot,ac.pose_to_T,robot.forward_kin,
                         T_c2g=T_c2g,euler_order=ac._EULER)
    guard.set_target(target['centroid'])
    guard.validate([])
    require_guard(guard)
    return poses,guard,list(q_start)

class VisualTracker:
    """Ridetecta gli ID e i QUATTRO vertici con ArucoDetector su ogni frame.
    Nessun template matching, LK o riconoscimento basato solo sulla mappa.
    La PnP confronta vertici 3D mappati e vertici realmente rilevati in pixel.
    Durante il moto la previsione FK resta utilizzabile se mancano misure;
    allo scatto, invece, il rilevamento reale e obbligatorio.
    VisualTracker analizza le immagini per stimare dove si trova la camera rispetto
    alla mappa degli ArUco. Per farlo confronta i quattro vertici 3D già memorizzati 
    con i quattro vertici riconosciuti nell'immagine attuale.
    Non muove il robot e non salva fotografie. Produce informazioni che verranno 
    utilizzate dalle altre parti del programma.
    """

    def __init__(self,frame,cfg,initial_camera_T_base):
        self.cfg=cfg
        self.detector=make_aruco_detector(cfg)
        B=np.linalg.inv(initial_camera_T_base)
        self.rvec=cv.Rodrigues(B[:3,:3])[0]
        self.tvec=B[:3,3].reshape(3,1)
        self.state=None
        # Non solleva un errore permanente se il primo frame e sfocato:
        # il rilevatore verra comunque riprovato sui frame successivi.
        try:
            self.update(frame)
        except RuntimeError:
            pass

    def update(self,frame):
        found=detect_complete_markers(frame,self.cfg,self.detector)
        known=self.cfg['_map_snapshot']['markers']
        ids=sorted(i for i in found if str(i) in known)
        if len(ids)< MIN_ARUCO_VISIBILI:
            raise RuntimeError('Meno di tre ArUco realmente rilevati completi')
        obj=np.concatenate([known[str(i)] for i in ids]).astype(np.float64)
        pixels=np.concatenate([found[i] for i in ids]).astype(np.float64)
        ok,r,t=cv.solvePnP(obj,pixels,self.cfg['_K'],self.cfg['_D'],
                          self.rvec.copy(),self.tvec.copy(),True,
                          flags=cv.SOLVEPNP_ITERATIVE)
        if not ok:
            raise RuntimeError('PnP sui vertici rilevati fallita')
        R = cv.Rodrigues(r)[0]
        pc=(R@obj.T).T+t.reshape(3)
        if not np.isfinite(pc).all() or np.any(pc[:, 2] <= 1):
            raise RuntimeError(
                'PnP: coordinate non valide o vertici dietro camera'
            )
        B=np.eye(4); B[:3,:3]= R; B[:3,3]=t.reshape(3)
        T=np.linalg.inv(B)
        target=B[:3,:3]@self.cfg['_target']['centroid']+B[:3,3]
        self.rvec,self.tvec=r,t
        self.state={'T':T,'target_camera':target,'ids':ids,
                    'corners_px':{str(i):found[i].tolist() for i in ids},
                    'centers_px':{str(i):found[i].mean(axis=0).tolist() for i in ids},
                    'timestamp':time.monotonic()}
        #PnP conosce i punti del sistema di rif della base del robot, vede dove appaiono nell'immagine 
        #e trova la trasformazione base-camera che li collega.
    def snapshot(self):
        if self.state is None:
            raise RuntimeError('Nessuna PnP visiva valida')
        return copy.deepcopy(self.state)

def marker_projection(T,cfg):
    """ID con tutti i quattro corners della MAPPA previsti nei margini.
    Serve soltanto a scegliere una correzione, mai ad autorizzare una foto.
    """
    B=np.linalg.inv(T); ids=[]
    for key,corners in cfg['_map_snapshot']['markers'].items():
        pc=(B[:3,:3]@np.asarray(corners,float).T).T+B[:3,3]
        if not np.isfinite(pc).all() or np.any(pc[:,2]<=1):
            continue
        uv=cv.projectPoints(pc,np.zeros(3),np.zeros(3),cfg['_K'],cfg['_D'])[0].reshape(4,2)
        if corners_inside(uv,cfg['camera']['width'],cfg['camera']['height']):
            ids.append(int(key))
    return ids

def verify_photo_state(state,cfg):
    """Autorizza lo scatto SOLO con almeno 3 ID appena ridetectati completi."""
    corners=state.get('detected_corners_px',{})
    valid=[i for i,p in corners.items() if str(i) in cfg['_map_snapshot']['markers']
           and corners_inside(p,cfg['camera']['width'],cfg['camera']['height'])]
    if len(set(valid))<MIN_ARUCO_VISIBILI:
        raise PhotoRejected('Foto rifiutata: servono 3 ArUco rilevati, ciascuno con 4 vertici nei margini')
    if not state.get('photo_detection_fresh'):
        raise PhotoRejected('Foto rifiutata: manca il nuovo rilevamento sul frame da salvare')
    if not state.get('visual_feedback_fresh'):
        raise PhotoRejected('Foto rifiutata: PnP del frame non coerente con FK e mappa')
    error=target_error_px(state,cfg)
    if not math.isfinite(error) or error>5:
        raise PhotoRejected('Foto rifiutata: centro del provino oltre 5 pixel')

def checked_camera(robot, cfg):
    q = robot.get_joints()
    if not valid_joints(q):
        raise RuntimeError('Lettura giunti non valida')
    fk = robot.forward_kin(q)
    if not valid_joints(fk):
        raise RuntimeError('FK nativa non valida')
    return ac.pose_to_T(fk) @ cfg['_handeye'], list(map(float, q))

def measured_state(robot, bridge, cfg):
    """Sincronizzazione a robot fermo: frame nuovo tra due letture dei giunti."""
    if not robot.done():
        raise RuntimeError('Misura per correzione richiesta a robot in moto')
    T, q = checked_camera(robot, cfg)
    bridge.update_robot_pose(T)
    frame, state = bridge.grab_measurement(timeout=2)
    T_after, q_after = checked_camera(robot, cfg)
    if not robot.done() or np.max(np.abs(np.array(q_after)-q)) > 0.05:
        raise RuntimeError('Robot mosso durante misura visiva')
    angle = np.linalg.norm(cv.Rodrigues(T[:3,:3].T @ state['T'][:3,:3])[0])
    if np.linalg.norm(T[:3,3]-state['T'][:3,3]) > 25 or angle > math.radians(8):
        raise RuntimeError('Stima visiva/FK discordanti oltre 25 mm o 8 gradi')
    robot.assert_ready()
    return frame, state, T_after, q_after

def target_error_px(state, cfg):
    P = state['target_camera']
    uv = cv.projectPoints(P.reshape(1,3), np.zeros(3), np.zeros(3), cfg['_K'], cfg['_D'])[0].reshape(2)
    return float(np.linalg.norm(uv-cfg['_K'][:2, 2]))

def solve_camera_pose(robot, cfg, desired, previous):
    flange = ac.gripper_pose_from_camera_T(desired, cfg['_handeye'])
    if abs(abs(flange[4])-90) < float(cfg['visibility']['gimbal_lock_margin_deg']):
        raise RuntimeError('Orientamento nella zona Euler esclusa')
    q = robot.inverse_kin_near(flange, previous)
    actual = ac.pose_to_T(robot.forward_kin(q)) @ cfg['_handeye']
    rotation_error = np.linalg.norm(cv.Rodrigues(actual[:3,:3].T @ desired[:3,:3])[0])
    if np.linalg.norm(actual[:3,3]-desired[:3,3]) > 1 or rotation_error > math.radians(0.5):
        raise RuntimeError('IK/FK discordanti nella correzione')
    return q

class FastFrames(VideoFrames):
    """Previsione FK per il movimento, misure ArUco fresche quando disponibili.
    Una previsione non equivale a un ID riconosciuto. La foto viene verificata
    separatamente, sul frame da salvare, da photo_when_still.
    """
    def __init__(self, stop):
        super().__init__(stop)
        self.tracker = None
        self.video_time = time.monotonic()
        self.fast_state=None
        self.pose_data=None
        self.visual_data=None
        self.pose_history=deque(maxlen=100)
        self.pose_lock=threading.Lock()
        self.model_cfg=None
        self.visual_warning=None

    def grab_measurement(self, timeout=2.0):
        """Immagine e stima dello STESSO frame, copiate sotto il medesimo lock.
        Un lock è un meccanismo di sincronizzazione (come un lucchetto) che 
        impedisce a più thread di leggere o modificare contemporaneamente gli stessi dati condivisi.
        """
        deadline = time.monotonic()+timeout
        with self.condition:
            previous = self.number
            while self.number == previous:
                if self.stop.is_set():
                    raise RuntimeError('Interruzione richiesta')
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise RuntimeError('Timeout frame visivo nuovo')
                self.condition.wait(min(0.1, remaining))
            if self.stop.is_set():
                raise RuntimeError('Interruzione richiesta')
            return self.frame.copy(), self.fast_measurement()

    def update_robot_pose(self, T, timestamp=None):
        T=np.asarray(T,float)
        if T.shape!=(4,4) or not np.isfinite(T).all():
            raise StreamFault('Posa robot non valida per proiettare i centri')
        stamp=time.monotonic() if timestamp is None else float(timestamp)
        data=(T.copy(),stamp)
        with self.pose_lock:
            self.pose_data=data
            self.pose_history.append(data)
        self.refresh_state()

    def accept_visual(self, state, frame_time):
        with self.pose_lock:
            history=list(self.pose_history)
        if not history:
            return
        exposure_time=frame_time-self.model_cfg.get('_vision_latency',0.)
        robot_T,stamp=min(history,key=lambda pair:abs(pair[1]-exposure_time))
        if abs(stamp-exposure_time)>.25:
            self.visual_warning='Misura visiva senza posa robot temporalmente vicina: uso previsione'
            return
        correction=state['T']@np.linalg.inv(robot_T)
        angle=np.linalg.norm(cv.Rodrigues(correction[:3,:3])[0])
        if np.linalg.norm(state['T'][:3,3]-robot_T[:3,3])>25 or angle>math.radians(5):
            self.visual_warning='Misura visiva discordante: uso previsione'
            return
        self.visual_data=(state,correction,frame_time)
        self.visual_warning=None

    def start_tracking(self, cfg, T):
        with self.condition:
            if self.frame is None or time.monotonic()-self.video_time>1:
                raise StreamFault('Nessun video recente per inizializzare la mappa')
            frame=self.frame.copy(); frame_time=self.video_time
        self.model_cfg=cfg
        self.update_robot_pose(T)
        try:
            tracker=VisualTracker(frame,cfg,T)
            self.tracker=tracker
            if tracker.state is not None:
                self.accept_visual(tracker.snapshot(),frame_time)
        except Exception as exc:
            self.tracker=None
            self.visual_warning=f'Tracking non inizializzato; previsione dalla mappa: {exc}'
        self.refresh_state()

    def publish(self, frame):
        acquired=time.monotonic()
        with self.condition:
            self.video_time=acquired
        if self.tracker is not None:
            try:
                if self.pose_data is not None:
                    T,_=self.pose_data
                    visual=self.visual_data
                    usable=(visual is not None and 0 <= time.monotonic()-visual[2] <= VISION_MAX_AGE)
                    correction=visual[1] if usable else np.eye(4)
                    B=np.linalg.inv(correction@T)
                    self.tracker.rvec=cv.Rodrigues(B[:3,:3])[0]
                    self.tracker.tvec=B[:3,3].reshape(3,1)
                self.tracker.update(frame)
                self.accept_visual(self.tracker.snapshot(),acquired)
            except Exception as exc:
                self.visual_warning=f'Nessuna nuova correzione visiva: {exc}'
        with self.condition:
            self.frame=frame.copy()
            self.number+=1
            self.refresh_state()
            self.condition.notify_all()

    def refresh_state(self):
        if self.model_cfg is None or self.pose_data is None:
            return
        cfg=self.model_cfg
        robot_T,robot_time=self.pose_data
        visual=self.visual_data
        visual_age=None if visual is None else time.monotonic()-visual[2]
        usable=visual_age is not None and 0 <= visual_age <= VISION_MAX_AGE
        # Una misura visiva scaduta non deve modificare la previsione FK.
        correction=visual[1] if usable else np.eye(4)
        T=correction@robot_T
        B=np.linalg.inv(T)
        h,w=cfg['camera']['height'],cfg['camera']['width']
        m=MARGINE_MARKER_PX
        predicted={};visible=[]
        for key,center in cfg['_map_snapshot']['centers_base_mm'].items():
            P=B[:3,:3]@np.asarray(center,float)+B[:3,3]
            if not np.isfinite(P).all() or P[2]<=1:
                continue
            uv=cv.projectPoints(P.reshape(1,3),np.zeros(3),np.zeros(3),cfg['_K'],cfg['_D'])[0].reshape(2)
            if not np.isfinite(uv).all():
                continue
            predicted[str(key)]=uv.tolist()
            if m<=uv[0]<w-m and m<=uv[1]<h-m:
                visible.append(int(key))
        fresh=(usable and abs(visual[2]-self.video_time)<1e-6)
        raw=visual[0] if fresh else {}
        observed=sorted(set(raw.get('ids',[]))&set(visible))
        target=B[:3,:3]@np.asarray(cfg['_target']['centroid'],float)+B[:3,3]
        self.fast_state={
            'T':T.copy(), 'target_camera':target,
            'ids':sorted(visible),
            'observed_ids':observed,
            'prediction_only_ids':sorted(set(visible)-set(observed)),
            'centers_px':{str(i):raw.get('centers_px',{}).get(str(i)) for i in observed},
            'predicted_centers_px':predicted,
            'visual_feedback_fresh':bool(fresh),
            'last_visual_timestamp':None if visual is None else visual[2],
            'visual_correction_usable':bool(usable),
            'visual_age_s':visual_age,
            'pose_source':'robot_fk_with_last_visual_correction' if usable else 'robot_fk_only',
            'visual_warning':self.visual_warning,
            'robot_pose_timestamp':robot_time,
            'robot_T':robot_T.copy(),
            'timestamp':self.video_time,
            'visibility_criterion':'motion_prediction_only_photo_requires_new_detection',
        }

    def fast_measurement(self):
        state=self.fast_state
        if state is None:
            raise StreamFault('Previsione centri non inizializzata')
        now=time.monotonic()
        if now-state['timestamp']>VISION_MAX_AGE:
            raise StreamFault('Video non aggiornato entro 400 ms')
        if now-state['robot_pose_timestamp']>.5:
            raise StreamFault('Posa robot non aggiornata entro 500 ms')
        if not np.isfinite(state['target_camera']).all() or state['target_camera'][2]<=1:
            raise StreamFault('Target previsto dietro camera')
        return state

class CommandHistory:
    """Storia dei riferimenti inviati; nessuna RPC nel thread veloce."""

    def __init__(self, q0):
        self.values=deque([(time.monotonic(),tuple(q0))],maxlen=1000)

    def sent(self,packet,when):
        self.values.append((when,packet.joints))

    def latest(self):
        return np.array(self.values[-1][1],float)

def rotation_distance_deg(a, b):
    value = (np.trace(np.asarray(a).T @ np.asarray(b)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(value, -1.0, 1.0))))


class LocalCameraFK:
    """wrist3 URDF -> offset flangia validato -> hand-eye della sessione.

    FK del modello e offset sono in metri; il risultato restituito e in mm.
    Non usa l'offset della scatola/corpo camera al posto del centro ottico.
    """
    def __init__(self, guard, handeye):
        if not (guard.available and guard.validated and guard.model is not None):
            raise RuntimeError('Modello locale non disponibile o non validato')
        self.model = guard.model
        self.offset = np.asarray(self.model.T_flange2tcp, float).copy()
        self.handeye = np.asarray(handeye, float).copy()
        for matrix in (self.offset, self.handeye):
            if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[3], [0, 0, 0, 1])):
                raise RuntimeError('Trasformazione FK locale non valida')
        self.last_key = None
        self.last_T = None

    def __call__(self, joints):
        q = np.asarray(joints, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise RuntimeError('FK locale: richiesti sei giunti finiti')
        key = tuple(q.tolist())  # nessun arrotondamento
        if key == self.last_key:
            return self.last_T.copy()
        links = self.model.fk(np.deg2rad(q))
        flange = np.asarray(links['wrist3_link'], float) @ self.offset
        flange = flange.copy()
        flange[:3, 3] *= 1000.0
        camera = flange @ self.handeye
        if camera.shape != (4, 4) or not np.isfinite(camera).all():
            raise RuntimeError('FK locale: risultato non valido')
        self.last_key, self.last_T = key, camera.copy()
        return camera


def compare_local_fk(local, poses, position_mm=1.0, angle_deg=0.5):
    """Confronto con FK controller gia salvata nei nodi: nessuna RPC qui.

    Le soglie conservano 1 mm/0.5 gradi del programma; non certificano
    l'intero spazio articolare o la geometria fisica del robot.
    """
    rows = []
    for node in poses:
        actual = np.asarray(node['cam_T_base'], float)
        predicted = local(node['joints'])
        rows.append({'name': node['name'],
                     'position_mm': float(np.linalg.norm(predicted[:3, 3]-actual[:3, 3])),
                     'angle_deg': rotation_distance_deg(predicted[:3, :3], actual[:3, :3])})
    if not rows:
        raise RuntimeError('Nessun nodo disponibile per verificare la FK locale')
    return {'passed': all(r['position_mm'] <= position_mm and r['angle_deg'] <= angle_deg for r in rows),
            'position_limit_mm': position_mm, 'angle_limit_deg': angle_deg,
            'max_position_mm': max(r['position_mm'] for r in rows),
            'max_angle_deg': max(r['angle_deg'] for r in rows), 'nodes': rows}


class ExactCollisionSegments:
    """Stessi inizio/meta/fine di CollisionGuard.path_safe(..., n=3).

    Riusa SOLO il risultato dell'ultima configurazione verificata, se
    esattamente identica: il modello FCL resta gia collocato in quel punto.
    L'oggetto dura un singolo validate_curve; niente cache fra blocchi,
    scene, nuove mappe o tentativi di correzione.
    """
    def __init__(self, guard):
        if not (guard.available and guard.validated):
            raise RuntimeError('CollisionGuard non disponibile o non validato')
        self.guard = guard
        self.last_key = self.last_result = None
        self.checks = self.reused = 0

    def path_safe(self, q0, q1, n=3):
        # Questa ottimizzazione e prevista solo per il campionamento n=3
        # usato dal programma e verificato nel CollisionGuard fornito.
        if n != 3:
            return self.guard.path_safe(q0, q1, n=n)
        q0, q1 = np.asarray(q0, float).ravel(), np.asarray(q1, float).ravel()
        if q0.shape != (6,) or q1.shape != (6,) or not np.isfinite([q0, q1]).all():
            raise RuntimeError('Segmento collisioni non valido')
        for t in np.linspace(0.0, 1.0, 3):
            q = q0 + t * (q1-q0)  # stessa aritmetica del path_safe originale
            key = tuple(q.tolist())
            if key == self.last_key:
                ok, reasons = self.last_result
                self.reused += 1
            else:
                ok, reasons = self.guard.config_safe(q)
                self.last_key = key
                self.last_result = (ok, list(reasons))
                self.checks += 1
            if not ok:
                return False, [f't={t:.2f}: ' + '; '.join(reasons)]
        return True, []


def timed_planner_call(cfg, stage, function, *args, **kwargs):
    """Misura il lavoro del produttore senza stampare nel ciclo ServoJ."""
    started = time.perf_counter()
    try:
        return function(*args, **kwargs)
    finally:
        record = cfg.get('_active_block_timing')
        if record is not None:
            record[stage + '_ms'] = record.get(stage + '_ms', 0.0) + (time.perf_counter()-started)*1000
            record[stage + '_calls'] = record.get(stage + '_calls', 0) + 1

def camera_for(robot, cfg, q):
    local = cfg.get('_local_camera_fk')
    if local is not None:
        return timed_planner_call(cfg, 'local_fk', local, q)
    flange=timed_planner_call(cfg,'forward_kin',robot.forward_kin,list(map(float,q)))
    if not valid_joints(flange):
        raise StreamFault('FK nativa non disponibile')
    return ac.pose_to_T(flange) @ cfg['_handeye']

def validate_curve(curve, robot, cfg, guard, state, reference_T, previous_q):
    """Valida il polinomio e ogni punto ServoJ prima che entri nella coda."""
    curve.require_limits(VELOCITY,ACCELERATION,JERK)
    count=round(curve.duration/PERIOD)
    joints=[curve.at(k*PERIOD) for k in range(1,count+1)]
    prev=np.asarray(previous_q,float)
    require_guard(guard)
    correction=state['T'] @ np.linalg.inv(reference_T)
    segments=ExactCollisionSegments(guard)
    for q in joints:
        if np.max(np.abs(q-prev))>VELOCITY*PERIOD+1e-6:
            raise StreamFault('Incremento ServoJ oltre il limite di velocita')
        ok,reasons=timed_planner_call(cfg,'collision',segments.path_safe,prev.tolist(),q.tolist(),n=3)
        if not ok:
            raise StreamFault(f'Collisione prevista nel blocco servo: {reasons}')
        T=camera_for(robot,cfg,q)
        require_target_in_image(T,cfg)
        measured_prediction=correction @ T
        require_target_in_image(measured_prediction,cfg)
        prev=q
    record=cfg.get('_active_block_timing')
    if record is not None:
        record['collision_config_checks']=record.get('collision_config_checks',0)+segments.checks
        record['collision_config_reused']=record.get('collision_config_reused',0)+segments.reused
    return joints

class TrajectoryProducer(threading.Thread):
    """FK/IK e collisioni su una connessione SEPARATA dall'invio ServoJ.

    Una nuova correzione viene raccordata con quintiche C2 alla parte gia
    accodata. Non cambia retroattivamente i riferimenti gia approvati.
    """

    def __init__(self, robot, cfg, bridge, guard, path, q0, bias, history, buffer, stop, log):
        super().__init__(name='servo-planner',daemon=True)
        self.robot,self.cfg,self.bridge,self.guard=robot,cfg,bridge,guard
        self.path,self.history,self.buffer,self.stop,self.log=path,history,buffer,stop,log
        self.q=np.array(q0,float); self.v=np.zeros(6); self.a=np.zeros(6)
        self.bias=bias.copy(); self.final_q=None
        self.telemetry=(time.monotonic(),self.q.copy())
        self.ready=threading.Event()

    def health(self):
        self.bridge.fast_measurement()
        stamp,actual=self.telemetry
        if time.monotonic()-stamp>.5:
            raise StreamFault('Telemetria robot non aggiornata entro 500 ms')
        if self.buffer.fault:
            raise StreamFault(self.buffer.fault)

    def run(self):
        try:
            self.produce()
        except BaseException as exc:
            record=self.cfg.get('_active_block_timing')
            if record is not None:
                record.update(status='failed',error=str(exc))
            self.buffer.fault=str(exc)
        finally:
            self.ready.set()

    def produce(self):
        dt=CHUNK_SAMPLES*PERIOD
        index=0; path_t=0.; stable_since=None; settled_frames=0; last_frame=None
        ended_at=None; previous_actual=None
        # Dopo la preparazione del percorso, legge nuovamente i giunti reali e calcola la posa corrente della camera.
        self.robot.assert_ready()
        actual = self.robot.get_joints()

        if not valid_joints(actual):
            raise StreamFault(
                "Giunti non leggibili prima della preparazione del buffer"
            )

        actual_T = camera_for(self.robot, self.cfg, actual)
        self.bridge.update_robot_pose(actual_T)
        # Ora controlla una posa appena aggiornata.
        state = self.bridge.fast_measurement()
        self.buffer.put(Packet(index,tuple(self.q),state['timestamp']+PACKET_MAX_AGE))
        index+=1
        while not self.stop.is_set() and not self.buffer.cancel.is_set():
            while self.buffer.queue.qsize()>MAX_QUEUE-CHUNK_SAMPLES:
                if self.stop.wait(.002) or self.buffer.cancel.is_set():
                    return
            block_started=time.perf_counter()
            block_timing={'block':index,'nominal_ms':dt*1000,
                          'queue_at_start':self.buffer.queue.qsize(), 'status':'preparing'}
            self.cfg.setdefault('_producer_timing',[]).append(block_timing)
            self.cfg['_active_block_timing']=block_timing
            self.robot.assert_ready()
            actual=timed_planner_call(self.cfg,'read_joints',self.robot.get_joints)
            if not valid_joints(actual):
                raise StreamFault('Giunti effettivi non leggibili durante servo')
            actual=np.array(actual,float)
            if np.max(np.abs(actual-self.history.latest()))>1.0:
                raise StreamFault('Inseguimento articolare oltre 1 grado')
            self.telemetry=(time.monotonic(),actual.copy())
            self.bridge.update_robot_pose(camera_for(self.robot,self.cfg,actual))
            state=self.bridge.fast_measurement()
            reference_T=state['robot_T']
            rotation_gap=np.linalg.norm(cv.Rodrigues(reference_T[:3,:3].T@state['T'][:3,:3])[0])
            position_gap=float(np.linalg.norm(reference_T[:3,3]-state['T'][:3,3]))
            block_timing.update(vision_position_gap_mm=position_gap,
                vision_rotation_gap_deg=float(math.degrees(rotation_gap)),
                visual_age_s=state.get('visual_age_s'),
                visual_feedback_fresh=bool(state.get('visual_feedback_fresh',False)),
                pose_source=state.get('pose_source'),
                visual_warning=state.get('visual_warning'))
            if position_gap>25 or rotation_gap>math.radians(8):
                raise StreamFault(
                    f'Visione e riferimento temporale discordanti: '
                    f'posizione={position_gap:.3f} mm / 25 mm; '
                    f'rotazione={math.degrees(rotation_gap):.3f} gradi / 8 gradi; '
                    f'eta visiva={state.get("visual_age_s")} s; '
                    f'fonte={state.get("pose_source")}'
                )
            next_t=min(path_t+dt,self.path.duration)
            nominal_q=self.path.at(next_t)
            nominal_T=camera_for(self.robot,self.cfg,nominal_q)
            desired=nominal_T.copy()
            desired[:3,:3]=nominal_T[:3,:3]@self.bias
            predicted_visual=state['T'] @ np.linalg.inv(reference_T) @ desired
            P=(np.linalg.inv(predicted_visual)@np.r_[self.cfg['_target']['centroid'],1.])[:3]
            delta=pointing_increment(P,gain=.4,max_angle_rad=math.radians(CORRECTION_RATE*dt))
            error=target_error_px(state,self.cfg)
            # Senza un rilevamento fresco non integrare un nuovo feedback
            # ottico da punti soltanto previsti. Il percorso look-at continua.
            if not state.get('visual_feedback_fresh',False) or (path_t>=self.path.duration and error<=5):
                delta=np.zeros(3)
            accepted=None; errors=[]
            for scale in (1.,.5,.25,0.):
                candidate_bias=self.bias@rotation_exp(delta*scale)
                if np.linalg.norm(cv.Rodrigues(candidate_bias)[0])>math.radians(MAX_CORRECTION_ANGLE_DEG):
                    raise StreamFault(f'Correzione accumulata oltre {MAX_CORRECTION_ANGLE_DEG:g} gradi')
                desired[:3,:3]=nominal_T[:3,:3]@candidate_bias
                try:
                    goal=timed_planner_call(self.cfg,'solve_pose',solve_camera_pose,self.robot,self.cfg,desired,self.q.tolist())
                    curve=Quintic(self.q,self.v,self.a,goal,self.path.at(next_t,1),
                                  self.path.at(next_t,2),dt)
                    joints=timed_planner_call(self.cfg,'validation',validate_curve,curve,self.robot,self.cfg,self.guard,state,reference_T,self.q)
                    accepted=(candidate_bias,curve,joints,scale)
                    break
                except (RuntimeError,ValueError) as exc:
                    errors.append(str(exc))
            if accepted is None:
                raise StreamFault(f'Nessun raccordo valido: {errors[-1]}')
            candidate_bias,curve,joints,scale=accepted
            if time.monotonic()-state['timestamp']>VISION_MAX_AGE:
                raise StreamFault('Validazione del blocco troppo lenta rispetto alla visione')
            self.bias=candidate_bias
            self.q,self.v,self.a=curve.at(dt),curve.at(dt,1),curve.at(dt,2)
            path_t=next_t
            is_last=False
            if path_t>=self.path.duration:
                ended_at=time.monotonic() if ended_at is None else ended_at
                if time.monotonic()-ended_at>SETTLING_TIMEOUT_S:
                    raise StreamFault(f'Centratura/assestamento alla tappa non conclusi entro {SETTLING_TIMEOUT_S:g} s')
                stationary=(previous_actual is not None and np.max(np.abs(actual-previous_actual))<=.03
                            and np.max(np.abs(actual-self.q))<=.15)
                if stationary and error<=5 and np.max(np.abs(self.v))<1e-6 and np.max(np.abs(self.a))<1e-6:
                    stable_since=time.monotonic() if stable_since is None else stable_since
                    if state['timestamp']!=last_frame:
                        settled_frames+=1
                        last_frame=state['timestamp']
                    is_last=(time.monotonic()-stable_since>=.6 and settled_frames>=FRAME_CONSECUTIVI_OK)
                else:
                    stable_since=None; settled_frames=0
            previous_actual=actual.copy()
            self.log.append({'time_monotonic':time.monotonic(),'nominal_t':path_t,
                'target_error_px':error,'visible_predicted_ids':state['ids'],
                'observed_ids':state['observed_ids'],
                'prediction_only_ids':state['prediction_only_ids'],
                'visual_feedback_fresh':state['visual_feedback_fresh'],
                'visual_age_s':state.get('visual_age_s'),
                'vision_position_gap_mm':position_gap,
                'vision_rotation_gap_deg':float(math.degrees(rotation_gap)),
                'pose_source':state['pose_source'],'correction_scale':scale,
                'queue_packets':self.buffer.queue.qsize(),
                'bias_rad':cv.Rodrigues(self.bias)[0].reshape(3).tolist()})
            block_timing.update(status='validated', samples=len(joints),
                                prepare_ms=(time.perf_counter()-block_started)*1000,
                                queue_before_put=self.buffer.queue.qsize())
            self.cfg['_active_block_timing']=None
            if is_last:
                self.final_q=self.q.copy()
            for k,q in enumerate(joints):
                self.buffer.put(Packet(index,tuple(q),state['timestamp']+PACKET_MAX_AGE,
                                       last=is_last and k==len(joints)-1))
                index+=1
            if self.buffer.queue.qsize()>=CHUNK_SAMPLES+1:
                self.ready.set()
            if is_last:
                self.ready.set()
                return

def stream_leg(sender, planner, cfg, bridge, guard, nodes, stop, messages, log):
    q_actual=sender.get_joints()
    if not valid_joints(q_actual):
        raise StreamFault('Giunti iniziali servo non disponibili')
    actual_T=camera_for(planner,cfg,q_actual)
    prefix=correction_nodes(planner,cfg,actual_T,nodes[0]['cam_T_base'],q_actual)
    nodes=prefix+nodes[1:]
    # Il raccordo contiene gia la correzione della sosta precedente.
    bias=np.eye(3)
    path=NominalPath([p['joints'] for p in nodes],
        [p['cam_T_base'][:3,3] for p in nodes],period=PERIOD,camera_speed=CAMERA_SPEED,
        velocity=VELOCITY*.65,acceleration=ACCELERATION*.5,jerk=JERK*.5)
    history=CommandHistory(q_actual); buffer=PacketBuffer(MAX_QUEUE)
    producer=TrajectoryProducer(planner,cfg,bridge,guard,path,q_actual,bias,history,buffer,stop,log)
    active=False; stream_log=[]
    producer.start()
    try:
        deadline=time.monotonic()+10
        while not producer.ready.wait(.02):
            if stop.is_set():
                raise StreamFault('Interruzione richiesta prima della partenza servo')
            if time.monotonic()>deadline:
                raise StreamFault('Preparazione buffer servo troppo lenta')
        if buffer.fault:
            raise StreamFault(buffer.fault)
        producer.health()
        q_now=sender.get_joints()
        if not valid_joints(q_now) or np.max(np.abs(np.array(q_now)-q_actual))>.05:
            raise StreamFault('Robot mosso durante preparazione servo')
        sender.assert_ready()
        if stop.is_set():
            raise StreamFault('Interruzione richiesta')
        active=True
        cfg['_motion_pending']=True
        check(sender.rpc.ServoMoveStart(),'ServoMoveStart')
        messages.put(f'Servo continuo: {nodes[-1]["name"]}; invio richiesto {1/PERIOD:g} Hz')
        stream_log=send_packets(sender.rpc,buffer,producer.health,stop,period=PERIOD,
                               on_sent=history.sent, records=stream_log)
        check(sender.rpc.ServoMoveEnd(),'ServoMoveEnd')
        active=False
        return np.asarray(producer.final_q)
    finally:
        cfg.setdefault('_timing_records',[]).extend(stream_log)
        buffer.cancel.set()
        if active:
            try:
                check(sender.rpc.StopMotion(),'StopMotion')
            except BaseException as exc:
                messages.put(f'STOP NON CONFERMATO: {exc}; verificare arresto fisico')
            try:
                check(sender.rpc.ServoMoveEnd(),'ServoMoveEnd dopo errore')
            except BaseException as exc:
                messages.put(f'Chiusura servo non confermata: {exc}')
        producer.join(timeout=1)
        if producer.is_alive():
            cfg['_planner_stuck']=True
            messages.put('RPC del pianificatore ancora attiva; nessuna ripartenza')

def keep_pose_fresh(sender, bridge, cfg, stop, seconds=None, period=.05):
    end = None if seconds is None else time.monotonic() + seconds
    while not stop.is_set() and (end is None or time.monotonic() < end):
        T_now, _ = checked_camera(sender, cfg)
        bridge.update_robot_pose(T_now)
        stop.wait(period)
    if seconds is not None and stop.is_set():
        raise RuntimeError("Interruzione richiesta")

def photo_when_still(sender,bridge,cfg,expected,stop):
    """Aspetta un secondo fermo, poi ridetecta sullo STESSO frame da salvare."""
    deadline=time.monotonic()+6; stable=None
    while time.monotonic()<deadline:
        if stop.is_set():
            raise StreamFault('Interruzione prima della foto')
        sender.assert_ready()
        actual_T,q=checked_camera(sender,cfg)
        bridge.update_robot_pose(actual_T)
        if sender.done() and np.max(np.abs(np.asarray(q)-expected))<=.15:
            stable=time.monotonic() if stable is None else stable
            if time.monotonic()-stable>=1:
                frame,state,T,actual=measured_state(sender,bridge,cfg)
                # Rilevatore separato: non legge osservazioni vecchie del bridge.
                try:
                    tracker=VisualTracker(frame,cfg,T)
                    fresh=tracker.snapshot()
                except RuntimeError as exc:
                    raise PhotoRejected(f'ArUco non rilevati in modo affidabile: {exc}') from exc
                gap=np.linalg.norm(cv.Rodrigues(T[:3,:3].T@fresh['T'][:3,:3])[0])
                if np.linalg.norm(T[:3,3]-fresh['T'][:3,3])>25 or gap>math.radians(5):
                    raise StreamFault('Rilevamento foto discordante da FK')
                state=dict(state)
                state.update(T=fresh['T'],target_camera=fresh['target_camera'],
                             detected_corners_px=fresh['corners_px'],
                             observed_ids=fresh['ids'],centers_px=fresh['centers_px'],
                             photo_detection_fresh=True,visual_feedback_fresh=True,
                             pose_source='fresh_aruco_corners_pnp')
                verify_photo_state(state,cfg)
                # La ridetection richiede tempo: ricontrolla il fermo anche DOPO.
                sender.assert_ready()
                _,q_after=checked_camera(sender,cfg)
                if not sender.done() or np.max(np.abs(np.asarray(q_after)-actual))>.05:
                    raise StreamFault('Robot mosso durante ridetection della foto')
                return frame,state,q_after
        else:
            stable=None
        stop.wait(.05)
    raise StreamFault('Robot non fermo entro il tempo previsto per la foto')

def photo_groups(poses):
    # La prima foto e P1: il nodo iniziale non e una foto aggiuntiva.
    group=[poses[0]]
    for p in poses[1:]:
        group.append(p)
        if p['photo']:
            yield group
            group=[p]
    if len(group)>1:
        raise StreamFault('Percorso privo di tappa fotografica finale')

def prepare_local_runtime(cfg, guard, poses, messages):
    """Verifica la FK locale su tutti i nodi prima di usarla. Nessun movimento."""
    root=Path(cfg['_photos_dir'])
    root.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix='check_runtime_',dir=str(root)))
    cfg['_runtime_report_dir']=str(folder)
    local=LocalCameraFK(guard,cfg['_handeye'])
    result=compare_local_fk(local,poses)
    (folder/'fk_locale.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    messages.put(f"FK locale: max {result['max_position_mm']:.3f} mm, "
                 f"{result['max_angle_deg']:.3f} gradi; report {folder}")
    if not result['passed']:
        raise StreamFault('FK locale fuori dalle tolleranze esistenti di 1 mm / 0.5 gradi; nessun movimento')
    cfg['_local_camera_fk']=local


def check_runtime_without_motion(planner,cfg,guard,poses,messages,blocks=5):
    """Esegue il produttore su giunti SIMULATI; IK controller solo di calcolo.

    NON chiama ServoJ, ServoMoveStart, Mode o RobotEnable. Il robot deve
    restare fermo. Il test misura preparazione/FCL, NON le prestazioni ServoJ
    concorrenti o il funzionamento del servoing visivo reale.
    """
    planner.assert_ready()
    initial=np.asarray(planner.get_joints(),float)
    nodes=next(photo_groups(poses))
    if np.max(np.abs(initial-np.asarray(nodes[0]['joints'])))>.05:
        raise StreamFault('Robot mosso prima della verifica senza movimento')
    path=NominalPath([p['joints'] for p in nodes],
        [p['cam_T_base'][:3,3] for p in nodes],period=PERIOD,camera_speed=CAMERA_SPEED,
        velocity=VELOCITY*.65,acceleration=ACCELERATION*.5,jerk=JERK*.5)
    test_cfg=dict(cfg)
    test_cfg['_producer_timing']=[]
    test_cfg['_active_block_timing']=None
    simulated={'q':initial.copy(),'count':0,'T':None}
    cancel=threading.Event()

    def put(packet):
        simulated['q']=np.asarray(packet.joints,float)
        simulated['count']+=1
        if simulated['count']>=1+blocks*CHUNK_SAMPLES or packet.last:
            cancel.set()

    def update_pose(T,timestamp=None):
        simulated['T']=np.asarray(T,float).copy()

    def measurement():
        T=simulated['T']
        if T is None:
            raise StreamFault('Posa simulata non inizializzata')
        B=np.linalg.inv(T)
        target=B[:3,:3]@np.asarray(cfg['_target']['centroid'])+B[:3,3]
        return {'T':T.copy(),'robot_T':T.copy(),'target_camera':target,
                'timestamp':time.monotonic(),'ids':[], 'observed_ids':[],
                'prediction_only_ids':[], 'visual_feedback_fresh':False,
                'pose_source':'simulated_joints_no_robot_motion'}

    simulated_planner=SimpleNamespace(
        assert_ready=planner.assert_ready,
        get_joints=lambda:simulated['q'].tolist(),
        forward_kin=planner.forward_kin,
        inverse_kin_near=planner.inverse_kin_near)
    bridge=SimpleNamespace(update_robot_pose=update_pose,fast_measurement=measurement)
    history=SimpleNamespace(latest=lambda:simulated['q'].copy())
    buffer=SimpleNamespace(queue=SimpleNamespace(qsize=lambda:0),fault=None,
                           cancel=cancel,put=put)
    producer=TrajectoryProducer(simulated_planner,test_cfg,bridge,guard,path,
        initial,np.eye(3),history,buffer,threading.Event(),[])
    messages.put('Verifica produttore con giunti simulati: nessun comando di movimento')
    producer.run()  # stesso produttore reale, eseguito qui senza thread di invio
    rows=test_cfg['_producer_timing']
    completed=[r for r in rows if r.get('status')=='validated']
    result={'mode':'no_motion_simulated_joints',
            'tests_servoj_timing':False,'tests_real_visual_feedback':False,
            'requested_blocks':blocks,'completed_blocks':len(completed),
            'producer_error':buffer.fault,
            'all_tested_blocks_within_budget':bool(completed) and not buffer.fault
                and all(r['prepare_ms']<r['nominal_ms'] for r in completed),
            'max_prepare_ms':max((r['prepare_ms'] for r in completed),default=None),
            'blocks':rows}
    folder=Path(cfg['_runtime_report_dir'])
    (folder/'benchmark_produttore.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    if np.max(np.abs(np.asarray(planner.get_joints())-initial))>.05:
        raise StreamFault('Robot mosso durante verifica senza movimento')
    messages.put(f"Verifica conclusa: {len(completed)} blocchi; errore={buffer.fault}; report {folder}")
    if not result['all_tested_blocks_within_budget']:
        raise StreamFault('Verifica produttore non superata: leggere benchmark_produttore.json; nessun movimento eseguito')
    messages.put(f'Blocchi provati entro {CHUNK_SAMPLES*PERIOD*1000:g} ms; questo NON verifica la temporizzazione ServoJ sotto carico')



def worker(cfg,bridge,K,D,stop,messages,plan_only):
    sender=planner=photos=None; log=[]; timing=[]
    cfg.update(_motion_pending=False,_planner_stuck=False,_timing_records=timing)
    try:
        sender=RobotIO(cfg['robot']['ip'])
        sender.assert_ready()
        if not sender.done():
            raise StreamFault('Robot gia in movimento')
        ac._EULER=cfg['robot']['euler_order']
        H=np.asarray(ac.load_T_cam2gripper(cfg),float)
        if (H.shape!=(4,4) or not np.isfinite(H).all() or not np.allclose(H[3],[0,0,0,1]) or
            not np.allclose(H[:3,:3].T@H[:3,:3],np.eye(3),atol=1e-4) or
            not np.isclose(np.linalg.det(H[:3,:3]),1,atol=1e-4)):
            raise StreamFault('Hand-eye non rigida')
        cfg.update(_K=K,_D=D,_handeye=H)
        messages.put('Creo nuova mappa; alle foto richiedo tre ArUco ridetectati completi')
        cfg['_target']=persistent_target(sender,bridge,cfg,H,K,D)
        messages.put(f"Nuova mappa: {cfg['_map_snapshot']['marker_count']} ArUco, {Path(cfg['_map_file']).resolve()}")
        if plan_only:
            messages.put('Mappa creata; plan-only terminato senza IK, guard o movimento')
            return
        for name in ('ServoMoveStart','ServoJ','ServoMoveEnd','StopMotion'):
            if not callable(getattr(sender.rpc,name,None)):
                raise StreamFault(f'SDK privo di {name}')
        poses,guard,q_start=plan_joints(sender,cfg,cfg['_target'],H,K,D,stop)
        prepare_local_runtime(cfg,guard,poses,messages)
        if cfg.get('_check_runtime'):
            planner=create_planner(sender,cfg['robot']['ip'])
            check_runtime_without_motion(planner,cfg,guard,poses,messages)
            return
        T,q=checked_camera(sender,cfg)
        if np.max(np.abs(np.array(q)-q_start))>.05:
            raise StreamFault('Robot mosso durante pianificazione')
        bridge.start_tracking(cfg,T)
        measured_state(sender,bridge,cfg)
        # Nessuna scansione collisioni dell'intero piano: controllo a blocchi in esecuzione.
        planner=create_planner(sender,cfg['robot']['ip'])
        planner.assert_ready()
        photos=WaypointPhotos(cfg['_photos_dir'],cfg,K,D,H)
        (photos.folder/'mappa_usata.json').write_text(json.dumps(cfg['_map_snapshot'],indent=2))
        messages.put(f'Foto: {photos.folder}. Partenza dopo 5 secondi; Q interrompe')
        keep_pose_fresh(sender,bridge,cfg,stop,5)
        q=sender.get_joints()
        if not valid_joints(q) or np.max(np.abs(np.array(q)-q_start))>.05:
            raise StreamFault('Robot mosso durante attesa')
        sender.assert_ready()
        actual_T,_=checked_camera(sender,cfg)
        bridge.update_robot_pose(actual_T)
        bridge.fast_measurement()
        if stop.is_set():
            raise StreamFault('Interruzione richiesta')
        sender.enable_backstop(cfg)
        check(sender.rpc.Mode(0),'Modalita automatica')
        check(sender.rpc.RobotEnable(1),'Abilitazione')
        for nodes in photo_groups(poses):
            if cfg['_planner_stuck']:
                raise StreamFault('Pianificatore non terminato')
            expected=stream_leg(sender,planner,cfg,bridge,guard,nodes,stop,messages,log)
            frame,state,q=acquire_waypoint(
                sender=sender, planner=planner, bridge=bridge, cfg=cfg,
                guard=guard, expected=expected, stop=stop, messages=messages, log=log
            )
            cfg['_motion_pending']=False
            cfg['_last_visual']={'detected_corners_px':state['detected_corners_px'],
                                 'detected_marker_count':len(state['observed_ids']),
                                 'visible_predicted_ids':state['ids'],
                'observed_ids':state['observed_ids'],
                'prediction_only_ids':state['prediction_only_ids'],
                'visual_feedback_fresh':state['visual_feedback_fresh'],
                'pose_source':state['pose_source'],
                'visual_warning':state['visual_warning'],'marker_centers_px':state['centers_px'],
                'predicted_centers_px':state['predicted_centers_px'],
                'centering_error_source':state['pose_source'],
                'centering_error_px':target_error_px(state,cfg),
                'estimated_camera_T_base_mm':state['T'].tolist(),'controller':'continuous_ServoJ'}
            saved=photos.save(frame,nodes[-1]['name'],q,nodes[-1]['joints'])
            messages.put(f'{nodes[-1]["name"]}: robot fermo, foto salvata in {saved}')
        messages.put('FINITO: trasferimenti ServoJ continui e foto alle tappe')
    except BaseException as exc:
        messages.put(f'INTERROTTO: {exc}')
    finally:
        if sender is not None:
            if cfg['_motion_pending']:
                try:
                    check(sender.rpc.StopMotion(),'StopMotion finale')
                except BaseException as exc:
                    messages.put(f'STOP NON CONFERMATO: {exc}')
            sender.close()
        if planner is not None and not cfg['_planner_stuck']:
            planner.close()
        if photos is not None:
            try:
                (photos.folder/'servo_log.json').write_text(json.dumps(log,indent=2,allow_nan=False))
                (photos.folder/'timing_servoj.json').write_text(json.dumps(timing,indent=2,allow_nan=False))
                (photos.folder/'timing_produttore.json').write_text(json.dumps(cfg.get('_producer_timing',[]),indent=2,allow_nan=False))
            except Exception as exc:
                messages.put(f'Log non salvato: {exc}')
        messages.put(None)

def setup_camera_cfg(cfg):
    """Apre esclusivamente GC1020C. Usa il suo blocco YAML e la sua hand-eye."""
    raw=dict(cfg.get('camera') or {})
    # Se il YAML seleziona un altro tipo, per questo programma lo sostituiamo
    # con la GC1020C, usando i parametri del relativo blocco dedicato.
    raw['type']='gc1020c'
    cam=resolve_camera_cfg(raw)
    cam['depth']=False
    cfg['camera']=cam
    cfg['camera_box']=cam.get('camera_box')
    root=os.path.dirname(cfg['_calib_dir'])
    cfg['_calib_dir']=os.path.join(root,calibration_dir_name('gc1020c'))
    # Precedenza: opzione del comando, percorso YAML, file accanto al programma.
    H_path=r"C:\Users\spflg\Desktop\SpectraBreast-Full\DATA\camera_calibration_gc1020c\output\calibration\cam2gripper.txt"
    if not isinstance(H_path,(str,os.PathLike)):
        raise SystemExit('T_cam2gripper deve essere il percorso di cam2gripper.txt')
    H_path=Path(H_path).expanduser().resolve()
    if not H_path.is_file():
        raise SystemExit(f'File hand-eye non trovato: {H_path}')
    try:
        H=np.loadtxt(H_path)
    except (OSError,ValueError) as exc:
        raise SystemExit(f'Impossibile leggere hand-eye {H_path}: {exc}') from exc
    if H.shape!=(4,4) or not np.isfinite(H).all():
        raise SystemExit('cam2gripper.txt deve contenere una sola matrice 4x4 finita')
    cfg['hand_eye']={'T_cam2gripper':H.tolist()}
    return 'gc1020c'

def resolve_intrinsics(cfg,camera):
    """Legge K, D e img_size dal JSON; non contiene calibrazioni incorporate."""
    path=r"C:\Users\spflg\Desktop\SpectraBreast-Full\DATA\camera_calibration_gc1020c\output\calibration\intrinsics_opencv.json"
    path=str(Path(path).expanduser().resolve())
    try:
        with open(path,encoding='utf-8-sig') as f:
            data=json.load(f)
    except (OSError,ValueError) as exc:
        raise SystemExit(f'Impossibile leggere le intrinseche {path}: {exc}') from exc
    if data.get('img_size')!=[camera.w,camera.h]:
        raise SystemExit('Risoluzione stream diversa da quella della calibrazione GC1020C')
    K=np.asarray(data['K'],float); D=np.asarray(data['D'],float).reshape(-1)
    if K.shape!=(3,3) or not np.isfinite(K).all() or not np.isfinite(D).all() or K[0,0]<=0 or K[1,1]<=0:
        raise SystemExit('Intrinseche GC1020C non valide')
    cfg['_intrinsics_source']={'source':'json_file',
                              'path':path,'width':camera.w,'height':camera.h,
                              'K':K.tolist(),'D':D.tolist()}
    return K,D

def poll_frame(camera,last):
    """Nuovo frame BGR della GC1020C, senza attesa bloccante."""
    img,idx=camera._next(last,0.0)
    return (None,last) if img is None else (img.copy(),idx)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=ac.DEFAULT_CONFIG)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--preview-only", action="store_true", help="Solo camera, senza robot")
    modes.add_argument("--check-runtime", action="store_true", help="Misura il produttore con giunti simulati: nessun movimento")
    modes.add_argument("--execute", action="store_true", help="Abilita il moto dopo i controlli")
    modes.add_argument("--plan-only", action="store_true", help="Ricrea solo la mappa, senza piano o movimento")
    ap.add_argument("--marker-ids", nargs="+", type=int, default=ID_MARKER_TARGET,
                    help="ID dei marker che delimitano il target")
    ap.add_argument("--photos-dir", default="foto_waypoints",
                    help="Cartella foto; crea una nuova sottocartella a ogni esecuzione")
    ap.add_argument("--marker-mm", type=float, default=None, help="Override lato marker; deve coincidere col YAML")
    ap.add_argument("--map-file", default="mappa_aruco.json")
    ap.add_argument("--intrinsics", help="Percorso del JSON K/D; default: YAML o file accanto al programma")
    ap.add_argument("--hand-eye", help="Percorso di cam2gripper.txt; default: YAML o file accanto al programma")
    ap.add_argument("--vision-latency", type=float, default=0., help="Ritardo video misurato in secondi (0 se non compensato)")
    args = ap.parse_args()
    if not math.isfinite(args.vision_latency) or not 0 <= args.vision_latency <= .2:
        ap.error("--vision-latency deve essere tra 0 e 0.2 s")
    cfg = copy.deepcopy(ac.load_config(args.config))
    marker_mm = float(cfg["aruco"]["marker_length_mm"])
    if not math.isfinite(marker_mm) or marker_mm <= 0:
        ap.error("Lato marker YAML non valido")
    if args.marker_mm is not None and not math.isclose(args.marker_mm, marker_mm, abs_tol=1e-6):
        ap.error("--marker-mm deve coincidere con vision.aruco.marker_edge_length_mm")
    if cfg["robot"].get("tool") != 0 or cfg["robot"].get("user") != 0:
        raise SystemExit("Questa versione richiede tool=0 e user=0, come nel file ricevuto")
    if cfg["robot"].get("euler_order") not in ("ZYX", "XYZ"):
        raise SystemExit("Serve la convenzione Euler esplicita, non AUTO")
    if (args.execute or args.check_runtime) and not cfg.get("collision", {}).get("enable"):
        raise SystemExit("collision.enable deve restare true")
    if not args.preview_only:        
        cfg["waypoint_check"] = waypoint_options(cfg, marker_ids=args.marker_ids)
        print("[waypoint]", cfg["waypoint_check"], flush=True)
    kind = setup_camera_cfg(cfg)
    cfg["_calib_dir"]=r"C:\Users\spflg\Desktop\SpectraBreast-Full\DATA\camera_calibration_gc1020c"
    print(f"[camera] {kind}", flush=True)
    if not cfg.get("camera_box") and (args.execute or args.check_runtime):
        raise SystemExit(f"acquisition.camera.{kind}.camera_box mancante: configurare gli ingombri reali")
    cfg["camera"]["depth"] = False
    cfg["_check_runtime"] = args.check_runtime
    cfg["_photos_dir"] = args.photos_dir
    cfg.update(_marker_mm=marker_mm, _map_file=args.map_file, _vision_latency=args.vision_latency)
    stop = threading.Event()
    messages = queue.Queue()
    bridge = FastFrames(stop)
    camera = thread = None
    window = "VISUO SERVO CONTINUO - video dal vivo - Q interrompe"
    status = "Apro la telecamera"
    finished = False
    try:
        camera = open_camera(cfg["camera"], depth=False)
        K, D = resolve_intrinsics(cfg, camera)
        cfg["camera"]["width"], cfg["camera"]["height"] = int(camera.w), int(camera.h)
        cv.namedWindow(window, cv.WINDOW_NORMAL)
        cv.resizeWindow(window, 960, int(round(960 * camera.h / camera.w)))
        last_frame = time.monotonic()
        frame = None
        frame_idx = 0
        while not finished:
            new, frame_idx = poll_frame(camera, frame_idx)
            if new is not None:
                frame = new
                last_frame = time.monotonic()
                bridge.publish(frame)
            if time.monotonic()-last_frame > 3:
                raise RuntimeError("Video assente per oltre 3 secondi")
            if frame is not None:
                if thread is None and not args.preview_only:
                    thread = threading.Thread(target=worker,
                        args=(cfg, bridge, K, D, stop, messages, not (args.execute or args.check_runtime)))
                    thread.start()
                if args.preview_only:
                    status = "SOLO VIDEO: nessuna connessione al robot"
                shown = frame.copy()
                cv.putText(shown, status[:100], (15, 30), cv.FONT_HERSHEY_SIMPLEX,
                           0.65, (0, 255, 0), 2)
                if bridge.fast_state is not None:
                    current = bridge.fast_state
                    mode = "VISIONE + MAPPA" if current["visual_feedback_fresh"] else "SOLO MAPPA"
                    info = f"ArUco completi rilevati: {len(current['observed_ids'])} | {mode} (foto: nuova verifica)"
                    cv.putText(shown, info, (15, 60), cv.FONT_HERSHEY_SIMPLEX,
                               0.55, (0, 255, 255), 2)
                    if current.get("visual_warning"):
                        cv.putText(shown, str(current["visual_warning"])[:110], (15, 90),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cv.imshow(window, shown)
            while not messages.empty():
                msg = messages.get()
                if msg is None:
                    finished = True
                else:
                    status = msg
                    print(msg, flush=True)
            if cv.waitKey(1) & 0xFF == ord("q"):
                break
            if cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=2)
            if thread.is_alive():
                print("Operazione SDK ancora attiva: verificare il robot; usare arresto fisico se necessario")
        if camera is not None:
            camera.stop()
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
