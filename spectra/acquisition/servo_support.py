"""servo_support.py — traiettorie in SPAZIO GIUNTI e invio ServoJ temporizzato.

Solo matematica e temporizzazione: nessuna connessione al robot, nessuna IK/FK.
Usato da acquire_new_camera_visuoservo.py.

Perche' tutto in spazio giunti
------------------------------
La versione precedente interpolava la posa della CAMERA (SLERP attorno al
centroide + look-at con "y di riferimento" fissa) e chiedeva al controller una IK
(GetInverseKinRef) per ogni nodo, ogni 2.5 mm. Girando attorno al provino con il
roll bloccato rispetto al mondo, J6 deve ruotare di ~360 gradi per giro di
azimut: supera i +-175 gradi del FR5 e la IK "vicina al nodo precedente" non ha
piu' soluzione -> errore 112. (Offline, con la cinematica URDF, gli stessi nodi
mostrano salti di 180-195 gradi tra nodi consecutivi.)

Qui la traiettoria e' definita dai GIUNTI pianificati da acquire.plan_sequence
(stessa soluzione IK della posa precedente, roll libero entro +-45 gradi, pose
"via" sopra il provino per cambiare configurazione): il ramo IK e' deciso dal
planner, non dalla IK punto per punto, e il percorso e' esattamente quello che
CollisionGuard ha controllato. L'eventuale look-at durante il trasferimento e'
solo una piccola deviazione da quella linea (vedi acquire_new_camera_visuoservo).
"""
import math
import time

import numpy as np


class StreamFault(RuntimeError):
    """Errore durante lo streaming ServoJ: il chiamante ferma il robot."""


# -----------------------------------------------------------------------------
#  Profili polinomiali
# -----------------------------------------------------------------------------
class Quintic:
    """Polinomio di 5o grado su tempo normalizzato, con posizione/velocita'/
    accelerazione imposte ai due capi (vettori di 6 giunti, gradi)."""

    def __init__(self, q0, v0, a0, q1, v1, a1, duration):
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Durata non valida")
        values = np.array([q0, v0, a0, q1, v1, a1], float)
        if values.shape != (6, 6) or not np.isfinite(values).all():
            raise ValueError("Sei vettori articolari finiti richiesti")
        self.duration = float(duration)
        T = self.duration
        self.c = np.zeros((6, 6))
        self.c[:3] = [values[0], values[1] * T, values[2] * T * T / 2]
        rhs = np.array([values[3] - self.c[:3].sum(axis=0),
                        values[4] * T - self.c[1] - 2 * self.c[2],
                        values[5] * T * T - 2 * self.c[2]])
        self.c[3:] = np.linalg.solve(np.array([[1, 1, 1], [3, 4, 5], [6, 12, 20]], float), rhs)

    def at(self, seconds, derivative=0):
        u = float(np.clip(seconds / self.duration, 0, 1))
        c = self.c.copy()
        for _ in range(derivative):
            c = c[1:] * np.arange(1, len(c))[:, None] / self.duration
        return np.polynomial.polynomial.polyval(u, c)

    def peak(self, derivative):
        """Massimo |derivata| per giunto: capi e radici della derivata successiva."""
        result = []
        for j in range(6):
            c = self.c[:, j].copy()
            for _ in range(derivative):
                c = np.arange(1, len(c)) * c[1:] / self.duration
            dc = np.arange(1, len(c)) * c[1:]
            roots = np.polynomial.polynomial.polyroots(dc) if np.any(dc) else []
            cands = [0.0, 1.0] + [float(r.real) for r in roots
                                  if abs(r.imag) < 1e-9 and 0 < r.real < 1]
            result.append(max(abs(np.polynomial.polynomial.polyval(u, c)) for u in cands))
        return np.array(result)


class NominalPath:
    """Attraversa i nodi articolari senza fermarsi ai nodi interni; v = a = 0 al
    primo e all'ultimo nodo (robot fermo alla partenza e alla foto).

    I limiti (velocita', accelerazione, jerk articolari; velocita' della camera
    se si passano le sue posizioni) sono rispettati scalando le durate. Le durate
    sono multipli del periodo: nessun campione duplicato ai confini."""

    def __init__(self, joints, positions=None, *, period=0.016, velocity=10.0,
                 acceleration=20.0, jerk=100.0, camera_speed=None, min_segment_s=0.048):
        q = np.asarray(joints, float)
        if q.ndim != 2 or q.shape[1] != 6 or len(q) < 2 or not np.isfinite(q).all():
            raise ValueError("Nodi percorso non validi")
        dq = np.max(np.abs(np.diff(q, axis=0)), axis=1)
        # partenza: crociera alla velocita' limite; i tratti che violano un limite
        # (tipicamente il primo e l'ultimo, che accelerano da/verso fermo)
        # vengono allungati UNO PER UNO, gli altri restano a piena velocita'.
        durations = np.maximum(min_segment_s, dq / velocity)
        if len(durations) == 1:
            durations = durations * 2.0               # singolo tratto fermo-fermo
        if positions is not None and camera_speed:
            p = np.asarray(positions, float)
            if p.shape != (len(q), 3):
                raise ValueError("Posizioni camera non coerenti con i nodi")
            durations = np.maximum(durations, np.linalg.norm(np.diff(p, axis=0), axis=1) / camera_speed)
        for it in range(60):
            durations = np.ceil(durations / period - 1e-9) * period
            pieces = self._pieces(q, durations)
            factors = np.array([max(1.0,
                                    np.max(x.peak(1)) / velocity,
                                    math.sqrt(np.max(x.peak(2)) / acceleration),
                                    (np.max(x.peak(3)) / jerk) ** (1 / 3)) for x in pieces])
            if np.all(factors <= 1 + 1e-8):
                self.pieces = pieces
                self.ends = np.cumsum(durations)
                self.duration = float(self.ends[-1])
                self.start = q[0].copy()
                self.end = q[-1].copy()
                return
            if it < 40:
                # allunga i tratti in violazione e (meno) i vicini, le cui velocita'
                # ai nodi dipendono da quelle pendenze
                bad = factors > 1 + 1e-8
                grow = np.where(bad, factors * 1.02, 1.0)
                near = np.zeros_like(bad)
                near[1:] |= bad[:-1]
                near[:-1] |= bad[1:]
                grow = np.where(~bad & near, 1.05, grow)
                durations = durations * grow
            else:
                durations *= float(np.max(factors)) * 1.02   # ultima risorsa: scala tutto
        raise StreamFault("Impossibile temporizzare il percorso entro i limiti")

    @staticmethod
    def _pieces(q, durations):
        slopes = np.diff(q, axis=0) / durations[:, None]
        v = np.zeros_like(q)
        for k in range(1, len(q) - 1):
            same = slopes[k - 1] * slopes[k] > 0         # niente inversione: media armonica
            v[k, same] = 2 / (1 / slopes[k - 1, same] + 1 / slopes[k, same])
        return [Quintic(q[k], v[k], np.zeros(6), q[k + 1], v[k + 1], np.zeros(6), durations[k])
                for k in range(len(q) - 1)]

    def at(self, t, derivative=0):
        index = min(int(np.searchsorted(self.ends, t, side="right")), len(self.pieces) - 1)
        start = 0.0 if index == 0 else self.ends[index - 1]
        return self.pieces[index].at(t - start, derivative)


def sample_path(path, period):
    """Campioni articolari ogni `period` s (escluso t=0, incluso l'ultimo, che
    coincide esattamente con l'ultimo nodo). Array (N, 6) in gradi."""
    n = max(1, int(round(path.duration / period)))
    out = np.array([path.at(k * period) for k in range(1, n + 1)], float)
    out[-1] = path.end
    return out


def check_points(q0, samples, step_deg):
    """Indici dei campioni da sottoporre al controllo collisioni: uno ogni
    `step_deg` di moto (max sul singolo giunto) dall'ultimo controllato, piu'
    l'ultimo campione. Densita' uniforme nello spazio giunti, non nel tempo."""
    idx, last = [], np.asarray(q0, float)
    for k, q in enumerate(samples):
        if np.max(np.abs(q - last)) >= step_deg:
            idx.append(k)
            last = q
    if not idx or idx[-1] != len(samples) - 1:
        idx.append(len(samples) - 1)
    return idx


# -----------------------------------------------------------------------------
#  Invio ServoJ temporizzato (nessuna IK/FK/immagine in questo ciclo)
# -----------------------------------------------------------------------------
def _make_wait(stop, clock):
    def wait(seconds):
        end = clock() + max(0.0, seconds)
        while not stop.is_set():
            remaining = end - clock()
            if remaining <= 0:
                return
            # Su Windows time.sleep ha jitter di 1-4 ms: dorme a passi brevi finche'
            # mancano piu' di 3 ms, poi attesa attiva negli ultimi 3 ms.
            if remaining > 0.003:
                time.sleep(min(remaining - 0.003, 0.001))
    return wait


def stream_servoj(rpc, packets, health, stop, *, period=0.016, lateness=0.008,
                  rpc_spike_limit=None, clock=time.perf_counter, records=None):
    """Invia `packets` (lista di 6 giunti, gradi) con ServoJ, uno ogni `period` s.

    Il chiamante gestisce ServoMoveStart / ServoMoveEnd / StopMotion. Il primo
    pacchetto deve essere la posizione attuale. `health(k, q_cmd)` e' chiamata
    prima di ogni invio e solleva StreamFault per fermare (errori controller,
    inseguimento, interruzione). Un invio in ritardo oltre `lateness`, oppure due
    RPC consecutive piu' lente del periodo, sono errori: niente recuperi a raffica.
    Ritorna la lista dei record di temporizzazione."""
    if not (0.001 <= period <= 0.016 and 0 < lateness < period):
        raise ValueError("Periodo o tolleranza temporale non validi")
    if rpc_spike_limit is None:
        rpc_spike_limit = max(period * 1.25, 0.020)
    wait = _make_wait(stop, clock)
    records = [] if records is None else records
    prev_over = False
    deadline = clock()
    for k, q in enumerate(packets):
        if stop.is_set():
            raise StreamFault("Interruzione richiesta")
        t_loop = clock()
        health(k, q)
        t_health = clock()
        remaining = deadline - clock()
        if remaining > 0:
            wait(remaining)
        if stop.is_set():
            raise StreamFault("Interruzione richiesta")
        began = clock()
        if began - deadline > lateness:
            raise StreamFault(
                f"Scadenza ServoJ mancata al pacchetto {k}: ritardo {(began - deadline) * 1000:.1f} ms "
                f"(controlli {(t_health - t_loop) * 1000:.1f} ms, RPC precedente "
                f"{records[-1]['rpc_ms'] if records else 0:.1f} ms)")
        result = rpc.ServoJ(list(map(float, q)), [0.0, 0.0, 0.0, 0.0], cmdT=period)
        finished = clock()
        if result != 0:
            raise StreamFault(f"ServoJ: codice {result} al pacchetto {k}")
        rpc_s = finished - began
        rec = {"index": k, "lateness_ms": (began - deadline) * 1000, "rpc_ms": rpc_s * 1000}
        records.append(rec)
        if rpc_s > period:
            if rpc_s > rpc_spike_limit or prev_over:
                rec["failed"] = True
                raise StreamFault(f"RPC ServoJ piu' lenta del periodo al pacchetto {k}: "
                                  f"{rpc_s * 1000:.1f} ms" + (" (due consecutive)" if prev_over else ""))
            prev_over = True
            rec["rpc_spike"] = True
        else:
            prev_over = False
        deadline += period
    return records
