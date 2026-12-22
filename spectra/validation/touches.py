# -*- coding: utf-8 -*-
"""Phase 3 — step ``touch`` of the robot validation: the probe tip is brought
BY HAND (controller / jog in the TUI, Robot tab) onto each target of the
sample, and the robot state is recorded there.

Per touch, N robot states (default 1) are sampled while the arm is still:
joints, controller flange pose (tool 0), controller TCP pose, tool / user ids.
From the flange pose the probe tip is computed in the robot base {B} with
BOTH tip definitions, so they can be compared on the same touches:

    stl         Probe.stl: the point where its fitted tip axis leaves the mesh
                (spectra/calibration/probe.py cad_axis), placed in the flange
                with end_effector.cad_to_flange; orientation: that axis as +Z
    calibrated  DATA/probe_calibration/output/tcp.json (T_flange_tip, pivot
                calibration); a snapshot of the file is kept with the touches

When targets_base.json (step ``targets``, the predictions) exists, each touch
is compared with its target (a: RGB, b: HSI registration): distance, along the
target normal and across it. The predictions are frozen before the first
touch: touches.json keeps their SHA-256.

Everything goes to RESULTS/<date>/<sample>/<model>/validation/robot/ (the
folder of targets_base.json when it exists):

    touches.json             summary: tip definitions, targets, every touch
                             (means, spread, errors), the procedure settings
    touches.csv              one row per recorded robot state (Excel / pandas)
    touches/
      <id>_<n>_<HHMMSS>.json raw: the N robot states of one touch, as recorded
      tcp_used.json          the tcp.json the calibrated tip came from
      tips.json              both tip definitions (4x4, flange frame) used

A touch is never deleted: "discard" marks it (with the reason) and the
summary leaves it out. Units: mm, degrees.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .robot import TARGETS_JSON, TOUCHES_JSON

N_TARGETS = 7                 # targets per sample when neither targets_base.json nor the
                              # phantom STL says (the 5 phantoms T1-T5: 7 holes each)
DEFAULT_SAMPLES = 1
DEFAULT_PERIOD_S = 0.1
STILL_TOL_DEG = 0.05          # joints spread over the N states above this = moved
RAW_DIR = "touches"
CSV_NAME = "touches.csv"
REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------ tips ---
def tip_definitions(acq: dict, data_root: Path) -> dict[str, Any]:
    """Both probe tips in the flange frame: {"stl": {...}, "calibrated": {...} | None}."""
    from ..calibration import probe as probe_cal

    ee = (acq or {}).get("end_effector") or {}
    out: dict[str, Any] = {}
    try:
        T_stl, info = probe_cal.stl_tip_frame(ee, str(data_root))
        out["stl"] = {"T_flange_tip": T_stl.tolist(),
                      "tip_flange_mm": T_stl[:3, 3].tolist(), "axis_flange": info["axis_flange"].tolist(),
                      "cad_point_flange_mm": info["cad_point_flange_mm"].tolist(),
                      "face_radius_mm": info.get("face_radius_cad_mm"),
                      "source": info.get("source"),
                      "cad_to_flange": ee.get("cad_to_flange"),
                      "what": "centre of the end face of Probe.stl, Z along its fitted tip axis (cad_point = "
                              "acquisition.end_effector.probe_tip_cad_mm, for reference)"}
    except (Exception, SystemExit) as e:
        out["stl"] = None
        out["stl_error"] = str(e)
    path = Path(data_root) / "probe_calibration" / "output" / "tcp.json"
    if path.is_file():
        d = json.loads(path.read_text(encoding="utf-8"))
        out["calibrated"] = {"T_flange_tip": d["T_flange_tip"],
                             "tip_flange_mm": d["p_face_flange_mm"],
                             "axis_flange": d.get("axis_flange"),
                             "tcp_json": str(path), "created": d.get("created"),
                             "residual_rms_mm": d.get("residual_rms_mm"),
                             "warnings": d.get("warnings") or [],
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    else:
        out["calibrated"] = None
    if out.get("stl") and out.get("calibrated"):
        a = np.asarray(out["calibrated"]["tip_flange_mm"], float)
        b = np.asarray(out["stl"]["tip_flange_mm"], float)
        ax = np.asarray(out["stl"]["axis_flange"], float)
        out["calibrated_minus_stl_mm"] = {"vector": (a - b).round(3).tolist(),
                                          "norm": round(float(np.linalg.norm(a - b)), 3),
                                          "along_axis": round(float((a - b) @ ax), 3)}
    return out


# ---------------------------------------------------------------- folder ---
def find_robot_dir(results_root: Path, sample: str, model: str, date: str) -> Path:
    """validation/robot/ of this sample and model: the one with targets_base.json
    (newest date first), else the one of ``date``."""
    root = Path(results_root)
    hits = sorted(root.glob(f"*/{sample}/{model}/validation/robot/{TARGETS_JSON}"),
                  key=lambda p: _date_key(p.parents[4].name), reverse=True)
    if hits:
        return hits[0].parent
    return root / date / sample / model / "validation" / "robot"


def _date_key(name: str):
    try:
        return time.strptime(name, "%d-%m-%Y")
    except ValueError:
        return time.gmtime(0)


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_jsonable), encoding="utf-8")
    tmp.replace(path)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


_HOLES_CACHE: dict[tuple[str, float], int] = {}


def phantom_n_targets(raw: dict, sample: str, data_root: Path) -> Optional[int]:
    """Number of bersagli (blind holes) of the sample's phantom STL
    (validation.cases, else validation.sample_pattern -> validation.phantoms),
    for the touches done before targets_base.json exists. None if unknown."""
    import re
    try:
        v = raw.get("validation") or {}
        phantom = (v.get("cases") or {}).get(sample)
        if not phantom:
            m = re.match(v.get("sample_pattern")
                         or r"^(?P<phantom>[^_]+)_(?P<pose>[^_]+)_(?P<rep>[^_]+)$", sample)
            phantom = m.group("phantom") if m else None
        ph = (v.get("phantoms") or {}).get(phantom) if phantom else None
        stl = Path(data_root) / "validation" / str((ph or {}).get("stl") or "")
        if not ph or not stl.is_file():
            return None
        key = (str(stl), stl.stat().st_mtime)
        if key not in _HOLES_CACHE:
            from .fixture import find_holes, load_mesh
            _HOLES_CACHE[key] = len(find_holes(*load_mesh(stl)))
        return _HOLES_CACHE[key] or None
    except Exception:
        return None


# --------------------------------------------------------------- session ---
class TouchSession:
    """The touches of one sample (and reconstruction model). Created / reopened
    by the TUI; every recorded touch is written at once."""

    def __init__(self, robot_dir: Path, *, sample: str, model: str, acq: dict,
                 data_root: Path = REPO / "DATA", n_targets: Optional[int] = None):
        self.dir = Path(robot_dir)
        self.raw = self.dir / RAW_DIR
        self.sample, self.model = sample, model
        self.acq = acq
        tpath = self.dir / TARGETS_JSON
        self.targets_doc = json.loads(tpath.read_text(encoding="utf-8")) if tpath.is_file() else None
        self.targets_sha = (hashlib.sha256(tpath.read_bytes()).hexdigest()
                            if tpath.is_file() else None)
        if self.targets_doc:
            self.targets = {int(t["id"]): t for t in self.targets_doc.get("targets") or []}
        else:
            self.targets = {}
        self.ids = sorted(self.targets) or list(range(1, (n_targets or N_TARGETS) + 1))
        path = self.dir / TOUCHES_JSON
        self.doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if self.doc and self.doc.get("targets_sha256") not in (None, self.targets_sha):
            raise SystemExit(f"[touch] {tpath} changed after the first touch (SHA-256 differs "
                             f"from {path}): the predictions must stay frozen.")
        if self.doc and self.doc.get("blind") and self.targets_doc:
            # touched blind, predictions written since: compared now, frozen from now on
            self.doc.update(blind=False, targets_sha256=self.targets_sha,
                            targets_json=str(tpath), predictions_after_touches=True)
            for t in self.doc.get("touches", []):
                for k, tip in t.get("tip", {}).items():
                    t["error"][k] = self._errors(t["target"], np.asarray(tip["p_B"], float),
                                                 np.asarray(tip["axis_B"], float))
            self._summary()
            _write_json(path, self.doc)
        self.tips = tip_definitions(acq, data_root)
        if self.tips.get("stl") is None and self.tips.get("calibrated") is None:
            raise SystemExit("[touch] no probe tip: neither Probe.stl "
                             f"({self.tips.get('stl_error')}) nor tcp.json")

    # -- state ---------------------------------------------------------------
    def touches(self, target_id: Optional[int] = None, include_discarded=False) -> list:
        t = (self.doc or {}).get("touches") or []
        return [x for x in t if (target_id is None or x["target"] == target_id)
                and (include_discarded or not x.get("discarded"))]

    def next_target(self, after: Optional[int] = None) -> int:
        """First target without a touch (after ``after``), else the next one."""
        ids = self.ids
        start = ids.index(after) + 1 if after in ids else 0
        order = ids[start:] + ids[:start]
        for i in order:
            if not self.touches(i):
                return i
        return order[0]

    # -- one touch -----------------------------------------------------------
    def add(self, target_id: int, states: list[dict], *, settings: dict) -> dict:
        """Stores one touch (``states``: the agent's samples). Returns its entry."""
        from ..hw import _acq_import
        _acq_import()
        import acquire
        acquire._EULER = str((self.acq.get("robot") or {}).get("euler_order") or "ZYX").upper()
        if not states:
            raise ValueError("no robot state recorded")
        first = self.doc is None
        self.raw.mkdir(parents=True, exist_ok=True)
        if first:
            self._start_doc(settings)

        tips = {k: np.asarray(v["T_flange_tip"], float)
                for k, v in self.tips.items() if k in ("stl", "calibrated") and v}
        rows = []
        per = {k: [] for k in tips}
        axes = {k: [] for k in tips}
        for s in states:
            T_bf = acquire.pose_to_T(s["flange_pose"])
            s["T_base_flange"] = T_bf.round(6).tolist()
            s["tip_B_mm"] = {}
            for k, Tt in tips.items():
                T_bt = T_bf @ Tt
                per[k].append(T_bt[:3, 3])
                axes[k].append(T_bt[:3, 2])
                s["tip_B_mm"][k] = T_bt[:3, 3].round(4).tolist()
            rows.append(s)
        q = np.array([s["joints"] for s in states], float)
        moved = float(np.ptp(q, axis=0).max()) if len(q) > 1 else 0.0

        n = len(self.touches(target_id, include_discarded=True)) + 1
        stamp = time.strftime("%H%M%S")
        raw_name = f"{target_id:02d}_{n}_{stamp}.json"
        entry: dict[str, Any] = {
            "target": int(target_id), "n": n, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "raw": f"{RAW_DIR}/{raw_name}", "n_states": len(states),
            "joints_spread_deg": round(moved, 4),
            "still": moved <= STILL_TOL_DEG,
            "frame": settings.get("frame"), "tip": {}, "error": {},
        }
        for k in tips:
            P = np.array(per[k])
            A = np.array(axes[k])
            mean = P.mean(0)
            ax = A.mean(0)
            ax /= np.linalg.norm(ax)
            entry["tip"][k] = {"p_B": mean.round(3).tolist(),
                               "axis_B": ax.round(5).tolist(),
                               "spread_mm": round(float(np.linalg.norm(P - mean, axis=1).max()), 4)
                               if len(P) > 1 else 0.0}
            entry["error"][k] = self._errors(target_id, mean, ax)
        _write_json(self.raw / raw_name, {"sample": self.sample, "model": self.model,
                                          "target": int(target_id), "touch": n,
                                          "settings": settings, "states": rows,
                                          "tips_flange": {k: v.tolist() for k, v in tips.items()}})
        self.doc["touches"].append(entry)
        self.doc["updated"] = entry["time"]
        self._summary()
        _write_json(self.dir / TOUCHES_JSON, self.doc)
        self._csv(entry, rows)
        return entry

    def discard(self, index: int = -1, reason: str = "discarded by the operator") -> Optional[dict]:
        """Marks a touch (default: the last kept one) as discarded; nothing is deleted."""
        kept = [t for t in (self.doc or {}).get("touches", []) if not t.get("discarded")]
        if not kept:
            return None
        t = kept[index]
        t["discarded"] = True
        t["discard_reason"] = reason
        t["discarded_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._summary()
        _write_json(self.dir / TOUCHES_JSON, self.doc)
        return t

    def recompute_tips(self, note: str = "") -> int:
        """Tip positions and errors of every touch again from its raw robot
        states, with the tip definitions as they are now (e.g. after a new
        tcp.json or a change of the STL tip). touches.json / touches.csv /
        tips.json are first copied to touches/*_before_<time>.*. Returns the
        number of touches redone."""
        from ..hw import _acq_import
        _acq_import()
        import acquire
        acquire._EULER = str((self.acq.get("robot") or {}).get("euler_order") or "ZYX").upper()
        if not self.doc:
            return 0
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for name in (TOUCHES_JSON, CSV_NAME, f"{RAW_DIR}/tips.json"):
            src = self.dir / name
            if src.is_file():
                shutil.copy2(src, self.raw / f"{Path(name).stem}_before_{stamp}{Path(name).suffix}")
        tips = {k: np.asarray(v["T_flange_tip"], float)
                for k, v in self.tips.items() if k in ("stl", "calibrated") and v}
        csv_path = self.dir / CSV_NAME
        if csv_path.is_file():
            csv_path.unlink()
        n = 0
        for t in self.doc.get("touches", []):
            raw = json.loads((self.dir / t["raw"]).read_text(encoding="utf-8"))
            states = raw["states"]
            per = {k: [] for k in tips}
            axes = {k: [] for k in tips}
            for st in states:
                T_bf = acquire.pose_to_T(st["flange_pose"])
                st["tip_B_mm"] = {}
                for k, Tt in tips.items():
                    T_bt = T_bf @ Tt
                    per[k].append(T_bt[:3, 3])
                    axes[k].append(T_bt[:3, 2])
                    st["tip_B_mm"][k] = T_bt[:3, 3].round(4).tolist()
            for k in tips:
                P = np.array(per[k])
                mean = P.mean(0)
                ax = np.array(axes[k]).mean(0)
                ax /= np.linalg.norm(ax)
                t["tip"][k] = {"p_B": mean.round(3).tolist(), "axis_B": ax.round(5).tolist(),
                               "spread_mm": round(float(np.linalg.norm(P - mean, axis=1).max()), 4)
                               if len(P) > 1 else 0.0}
                t["error"][k] = self._errors(t["target"], mean, ax)
            raw["tips_flange"] = {k: v.tolist() for k, v in tips.items()}
            _write_json(self.dir / t["raw"], raw)
            self._csv(t, states)
            n += 1
        _write_json(self.raw / "tips.json", self.tips)
        self.doc["tips"] = {k: {kk: vv for kk, vv in v.items() if kk != "warnings"}
                            if isinstance(v, dict) else v for k, v in self.tips.items()}
        self.doc.setdefault("recomputed", []).append(
            {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note,
             "backup": f"{RAW_DIR}/touches_before_{stamp}.json"})
        self._summary()
        _write_json(self.dir / TOUCHES_JSON, self.doc)
        return n

    # -- internals -----------------------------------------------------------
    def _errors(self, target_id: int, p: np.ndarray, axis: np.ndarray) -> dict:
        """Touch - prediction, for each prediction (a, b) of this target."""
        t = self.targets.get(int(target_id))
        out = {}
        for key in ("a", "b"):
            pred = (t or {}).get(key)
            if not pred:
                continue
            d = p - np.asarray(pred["p_B"], float)
            n = np.asarray(pred.get("normal_B") or [0, 0, 1], float)
            n /= np.linalg.norm(n)
            along = float(d @ n)
            out[key] = {"vector_mm": d.round(3).tolist(), "distance_mm": round(float(np.linalg.norm(d)), 3),
                        "along_normal_mm": round(along, 3),
                        "lateral_mm": round(float(np.linalg.norm(d - along * n)), 3),
                        # angle between the probe axis and the surface normal (into it: 180°)
                        "probe_vs_normal_deg": round(float(np.degrees(np.arccos(
                            np.clip(-axis @ n, -1, 1)))), 2)}
        return out

    def _start_doc(self, settings: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tips_out = {k: v for k, v in self.tips.items()}
        _write_json(self.raw / "tips.json", tips_out)
        cal = self.tips.get("calibrated")
        if cal:
            shutil.copyfile(cal["tcp_json"], self.raw / "tcp_used.json")
        self.doc = {
            "what": "probe tip brought by hand onto each target; robot states recorded there "
                    "(spectra/validation/touches.py)",
            "sample": self.sample, "model": self.model,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "units": "mm, deg",
            "frames": {"B": "robot base (controller tool 0 / flange poses)",
                       "flange": "controller tool 0"},
            "targets_json": str(self.dir / TARGETS_JSON) if self.targets_doc else None,
            "targets_sha256": self.targets_sha,
            "blind": self.targets_doc is None,
            "target_ids": self.ids,
            "settings": settings,
            "tips": {k: {kk: vv for kk, vv in v.items() if kk != "warnings"} if isinstance(v, dict) else v
                     for k, v in self.tips.items()},
            "tips_file": f"{RAW_DIR}/tips.json",
            "tcp_snapshot": f"{RAW_DIR}/tcp_used.json" if cal else None,
            "touches": [], "summary": {},
        }

    def _summary(self) -> None:
        s: dict[str, Any] = {"n_touches": len(self.touches()),
                             "targets_touched": sorted({t["target"] for t in self.touches()}),
                             "targets_missing": [i for i in self.ids if not self.touches(i)]}
        for tip in ("stl", "calibrated"):
            for key in ("a", "b"):
                d = [t["error"][tip][key]["distance_mm"] for t in self.touches()
                     if t["error"].get(tip, {}).get(key)]
                if d:
                    s[f"{tip}_vs_{key}_mm"] = {"n": len(d), "mean": round(float(np.mean(d)), 3),
                                               "rms": round(float(np.sqrt(np.mean(np.square(d)))), 3),
                                               "max": round(float(np.max(d)), 3)}
        # the two tips on the same touches
        both = [np.linalg.norm(np.subtract(t["tip"]["calibrated"]["p_B"], t["tip"]["stl"]["p_B"]))
                for t in self.touches() if "calibrated" in t["tip"] and "stl" in t["tip"]]
        if both:
            s["calibrated_vs_stl_mm"] = {"mean": round(float(np.mean(both)), 3),
                                         "max": round(float(np.max(both)), 3)}
        self.doc["summary"] = s

    def _csv(self, entry: dict, rows: list[dict]) -> None:
        path = self.dir / CSV_NAME
        new = not path.is_file()
        cols = (["target", "touch", "state", "time", "t_s"] + [f"j{i}" for i in range(1, 7)]
                + [f"flange_{c}" for c in ("x", "y", "z", "rx", "ry", "rz")]
                + [f"tcp_{c}" for c in ("x", "y", "z", "rx", "ry", "rz")]
                + [f"{k}_{c}" for k in ("stl", "calibrated") for c in ("x", "y", "z")]
                + [f"{k}_err_{p}_mm" for k in ("stl", "calibrated") for p in ("a", "b")]
                + ["tool", "user"])
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(cols)
            for i, s in enumerate(rows):
                tip = s.get("tip_B_mm", {})
                err = [entry["error"].get(k, {}).get(p, {}).get("distance_mm", "")
                       for k in ("stl", "calibrated") for p in ("a", "b")]
                w.writerow([entry["target"], entry["n"], i, entry["time"], s.get("t", "")]
                           + list(s["joints"]) + list(s["flange_pose"]) + list(s.get("tcp_pose") or [""] * 6)
                           + [v for k in ("stl", "calibrated") for v in (tip.get(k) or ["", "", ""])]
                           + err + [s.get("tool", ""), s.get("user", "")])
