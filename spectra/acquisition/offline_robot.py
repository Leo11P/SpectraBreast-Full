# =============================================================================
#  offline_robot.py  —  robot stand-in for `spectra acquire preview --offline`
# -----------------------------------------------------------------------------
#  Answers the few calls the preview makes to the robot (joints, forward and
#  inverse kinematics) without a controller, from the URDF of the FR5:
#    - forward_kin : URDF FK of wrist3_link @ the wrist3 -> flange offset
#                    (measured on the real controller, ~[0, 0, 99.7] mm);
#    - rpc.GetInverseKin / GetInverseKinRef : closed-form IK of the UR-type
#      arm (the FR5 URDF has the UR5 structure), all 8 branches, joint limits
#      applied, every solution re-checked with the FK.
#  The IK branch numbers 0..7 are NOT the Fairino ones (only their set is the
#  same): the preview enumerates all of them anyway. For the real thing use the
#  robot (`spectra acquire preview`), whose controller is the only kinematic truth.
# =============================================================================
import math
import xml.etree.ElementTree as ET

import numpy as np

#: wrist3_link (URDF) -> controller flange (tool 0), mm. Measured on the FR5
#: of the lab (residual 0.2 mm over the 26 poses of T3_P1_R2).
DEFAULT_FLANGE_OFFSET_MM = (0.0, 0.0, 99.7)


def _T(xyz, R):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = xyz
    return M


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def _Rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _dh(theta, d, a, alpha):
    """Standard DH: Rz(theta) Tz(d) Tx(a) Rx(alpha)."""
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0, sa, ca, d],
                     [0, 0, 0, 1.0]])


class _URDFArm:
    """The 6 revolute joints of the URDF (z axes), with FK and limits."""

    def __init__(self, urdf_path):
        root = ET.parse(urdf_path).getroot()
        self.joints = []
        for j in root.findall("joint"):
            if j.get("type") not in ("revolute", "continuous"):
                continue
            o, a, lim = j.find("origin"), j.find("axis"), j.find("limit")
            vec = lambda e, k, d: [float(v) for v in (e.get(k, d) if e is not None else d).split()]
            self.joints.append(dict(name=j.get("name"), xyz=vec(o, "xyz", "0 0 0"),
                                    rpy=vec(o, "rpy", "0 0 0"), axis=vec(a, "xyz", "0 0 1"),
                                    lower=float(lim.get("lower")), upper=float(lim.get("upper"))))
        if len(self.joints) != 6 or any(abs(j["axis"][2] - 1) > 1e-6 for j in self.joints):
            raise SystemExit(f"[offline] {urdf_path}: expected 6 revolute joints about z")
        self.fixed = [_T(j["xyz"], _rpy(*j["rpy"])) for j in self.joints]
        self.lower = np.array([j["lower"] for j in self.joints])
        self.upper = np.array([j["upper"] for j in self.joints])
        # UR-type structure (UR5 DH: alpha = pi/2, 0, 0, pi/2, -pi/2, 0)
        J = self.joints
        hp = math.pi / 2
        want = [(0, 0, 0), (hp, 0, 0), (0, 0, 0), (0, 0, 0), (hp, 0, 0), (-hp, 0, 0)]
        if any(max(abs(x - y) for x, y in zip(j["rpy"], w)) > 1e-3 for j, w in zip(J, want)):
            raise SystemExit(f"[offline] {urdf_path}: not a UR-type chain, closed-form IK not valid")
        self.d1, self.a2, self.a3 = J[1]["xyz"][2], J[2]["xyz"][0], J[3]["xyz"][0]
        self.d4, self.d5 = J[4]["xyz"][2], J[5]["xyz"][2]

    def fk(self, q_rad):
        """wrist3_link in the base frame (4x4, m)."""
        T = np.eye(4)
        for F, q in zip(self.fixed, q_rad):
            T = T @ F
            T[:3, :3] = T[:3, :3] @ _Rz(q)
        return T

    def ik(self, T06):
        """All closed-form solutions (rad, in (-pi, pi]) reaching wrist3 = T06,
        each with its branch (shoulder, elbow, wrist bits). Hawkins, 'Analytic
        inverse kinematics for the Universal Robots UR-5/UR-10', with a virtual
        d6 (the wrist3 frame moved along its z, which commutes with q6)."""
        d1, a2, a3, d4, d5, d6 = self.d1, self.a2, self.a3, self.d4, self.d5, 0.1
        T = T06 @ _T([0, 0, d6], np.eye(3))
        dh = [(d1, 0, math.pi / 2), (0, a2, 0), (0, a3, 0),
              (d4, 0, math.pi / 2), (d5, 0, -math.pi / 2), (d6, 0, 0)]
        p05 = T @ np.array([0, 0, -d6, 1.0])
        r = math.hypot(p05[0], p05[1])
        if r < abs(d4) - 1e-9:
            return []
        psi, phi = math.atan2(p05[1], p05[0]), math.acos(max(-1.0, min(1.0, d4 / r)))
        T60 = np.linalg.inv(T)
        out = []
        for b1, s1 in ((0, 1), (1, -1)):
            t1 = psi + s1 * phi + math.pi / 2
            c5 = (T[0, 3] * math.sin(t1) - T[1, 3] * math.cos(t1) - d4) / d6
            if abs(c5) > 1 + 1e-9:
                continue
            for b5, s5 in ((0, 1), (1, -1)):
                t5 = s5 * math.acos(max(-1.0, min(1.0, c5)))
                sn5 = math.sin(t5)
                if abs(sn5) < 1e-9:
                    t6 = 0.0                              # wrist singularity: q6 free
                else:
                    t6 = math.atan2((-T60[1, 0] * math.sin(t1) + T60[1, 1] * math.cos(t1)) / sn5,
                                    (T60[0, 0] * math.sin(t1) - T60[0, 1] * math.cos(t1)) / sn5)
                T14 = (np.linalg.inv(_dh(t1, *dh[0])) @ T
                       @ np.linalg.inv(_dh(t5, *dh[4]) @ _dh(t6, *dh[5])))
                p13 = (T14 @ np.array([0, -d4, 0, 1.0]))[:3]
                n = float(np.linalg.norm(p13))
                c3 = (n * n - a2 * a2 - a3 * a3) / (2 * a2 * a3)
                if abs(c3) > 1 + 1e-9:
                    continue
                for b3, s3 in ((0, 1), (1, -1)):
                    t3 = s3 * math.acos(max(-1.0, min(1.0, c3)))
                    t2 = -math.atan2(p13[1], -p13[0]) + math.asin(
                        max(-1.0, min(1.0, a3 * math.sin(t3) / n)))
                    T34 = np.linalg.inv(_dh(t2, *dh[1]) @ _dh(t3, *dh[2])) @ T14
                    t4 = math.atan2(T34[1, 0], T34[0, 0])
                    q = np.array([t1, t2, t3, t4, t5, t6])
                    q = (q + math.pi) % (2 * math.pi) - math.pi
                    out.append((4 * b1 + 2 * b3 + b5, q))
        return out


class _OfflineRPC:
    """The subset of fairino.Robot.RPC used by the preview (same answers:
    (0, joints_deg) on success, (error, None) on failure)."""

    def __init__(self, robot):
        self._r = robot

    def GetInverseKin(self, type_, pose, config=-1):
        q = self._r._ik(pose, int(config), self._r.q)
        return (0, q) if q is not None else (-1, None)

    def GetInverseKinRef(self, type_, pose, q_ref):
        q = self._r._ik(pose, -1, q_ref)
        return (0, q) if q is not None else (-1, None)

    def GetForwardKin(self, joints):
        return 0, self._r.forward_kin(joints)

    def GetActualJointPosDegree(self, flag=0):
        return 0, list(self._r.q)

    def CloseRPC(self):
        pass


class OfflineRobot:
    """Drop-in for acquire.RobotIO in the preview: nothing moves, nothing is
    connected. pose_to_T / T_to_pose: acquire.py's (controller Euler convention)."""

    TOL_MM, TOL_DEG = 0.05, 0.01      # FK re-check of every IK solution

    def __init__(self, urdf_path, pose_to_T, T_to_pose, flange_offset_mm=None, q_start=None):
        self.arm = _URDFArm(urdf_path)
        self.pose_to_T, self.T_to_pose = pose_to_T, T_to_pose
        off = DEFAULT_FLANGE_OFFSET_MM if flange_offset_mm is None else flange_offset_mm
        off = np.asarray(off, float)
        self.T_off = np.asarray(off, float) if off.shape == (4, 4) else _T(off.ravel()[:3], np.eye(3))
        self.T_off_inv = np.linalg.inv(self.T_off)
        self.q = None if q_start is None else [float(v) for v in q_start]
        self.rpc = _OfflineRPC(self)
        print(f"[offline] no robot: URDF kinematics ({urdf_path}), wrist3 -> flange "
              f"{np.round(self.T_off[:3, 3], 2).tolist()} mm")

    # -- what acquire.py / collision_guard.py read --------------------------
    def get_joints(self):
        return None if self.q is None else list(self.q)

    def forward_kin(self, joints):
        T = self.arm.fk(np.radians(np.asarray(joints, float)))
        T[:3, 3] *= 1000.0
        return list(map(float, self.T_to_pose(T @ self.T_off)))

    def get_tcp_pose(self):
        return None if self.q is None else self.forward_kin(self.q)

    get_flange_pose = get_tcp_pose

    def inverse_kin_near(self, flange, q_ref):
        return self._ik(flange, -1, q_ref)

    def reset_errors(self):
        pass

    def safety_code(self):
        return 0

    def close(self):
        pass

    def move_j(self, *a, **k):
        raise SystemExit("[offline] no robot: motion is not possible offline")

    move_cart = move_l = move_j

    # -- IK ---------------------------------------------------------------
    def _wrap(self, q, q_ref):
        """2*pi equivalent of each joint inside the limits, nearest to q_ref
        (deg); None if a joint cannot be brought inside."""
        out = []
        for k, v in enumerate(q):
            cands = [v + s * 2 * math.pi for s in (-1, 0, 1)
                     if self.arm.lower[k] - 1e-9 <= v + s * 2 * math.pi <= self.arm.upper[k] + 1e-9]
            if not cands:
                return None
            ref = math.radians(q_ref[k]) if q_ref is not None else 0.0
            out.append(min(cands, key=lambda c: abs(c - ref)))
        return np.degrees(out)

    def _ik(self, flange, config, q_ref):
        """Joints (deg) reaching the controller flange pose: branch `config`
        (0..7) or, with -1, the solution nearest to q_ref. None if unreachable."""
        T = self.pose_to_T(list(map(float, flange)))
        T[:3, 3] /= 1000.0
        T_off = self.T_off.copy(); T_off[:3, 3] /= 1000.0
        T06 = T @ np.linalg.inv(T_off)
        best, best_cost = None, float("inf")
        for branch, q in self.arm.ik(T06):
            if config >= 0 and branch != config:
                continue
            qd = self._wrap(q, q_ref)
            if qd is None:
                continue
            Tc = self.arm.fk(np.radians(qd))
            dpos = np.linalg.norm(Tc[:3, 3] - T06[:3, 3]) * 1000.0
            drot = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Tc[:3, :3].T @ T06[:3, :3]) - 1) / 2))))
            if dpos > self.TOL_MM or drot > self.TOL_DEG:
                continue
            cost = 0.0 if q_ref is None else float(np.max(np.abs(qd - np.asarray(q_ref, float))))
            if cost < best_cost:
                best, best_cost = [float(v) for v in qd], cost
        return best
