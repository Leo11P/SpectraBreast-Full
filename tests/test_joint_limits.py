"""Joint-limit helpers and the per-joint motion self-tests (no robot needed)."""
from spectra import hw, selftest


def test_limits_match_urdf():
    import math
    import re
    urdf = (selftest.REPO / "spectra/acquisition/fairino_description/urdf/"
            "fairino5_v6.urdf").read_text(encoding="utf-8")
    lim = re.findall(r'lower="([-\d.]+)"\s+upper="([-\d.]+)"', urdf)
    assert len(lim) == 6
    for (lo, hi), (dlo, dhi) in zip(lim, hw.JOINT_LIMITS_DEG):
        assert abs(math.degrees(float(lo)) - dlo) < 0.1
        assert abs(math.degrees(float(hi)) - dhi) < 0.1


def test_near_limit_note_every_joint():
    assert hw.near_limit_note([0.0] * 6) == ""
    for k, (lo, hi) in enumerate(hw.JOINT_LIMITS_DEG):
        for v, lbl in ((hi - 1.0, f"limit +{hi:g}"), (lo + 1.0, f"limit {lo:g}")):
            q = [0.0] * 6
            q[k] = v
            note = hw.near_limit_note(q)
            assert f"J{k + 1} at" in note and lbl in note, (k, v, note)


def test_one_motion_test_per_joint():
    ids = {t.id: t for t in selftest.TESTS}
    for j in range(1, 7):
        t = ids[f"move-j{j}"]
        assert t.group == "motion" and "motion" in t.needs
    # motion tests never run in the default (safe) selection
    assert not any(t.id.startswith("move-") for t in selftest.select([], None))
