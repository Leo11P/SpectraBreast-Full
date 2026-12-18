"""Run tab: the probe-tip calibration pipeline (own entry, settings, readiness)."""
import asyncio
import time

from spectra.tui import schema
from spectra.tui.run_tab import BY_ID
from spectra.tests.test_run_params import _pick, cfg, make_app  # noqa: F401  (fixture)
from spectra.tests.test_tui_smoke import SIZE


def test_probe_is_its_own_pipeline():
    p = BY_ID["probe"]
    assert p.build({"step": "full"}, {}) == ["calibrate", "probe", "full"]
    assert p.build({"step": "calibrate"}, {}) == ["calibrate", "probe", "calibrate"]
    assert p.robot({"step": "acquire"}) and not p.robot({"step": "calibrate"})
    assert not p.camera({"step": "full"})
    assert "DRAG" in p.confirm({"step": "full"}, {}) and p.confirm({"step": "calibrate"}, {}) == ""
    parts = dict((v, k) for k, v in next(o for o in BY_ID["calibrate"].opts if o.key == "what").values)
    assert "probe" not in parts                       # not listed twice


def test_probe_settings_rows():
    main, adv = schema.params_for("probe", "mast3r")
    paths = [f.path for f in main]
    assert paths[0] == "calibration.probe.tip_radius_mm"
    assert "acquisition.end_effector.mount" in paths


def test_probe_page_readiness_and_start(cfg):  # noqa: F811
    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            started = []
            app.start_command = lambda args, title, **k: started.append((args, k)) or True
            app.robot.status, app.robot.t_status = {"connected": True}, time.time() + 999
            await _pick(app, pilot, "probe")
            chips = " ".join(app.readiness("probe"))
            assert "tip radius not set" in chips or "tip r " in chips
            vals = app.query_one("RunTab").values["probe"]
            vals["step"] = "calibrate"                     # no robot, no confirmation
            app.run_pipeline("probe", vals)
            await pilot.pause(0.5)
            assert started and started[0][0] == ["calibrate", "probe", "calibrate"]
            assert started[0][1]["owns_robot"] is False
    asyncio.run(go())
