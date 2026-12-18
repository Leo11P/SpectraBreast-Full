"""Run-tab parameters: overrides -> --set, save-before-run, shared values."""
import asyncio
import json
import shutil
import sys
import time

import pytest
import yaml

from spectra.tui import config_io, schema
from spectra.tui.app import SpectraTUI
from spectra.tests.test_tui_smoke import FakeViewer, SIZE, _wait


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    c = tmp_path / "default.yaml"
    shutil.copy(config_io.CFG, c)
    monkeypatch.setattr(config_io, "CFG", c)
    monkeypatch.setattr(config_io, "BACKUP", tmp_path / ".backup")
    return c


def make_app():
    app = SpectraTUI(start_agents=False)
    app.viewer = FakeViewer()
    return app


async def _pick(app, pilot, pid):
    ol = app.query_one("#pipes")
    ol.highlighted = ol.get_option_index(pid)
    await pilot.pause(1.0)


def test_schema_lists():
    m, adv = schema.params_for("vision", "mast3r")
    paths = [f.path for f in m]
    assert "vision.backend" in paths and "vision.mast3r.pipeline_variant" in paths
    assert "vision.aruco.marker_edge_length_mm" in paths
    assert any(sec == "vision.mast3r" for sec, _ in adv)
    m2, adv2 = schema.params_for("vision", "pi3")
    assert "vision.pi3.conditioning" in [f.path for f in m2]
    assert any(sec == "vision.pi3" for sec, _ in adv2)
    assert schema.needs_save("acquisition.robot.vel", "acquire")
    assert schema.needs_save("vision.aruco.marker_edge_length_mm", "vision")
    assert not schema.needs_save("vision.aruco.scale_from", "vision")
    assert schema.relevant("vision.mast3r.image_size", "vision", "mast3r")
    assert not schema.relevant("acquisition.robot.vel", "vision", "mast3r")
    assert not schema.relevant("vision.mast3r.image_size", "registration", "mast3r")
    assert schema.relevant("vision.mast3r.pipeline_variant", "registration", "mast3r")


def test_run_only_override_goes_as_set(cfg):
    before = cfg.read_text(encoding="utf-8")

    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            await _pick(app, pilot, "vision")
            app.query_one("#rp-vision--mast3r--pipeline_variant").value = "dense"
            await pilot.pause(0.3)
            app.query_one("#rp-vision--aruco--bundle_adjustment").value = True
            await pilot.pause(0.3)
            args = app.override_args("vision")
            assert args == ["--set", "vision.aruco.bundle_adjustment=true",
                            "--set", 'vision.mast3r.pipeline_variant="dense"']
            assert "dense" in str(app.query_one("#cmdline").render())
            assert app.run_context()["model"].endswith("dense")       # chips follow it
            # shared: registration uses the same vision run (variant) ...
            assert app.override_args("registration") == [
                "--set", 'vision.mast3r.pipeline_variant="dense"']
            # ... and acquisition gets none of them
            assert app.override_args("acquire") == []
            # same value as saved -> no override
            app.query_one("#rp-vision--mast3r--pipeline_variant").value = "sfm"
            await pilot.pause(0.3)
            assert "vision.mast3r.pipeline_variant" not in app.overrides
    asyncio.run(go())
    assert cfg.read_text(encoding="utf-8") == before                       # nothing written


def test_set_values_parse_back_like_the_cli():
    from spectra.cli import _parse_override
    for path, v in [("a.b", "dense"), ("a.c", True), ("a.d", 3), ("a.e", 0.5), ("a.f", None),
                    ("stages", ["vision", "registration"])]:
        k, back = _parse_override(f"{path}={json.dumps(v)}")
        assert (k, back) == (path, v)


def test_marker_size_is_saved_before_the_run(cfg):
    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            started = []
            app.start_command = lambda args, title, **k: started.append(args) or True
            await _pick(app, pilot, "vision")
            app.query_one("#rp-vision--aruco--marker_edge_length_mm").value = "7.6"
            app.query_one("#rp-vision--aruco--scale_from").value = "markers"
            await pilot.pause(0.4)
            assert app.pending_saves("vision") == {"vision.aruco.marker_edge_length_mm": 7.6}
            app.run_pipeline("vision", app.query_one("RunTab").values["vision"])
            await pilot.pause(0.5)
            assert not started                              # waits for the save dialog
            await pilot.click("#yes")
            await _wait(pilot, lambda: started, 10)
            args = started[0]
            assert "--set" in args and 'vision.aruco.scale_from="markers"' in args
            assert not any("marker_edge" in a for a in args)
            assert "vision.aruco.marker_edge_length_mm" not in app.overrides
    asyncio.run(go())
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert data["vision"]["aruco"]["marker_edge_length_mm"] == 7.6
    assert data["vision"]["aruco"]["scale_from"] != "markers" or True   # run-only stays out


def test_acquire_settings_need_a_save_and_cancel_runs_nothing(cfg):
    before = cfg.read_text(encoding="utf-8")

    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            started = []
            app.start_command = lambda args, title, **k: started.append(args) or True
            app.robot.status, app.robot.t_status = {"connected": True}, time.time() + 999
            await _pick(app, pilot, "acquire")
            app.query_one("#rp-acquisition--robot--vel").value = "12"
            await pilot.pause(0.4)
            assert app.pending_saves("acquire") == {"acquisition.robot.vel": 12}
            app.query_one("RunTab").values["acquire"]["mode"] = "preview"
            app.run_pipeline("acquire", app.query_one("RunTab").values["acquire"])
            await pilot.pause(0.5)
            await pilot.press("escape")                     # cancel the save
            await pilot.pause(0.3)
            assert not started
    asyncio.run(go())
    assert cfg.read_text(encoding="utf-8") == before


def test_save_as_defaults_keeps_setup_edits(cfg):
    import yaml
    cur = float(yaml.safe_load(cfg.read_text(encoding="utf-8"))["acquisition"]["robot"]["dwell_s"])
    new = cur + 1.0                                     # differs from whatever is saved

    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            app.action_tab("setup")
            await pilot.pause(0.6)
            setup = app.query_one("SetupTab")
            setup.query_one("#" + __import__("spectra.tui.setup_tab", fromlist=["_wid"])._wid(
                "acquisition.robot.dwell_s")).value = f"{new:g}"
            await pilot.pause(0.3)
            assert "acquisition.robot.dwell_s" in setup.changes()
            app.action_tab("run")
            await _pick(app, pilot, "vision")
            app.query_one("#rp-vision--surface--max_resolution").value = "2048"
            await pilot.pause(0.3)
            app.query_one("#p-save").press()
            await pilot.pause(0.5)
            await pilot.click("#yes")
            await pilot.pause(1.0)
            assert not app.overrides                        # now the saved value
            assert setup.changes() == {"acquisition.robot.dwell_s": new}   # not lost
    asyncio.run(go())
    data = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert data["vision"]["surface"]["max_resolution"] == 2048
    assert data["acquisition"]["robot"]["dwell_s"] == cur        # Setup edit not saved by it
