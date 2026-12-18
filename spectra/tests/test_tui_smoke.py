"""Headless TUI tests (Textual pilot). No robot, camera or Rerun needed: the
robot agent and the live viewer are replaced by fakes."""
import asyncio
import shutil
import sys
import time
from pathlib import Path

import pytest

from spectra.tui import config_io, setup_tab
from spectra.tui.app import SpectraTUI

SIZE = (160, 48)


class FakeViewer:
    """Stands in for ViewerAgent: records the camera handoff."""
    def __init__(self):
        self.calls, self.stats, self.t_stats = [], {}, 0.0
        self.alive, self.enabled, self.camera_paused = True, True, False
        self.live_camera = False
        self.restarts, self.last_exit = 0, None
        self.streaming_robot = False

    async def pause_camera(self):
        self.calls.append("pause")
        self.camera_paused = True
        return {"ok": True, "msg": "camera released"}

    async def resume_camera(self):
        self.calls.append("resume")
        self.camera_paused = False
        return {"ok": True, "msg": "camera resumed"}

    async def request(self, cmd, timeout=5):
        self.calls.append(cmd)
        return {"ok": True, "msg": cmd}

    def start(self):
        pass

    async def stop(self, wait=0):
        pass


def make_app():
    app = SpectraTUI(start_agents=False)
    app.viewer = FakeViewer()
    return app


async def _no_poll():
    """Stands in for SpectraTUI._poll: on a PC wired to the cell the real
    network probe would overwrite the pill states a test sets."""


def run(coro):
    return asyncio.run(coro)


async def _wait(pilot, cond, timeout=30.0):
    t0 = time.time()
    while not cond():
        if time.time() - t0 > timeout:
            raise AssertionError("timeout")
        await pilot.pause(0.1)


def test_tabs_render_and_switch():
    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.5)
            for i, tab in enumerate(["run", "robot", "setup", "tests", "logs", "guide"], 1):
                app.set_focus(None)
                await pilot.press(str(i))
                await pilot.pause(0.3)
                assert app.query_one("#tabs").active == tab
    run(go())


def test_pills_without_hardware():
    async def go():
        app = make_app()
        app._poll = _no_poll
        async with app.run_test(size=SIZE) as pilot:
            app.ping["robot"] = ("err", "no address", "192.168.58.2")
            app.ping["camera"] = ("warn", "no answer", "192.168.1.121")
            app._render_pills()
            await pilot.pause(0.2)
            r = app.query_one("#p-robot")
            c = app.query_one("#p-camera")
            assert r.has_class("err") and "no network" in str(r.render())
            assert c.has_class("warn")
    run(go())


def test_command_progress_and_single_slot():
    script = ("import json,time\n"
              "for k in ('a','b','done'):\n"
              "  print('__PHASE__'+json.dumps({'phase':k,'text':k,'k':1,'n':2}),flush=True)\n"
              "  print('line',k,flush=True); time.sleep(0.3)\n")

    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            done = []
            assert app.start_command([], "fake", argv=[sys.executable, "-c", script],
                                     on_done=done.append)
            await pilot.pause(0.1)
            assert not app.start_command([], "second", argv=[sys.executable, "-c", "pass"])
            await _wait(pilot, lambda: done)
            assert done == [0]
            pg = app.query_one("#progress")
            assert pg._state.get("done") == "ok" and pg._state.get("a") == "ok"
            assert any("line done" in t.plain for _, t in app._history)
    run(go())


def test_camera_handoff_wraps_the_command():
    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            done = []
            app.start_command([], "cam", camera=True, argv=[sys.executable, "-c", "print(1)"],
                              on_done=done.append)
            await _wait(pilot, lambda: done)
            assert app.viewer.calls[:2] == ["pause", "resume"]
            # also when the command fails
            done.clear()
            app.start_command([], "cam", camera=True,
                              argv=[sys.executable, "-c", "raise SystemExit(3)"],
                              on_done=done.append)
            await _wait(pilot, lambda: done)
            assert done == [3] and app.viewer.calls[-1] == "resume"
    run(go())


def test_live_camera_is_off_by_default_and_toggles():
    """The TUI leaves the camera free unless ctrl+l asks for the live camera."""
    from spectra.tui.procs import ViewerAgent
    agent = ViewerAgent(lambda *a: None, lambda d: None)
    assert agent.live_camera is False and "--camera-paused" in agent.argv()
    r = asyncio.run(agent.resume_camera())          # after a command: stays free
    assert r["ok"] and agent.camera_paused

    async def go():
        app = make_app()
        app._poll = _no_poll
        async with app.run_test(size=SIZE) as pilot:
            app.ping["camera"] = ("ok", "answers", "192.168.1.121")
            app._render_pills()
            await pilot.pause(0.2)
            assert "CAMERA free" in str(app.query_one("#p-camera").render())
            app.set_focus(None)
            await pilot.press("ctrl+l")
            await pilot.pause(0.3)
            assert app.viewer.live_camera and app.viewer.calls[-1] == "resume"
            await pilot.press("ctrl+l")
            await pilot.pause(0.3)
            assert not app.viewer.live_camera and app.viewer.calls[-1] == "pause"
    run(go())


def test_motion_refused_while_command_owns_arm():
    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            sent = []

            async def req(cmd, timeout=20):
                sent.append(cmd)
                return {"ok": True, "msg": "ok"}
            app.robot.request = req
            app.robot.status, app.robot.t_status = {"connected": True}, time.time() + 999
            app.start_command([], "owner", owns_robot=True,
                              argv=[sys.executable, "-c", "import time; time.sleep(2)"])
            await pilot.pause(0.5)
            r = await app.robot_request("jog joint 6 + 1 10", motion=True)
            assert r is None and not sent
            r = await app.robot_request("status", motion=False)
            assert r["ok"] and sent == ["status"]
            app.runner.kill()
    run(go())


def test_selftest_offline_through_tests_tab():
    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            app.run_tests(["config", "acq-config", "urdf"])
            tab = app.query_one("TestsTab")
            await _wait(pilot, lambda: all(tab.results.get(t, {}).get("status") in
                                           ("pass", "fail", "skip", "error")
                                           for t in ("config", "acq-config", "urdf")), 60)
            assert tab.results["config"]["status"] == "pass"
            assert tab.results["urdf"]["status"] == "pass"
    run(go())


def test_setup_save_writes_only_the_change(tmp_path, monkeypatch):
    cfg = tmp_path / "default.yaml"
    shutil.copy(config_io.CFG, cfg)
    monkeypatch.setattr(config_io, "CFG", cfg)
    monkeypatch.setattr(config_io, "BACKUP", tmp_path / ".backup")
    before = cfg.read_text(encoding="utf-8")

    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            app.action_tab("setup")
            await pilot.pause(0.5)
            tab = app.query_one("SetupTab")
            inp = app.query_one("#" + setup_tab._wid("sample_name"))
            inp.value = "TUI_TEST_SAMPLE"
            await pilot.pause(0.3)
            assert tab.changes() == {"sample_name": "TUI_TEST_SAMPLE"}
            tab.save()
            await pilot.pause(0.5)
            await pilot.click("#yes")
            await pilot.pause(0.5)
            assert tab.changes() == {}
    run(go())
    after = cfg.read_text(encoding="utf-8")
    diff = [a for a, b in zip(before.split("\n"), after.split("\n")) if a != b]
    assert len(diff) == 1 and "sample_name" in diff[0]
    assert 'sample_name: "TUI_TEST_SAMPLE"' in after
    assert list((tmp_path / ".backup").glob("default_*.yaml"))


def test_robot_tab_does_not_arm_jog_keys():
    """Opening the Robot tab must not focus the jog pad (arrows would move the arm)."""
    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            app.set_focus(None)
            await pilot.press("2")
            await pilot.pause(0.3)
            pad = app.query_one("#jogpad")
            assert not (pad.has_focus or pad.has_focus_within)
            assert not app.query_one("#jogbanner").has_class("active")
    run(go())


def test_activity_written_while_hidden_keeps_full_width():
    """Lines arriving while the Run tab is hidden must not be wrapped at ~20 columns."""
    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            await pilot.pause(0.3)
            app.action_tab("tests")
            await pilot.pause(0.3)
            long = "x" * 60 + " END"
            app.log_line(long, None, "tui")
            app.action_tab("run")
            await pilot.pause(0.5)
            act = app.query_one("#activity")
            rows = [s.text for s in act.lines]
            assert any(long in r for r in rows), rows[-5:]
            assert any("commands run from" in r for r in rows)
    run(go())


def _tests_tab(app):
    app.action_tab("tests")
    return app.query_one("TestsTab")


def test_tests_range_selection():
    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            tab = _tests_tab(app)
            await pilot.pause(0.3)
            ids = list(tab.tests)
            # shift+down x3 from row 0 -> rows 0..3
            await pilot.press("shift+down", "shift+down", "shift+down")
            assert tab.selected == set(ids[0:4])
            # v: select row 6 and row 9, then fill
            await pilot.press("a"); await pilot.press("a")          # all, then none
            assert not tab.selected
            t = app.query_one("#tests-table")
            t.move_cursor(row=6); await pilot.press("space")
            t.move_cursor(row=9); await pilot.press("space")
            await pilot.press("v")
            assert tab.selected == set(ids[6:10])
            # g: the whole group of the highlighted row
            await pilot.press("a"); await pilot.press("a")
            t.move_cursor(row=ids.index(next(i for i in ids if tab.tests[i].group == "motion")))
            await pilot.press("g")
            assert tab.selected == {i for i in ids if tab.tests[i].group == "motion"}
            # shift+click: from the anchor to the clicked row
            await pilot.press("a"); await pilot.press("a")
            t.move_cursor(row=2); await pilot.press("space")
            tbl = app.query_one("TestTable")
            tbl.shift_click = True
            tab._rowsel(type("E", (), {"row_key": type("K", (), {"value": ids[5]})()})())
            assert tab.selected == set(ids[2:6])
    run(go())


def test_hf_space_asks_before_uploading_and_cancel_sends_nothing(tmp_path, monkeypatch):
    from spectra.vision import hf_space
    imgs = []
    for i in range(3):                     # the sample's images need not exist on this PC
        f = tmp_path / f"img_{i}.png"
        f.write_bytes(b"x" * 1000)
        imgs.append(f)
    monkeypatch.setattr(hf_space, "list_images", lambda d: imgs)

    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            started = []
            app.start_command = lambda *a, **k: started.append(a) or True
            app.hf_start()
            await pilot.pause(0.5)
            box = app.screen.query_one("#box")
            text = " ".join(str(l.render()) for l in box.query("Label"))
            assert "SENT OVER THE INTERNET" in text and "facebook/vggt-omega" in text
            assert app.screen.focused.id == "no"           # Cancel is the default
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert not started
    run(go())


def test_copy_details_and_log(monkeypatch):
    """The Tests details and the log go to the clipboard (OSC 52 + pbcopy)."""
    copied = []

    async def go():
        app = make_app()
        monkeypatch.setattr(type(app), "copy_to_clipboard", lambda self, t: copied.append(t))
        async with app.run_test(size=SIZE) as pilot:
            app.action_tab("tests")
            await pilot.pause(0.5)
            tt = app.query_one("TestsTab")
            tt.results["config"] = {"status": "error", "msg": "Boom: x", "s": 0.1,
                                    "metrics": {"a": 1}, "trace": "Traceback\n  line 1\nBoom: x"}
            tt._detail("config")
            app.query_one("#t-copy").press()
            await pilot.pause(0.2)
            assert "Boom: x" in copied[-1] and "Traceback" in copied[-1] and "[b]" not in copied[-1]
            app.log_line("hello copy", "", "tui")
            app.action_tab("logs")
            await pilot.pause(0.3)
            app.query_one("#log-copy").press()
            await pilot.pause(0.2)
            assert "hello copy" in copied[-1]
    asyncio.run(go())


def test_switching_every_backend_builds_its_rows():
    """Every model can be picked in Setup and in Run > vision. Models with no
    section in default.yaml used to crash the Setup tab (Select.BLANK is
    Widget.BLANK = False in Textual 8), and the Run tab froze on a backend
    change (an exclusive rebuild cancelled inside remove_children)."""
    from spectra.tui import schema
    from textual.widgets import Select

    def ok(app, ids_vals, sel=None, b=None):
        if sel is not None and not (app.query(sel) and app.query_one(sel, Select).value == b):
            return False
        return all(app.query(i) and app.query_one(i, Select).value == v for i, v in ids_vals)

    async def go():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            sv = app.saved_values()
            app.action_tab("setup")
            await pilot.pause(0.5)
            sel = "#" + setup_tab._wid("vision.backend")
            for b in schema.backends():
                app.query_one(sel, Select).value = b
                want = [("#" + setup_tab._wid(f.path), str(sv[f.path]))
                        for f in schema.backend_fields(b)]
                await _wait(pilot, lambda: ok(app, want), timeout=20)
            app.action_tab("run")
            await pilot.pause(0.3)
            rt = app.query_one("RunTab")
            ol = app.query_one("#pipes")
            ol.highlighted = ol.get_option_index("vision")
            sel = "#" + rt._wid("vision.backend")
            await _wait(pilot, lambda: bool(app.query(sel)))
            for b in schema.backends():
                await _wait(pilot, lambda: bool(app.query(sel)), timeout=20)
                app.query_one(sel, Select).value = b
                want = [("#" + rt._wid(f.path), str(sv[f.path]))
                        for f in schema.backend_fields(b)]
                await _wait(pilot, lambda: ok(app, want, sel, b), timeout=20)
    run(go())
