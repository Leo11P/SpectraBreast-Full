"""Saved poses: save, rename, delete; kept in the file across TUI launches."""
import asyncio
import json
import time

from spectra.tui import robot_tab
from spectra.tui.app import SpectraTUI
from spectra.tests.test_tui_smoke import FakeViewer, SIZE


def make_app():
    app = SpectraTUI(start_agents=False)
    app.viewer = FakeViewer()
    return app


def test_save_rename_delete_persist(tmp_path, monkeypatch):
    monkeypatch.setattr(robot_tab, "POSES", tmp_path / "poses.json")

    async def first_launch():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            app.robot.status = {"connected": True, "joints": [1, 2, 3, 4, 5, 6], "tcp": [0] * 6}
            app.robot.t_status = time.time() + 999
            app.action_tab("robot")
            await pilot.pause(0.5)
            rt = app.query_one(robot_tab.RobotTab)
            rt.query_one("#pose-name").value = "over the sample"
            rt.query_one("#pose-save").press()
            await pilot.pause(0.3)
            rt.query_one("#pose-name").value = "home"
            rt.query_one("#pose-save").press()
            await pilot.pause(0.3)
            assert list(robot_tab.load_poses()) == ["over_the_sample", "home"]
            ol = rt.query_one("#poses")
            ol.highlighted = ol.get_option_index("over_the_sample")
            await pilot.pause(0.2)
            assert rt.query_one("#pose-name").value == "over_the_sample"   # ready to edit
            rt.query_one("#pose-name").value = "above_phantom"
            rt.query_one("#pose-ren").press()
            await pilot.pause(0.3)
            assert list(robot_tab.load_poses()) == ["above_phantom", "home"]   # order kept
            rt.query_one("#pose-name").value = "home"                          # name taken
            ol.highlighted = ol.get_option_index("above_phantom")
            await pilot.pause(0.2)
            rt.query_one("#pose-name").value = "home"
            rt.query_one("#pose-ren").press()
            await pilot.pause(0.3)
            assert list(robot_tab.load_poses()) == ["above_phantom", "home"]
            # saving over an existing name asks first
            rt.query_one("#pose-name").value = "home"
            app.robot.status["joints"] = [9, 9, 9, 9, 9, 9]
            rt.query_one("#pose-save").press()
            await pilot.pause(0.4)
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert robot_tab.load_poses()["home"]["joints"] == [1, 2, 3, 4, 5, 6]
            # delete asks too
            ol.highlighted = ol.get_option_index("home")
            await pilot.pause(0.2)
            rt.query_one("#pose-del").press()
            await pilot.pause(0.4)
            await pilot.click("#yes")
            await pilot.pause(0.3)
            assert list(robot_tab.load_poses()) == ["above_phantom"]

    async def second_launch():
        app = make_app()
        async with app.run_test(size=SIZE) as pilot:
            app.action_tab("robot")
            await pilot.pause(0.5)
            ol = app.query_one("#poses")
            assert [ol.get_option_at_index(i).id for i in range(ol.option_count)] == \
                ["above_phantom"]

    asyncio.run(first_launch())
    assert json.loads((tmp_path / "poses.json").read_text(encoding="utf-8"))["above_phantom"]["joints"] == \
        [1, 2, 3, 4, 5, 6]
    asyncio.run(second_launch())
