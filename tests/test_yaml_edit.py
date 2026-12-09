"""spectra/tui/yaml_edit.py on a copy of the real configs/default.yaml."""
import difflib
from pathlib import Path

import pytest
import yaml

from spectra.tui import yaml_edit as ye

CFG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
TEXT = CFG.read_text(encoding="utf-8")


def _changed_lines(a, b):
    return [l for l in difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]


@pytest.mark.parametrize("path,value", [
    ("sample_name", "S_NEW"), ("results_date", "01-12-2026"), ("results_date", None),
    ("stages", ["acquisition", "vision"]), ("mufasa.enabled", False),
    ("vision.backend", "pi3"), ("vision.mast3r.pipeline_variant", "dense"),
    ("registration.mode", "roi"), ("acquisition.robot.vel", 15),
    ("acquisition.robot.dwell_s", 2.5), ("acquisition.layers[1].n_poses", 10),
    ("acquisition.servo.enable", False), ("acquisition.camera.type", "realsense"),
])
def test_set_value_changes_one_line(path, value):
    new = ye.set_value(TEXT, path, value)
    assert ye.get_path(yaml.safe_load(new), path) == value
    ch = _changed_lines(TEXT, new)
    if ye.get_path(yaml.safe_load(TEXT), path) != value:
        assert len(ch) == 2, ch                  # one line out, one line in


def test_comments_kept():
    new = ye.set_value(TEXT, "acquisition.robot.vel", 12)
    line = next(l for l in new.split("\n") if l.strip().startswith("vel: 12"))
    assert "#" in line                           # the trailing comment survived


def test_everything_else_unchanged():
    data = yaml.safe_load(TEXT)
    new = ye.set_value(TEXT, "sample_name", "X1")
    d2 = yaml.safe_load(new)
    d2["sample_name"] = data["sample_name"]
    assert d2 == data


def test_block_list_rewrite():
    data = yaml.safe_load(TEXT)
    layers = data["acquisition"]["layers"]
    layers.append(dict(layers[0], name="extra", n_poses=4))
    new = ye.set_block_list(TEXT, "acquisition.layers", layers)
    d2 = yaml.safe_load(new)
    assert d2["acquisition"]["layers"] == layers
    d2["acquisition"]["layers"] = data["acquisition"]["layers"][:-1]
    data["acquisition"]["layers"] = data["acquisition"]["layers"][:-1]
    assert d2 == data


def test_unknown_key_refused():
    with pytest.raises(ye.YamlEditError):
        ye.set_value(TEXT, "acquisition.robot.nope", 1)


def test_mapping_refused():
    with pytest.raises(ye.YamlEditError):
        ye.set_value(TEXT, "acquisition.robot", 3)


def test_apply_many():
    new = ye.apply(TEXT, {"sample_name": "Z", "acquisition.robot.vel": 7})
    d = yaml.safe_load(new)
    assert d["sample_name"] == "Z" and d["acquisition"]["robot"]["vel"] == 7
