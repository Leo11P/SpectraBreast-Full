"""The TUI console mirror: levels, and lines really reaching a Rerun recording."""
import time

import pytest

from spectra.tui import rerun_console as rc


@pytest.mark.parametrize("text,style,level", [
    ("[pass] config: sample T3", "", "INFO"),
    ("Traceback (most recent call last):", "", "ERROR"),
    ("✘ spectra vision: exit 1", "", "ERROR"),
    ("[viewer] camera: no camera found; retrying", "", "WARN"),
    ("plain line in red", "bold #f04438", "ERROR"),
    ("plain line in amber", "#f5a524", "WARN"),
    ("[skip] net-robot: no address", "", "WARN"),
])
def test_levels(text, style, level):
    assert rc.level_of(text, style) == level


def test_lines_reach_a_recording(tmp_path, monkeypatch):
    import gc

    import rerun as rr
    import rerun.recording as rrec
    out = tmp_path / "console.rrd"
    streams = []

    def fake_connect(self):
        rec = rr.RecordingStream("spectrabreast", recording_id="test-console",
                                 send_properties=False)
        rec.save(str(out))
        streams.append(rec)
        return rec
    monkeypatch.setattr(rc.RerunConsole, "_connect", fake_connect)
    con = rc.RerunConsole(enabled=True)
    con.start()
    con.push("cmd", "$ spectra vision --dry-run")
    con.push("cmd", "Traceback (most recent call last):")
    con.push("agent", "[agent] robot 192.168.58.2: no answer; retrying")
    con.push("tui", "   ")                         # blank: not logged
    t0 = time.time()
    while not con.q.empty() and time.time() - t0 < 10:
        time.sleep(0.05)
    time.sleep(0.3)
    con.stop()
    con._thread.join(3)
    for s_ in streams:
        s_.flush()
    streams.clear()
    gc.collect()
    rows = []
    for c in rrec.load_recording(str(out)).chunks():
        if not c.entity_path.startswith("/console"):
            continue
        b = c.to_record_batch()
        d = {n: b.column(n).to_pylist() for n in ("TextLog:text", "TextLog:level")
             if n in b.schema.names}
        for txt, lvl in zip(d.get("TextLog:text", []), d.get("TextLog:level", [])):
            rows.append((c.entity_path, txt[0], lvl[0] if lvl else None))
    ents = {r[0] for r in rows}
    assert {"/console/cmd", "/console/agent"} <= ents, rows
    lv = {r[1]: r[2] for r in rows}
    assert lv["Traceback (most recent call last):"] == "ERROR"
    assert lv["[agent] robot 192.168.58.2: no answer; retrying"] == "WARN"
    assert lv["$ spectra vision --dry-run"] == "INFO"
    assert len(rows) == 3
