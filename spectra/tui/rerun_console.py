"""Mirror of the TUI console into the shared Rerun window.

Every line the TUI shows (Activity / Logs: commands, robot agent, live viewer,
self-tests) is logged as an `rr.TextLog` under `/console/<source>` of the cell
recording, so the Rerun window has the same messages, with levels (ERROR /
WARN / INFO) its log view can filter. The "Console" tab next to "Status" in
the cell layout shows them.

Never blocks the UI: lines go through a bounded queue to a background thread,
which (re)connects to the viewer only when one is running and drops lines
(counting them) if Rerun cannot keep up. SPECTRA_RERUN_CONSOLE=0 turns it off.
"""
from __future__ import annotations

import os
import queue
import re
import threading
import time

ENTITY = "console"
_ERR = re.compile(r"traceback|\berror\b|exception|\bfail(ed|ure)?\b|✘|e-stop|refused",
                  re.IGNORECASE)
_WARN = re.compile(r"\bwarn(ing)?\b|retrying|not found|missing|skip|timeout|⚠",
                   re.IGNORECASE)


def level_of(text: str, style: str = "") -> str:
    """ERROR / WARN / INFO from the line text and, if any, its display style."""
    s = style.lower()
    if _ERR.search(text) or "f04438" in s or "red" in s:
        return "ERROR"
    if _WARN.search(text) or "f5a524" in s or "yellow" in s:
        return "WARN"
    return "INFO"


class RerunConsole:
    MAX_QUEUE = 5000

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and os.environ.get("SPECTRA_RERUN_CONSOLE", "1") != "0"
        self.q: queue.Queue = queue.Queue(maxsize=self.MAX_QUEUE)
        self.dropped = 0
        self.connected = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------- UI side
    def start(self) -> None:
        if self.enabled and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="rerun-console",
                                            daemon=True)
            self._thread.start()

    def push(self, source: str, text: str, style: str = "") -> None:
        if not self.enabled or not text.strip():
            return
        try:
            self.q.put_nowait((time.time(), source or "tui", text.rstrip(),
                               level_of(text, style)))
        except queue.Full:
            self.dropped += 1

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------- the thread
    def _connect(self):
        from ..acquisition import rerun_hub as hub
        if not hub.viewer_running():
            return None
        import rerun as rr
        rec = rr.RecordingStream(hub.APP_ID, recording_id=hub.RECORDING_ID,
                                 send_properties=False)
        rec.connect_grpc(hub.proxy_url())
        return rec

    def _run(self) -> None:
        import rerun as rr
        rec, next_try = None, 0.0
        while not self._stop.is_set():
            if rec is None:
                if time.time() < next_try:
                    self._stop.wait(0.5)
                    continue
                try:
                    rec = self._connect()
                except Exception:
                    rec = None
                self.connected = rec is not None
                if rec is None:
                    next_try = time.time() + 3.0     # viewer not up yet: lines wait in the queue
                    continue
                if self.dropped:
                    rec.log(f"{ENTITY}/tui", rr.TextLog(
                        f"({self.dropped} console lines dropped: Rerun was not keeping up)",
                        level="WARN"))
                    self.dropped = 0
            try:
                t, src, text, lvl = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                # no custom timeline: the live data is on the default log_time; a
                # second timeline made Rerun show only static data (home pose)
                rec.log(f"{ENTITY}/{src}", rr.TextLog(text, level=lvl))
            except Exception:
                rec, self.connected = None, False      # viewer closed: reconnect later
                next_try = time.time() + 3.0
