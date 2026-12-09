"""Tab 4 · Tests — the self-tests of spectra/selftest.py, run on demand.

Select rows with Space / click; ranges with shift+click or shift+↑↓ (shift+Home /
End to the top / bottom), or select the first and the last test and press v
(fills the rows between them; some terminals keep shift+click for themselves);
g = the whole group of the row, a = all. Results
stream in as they finish. Tests that move the robot ask first; tests that
need the camera borrow it from the live view (handoff) like any command."""
from __future__ import annotations

from rich.markup import escape
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets.data_table import ColumnKey
from textual.widgets import Button, DataTable, Static

from .theme import ACC, ERR, MUTED, OK, WARN
from .widgets import card

STATUS = {
    None: Text("·", style=MUTED), "run": Text("● running", style=f"bold {WARN}"),
    "pass": Text("✔ pass", style=f"bold {OK}"), "fail": Text("✘ FAIL", style=f"bold {ERR}"),
    "error": Text("✘ error", style=f"bold {ERR}"), "skip": Text("– skip", style=MUTED),
    "queued": Text("… queued", style=MUTED),
}
NEED_BADGE = {"robot": ("robot", ACC), "camera": ("camera", ACC), "viewer": ("rerun", MUTED),
              "network": ("network", MUTED), "motion": ("MOVES", ERR)}


class TestTable(DataTable):
    """DataTable that remembers whether the last click had shift held
    (RowSelected itself does not carry the modifiers)."""
    shift_click = False

    async def _on_click(self, event: events.Click) -> None:
        self.shift_click = bool(event.shift)
        await super()._on_click(event)


class TestsTab(Vertical):
    BINDINGS = [Binding("space", "toggle", "Select", show=True),
                Binding("shift+down", "extend(1)", "Extend ↓", show=False),
                Binding("shift+up", "extend(-1)", "Extend ↑", show=False),
                Binding("shift+end", "extend(999)", show=False),
                Binding("shift+home", "extend(-999)", show=False),
                Binding("v", "fill", "Fill range", show=True),
                Binding("g", "group", "Select group", show=True),
                Binding("a", "all", "Select all", show=True),
                Binding("r", "run_current", "Run this one", show=True),
                Binding("c", "copy_detail", "Copy details", show=True)]

    def compose(self) -> ComposeResult:
        t = TestTable(id="tests-table", cursor_type="row", zebra_stripes=True)
        yield card(t, "Self-tests", "space / click = select · range: shift+↑↓, or select first + last then v · "
                                    "g = group · a = all · r = run highlighted")
        with Horizontal(id="testbar"):
            yield Button("▶ Run selected", id="t-run", variant="success", compact=True)
            yield Button("Offline", id="t-offline", compact=True,
                         tooltip="every test that needs no hardware")
            yield Button("Safe (no motion)", id="t-safe", compact=True,
                         tooltip="everything except the tests that move the robot")
            yield Button("Robot motion…", id="t-motion", variant="error", compact=True,
                         tooltip="the tests that MOVE the robot (asks first)")
            yield Button("Select none", id="t-none", compact=True)
            yield Button("■ Stop", id="t-stop", variant="warning", compact=True)
            yield Button("⧉ Copy details", id="t-copy", compact=True,
                         tooltip="copies the details below to the clipboard (key c)")
            yield Static("", id="t-summary", classes="spacer")
        yield card(Static("", id="test-detail"), "Details")

    def on_mount(self) -> None:
        from .. import selftest
        self.tests = {t.id: t for t in selftest.TESTS}
        self.selected: set[str] = set()
        self.anchor: str | None = None          # start of a shift range
        self.marks: list[str] = []              # last rows selected one by one (v)
        self.results: dict[str, dict] = {}
        t = self.query_one(DataTable)
        t.add_column("", key="sel", width=3)
        t.add_column("group", key="group", width=12)
        t.add_column("test", key="title", width=50)
        t.add_column("needs", key="needs", width=18)
        t.add_column("result", key="status", width=11)
        t.add_column("time", key="s", width=7)
        t.add_column("outcome", key="msg")
        for tid, tt in self.tests.items():
            needs = Text()
            for n in tt.needs:
                lbl, col = NEED_BADGE.get(n, (n, MUTED))
                needs.append(f"{lbl} ", style=f"bold {col}" if n == "motion" else col)
            if not tt.needs:
                needs.append("offline", style=MUTED)
            t.add_row(" ", tt.group, tt.title, needs, STATUS[None], "", "", key=tid)
        self._detail(next(iter(self.tests)))

    # ------------------------------------------------------- selection
    def _cur(self) -> str | None:
        t = self.query_one(DataTable)
        if t.row_count == 0:
            return None
        return t.coordinate_to_cell_key(t.cursor_coordinate).row_key.value

    def action_toggle(self) -> None:
        tid = self._cur()
        if tid:
            self._select(tid, tid not in self.selected)
            self._mark(tid)

    def _order(self) -> list[str]:
        return list(self.tests)

    def _select_range(self, a: str, b: str, on_: bool = True) -> None:
        ids = self._order()
        i, j = sorted((ids.index(a), ids.index(b)))
        for tid in ids[i:j + 1]:
            self._select(tid, on_)

    def action_extend(self, step: int) -> None:
        """shift+↑/↓: move the cursor and select every row passed over."""
        t = self.query_one(DataTable)
        cur = self._cur()
        if cur is None:
            return
        if self.anchor is None or cur not in self.selected:
            self.anchor = cur
        row = max(0, min(t.row_count - 1, t.cursor_coordinate.row + step))
        t.move_cursor(row=row)
        self._select_range(cur, self._order()[row], True)

    def action_group(self) -> None:
        """g: toggles every test of the highlighted row's group."""
        cur = self._cur()
        if cur is None:
            return
        grp = [t for t, tt in self.tests.items() if tt.group == self.tests[cur].group]
        on_ = not all(t in self.selected for t in grp)
        for t in grp:
            self._select(t, on_)

    def action_all(self) -> None:
        """a: select all; again = select none."""
        on_ = len(self.selected) < len(self.tests)
        for t in self.tests:
            self._select(t, on_)

    def _mark(self, tid: str) -> None:
        """Remembers the last two rows selected one at a time, for v."""
        self.anchor = tid
        if tid in self.selected:
            self.marks = [m for m in self.marks if m != tid][-1:] + [tid]

    def action_fill(self) -> None:
        """v: selects every test between the last two rows selected."""
        if len(self.marks) < 2:
            self.app.notify("Select the first and the last test of the range, then press v.")
            return
        self._select_range(self.marks[-2], self.marks[-1], True)
        self.marks = []

    def _select(self, tid: str, on_: bool) -> None:
        (self.selected.add if on_ else self.selected.discard)(tid)
        self.query_one(DataTable).update_cell(tid, "sel", Text("■", style=f"bold {ACC}")
                                              if on_ else " ")
        self._summary()

    def action_run_current(self) -> None:
        tid = self._cur()
        if tid:
            self.app.run_tests([tid])

    @on(DataTable.RowHighlighted)
    def _hl(self, ev: DataTable.RowHighlighted) -> None:
        if ev.row_key is not None:
            self._detail(ev.row_key.value)

    @on(DataTable.RowSelected)
    def _rowsel(self, ev: DataTable.RowSelected) -> None:
        """Enter / click toggles the selection (never runs anything by itself)."""
        if ev.row_key is None:
            return
        tid = ev.row_key.value
        table = self.query_one(TestTable)
        if table.shift_click and self.anchor and self.anchor != tid:
            table.shift_click = False
            # the range takes the state of its first row (usually: select)
            self._select_range(self.anchor, tid, True)
        else:
            table.shift_click = False
            self._select(tid, tid not in self.selected)
            self._mark(tid)
            return
        self.anchor = tid

    def _detail(self, tid: str) -> None:
        tt = self.tests.get(tid)
        if tt is None:
            return
        r = self.results.get(tid)
        lines = [f"[b]{tt.title}[/b]  [{MUTED}]({tid} · {tt.group})[/]", tt.help]
        if r and r.get("status") not in (None, "run", "queued"):
            st = STATUS.get(r["status"], STATUS[None])
            lines.append(f"\n[{st.style}]{st.plain}[/]  {r.get('msg', '')}  "
                         f"[{MUTED}]{r.get('s', 0):.1f}s[/]")
            m = r.get("metrics") or {}
            if m:
                lines.append(f"[{MUTED}]" + "  ·  ".join(f"{k} {v}" for k, v in m.items()) + "[/]")
            if r.get("trace"):
                lines.append(f"[{MUTED}]" + escape(r["trace"]) + "[/]")
        text = "\n".join(lines)
        self._detail_text = Text.from_markup(text).plain
        self.query_one("#test-detail", Static).update(text)

    def action_copy_detail(self) -> None:
        txt = getattr(self, "_detail_text", "")
        if txt.strip():
            self.app.copy_text(txt, "test details")

    # --------------------------------------------------------- buttons
    @on(Button.Pressed, "#t-copy")
    def _copy_btn(self, ev: Button.Pressed) -> None:
        ev.stop()
        self.action_copy_detail()

    @on(Button.Pressed)
    def _btn(self, ev: Button.Pressed) -> None:
        bid = ev.button.id or ""
        if not bid.startswith("t-"):
            return
        ev.stop()
        if bid == "t-run":
            ids = [t for t in self.tests if t in self.selected] or (
                [self._cur()] if self._cur() else [])
            self.app.run_tests(ids)
        elif bid == "t-offline":
            self.app.run_tests([t for t, tt in self.tests.items() if tt.group == "offline"])
        elif bid == "t-safe":
            self.app.run_tests([t for t, tt in self.tests.items() if tt.group != "motion"])
        elif bid == "t-motion":
            self.app.run_tests([t for t, tt in self.tests.items() if tt.group == "motion"])
        elif bid == "t-none":
            for tid in list(self.selected):
                self._select(tid, False)
            self.marks, self.anchor = [], None
        elif bid == "t-stop":
            self.app.action_stop_cmd()

    # ---------------------------------------------------------- results
    def queued(self, ids) -> None:
        for tid in ids:
            self.results[tid] = {"status": "queued"}
            self._row(tid)

    def result(self, r: dict) -> None:
        tid = r.get("id")
        if tid not in self.tests:
            return
        self.results[tid] = r
        self._row(tid)
        if self._cur() == tid:
            self._detail(tid)
        self._summary()

    def finished(self) -> None:
        for tid, r in self.results.items():
            if r.get("status") in ("queued", "run"):
                r.update(status="skip", msg="not run (stopped)")
                self._row(tid)
        self._summary()

    def _row(self, tid: str) -> None:
        r = self.results.get(tid) or {}
        t = self.query_one(DataTable)
        t.update_cell(tid, "status", STATUS.get(r.get("status"), STATUS[None]))
        t.update_cell(tid, "s", f"{r['s']:.1f}s" if isinstance(r.get("s"), (int, float)) else "")
        msg = " ".join(str(r.get("msg", "")).split())
        w = self._msg_width()
        if len(msg) > w:
            msg = msg[:w - 1] + "…"                 # the whole text is in Details
        t.update_cell(tid, "msg", Text(msg, style=ERR if r.get("status") in ("fail", "error")
                                       else ""))

    def _msg_width(self) -> int:
        """The outcome column takes what is left of the table width."""
        t = self.query_one(DataTable)
        used = sum(c.width + 2 * t.cell_padding for k, c in t.columns.items()
                   if k.value != "msg")
        return max(20, t.size.width - used - 2 * t.cell_padding - 3)

    def on_resize(self) -> None:
        self.call_after_refresh(self._fit)

    def _fit(self) -> None:
        t = self.query_one(DataTable)
        col = t.columns.get(ColumnKey("msg"))
        if col is None or not t.size.width:
            return
        col.auto_width, col.width = False, self._msg_width()
        for tid in self.results:
            self._row(tid)
        t.refresh()

    def _summary(self) -> None:
        n = {s: sum(1 for r in self.results.values() if r.get("status") == s)
             for s in ("pass", "fail", "error", "skip")}
        sel = f"{len(self.selected)} selected · " if self.selected else ""
        self.query_one("#t-summary", Static).update(
            f"  {sel}[{OK}]{n['pass']} pass[/] · [{ERR}]{n['fail'] + n['error']} fail[/] · "
            f"[{MUTED}]{n['skip']} skip[/]")
