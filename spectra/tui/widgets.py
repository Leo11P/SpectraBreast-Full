"""Small shared widgets: confirmation dialog, card frame, progress stepper."""
from __future__ import annotations

import time

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Label, ProgressBar, Static

from .theme import ACC, ERR, MUTED, OK, WARN


def card(widget, title: str, subtitle: str = "", danger: bool = False):
    """Rounded frame with a title around any widget."""
    widget.add_class("card")
    if danger:
        widget.add_class("danger-card")
    widget.border_title = title
    if subtitle:
        widget.border_subtitle = subtitle
    return widget


class Confirm(ModalScreen[bool]):
    """Yes / Cancel. Cancel has the focus: Enter alone never confirms."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, text, yes: str = "Yes, go", title: str = "", kind: str = "",
                 wide: bool = False, extra=None, no: str = "Cancel"):
        super().__init__()
        self.text, self.yes, self.no, self.title_text = text, yes, no, title
        self.kind, self.wide, self.extra = kind, wide, extra

    def compose(self) -> ComposeResult:
        box = Vertical(id="box", classes=" ".join(c for c in (self.kind, "wide" if self.wide else "")
                                                  if c))
        box.border_title = self.title_text
        with box:
            yield Label(self.text)
            if self.extra is not None:
                with VerticalScroll(id="diff"):
                    yield Static(self.extra)
            with Horizontal(classes="buttons"):
                yield Button(self.yes, variant="error" if self.kind == "danger" else "warning",
                             id="yes")
                yield Button(self.no, variant="primary", id="no")

    def on_mount(self) -> None:
        self.query_one("#no", Button).focus()

    def action_cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed)
    def _done(self, ev: Button.Pressed) -> None:
        ev.stop()
        self.dismiss(ev.button.id == "yes")


class ProgressCard(Vertical):
    """Stepper + bar for the running command, fed by `__PHASE__` lines:
    {"phase": key, "text", "steps": [...], "k", "n", "sub", "ok"}."""

    MARKS = {"ok": f"[{OK}]✔[/]", "run": f"[{WARN}]●[/]", "fail": f"[{ERR}]✘[/]",
             "skip": f"[{MUTED}]–[/]", None: f"[{MUTED}]○[/]"}

    def compose(self) -> ComposeResult:
        yield Static("", id="pg-steps")
        yield ProgressBar(total=100, show_eta=False, id="pg-bar")
        yield Static("", id="pg-text")

    def on_mount(self) -> None:
        self.reset(None)

    def reset(self, title: str | None, steps: list[str] | None = None) -> None:
        self._steps: list[str] = list(steps or [])
        self._state: dict[str, str] = {}
        self._t_step = time.time()
        self._cur = None
        self.status_text = "" if title else f"[{MUTED}]nothing running — pick a pipeline and press ▶ Run[/]"
        self._title = title
        bar = self.query_one("#pg-bar", ProgressBar)
        bar.update(total=100, progress=0)
        bar.display = False
        self.border_title = "Progress" + (f" · {title}" if title else "")
        self._paint()

    def phase(self, ev: dict) -> None:
        key = str(ev.get("phase", ""))
        if not key:
            return
        if ev.get("steps"):
            self._steps = [str(s) for s in ev["steps"]]
        if key not in self._steps:
            self._steps.append(key)
        if key != self._cur:
            for k, v in list(self._state.items()):
                if v == "run":
                    self._state[k] = "ok"
            self._cur, self._t_step = key, time.time()
        self._state[key] = "ok" if key == "done" else "run"
        if key == "done":
            for k in self._steps:
                self._state.setdefault(k, "skip")
        self.status_text = str(ev.get("text", ""))
        bar = self.query_one("#pg-bar", ProgressBar)
        k, n = ev.get("k"), ev.get("n")
        if isinstance(k, (int, float)) and isinstance(n, (int, float)) and n:
            bar.display = True
            bar.update(total=float(n), progress=float(k))
        elif key == "done":
            bar.display = bool(bar.total) and bar.display
            if bar.display:
                bar.update(progress=bar.total)
        self._paint()

    def finished(self, rc: int | None) -> None:
        if rc == 0:
            for k, v in list(self._state.items()):
                if v == "run":
                    self._state[k] = "ok"
            if not self.status_text:
                self.status_text = "done"
            self.status_text = f"[{OK}]✔ finished[/]  {self.status_text}"
        else:
            for k, v in list(self._state.items()):
                if v == "run":
                    self._state[k] = "fail"
            why = "stopped" if rc in (-2, 130, 2) else f"failed (exit {rc})"
            self.status_text = f"[{ERR}]✘ {why}[/] — the reason is in the Activity log / 5 Logs"
        self._cur = None
        self._paint()

    def tick(self) -> None:
        if self._cur:
            self._paint()

    def _paint(self) -> None:
        if self._steps:
            parts = []
            for k in self._steps:
                st = self._state.get(k)
                lbl = k if st else f"[{MUTED}]{k}[/]"
                if st == "run":
                    lbl = f"[b]{k}[/b] [{MUTED}]{int(time.time() - self._t_step)}s[/]"
                parts.append(f"{self.MARKS.get(st, self.MARKS[None])} {lbl}")
            steps = "  ".join(parts)
        else:
            steps = f"[{ACC}]▶ {self._title}[/]" if self._title else ""
        self.query_one("#pg-steps", Static).update(steps)
        self.query_one("#pg-text", Static).update(self.status_text)


def kv(label: str, value: str, width: int = 0) -> str:
    """'label value' with a muted label (Rich markup)."""
    return f"[{MUTED}]{label.ljust(width)}[/] {value}"


def text_from_ansi(line: str) -> Text:
    try:
        return Text.from_ansi(line)
    except Exception:
        return Text(line)
