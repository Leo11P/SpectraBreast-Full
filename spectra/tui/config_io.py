"""Reading the saved config as flat dotted values, and writing changes to
configs/default.yaml the safe way (shared by the Setup and Run tabs):
only the changed lines are rewritten, comments kept, the result validated,
a diff shown, the old file backed up, the new one written atomically."""
from __future__ import annotations

import difflib
import os
import shutil
import time
from pathlib import Path

import yaml
from rich.syntax import Syntax

from . import yaml_edit
from .theme import MUTED, OK
from .widgets import Confirm

REPO = Path(__file__).resolve().parents[2]
CFG = REPO / "configs" / "default.yaml"
BACKUP = REPO / "configs" / ".backup"


def flatten(d, prefix="") -> dict:
    out = {}
    for k, v in (d or {}).items():
        p = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flatten(v, p + "."))
        else:
            out[p] = v
    return out


def saved_values(raw: dict) -> dict:
    """Dotted path -> value of the saved config, the code's defaults included
    (keys the YAML does not list). acquisition.* comes from the file as is."""
    vals = {}
    try:
        from ..config import UnifiedConfig
        vals = flatten(UnifiedConfig.model_validate(raw).model_dump(mode="json"))
    except Exception:
        pass
    raw_flat = flatten(raw)
    vals.update({k: v for k, v in raw_flat.items()
                 if k.startswith("acquisition.") or k not in vals})
    return vals


def validate_text(text: str) -> tuple[bool, str]:
    try:
        from ..config import UnifiedConfig
        data = yaml.safe_load(text)
        cfg = UnifiedConfig.model_validate(data)
        return True, f"config OK — sample {cfg.sample_name}, stages {' → '.join(cfg.stages)}"
    except Exception as e:
        return False, " ".join(str(e).strip().splitlines()[:6])[:600]


def save_changes(app, changes: dict, on_saved=None, *, title="Save the config",
                 intro: str = "", cfg: Path | None = None) -> None:
    """Diff modal, then backup + atomic write of ``changes`` (dotted path -> value)."""
    cfg = cfg or CFG
    text = cfg.read_text(encoding="utf-8")
    try:
        new = yaml_edit.apply(text, changes)
    except yaml_edit.YamlEditError as e:
        app.notify(f"cannot write this change: {e}. Add the key with Edit YAML (3 Setup).",
                   severity="error", timeout=12)
        return
    ok, msg = validate_text(new)
    if not ok:
        app.notify(msg, severity="error", title="not saved: config invalid", timeout=12)
        return
    diff = "\n".join(difflib.unified_diff(text.split("\n"), new.split("\n"),
                                          "default.yaml (now)", "default.yaml (new)",
                                          lineterm="", n=1))

    def write(yes):
        if not yes:
            return
        if cfg.read_text(encoding="utf-8") != text:
            app.notify("configs/default.yaml changed meanwhile: nothing written, try again.",
                       severity="error", timeout=10)
            return
        BACKUP.mkdir(parents=True, exist_ok=True)
        bk = BACKUP / time.strftime("default_%Y%m%d_%H%M%S.yaml")
        shutil.copy2(cfg, bk)
        tmp = cfg.with_suffix(".yaml.tmp")
        tmp.write_text(new, encoding="utf-8")
        os.replace(tmp, cfg)
        shown = bk.relative_to(REPO) if bk.is_relative_to(REPO) else bk
        app.notify(f"configs/default.yaml saved (backup {shown})", title="config saved")
        app.log_line(f"[config] {len(changes)} setting(s) saved; backup {shown}", "green")
        app.config_saved()
        if on_saved:
            on_saved()

    app.push_screen(
        Confirm((intro + "\n\n" if intro else "")
                + f"Write {len(changes)} change(s) to configs/default.yaml?  [{OK}]{msg}[/]\n"
                f"[{MUTED}]the current file is copied to configs/.backup/ first[/]",
                yes="💾 Write", title=title, kind="info", wide=True,
                extra=Syntax(diff, "diff", theme="ansi_dark", word_wrap=True)),
        write)
