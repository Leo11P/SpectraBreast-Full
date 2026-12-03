"""Machine-readable progress for the TUI.

When the TUI starts a command it sets ``SPECTRA_PHASES=1``; every call to
:func:`phase` then also prints one ``__PHASE__{json}`` line that the TUI turns
into the Progress card (stepper + bar). Without the variable nothing extra is
printed, so the CLI output is unchanged.

    phase("plan", "planning 26 poses")                    # a step starts
    phase("pose", "pose 7/26: servo", k=7, n=26, sub="servo")
    phase("done", "26 images saved", ok=True)

``key`` names the step (the TUI shows the steps in the order they arrive,
or the order of ``steps=[...]`` if the first call passes it); ``k``/``n``
draw a progress bar; ``sub`` is a short sub-step label.
"""
from __future__ import annotations

import json
import os
import sys

PHASE_ENV = "SPECTRA_PHASES"


def enabled() -> bool:
    return bool(os.environ.get(PHASE_ENV))


def phase(key: str, text: str = "", log=None, **info) -> None:
    """One progress step: ``log(text)`` for people (if given) and, under the
    TUI, a ``__PHASE__`` line for the machine."""
    if enabled():
        try:
            line = json.dumps({"phase": key, "text": text, **info}, default=str)
        except (TypeError, ValueError):
            line = json.dumps({"phase": key, "text": text})
        sys.stdout.write("__PHASE__" + line + "\n")
        sys.stdout.flush()
    if log is not None and text:
        log(text)
