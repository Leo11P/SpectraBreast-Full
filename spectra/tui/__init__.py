"""Textual TUI of the SpectraBreast cell (`uv run spectra tui`), see app.py."""


def main() -> None:
    from .app import main as _main
    _main()
