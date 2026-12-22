"""Colours and styles of the TUI. One meaning per colour, everywhere:

    teal   (primary / accent)  structure: titles, focus, selected things
    green  (success)           OK, connected, passed — nothing else
    amber  (warning)           attention: waiting, paused, needs a decision
    red    (error)             error, alarm, STOP, actions that move / delete
    grey   (muted)             labels, hints, "not applicable"
"""
from __future__ import annotations

from textual.theme import Theme

SPECTRA_THEME = Theme(
    name="spectra",
    primary="#2dd4bf",
    secondary="#38bdf8",
    accent="#2dd4bf",
    warning="#f5a524",
    error="#f04438",
    success="#22c55e",
    foreground="#e6edf3",
    background="#0b1117",
    surface="#111a23",
    panel="#1a2632",
    boost="#22313f",
    dark=True,
    variables={
        "block-cursor-text-style": "bold",
        "footer-key-foreground": "#2dd4bf",
        "input-selection-background": "#2dd4bf 35%",
        "border": "#2b3b4b",
        "border-blurred": "#22303d",
    },
)

# Rich markup used in Static texts (same palette as the theme)
OK, WARN, ERR, MUTED, ACC = "#22c55e", "#f5a524", "#f04438", "#7d8b99", "#2dd4bf"


def dot(level: str) -> str:
    """level: ok | warn | err | off -> a coloured ●"""
    c = {"ok": OK, "warn": WARN, "err": ERR}.get(level, MUTED)
    return f"[{c}]●[/]"


CSS = """
Screen { background: $background; }

/* ------------------------------------------------------------ top bar */
#topbar { dock: top; height: 1; background: $panel; }
#bar1 { height: 1; }
#brand { width: auto; padding: 0 1; background: $primary; color: $background;
         text-style: bold; }
.pill { width: auto; padding: 0 1; margin-left: 1; color: $text; background: $boost; }
.pill.ok   { background: $success 22%; }
.pill.warn { background: $warning 25%; }
.pill.err  { background: $error 30%; }
.pill.off  { color: $text-muted; }
#barfill { width: 1fr; padding: 0 1; margin-left: 1; color: $text; }
#barfill.busy { background: $warning 22%; text-style: bold; }
#netset { margin: 0 0 0 1; height: 1; min-width: 10; }
#rstop { margin: 0 0 0 1; min-width: 14; height: 1; text-style: bold; }

/* -------------------------------------------------------------- layout */
#tabs { height: 1fr; }
#tabs > ContentTabs { background: $surface; }
TabPane { padding: 0 1; }

.card { border: round $border; border-title-color: $accent; border-title-style: bold;
        border-subtitle-color: $text-muted; background: $surface; padding: 0 1;
        height: auto; margin-bottom: 1; }
.card:focus-within { border: round $accent; }
.danger-card { border: round $error 60%; border-title-color: $error; }
.hint { color: $text-muted; height: auto; }
.row { height: auto; margin-bottom: 0; }
.row > Button { margin-right: 1; }
.row > Label { padding: 0 1 0 0; }
.row > Select { width: 16; margin-right: 1; }
.row > Input { width: 14; margin-right: 1; }
.card > Vertical, .auto { height: auto; }
Checkbox { background: transparent; border: none; padding: 0; }
Checkbox:focus { background: $primary 20%; }
.spacer { width: 1fr; }
.col { height: 1fr; }

Button { min-width: 6; }
Button.-active { text-style: bold; }

/* hover: obvious everywhere (bright accent bar, bold, dark text) */
Button:hover { background: $accent; color: $background; text-style: bold; }
Button.-error:hover, #rstop:hover { background: $error; color: $text; }
Button.-warning:hover { background: $warning; color: $background; }
Button:disabled:hover { background: $boost; color: $text-muted; text-style: none; }
Tab:hover { background: $accent 45%; color: $text; text-style: bold; }
Checkbox:hover { background: $accent 30%; }
Select:hover > SelectCurrent, Input:hover { background: $accent 22%; }
OptionList > .option-list--option-hover { background: $accent 25%; }
DataTable > .datatable--hover { background: $accent 30%; }
Collapsible > CollapsibleTitle:hover { background: $accent 30%; text-style: bold; }
Button.sel { background: $primary 35%; text-style: bold; }

/* ---------------------------------------------------------------- Run */
#run-left { width: 54; height: 1fr; }
#run-right { width: 1fr; height: 1fr; padding-left: 1; }
#pipes { height: 1fr; border: round $border; background: $surface; padding: 0; }
#pipes:focus { border: round $accent; }
#pipes > .option-list--option-highlighted { background: $primary 50%; text-style: bold; }
#opts { height: auto; }
#opts-body { height: auto; }
.opt { height: auto; margin-right: 2; width: auto; }
.opt Label { color: $text-muted; }
.opt Select { width: 36; }
.opt Checkbox { margin-top: 1; }
#params { height: auto; margin-top: 1; }
#params .frow > .flabel { width: 32; text-wrap: nowrap; text-overflow: ellipsis; }
#params .frow > .fhelp { text-wrap: nowrap; text-overflow: ellipsis; height: 1; }
#params .hint { text-wrap: nowrap; text-overflow: ellipsis; height: 1; }
#params .frow > Input { width: 22; }
#params .frow > Select { width: 26; }
#params Collapsible { padding: 0; border: none; background: transparent; margin: 0; }
#params Collapsible > Contents { padding: 0 0 0 2; height: auto; }
#params .stages-box { height: auto; width: auto; }
#params .stages-box Checkbox { margin-right: 1; }
#parambar { height: 1; }
#parambar Button { margin-left: 1; }
#cmdline { color: $text-muted; height: auto; margin-top: 1; }
#runbar { height: 1; margin-top: 1; }
#runbar Button { margin-right: 1; }
#progress { height: auto; }
#progress ProgressBar { width: 1fr; margin-top: 0; }
#progress Bar { width: 1fr; }
#activity { height: 1fr; min-height: 6; border: round $border; background: $surface;
            border-title-color: $accent; border-title-style: bold;
            border-subtitle-color: $text-muted; }
#resbar { height: 1; }
#resbar Button { margin-right: 1; }

/* -------------------------------------------------------------- Robot */
#robot-left { width: 1fr; height: 1fr; }
#robot-right { width: 1fr; height: 1fr; padding-left: 1; }
#rstatus { height: auto; }
#jframe, #jaxis { width: 12; }
#jstep { width: 6; }
#spd-in { width: 10; }
#pose-name { width: 1fr; max-width: 24; }
#mv-acc, #mv-jerk { width: 8; }
#floor-jog, #floor-pad { width: 7; }
.mv-lab { margin: 0 1; color: $text-muted; }
#mv-row.changed .mv-lab { color: $warning; }
#speedval { width: 9; content-align: center middle; text-style: bold; }
#poses { height: 6; border: none; background: $surface; }
#jogpad { height: auto; }
#jogbanner { height: 1; background: $boost; color: $text-muted; padding: 0 1; }
#jogbanner.active { background: $warning 40%; color: $text; text-style: bold; }
#viewinfo { height: auto; padding: 0 1; }
#padinfo { height: 1; padding: 0 1; }
#padinfo.active { background: $warning 25%; }
.padrow { height: 1; margin-top: 1; }
.padrow Button { width: 1fr; max-width: 17; margin-right: 1; }
.padrow Button.motion { background: $boost; }
.padrow Button.motion:hover { background: $primary 30%; }
Button:disabled { opacity: 45%; }
.robot-blocked Button.motion { opacity: 50%; }

/* -------------------------------------------------------------- Setup */
#setup-scroll { height: 1fr; }
.frow { height: auto; margin-bottom: 0; }
.frow > .flabel { width: 34; padding: 0 1 0 0; color: $text; }
.frow > .fhelp { width: 1fr; color: $text-muted; padding-left: 2; }
.frow > Input { width: 26; }
.frow > Select { width: 30; }
.frow.changed > .flabel { color: $warning; text-style: bold; }
#stages-box { height: auto; width: auto; }
#stages-box Checkbox { margin-right: 1; }
.layer { height: auto; }
.layer Input { width: 11; margin-right: 1; }
.layer .lname { width: 16; }
.layer Checkbox { margin-right: 1; width: 8; }
.layer Button { min-width: 3; }
.layer-head { height: 1; color: $text-muted; }
#setupbar { dock: bottom; height: 1; background: $panel; padding: 0 1; }
#setupbar Button { margin-left: 1; }
#setup-state { width: 1fr; height: 1; }

/* -------------------------------------------------------------- Tests */
#tests-table { height: 1fr; border: round $border; }
#tests-table:focus { border: round $accent; }
#testbar { height: 1; margin: 1 0; }
#testbar Button { margin-right: 1; }
#test-detail { height: 9; }

/* --------------------------------------------------------------- Logs */
#logbar { height: 1; margin-bottom: 1; }
#logbar Select { width: 22; margin-right: 1; }
#logbar Input { width: 30; margin-right: 1; }
#logbar Button { margin-right: 1; }
#log { height: 1fr; border: round $border; background: $surface; }
#stdin { dock: bottom; }

/* ------------------------------------------------------------- modals */
Confirm { align: center middle; background: $background 60%; }
#box { width: 72; height: auto; max-height: 90%; border: thick $warning; padding: 1 2;
       background: $surface; border-title-color: $warning; border-title-style: bold; }
#box.danger { border: thick $error; border-title-color: $error; }
#box.info { border: thick $accent; border-title-color: $accent; }
#box.wide { width: 110; }
#box Label { width: 100%; }
#box #diff { height: auto; max-height: 30; }
#box .buttons { height: auto; margin-top: 1; }
#box Button { margin-right: 2; }
MarkdownTableOfContents { width: 40; }
"""
