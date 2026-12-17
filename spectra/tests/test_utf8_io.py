"""Every text file is opened as UTF-8 explicitly. Without it Windows uses cp1252,
and reading configs/default.yaml (it has non-ASCII characters) crashes there."""
import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKIP = ("fairino/", "step2_", "visuo_servo")     # vendor SDK, legacy scripts


def _binary_or_dynamic(call: ast.Call) -> bool:
    mode = call.args[1] if len(call.args) >= 2 else next(
        (k.value for k in call.keywords if k.arg == "mode"), None)
    if mode is None:
        return False
    return not isinstance(mode, ast.Constant) or "b" in str(mode.value)


def test_text_io_names_its_encoding():
    bad = []
    for d in ("spectra",):          # tests/ and scripts/ live inside it
        for f in (REPO / d).rglob("*.py"):
            rel = f.relative_to(REPO).as_posix()
            if any(s in rel for s in SKIP):
                continue
            for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                if not isinstance(n, ast.Call) or any(k.arg in ("encoding", None)
                                                      for k in n.keywords):
                    continue
                fn = n.func
                if isinstance(fn, ast.Name) and fn.id == "open" and n.args \
                        and not _binary_or_dynamic(n):
                    bad.append(f"{rel}:{n.lineno} open()")
                elif isinstance(fn, ast.Attribute) and (
                        (fn.attr == "read_text" and not n.args)
                        or (fn.attr == "write_text" and len(n.args) == 1)):
                    bad.append(f"{rel}:{n.lineno} .{fn.attr}()")
    assert not bad, "add encoding=\"utf-8\": " + ", ".join(bad)
