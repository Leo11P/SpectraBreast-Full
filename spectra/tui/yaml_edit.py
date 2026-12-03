"""Comment-preserving edits of configs/default.yaml (no ruamel needed).

The YAML of this repo is hand-written and full of comments, so a dump would
destroy it. These helpers change ONLY the value text of the keys that
changed, keeping indentation, quote style and the trailing ``# comment``:

    text = set_value(text, "sample_name", "S2")
    text = set_value(text, "vision.mast3r.pipeline_variant", "dense")
    text = set_value(text, "acquisition.layers[1].n_poses", 10)
    text = set_value(text, "stages", ["vision", "registration"])
    text = set_block_list(text, "acquisition.layers", [{...}, {...}])

Every call re-parses the result and checks that the path now holds exactly
the new value (YamlEditError otherwise), so a bad edit never reaches the
file.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import yaml


class YamlEditError(ValueError):
    pass


_SEG = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def parse_path(path: str) -> list:
    """"a.b[2].c" -> ["a", "b", 2, "c"]"""
    out = []
    for key, idx in _SEG.findall(path):
        out.append(int(idx) if idx else key)
    if not out:
        raise YamlEditError(f"empty path {path!r}")
    return out


def get_path(data, path: str):
    cur = data
    for seg in parse_path(path):
        if isinstance(seg, int):
            if not isinstance(cur, list) or seg >= len(cur):
                raise KeyError(path)
            cur = cur[seg]
        else:
            if not isinstance(cur, dict) or seg not in cur:
                raise KeyError(path)
            cur = cur[seg]
    return cur


# ----------------------------------------------------------------- lines
def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_content(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith("#")


def _split_comment(s: str) -> tuple[str, str]:
    """'value  # c' -> ('value', '  # c'), ignoring # inside quotes."""
    q = None
    for i, ch in enumerate(s):
        if q:
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch
        elif ch == "#" and (i == 0 or s[i - 1] in " \t"):
            j = i
            while j > 0 and s[j - 1] in " \t":
                j -= 1
            return s[:j], s[j:]
    return s.rstrip(), s[len(s.rstrip()):]


@dataclass
class _Hit:
    line: int          # index of the line holding "key:"
    col: int           # column where the value text starts (after "key:")
    indent: int        # indentation of the key
    end: int           # first line after the key's block


def _find_key(lines, lo, hi, key) -> _Hit:
    """`key:` at the shallowest content indent of lines[lo:hi]."""
    base = None
    pat = None
    for i in range(lo, hi):
        ln = lines[i]
        if not _is_content(ln):
            continue
        ind = _indent(ln)
        body = ln[ind:]
        item = body.startswith("- ")
        if item:                      # "- key: v" (first key of a list item)
            ind += 2
            body = body[2:].lstrip(" ")
            ind = len(ln) - len(body)
        if base is None:
            base = ind
        if ind != base:
            continue
        pat = pat or re.compile(r"(" + re.escape(key) + r"|\"" + re.escape(key) + r"\"|'"
                                + re.escape(key) + r"')\s*:(\s|$)")
        m = pat.match(body)
        if m:
            col = ind + m.end(1) + 1                    # just after ':'
            end = i + 1
            while end < len(lines):
                if _is_content(lines[end]) and _indent(lines[end]) <= ind and not (
                        lines[end].lstrip().startswith("- ") and _indent(lines[end]) == ind
                        and not ln[col:].strip()):
                    break
                end += 1
            return _Hit(i, col, ind, end)
    raise YamlEditError(f"key {key!r} not found")


def _find_item(lines, lo, hi, idx) -> tuple[int, int, int]:
    """(lo, hi, indent of its keys) of the idx-th "- " item in lines[lo:hi]."""
    starts = []
    base = None
    for i in range(lo, hi):
        ln = lines[i]
        if not _is_content(ln):
            continue
        ind = _indent(ln)
        if base is None:
            base = ind
        if ind == base and ln.lstrip().startswith("- "):
            starts.append(i)
    if idx >= len(starts):
        raise YamlEditError(f"list item [{idx}] not found ({len(starts)} items)")
    s = starts[idx]
    e = starts[idx + 1] if idx + 1 < len(starts) else hi
    return s, e


def _locate(lines, path) -> _Hit:
    lo, hi = 0, len(lines)
    hit = None
    for k, seg in enumerate(path):
        if isinstance(seg, int):
            if hit is None:
                raise YamlEditError("a path cannot start with an index")
            lo, hi = _find_item(lines, hit.line + 1, hit.end, seg)
            hit = None
            continue
        hit = _find_key(lines, lo, hi, seg)
        lo, hi = hit.line + 1, hit.end
    if hit is None:
        raise YamlEditError("the path must end with a key")
    return hit


# ------------------------------------------------------------- formatting
_PLAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_./-]*$")
_RESERVED = {"true", "false", "yes", "no", "on", "off", "null", "none", "~", "y", "n"}


def _fmt_str(v: str, old: str) -> str:
    if old.startswith('"'):
        return json.dumps(v)
    if old.startswith("'"):
        return "'" + v.replace("'", "''") + "'"
    if _PLAIN.match(v) and v.lower() not in _RESERVED:
        return v
    return json.dumps(v)


def format_value(v, old: str = "") -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(int(v)) if v.is_integer() and "." not in old else repr(v)
    if isinstance(v, str):
        return _fmt_str(v, old.strip())
    if isinstance(v, (list, tuple)):
        inner = old.strip()[1:2] if old.strip().startswith("[") else ""
        sep = ", " if (", " in old or not old) else ","
        return "[" + sep.join(format_value(x, inner if isinstance(x, str) else "")
                              for x in v) + "]"
    raise YamlEditError(f"cannot write a {type(v).__name__} as one value")


def _verify(new_text: str, path: str, value) -> None:
    try:
        data = yaml.safe_load(new_text)
    except yaml.YAMLError as e:
        raise YamlEditError(f"edit of {path} broke the YAML: {e}") from e
    try:
        got = get_path(data, path)
    except KeyError:
        raise YamlEditError(f"{path} missing after the edit") from None
    want = list(value) if isinstance(value, tuple) else value
    if got != want:
        raise YamlEditError(f"{path}: wrote {want!r} but reads back {got!r}")


# ------------------------------------------------------------------ edits
def set_value(text: str, path: str, value) -> str:
    """Sets the scalar / flow-list value of `path`, keeping everything else."""
    lines = text.split("\n")
    hit = _locate(lines, parse_path(path))
    ln = lines[hit.line]
    rest = ln[hit.col:]
    val, comment = _split_comment(rest)
    if val.strip():                                   # value on the key line
        lead = val[:len(val) - len(val.lstrip())] or " "
        lines[hit.line] = ln[:hit.col] + lead + format_value(value, val) + comment
    else:
        # value on a following line ("key: # comments" then "  [a, b]"), or
        # a block below ("- a" items / nested mapping)
        j = next((k for k in range(hit.line + 1, hit.end) if _is_content(lines[k])), None)
        if j is not None and not lines[j].lstrip().startswith("- ") and not re.match(
                r"^\s*[^#\s][^:#]*:(\s|$)", lines[j]):
            ind = _indent(lines[j])
            v2, c2 = _split_comment(lines[j][ind:])
            lines[j] = " " * ind + format_value(value, v2) + c2
        elif j is not None and lines[j].lstrip().startswith("- ") and isinstance(value, (list, tuple)):
            ind = _indent(lines[j])
            items = [k for k in range(hit.line + 1, hit.end) if _is_content(lines[k])]
            if any(_indent(lines[k]) != ind or not lines[k].lstrip().startswith("- ")
                   for k in items):
                raise YamlEditError(f"{path}: list of mappings, use set_block_list")
            new = [" " * ind + "- " + format_value(x) for x in value]
            lines[items[0]:items[-1] + 1] = new
        elif j is None:
            lines[hit.line] = ln[:hit.col] + " " + format_value(value) + comment
        else:
            raise YamlEditError(f"{path} is a mapping, not a value")
    out = "\n".join(lines)
    _verify(out, path, value)
    return out


def set_block_list(text: str, path: str, items: list[dict]) -> str:
    """Rewrites the block list of mappings at `path` (e.g. acquisition.layers)
    in the existing style: "- key: v" items, one blank line between them.
    Comments INSIDE the old items are dropped; the ones above the key stay."""
    lines = text.split("\n")
    hit = _locate(lines, parse_path(path))
    body = [k for k in range(hit.line + 1, hit.end) if _is_content(lines[k])]
    if body and lines[body[0]].lstrip().startswith("- "):
        ind = _indent(lines[body[0]])
    else:
        ind = hit.indent + 2
    out_items = []
    for it in items:
        keys = list(it)
        blk = []
        for n, k in enumerate(keys):
            pre = " " * ind + ("- " if n == 0 else "  ")
            blk.append(f"{pre}{k}: {format_value(it[k])}")
        out_items.append("\n".join(blk))
    new_block = ("\n\n".join(out_items)).split("\n") if items else []
    # keep trailing blank lines of the old block where they were
    last = body[-1] if body else hit.line
    head = lines[:hit.line] + [lines[hit.line].split("#")[0].rstrip() if not items
                               else lines[hit.line]]
    if not items:
        head[-1] = head[-1] + " []"
    lines = head + new_block + lines[last + 1:]
    out = "\n".join(lines)
    _verify(out, path, items)
    return out


def apply(text: str, changes: dict) -> str:
    """Several set_value / set_block_list at once: {path: value}; a list of
    dicts goes through set_block_list."""
    for path, value in changes.items():
        if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            text = set_block_list(text, path, value)
        else:
            text = set_value(text, path, value)
    return text
