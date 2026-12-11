"""Parameter tables: a grid is one run with many points.

``qed-nlce ... --points FILE`` reads FILE as a whitespace-separated table. The first line that is not blank or a
``#`` comment names the columns: model options of the chosen geometry, with or without the leading ``--``
(``Jzz``, ``h``, ``field_dir``, ...). Every further line is one point. A point's arguments are the command line's
with that row's values applied on top, so options not in the table keep their command-line value. A
multi-valued option takes its values joined by commas (``field_dir`` = ``1,1,0``); a flag takes 1/0
(true/false, yes/no)::

    # Jzz   Jxx    Jyy    h
    Jzz     Jxx    Jyy    h
    1.0     0.2    0.2    0.0
    1.0     0.2    0.2    0.5
"""
from __future__ import annotations

import argparse

__all__ = ["read_table", "row_argv", "TRUE", "FALSE"]

TRUE = {"1", "true", "yes", "on"}
FALSE = {"0", "false", "no", "off"}


def read_table(path: str) -> tuple[list, list]:
    """(column names, rows of cell strings) of a parameter table; ValueError with the line on a bad table."""
    header, rows = None, []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            s = line.split("#", 1)[0].strip()
            if not s:
                continue
            cells = s.split()
            if header is None:
                header = [c[2:] if c.startswith("--") else c for c in cells]
                dup = sorted({c for c in header if header.count(c) > 1})
                if dup:
                    raise ValueError(f"{path}:{lineno}: column(s) {', '.join(dup)} appear twice")
                continue
            if len(cells) != len(header):
                raise ValueError(f"{path}:{lineno}: {len(cells)} values for {len(header)} columns "
                                 f"({' '.join(header)})")
            rows.append(cells)
    if header is None:
        raise ValueError(f"{path}: empty parameter table (no header line)")
    if not rows:
        raise ValueError(f"{path}: the parameter table has a header but no points")
    return header, rows


def row_argv(parser: argparse.ArgumentParser, header: list, cells: list, allowed: set) -> list:
    """Command-line arguments that apply one table row. ``allowed`` holds the option destinations a table may
    set (the geometry's model options)."""
    argv = []
    for name, val in zip(header, cells):
        action = parser._option_string_actions.get("--" + name)
        if action is None or action.dest not in allowed:
            known = sorted(a.option_strings[0][2:] for a in parser._actions
                           if a.dest in allowed and a.option_strings)
            raise ValueError(f"column {name!r} is not a model option of this geometry; a parameter table may "
                             f"set: {', '.join(known)}")
        opt = action.option_strings[0]
        if action.nargs == 0:                                   # store_true / store_false flags
            v = val.lower()
            if v not in TRUE | FALSE:
                raise ValueError(f"column {name!r} is a flag: give 1 or 0, not {val!r}")
            on = v in TRUE
            if isinstance(action, argparse._StoreTrueAction) and on:
                argv.append(opt)
            elif isinstance(action, argparse._StoreFalseAction) and not on:
                argv.append(opt)
        elif action.nargs not in (None, "?"):
            vals = val.split(",")
            if isinstance(action.nargs, int) and len(vals) != action.nargs:
                raise ValueError(f"column {name!r} takes {action.nargs} comma-joined values, not {val!r}")
            for v in vals:
                _check(name, action, v)
            argv.append(opt)
            argv.extend(vals)
        else:
            _check(name, action, val)
            argv.append(f"{opt}={val}")
    return argv


def _check(name: str, action: argparse.Action, val: str) -> None:
    """Refuse a cell the option would refuse, naming the column (argparse alone would exit without the row)."""
    x = val
    if callable(action.type):
        try:
            x = action.type(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"column {name!r}: invalid value {val!r} ({exc})") from None
    if action.choices is not None and x not in action.choices:
        raise ValueError(f"column {name!r}: {val!r} is not one of {', '.join(map(str, action.choices))}")
