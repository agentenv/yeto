"""The names yeto puts into shell commands, paths and cloud resource names.

A run name (``run up``'s ``run``, ``--run``), a ``--cluster-prefix`` and a fleet island or
desired-state member name reach the launch scripts of the nodes (a kill script, a docker
name, a state path), the run directory (``~/.yeto/runs/<name>``) and the cluster names. Each
is checked where it enters (the CLI's parsers, the run config's compile, the desired state)
against one rule, :func:`name_problem`:

* letters, digits and ``_ . : + -`` only (:data:`NAME_CHARS`): no quote, backquote, ``$``,
  parenthesis, space or ``/`` that a shell or a path would read;
* at most :data:`NAME_MAX` characters;
* not ``.`` or ``..`` (a path component of the run directory) and not starting with ``-``
  (an option to argparse, ssh and docker).

The launch scripts themselves are unchanged: a name that passes holds nothing a double-quoted
shell word would expand.

A template's placeholder (:data:`PLACEHOLDER`, ``<run>`` in ``"<run>-smp"``) is a name to the
entries a dry run reads (``template=True``: ``run up``'s ``run``, ``launch --cluster-prefix``,
a pool's run tag), so a template dry-runs as it is; the real run refuses it before it orders,
creates or connects to anything (:func:`placeholder_problem`).
"""

from __future__ import annotations

import argparse
import re
from typing import Any

NAME_CHARS = "A-Za-z0-9_.:+-"  # the characters of a name, as a regex character class body
NAME_MAX = 64
NAME = re.compile(rf"[{NAME_CHARS}]+")
RULE = f"[{NAME_CHARS}], at most {NAME_MAX} characters, not starting with '-', not '.' or '..'"
PLACEHOLDER = re.compile(r"<[a-z][a-z0-9_-]*>")  # a template's placeholder in a name: <run>


def name_problem(value: Any, what: str, *, pattern: re.Pattern[str] = NAME, rule: str = RULE,
                 max_len: int = NAME_MAX, template: bool = False) -> str | None:
    """Why ``value`` is not a name (``what`` names it in the message), or None. ``pattern`` /
    ``rule``: a narrower rule of the caller (a fleet island name), checked on top. ``template``:
    each :data:`PLACEHOLDER` counts as one letter (the real run refuses it later)."""
    if not isinstance(value, str) or not value:
        return f"{what} {value!r}: must be a non-empty name ({rule})"
    shown_value = value
    if template:
        value = PLACEHOLDER.sub("x", value)
    bad = sorted({c for c in value if not NAME.fullmatch(c)})
    if bad:
        shown = ", ".join(repr(c) for c in bad)
        return f"{what} {shown_value!r}: character(s) {shown} not allowed; a name takes only {rule}"
    if len(value) > max_len:
        return f"{what} {shown_value[:20]!r}...: {len(value)} characters; a name takes only {rule}"
    if value in (".", "..") or value.startswith("-"):
        return f"{what} {shown_value!r}: not a name ({rule})"
    if not pattern.fullmatch(value):
        narrower = sorted({c for c in value if not pattern.fullmatch(c)})
        detail = f"character(s) {', '.join(repr(c) for c in narrower)} not allowed" if narrower else "not a name"
        return f"{what} {shown_value!r}: {detail}; a name takes only {rule}"
    return None


def check_name(value: Any, what: str, *, error: type[Exception] = ValueError, **narrower: Any) -> str:
    """``value`` when it is a name (:func:`name_problem`), else raises ``error``."""
    problem = name_problem(value, what, **narrower)
    if problem is not None:
        raise error(problem)
    return value


def name_arg(what: str, *, template: bool = False):
    """An argparse ``type`` for a name option: a bad value is argparse's own error (exit 2).
    ``template``: an option a dry run reads (:func:`name_problem`)."""

    def parse(value: str) -> str:
        return check_name(value, what, error=argparse.ArgumentTypeError, template=template)

    parse.__name__ = what  # argparse names the type in some messages
    return parse


def placeholders(value: Any) -> list[str]:
    """The template placeholders (:data:`PLACEHOLDER`) a name still holds."""
    return PLACEHOLDER.findall(value) if isinstance(value, str) else []


def placeholder_problem(value: Any, what: str, before: str) -> str | None:
    """Why a real run refuses ``value`` (a template's placeholder left in it), or None; ``before``
    names the command (``run up``)."""
    held = placeholders(value)
    if not held:
        return None
    return (f"{what} {value!r} still holds the template placeholder{'s' if len(held) > 1 else ''} "
            f"{', '.join(dict.fromkeys(held))}; fill it in before {before}")
