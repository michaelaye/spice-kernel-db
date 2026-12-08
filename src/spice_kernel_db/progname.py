"""The command the user typed to reach skd, for the hints skd prints (#52).

skd runs as its own console script (``spice-kernel-db``, ``skd``) and mounted inside a host's
command line (planetarypy's ``plp spice``). A hint such as "fetch it with spice-kernel-db get x.tm"
must name the command that works where the user is. The CLI's root callback sets the command path
once per run; everything that prints a command reads it through ``prog()``. Library use outside the
CLI sees the default, ``spice-kernel-db``.
"""
from __future__ import annotations

from contextvars import ContextVar

DEFAULT_PROG = "spice-kernel-db"

_prog: ContextVar[str] = ContextVar("spice_kernel_db_prog", default=DEFAULT_PROG)


def prog() -> str:
    """The command path that reaches skd in this run: ``spice-kernel-db``, or ``plp spice``."""
    return _prog.get()


def set_prog(command_path: str) -> None:
    """Record the command path for this run; the CLI's root callback calls it."""
    _prog.set(command_path or DEFAULT_PROG)
