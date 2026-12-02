"""Opt-in: keep the engine's RAM copy of the experts across an unload.

With "keep_resident_copy": true in the run config (or STRATA_KEEP_RESIDENT_COPY=1 in the server's environment) the
server makes one memory object (a memfd) the first time it starts the engine and keeps it until the server ends. Every
engine it starts gets its name in STRATA_RESIDENT_MEMFD (/proc/<server pid>/fd/<n>, as the shared arena of the replicas
does) and keeps its RAM copy of the experts there instead of in memory of its own. After POST /unload the engine
process ends and the card is free, but the RAM copy stays: the next start finds the experts already in place and only
page-locks them again, instead of copying them from the model files.

The price: while the engine is unloaded the RAM copy still holds its RAM (about 69 GB for UD-Q4_K_XL at
--resident-budget-gib 71). It is given back when the server stops. Linux only. Off by default.
"""
from __future__ import annotations

import os
import sys

KEY = "keep_resident_copy"
ENV = "STRATA_KEEP_RESIDENT_COPY"
ENGINE_ENV = "STRATA_RESIDENT_MEMFD"

_fd: int | None = None      # the memfd: made once, held for the server's lifetime (closed with the process)


def wanted(cfg: dict, environ=None) -> bool:
    """The run config's key wins; without it, the server's environment."""
    environ = os.environ if environ is None else environ
    v = (cfg or {}).get(KEY)
    if v is None:
        v = str(environ.get(ENV, "")).strip().lower() in ("1", "true", "on", "yes")
    return v is True


def engine_path(cfg: dict, environ=None, *, platform: str | None = None, make=None) -> tuple[str | None, str]:
    """(the value for STRATA_RESIDENT_MEMFD or None, a line for the log; "" when off)."""
    global _fd
    if not wanted(cfg, environ):
        return None, ""
    platform = sys.platform if platform is None else platform
    make = make if make is not None else getattr(os, "memfd_create", None)
    if not platform.startswith("linux") or make is None:
        return None, "keep_resident_copy: Linux only (a memfd); the RAM copy is made again after every unload"
    if _fd is None:
        try:
            _fd = make("strata-resident-copy", getattr(os, "MFD_CLOEXEC", 1))
        except OSError as e:
            return None, f"keep_resident_copy: no memfd ({e}); the RAM copy is made again after every unload"
    return (f"/proc/{os.getpid()}/fd/{_fd}",
            "keep_resident_copy: the engine's RAM copy of the experts is kept across an unload (a memfd of this "
            "server): an unload gives back the card but not that RAM, until the server stops")


def apply(cfg: dict, env: dict, environ=None, **kw) -> str:
    """Sets STRATA_RESIDENT_MEMFD in the engine's environment when the setting is on; returns the line to print."""
    path, note = engine_path(cfg, environ, **kw)
    if path:
        env[ENGINE_ENV] = path
    return note


def reset_for_tests() -> None:
    global _fd
    if _fd is not None:
        try:
            os.close(_fd)
        except OSError:
            pass
    _fd = None
