"""Lean is a required dependency of a normal run.

A run that does not pass ``skip_formal`` (CLI: ``--no-formal``) needs the pinned
Lean toolchain and StatLean environment. When they are not found the run stops
with :class:`LeanNotFoundError` and the CLI exits with
:data:`EXIT_LEAN_REQUIRED`; it never degrades silently to a numerical-only
result. Only the explicit ``--no-formal`` / ``skip_formal=True`` request yields
one, and its report says that no certificate was produced.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Iterator

from .config import DEFAULT_CONFIG, LeanConfig

#: CLI exit status of a run that needs Lean when none was found. Like 13 (an
#: incomplete installation), it says nothing about any candidate.
EXIT_LEAN_REQUIRED = 15

#: Developer-suite switch: with this environment variable set to ``1`` the
#: requirement is not checked. The developer test suite sets it on a host
#: without Lean (its Lean-needing tests skip, and test subprocesses inherit it). It is
#: not a user setting and is not documented as one: users who want a run
#: without Lean pass ``--no-formal``.
DEV_SUITE_ENV = "AUTOEIF_DEV_SUITE_NO_LEAN"


_waived: contextvars.ContextVar[bool] = contextvars.ContextVar("autoeif_lean_requirement_waived",
                                                              default=False)


@contextlib.contextmanager
def lean_requirement_waived() -> Iterator[None]:
    """Internal: a run inside this block compiles nothing, so it needs no Lean.

    Used only where the pipeline is run under a configuration that makes the
    runner report UNAVAILABLE at once, to obtain a generated artifact's text
    without a Lean check (``proof_task.task.default_artifact``). Never a user
    setting, and never a way to produce a verdict.
    """
    token = _waived.set(True)
    try:
        yield
    finally:
        _waived.reset(token)


class LeanNotFoundError(RuntimeError):
    """The Lean toolchain or StatLean environment AutoEIF requires was not found."""


def missing_reason(config: LeanConfig = DEFAULT_CONFIG) -> str:
    """Why the environment is unusable, or ``""`` when it is usable."""
    if not config.lean_exe.is_file():
        where = ("on PATH, and AUTOEIF_LEAN_BIN is not set" if str(config.lean_bin) == os.devnull
                 else f"in {config.lean_bin}")
        return f"no `lean` executable found {where}"
    statlean_lib = config.prebuilt_root / ".lake" / "build" / "lib" / "lean"
    if not statlean_lib.is_dir() and not config.local_build.is_dir():
        return ("no built StatLean libraries found "
                "(AUTOEIF_LEAN_PREBUILT is not set or has no built libraries)")
    return ""


def require_lean(config: LeanConfig = DEFAULT_CONFIG) -> None:
    """Raise :class:`LeanNotFoundError` unless the Lean environment is usable."""
    if os.environ.get(DEV_SUITE_ENV) == "1" or _waived.get():
        return
    reason = missing_reason(config)
    if reason:
        raise LeanNotFoundError(
            "AutoEIF requires Lean (the pinned toolchain and StatLean), and it was "
            f"not found: {reason}.\n"
            "Install it once, without sudo:\n"
            "    bash scripts/setup_lean.sh <dir>\n"
            "    source <dir>/env.sh      # exports AUTOEIF_LEAN_BIN, AUTOEIF_LEAN_PREBUILT, "
            "AUTOEIF_STATLEAN_SRC, AUTOEIF_LEAN_LOCAL_BUILD\n"
            "or point AutoEIF at an existing installation by exporting those "
            "variables.\n"
            "derive-report, demo, solve, replay-solve, execute and execute-request "
            "also run without Lean when given --no-formal (Python: skip_formal=True): "
            "a numerical-only run that produces no certificate. lean-assist always "
            "needs Lean.")
