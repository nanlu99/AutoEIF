"""A wall-clock and size bound for symbolic steps that read a SUBMITTED candidate.

``sympy.simplify`` and ``sympy.cancel`` have no time limit, and a wrong or
merely unusual candidate can make them run for hours (a wrong multi-stage
derivative can make the derivative-template comparison of
``retained_template_bridge`` run for hours). AutoEIF must not hang on such input:
it must fail closed with an ordinary refusal and a reason code. This module is the one mechanism for that.

:func:`run_bounded` evaluates a zero-argument callable

* after a DETERMINISTIC size gate: more than :data:`MAX_INPUT_OPS` SymPy
  operations in the inputs is refused outright (``size_code``), whatever the
  clock says;
* in a forked child process with a wall-clock limit
  (:data:`TIMEOUT_SECONDS`, override ``AUTOEIF_SYMBOLIC_TIMEOUT_SECONDS``): on
  expiry the child is killed and :class:`SymbolicBoundExceeded` carries
  ``timeout_code``. No signal is used (the pipeline holds thread locks and may
  run in a non-main thread, where ``SIGALRM`` does not work) and the main
  process is never interrupted in the middle of a SymPy cache update. Where
  ``fork`` is unavailable a daemon thread is joined with the same limit (the
  verdict is bounded; the abandoned computation cannot be killed there).

The callable's result is returned unchanged, so a run that finishes inside the
bound is exactly what the unbounded call would have returned; the bound can
only turn "no answer yet" into a refusal, never into an acceptance. The result
must be picklable (strings, numbers, SymPy expressions).

A wall-clock limit is not a function of the input alone: a run close to the
limit could be refused on a slow node and accepted on a fast one. The default
is therefore far above what every supported family needs (the slowest
comparison on the shipped example specs takes seconds), and the size gate is
the deterministic part.
"""
from __future__ import annotations

import multiprocessing
import os
import threading
import warnings
from typing import Any, Callable, Iterable

import sympy as sp

#: Wall-clock limit for one bounded symbolic step.
TIMEOUT_SECONDS = 120.0
TIMEOUT_ENV = "AUTOEIF_SYMBOLIC_TIMEOUT_SECONDS"
#: Deterministic size gate on the SymPy inputs of one bounded step (``count_ops``).
MAX_INPUT_OPS = 100_000


class SymbolicBoundExceeded(Exception):
    """A bounded symbolic step hit its size gate or its wall-clock limit.

    ``code`` is a stable upper-case slug for the refusal record; ``summary`` is
    a candidate-free sentence (the message may quote nothing of the candidate).
    """

    def __init__(self, code: str, summary: str):
        super().__init__(f"{summary} [{code}]")
        self.code = code
        self.summary = summary


class SymbolicWorkerError(RuntimeError):
    """The bounded step raised inside the worker (type and message preserved)."""


def timeout_seconds() -> float:
    raw = os.environ.get(TIMEOUT_ENV, "")
    try:
        value = float(raw)
    except ValueError:
        return float(TIMEOUT_SECONDS)
    return value if value > 0 else float(TIMEOUT_SECONDS)


def ops(exprs: Iterable[Any]) -> int:
    """Total SymPy operation count of the given expressions."""
    return sum(int(sp.count_ops(e)) for e in exprs if isinstance(e, sp.Basic))


def _child(conn: Any, fn: Callable[[], Any]) -> None:
    try:
        try:
            payload: Any = ("ok", fn())
            conn.send(payload)
        except BaseException as exc:  # reported to the parent, never swallowed
            conn.send(("err", type(exc).__name__, str(exc)[:500]))
    finally:
        conn.close()


def _forked(fn: Callable[[], Any], seconds: float) -> tuple:
    ctx = multiprocessing.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(send, fn), daemon=True)
    with warnings.catch_warnings():
        # Python 3.12 warns when forking while other threads exist; the child
        # runs one pure SymPy call and touches none of their locks.
        warnings.simplefilter("ignore", DeprecationWarning)
        proc.start()
    send.close()
    try:
        if recv.poll(seconds):
            try:
                return recv.recv()
            except EOFError:
                return ("err", "WorkerDied", "the symbolic worker exited without a result")
        return ("timeout",)
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join()
        recv.close()


def _threaded(fn: Callable[[], Any], seconds: float) -> tuple:
    box: list = []

    def target() -> None:
        try:
            box.append(("ok", fn()))
        except BaseException as exc:
            box.append(("err", type(exc).__name__, str(exc)[:500]))

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    return box[0] if box else ("timeout",)


def run_bounded(fn: Callable[[], Any], *, size: int, what: str, timeout_code: str,
                size_code: str, seconds: float | None = None) -> Any:
    """``fn()`` under the size gate and the wall-clock limit; see the module docstring.

    ``size`` is the SymPy operation count of the inputs (:func:`ops`); ``what``
    names the step in the refusal summary. Raises :class:`SymbolicBoundExceeded`
    (gate or limit) or :class:`SymbolicWorkerError` (the step itself raised).
    """
    if size > MAX_INPUT_OPS:
        raise SymbolicBoundExceeded(
            size_code, f"{what}: the expressions are larger than AutoEIF's symbolic "
                       f"size limit ({MAX_INPUT_OPS} operations), so the comparison is refused")
    limit = timeout_seconds() if seconds is None else float(seconds)
    try:
        multiprocessing.get_context("fork")
    except ValueError:  # no "fork" start method on this platform
        outcome = _threaded(fn, limit)
    else:
        outcome = _forked(fn, limit)
    if outcome[0] == "ok":
        return outcome[1]
    if outcome[0] == "timeout":
        raise SymbolicBoundExceeded(
            timeout_code, f"{what}: the symbolic comparison did not finish within "
                          f"{limit:g} s, so it is refused (not shown equal)")
    raise SymbolicWorkerError(f"{outcome[1]}: {outcome[2]}")
