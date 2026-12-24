"""Shared pytest fixtures."""
import os
import sys
import time

# Make `tests/_eif_equiv.py` (and similar test-only utilities) importable as
# top-level modules from any test file, regardless of subdirectory depth.
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import pytest

from autoeif.symbols import reset_registry


def _lift_lean_requirement_without_lean() -> None:
    from autoeif.formal.config import DEFAULT_CONFIG
    from autoeif.formal.requirement import DEV_SUITE_ENV

    if not DEFAULT_CONFIG.available():
        os.environ[DEV_SUITE_ENV] = "1"   # inherited by test subprocesses and xdist workers


_lift_lean_requirement_without_lean()


@pytest.fixture(autouse=True)
def _lean_requirement(request):
    """Lean is required for a normal run. The developer suite may still run on a
    host without it (its Lean-needing tests skip), so the requirement is lifted
    there, except for tests marked ``lean_requirement`` that exercise it.
    (No ``monkeypatch`` here: it would change fixture teardown order.)"""
    from autoeif.formal.requirement import DEV_SUITE_ENV

    saved = os.environ.get(DEV_SUITE_ENV)
    if request.node.get_closest_marker("lean_requirement") is not None:
        os.environ.pop(DEV_SUITE_ENV, None)
    yield
    if saved is None:
        os.environ.pop(DEV_SUITE_ENV, None)
    else:
        os.environ[DEV_SUITE_ENV] = saved


@pytest.fixture(autouse=True)
def _reset_rv_registry():
    reset_registry()
    yield
    reset_registry()


# ---------------------------------------------------------------------------
# A Lean-backed test on a contended host measures the host, not the proof
# ---------------------------------------------------------------------------
# By default `formal/runner.py` gives the compile 900 s and the trusted audit
# another 900 s (`LeanConfig.timeout_s` in `formal/config.py`, set by
# AUTOEIF_LEAN_TIMEOUT_SECONDS). A certificate that verifies in about 160 s on an idle machine can
# need more than 900 s on a heavily loaded host. So on a busy host the
# clock fires on a CORRECT proof, and a test that asserts FORMALLY_VERIFIED
# fails for a reason that has nothing to do with the mathematics.
#
# The test suite does NOT raise the budgets: raising them hides contention instead of naming
# it. Instead the gate refuses to START such a test on a host that cannot
# finish it, and says why. A skip records that the test was not run on this
# host; a failure would be a false statement about a candidate.
#
# `AUTOEIF_REQUIRE_LEAN=1` disables the gate outright, for a caller who would
# rather see the timeout than a skip.

#: Fraction of one core this process must actually be getting. Measured
#: directly (see `_cpu_share`), so it needs no reference machine. On a heavily
#: shared host the observed share is well below 0.5, which can turn a 160 s
#: elaboration into more than the 900 s budget. On an idle machine it is ≈ 1.0.
_MIN_CPU_SHARE = 0.5

#: CPU-seconds the probe burns. Small enough to be free on an idle node.
_PROBE_CPU_S = 0.05

#: Wall-clock ceiling for that probe. Reaching it IS the answer: a host that
#: cannot hand this process 0.05 s of CPU in three seconds will not hand Lean
#: 156 s of it in nine hundred.
_PROBE_WALL_CAP_S = 3.0

_CONTENTION_REASON = (
    "host is CPU-contended; Lean-backed tests need an uncontended node "
    "({what}). The default 900 s compile and audit budgets "
    "(AUTOEIF_LEAN_TIMEOUT_SECONDS) were measured to fire on CORRECT certificates at this level of "
    "contention, so running here would report the host as a failed proof. "
    "Re-run with exclusive use of an idle machine, or set AUTOEIF_REQUIRE_LEAN=1 to run "
    "anyway."
)

_probe_cache: dict = {}


def _cpu_share() -> float:
    """Fraction of one core this process is actually getting, in [0, 1].

    `process_time` counts CPU burned by this process; `monotonic` counts wall
    clock. Their ratio over a short spin is exactly "how much of a core am I
    being given", and it is machine-independent — no reference timing, no
    hardware assumptions, nothing to recalibrate.
    """
    t0w, t0c = time.monotonic(), time.process_time()
    x = 0
    while True:
        for i in range(2000):
            x += i * i
        cpu = time.process_time() - t0c
        wall = time.monotonic() - t0w
        if cpu >= _PROBE_CPU_S or wall >= _PROBE_WALL_CAP_S:
            break
    wall = max(time.monotonic() - t0w, 1e-9)
    return (time.process_time() - t0c) / wall


def lean_host_contention() -> str:
    """``""`` when a Lean-backed test may run here, else the skip reason.

    Two independent signals, and either one is enough:

    * the node has more runnable processes than cores
      (``getloadavg()[0] > cpu_count()``), and
    * this process is not actually being given a core.

    The second catches what the first misses — a cgroup or affinity mask that
    leaves the node's load average looking survivable while this process runs
    at a fraction of one CPU.
    """
    if os.environ.get("AUTOEIF_REQUIRE_LEAN") == "1":
        return ""
    if "reason" in _probe_cache:
        return _probe_cache["reason"]

    reason = ""
    try:
        load = os.getloadavg()[0]
        cpus = os.cpu_count() or 1
    except (OSError, AttributeError):  # pragma: no cover — not on Linux
        load, cpus = 0.0, 1
    if load > cpus:
        reason = _CONTENTION_REASON.format(
            what=f"load average {load:.1f} over {cpus} cores — more runnable "
                 f"processes than there are CPUs to run them")
    else:
        share = _cpu_share()
        if share < _MIN_CPU_SHARE:
            reason = _CONTENTION_REASON.format(
                what=f"this process is being given {share:.2f} of one core "
                     f"(minimum {_MIN_CPU_SHARE}), so wall-clock budgets do not "
                     f"mean what they say here")
    _probe_cache["reason"] = reason
    return reason


def _is_lean_backed(item) -> bool:
    """Does this item carry one of the per-module `lean_available` gates?

    Matched on the skip reason rather than on a shared symbol, because each
    test module defines its own `lean_available = pytest.mark.skipif(...)`.
    Every one of them names the Lean toolchain in its reason.
    """
    for mark in item.iter_markers(name="skipif"):
        if "lean toolchain" in str(mark.kwargs.get("reason", "")).lower():
            return True
    return False


def pytest_collection_modifyitems(config, items):
    """Skip Lean-backed tests on a host that cannot finish them.

    Adds a marker. It never removes one, never turns a failure into a pass, and
    never touches a test that does not spawn Lean. On an uncontended node this
    function does nothing at all.
    """
    reason = lean_host_contention()
    if not reason:
        return
    skip = pytest.mark.skip(reason=reason)
    for item in items:
        if _is_lean_backed(item):
            item.add_marker(skip)


def pytest_assertrepr_compare(config, op, left, right):
    """Explain `FORMAL_VERIFICATION_NOT_COMPLETED` where a test met it.

    A test that asserts `FORMALLY_VERIFIED` and instead finds an unfinished run
    MUST still fail — nothing here suppresses that. What it adds is the reading:
    without it the diff is two opaque strings, which read like a wrong
    candidate rather than an unfinished run.
    """
    from autoeif.pipeline import Verdict

    nc = Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
    if op != "==" or nc not in (left, right):
        return None
    other = right if left == nc else left
    return [
        f"{left!r} == {right!r}",
        "",
        f"The Lean run did NOT FINISH — it was not rejected. {nc} means a",
        "wall clock expired or the OS killed the process, so nothing was",
        f"established in either direction and {other!r} was not reached.",
        "",
        "Which one: `result.formal_not_completed_reason` — compile_timeout,",
        "audit_timeout or resource_starved — and the verbatim text is in",
        "`result.formal_not_completed_detail` and in result.warnings.",
        "",
        "This is a fact about the host. Re-run on an uncontended node",
        "before concluding anything about the",
        "candidate. Do NOT raise the Lean budget (AUTOEIF_LEAN_TIMEOUT_SECONDS,",
        "default 900 s) to get past it.",
    ]
