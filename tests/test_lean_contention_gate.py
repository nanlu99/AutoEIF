"""The gate that refuses to start a Lean test on a host that cannot finish it.

A SKIP here is a claim about the MACHINE. It must never be able to hide a
failing test, and it must never fire on a node that could have run the work —
so both directions are pinned.
"""
from __future__ import annotations

import pytest

import conftest


def _fresh():
    conftest._probe_cache.clear()


def _no_env(monkeypatch):
    monkeypatch.delenv("AUTOEIF_REQUIRE_LEAN", raising=False)


# ---------------------------------------------------------------------------
# When it must NOT fire
# ---------------------------------------------------------------------------
def test_an_idle_node_is_not_gated(monkeypatch):
    _fresh()
    _no_env(monkeypatch)
    monkeypatch.setattr(conftest.os, "getloadavg", lambda: (8.0, 8.0, 8.0))
    monkeypatch.setattr(conftest.os, "cpu_count", lambda: 112)
    monkeypatch.setattr(conftest, "_cpu_share", lambda: 1.0)
    assert conftest.lean_host_contention() == ""
    _fresh()


def test_an_exclusive_node_running_this_suite_is_not_gated(monkeypatch):
    """Load = cores is a node doing its job, not a node that is oversubscribed.

    The real shape is milder still — a typical test run asks for 16 cores
    on a 112-core node — but the boundary is worth pinning, because a gate that
    trips on a healthy node turns the whole Lean suite into skips and the
    acceptance run into a no-op.
    """
    _fresh()
    _no_env(monkeypatch)
    monkeypatch.setattr(conftest.os, "getloadavg", lambda: (112.0, 0, 0))
    monkeypatch.setattr(conftest.os, "cpu_count", lambda: 112)
    monkeypatch.setattr(conftest, "_cpu_share", lambda: 0.98)
    assert conftest.lean_host_contention() == ""
    _fresh()


def test_the_gate_can_be_switched_off(monkeypatch):
    """A caller who would rather see the timeout than a skip says so."""
    _fresh()
    monkeypatch.setenv("AUTOEIF_REQUIRE_LEAN", "1")
    monkeypatch.setattr(conftest.os, "getloadavg", lambda: (10_000.0, 0, 0))
    monkeypatch.setattr(conftest.os, "cpu_count", lambda: 1)
    assert conftest.lean_host_contention() == ""
    _fresh()


# ---------------------------------------------------------------------------
# When it must fire
# ---------------------------------------------------------------------------
def test_the_measured_login_node_is_gated_with_an_explicit_reason(monkeypatch):
    """Load average 130-180 over 112 cores — a host where a 156 s certificate
    took 931 s against a 900 s budget."""
    _fresh()
    _no_env(monkeypatch)
    monkeypatch.setattr(conftest.os, "getloadavg", lambda: (161.4, 0, 0))
    monkeypatch.setattr(conftest.os, "cpu_count", lambda: 112)
    reason = conftest.lean_host_contention()
    assert reason
    low = reason.lower()
    assert "cpu-contended" in low
    assert "uncontended node" in low
    assert "161" in reason and "112" in reason
    assert "exclusive" in low          # says what to do instead
    assert "autoeif_require_lean" in low  # says how to override
    _fresh()


def test_a_starved_cgroup_is_gated_even_when_the_load_average_looks_fine(
        monkeypatch):
    """The case a load-average test alone cannot see.

    An affinity mask or cgroup can leave this process on a fraction of one core
    while the node-wide load average is under its core count. Measured on a
    heavily shared host: 0.07-0.14 of a core, i.e. a 156 s elaboration would
    need 1100-2200 s against a 900 s budget.
    """
    _fresh()
    _no_env(monkeypatch)
    monkeypatch.setattr(conftest.os, "getloadavg", lambda: (10.0, 0, 0))
    monkeypatch.setattr(conftest.os, "cpu_count", lambda: 112)
    monkeypatch.setattr(conftest, "_cpu_share", lambda: 0.09)
    reason = conftest.lean_host_contention()
    assert "cpu-contended" in reason.lower()
    assert "0.09 of one core" in reason
    _fresh()


def test_the_probe_measures_a_share_and_is_cheap():
    """It must return a real fraction, and it must not cost anything to ask."""
    import time

    t0 = time.monotonic()
    share = conftest._cpu_share()
    elapsed = time.monotonic() - t0
    assert 0.0 < share <= 1.05, share
    assert elapsed <= conftest._PROBE_WALL_CAP_S + 1.0, elapsed


def test_the_answer_is_cached_so_collection_probes_once(monkeypatch):
    _fresh()
    _no_env(monkeypatch)
    calls = []
    monkeypatch.setattr(conftest.os, "getloadavg",
                        lambda: (calls.append(1), (1.0, 0, 0))[1])
    monkeypatch.setattr(conftest.os, "cpu_count", lambda: 112)
    monkeypatch.setattr(conftest, "_cpu_share", lambda: 1.0)
    conftest.lean_host_contention()
    conftest.lean_host_contention()
    conftest.lean_host_contention()
    assert len(calls) == 1
    _fresh()


# ---------------------------------------------------------------------------
# What the gate is allowed to touch
# ---------------------------------------------------------------------------
class _Mark:
    def __init__(self, reason):
        self.kwargs = {"reason": reason}


class _Item:
    def __init__(self, *reasons):
        self._marks = [_Mark(r) for r in reasons]
        self.added = []

    def iter_markers(self, name=None):
        return iter(self._marks)

    def add_marker(self, m):
        self.added.append(m)


def test_it_recognises_every_lean_available_gate_in_the_suite():
    """Matched on the skip reason, because each test module defines its own."""
    for reason in (
        "Lean toolchain / prebuilt StatLean oleans not available here",
        "pinned Lean toolchain not available",
    ):
        assert conftest._is_lean_backed(_Item(reason)), reason


def test_the_reasons_it_matches_are_the_ones_the_suite_actually_uses():
    """Pinned against the source, so a renamed gate cannot silently escape it.

    If a module stops naming the Lean toolchain in its skip reason this test
    fails rather than the gate quietly ceasing to cover it.
    """
    import re
    from pathlib import Path

    tests_dir = Path(__file__).resolve().parent
    found = 0
    pattern = re.compile(
        r"lean_available\s*=\s*pytest\.mark\.skipif\((.*?)\n\)", re.S)
    for path in tests_dir.glob("test_*.py"):
        for block in pattern.findall(path.read_text(encoding="utf-8")):
            found += 1
            m = re.search(r'reason\s*=\s*(".*?"|\'.*?\')', block, re.S)
            assert m, f"{path.name}: lean_available with no reason"
            assert conftest._is_lean_backed(_Item(m.group(1).strip("\"'"))), (
                f"{path.name}: gate would not cover this reason")
    assert found >= 10, f"only found {found} lean_available definitions"


def test_it_leaves_everything_else_alone():
    for reason in (
        "no bwrap/user-namespace boundary on this host",
        "needs pandoc",
        "",
    ):
        assert not conftest._is_lean_backed(_Item(reason)), reason


def test_collection_is_untouched_on_an_uncontended_host(monkeypatch):
    monkeypatch.setattr(conftest, "lean_host_contention", lambda: "")
    items = [_Item("Lean toolchain / prebuilt StatLean oleans not available here")]
    conftest.pytest_collection_modifyitems(None, items)
    assert items[0].added == []


def test_only_lean_items_are_skipped_when_contended(monkeypatch):
    monkeypatch.setattr(conftest, "lean_host_contention", lambda: "busy host")
    lean_item = _Item("Lean toolchain not available")
    other = _Item("needs pandoc")
    conftest.pytest_collection_modifyitems(None, [lean_item, other])
    assert len(lean_item.added) == 1
    assert lean_item.added[0].kwargs["reason"] == "busy host"
    assert other.added == []


def test_the_gate_only_ever_adds_a_skip(monkeypatch):
    """It cannot turn a failure into a pass: `skip` is the only mark it makes."""
    monkeypatch.setattr(conftest, "lean_host_contention", lambda: "busy host")
    item = _Item("Lean toolchain not available")
    conftest.pytest_collection_modifyitems(None, [item])
    assert [m.name for m in item.added] == ["skip"]


# ---------------------------------------------------------------------------
# What a test that expected a proof and met a timeout is told
# ---------------------------------------------------------------------------
def test_the_assertion_explainer_names_the_state_and_where_the_reason_is():
    from autoeif.pipeline import Verdict

    lines = conftest.pytest_assertrepr_compare(
        None, "==", Verdict.FORMAL_VERIFICATION_NOT_COMPLETED,
        Verdict.FORMALLY_VERIFIED)
    assert lines
    text = "\n".join(lines)
    assert "did NOT FINISH" in text
    assert "not rejected" in text
    assert "formal_not_completed_reason" in text
    assert "compile_timeout" in text and "audit_timeout" in text
    assert "resource_starved" in text
    assert "Do NOT raise the Lean budget (AUTOEIF_LEAN_TIMEOUT_SECONDS" in text


def test_the_explainer_stays_out_of_every_other_comparison():
    from autoeif.pipeline import Verdict

    assert conftest.pytest_assertrepr_compare(
        None, "==", Verdict.FORMAL_PROOF_FAILED,
        Verdict.FORMALLY_VERIFIED) is None
    assert conftest.pytest_assertrepr_compare(
        None, "in", Verdict.FORMAL_VERIFICATION_NOT_COMPLETED, ["x"]) is None


def test_the_explainer_does_not_turn_a_failure_into_a_pass():
    """It only supplies a repr. pytest still fails the comparison."""
    from autoeif.pipeline import Verdict

    with pytest.raises(AssertionError):
        assert (Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
                == Verdict.FORMALLY_VERIFIED)
