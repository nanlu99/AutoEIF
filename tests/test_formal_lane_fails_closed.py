"""A formal lane that cannot run the kernel must refuse, not report green.

Ordinary benchmark execution never attempts formal verification: every one of
the 40 measured rows reports ``formal_status = NOT_ATTEMPTED``. A separate
pinned-Lean lane is therefore the only way the corpus could ever produce
certificates, and the dangerous failure mode is obvious once stated -- a formal
job that finds no compiler, skips every case and exits 0 is indistinguishable
from one that proved everything.

``formal_preflight`` refuses a formal job that finds no compiler, for the same
reason, and these tests pin that it fails closed on every unavailable input
rather than on only the obvious one.

The lane is checked in both directions with the REAL configuration class:
a controlled missing environment must refuse (and write no shard), and a
configured pinned environment must report READY. The latter is gated like every
other Lean-backed test: it is skipped on a host without the pinned
inputs, and a hard requirement under ``AUTOEIF_REQUIRE_LEAN=1``, which the
pinned formal gate sets. Whether the host running the suite has Lean is not
asserted: that describes one shell's PATH, not the project's capability.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_literature_eif_benchmarks as runner  # noqa: E402


class FakeConfig:
    def __init__(self, available=True, source_status="matches_requested"):
        self._available = available
        self._source_status = source_status
        self.lean_exe = "/nonexistent/lean"

    def available(self):
        return self._available

    def describe(self):
        return {"statlean_source_status": self._source_status,
                "compiled_dependencies_authenticated": False}

    def lean_path(self):
        return []


class FakeContainment:
    def __init__(self, available, reason=""):
        self.available = available
        self.reason = reason


@pytest.fixture
def patched(monkeypatch):
    """Install fakes for the three external checks the preflight consults."""
    import autoeif.formal.config as cfg
    import autoeif.formal.containment as cont
    import autoeif.formal.runner as frun

    state = {"config": FakeConfig(), "toolchain_error": "",
             "containment": FakeContainment(True)}
    monkeypatch.setattr(cfg, "DEFAULT_CONFIG", state["config"], raising=False)
    monkeypatch.setattr(cont, "lean_ro_paths", lambda *a, **k: [], raising=False)
    monkeypatch.setattr(cont, "probe", lambda *a, **k: state["containment"],
                        raising=False)
    monkeypatch.setattr(frun, "toolchain_matches",
                        lambda *a, **k: state["toolchain_error"], raising=False)
    return state


def test_a_ready_environment_reports_ready(patched):
    status, _, reason = runner.formal_preflight()
    assert status == runner.FORMAL_LANE_READY
    assert reason == ""


def test_no_available_lean_environment_refuses(patched):
    patched["config"] = FakeConfig(available=False)
    import autoeif.formal.config as cfg
    cfg.DEFAULT_CONFIG = patched["config"]
    status, _, reason = runner.formal_preflight()
    assert status == runner.FORMAL_LANE_UNAVAILABLE
    assert "AUTOEIF_LEAN_BIN" in reason


def test_a_drifted_statlean_source_refuses(patched):
    patched["config"] = FakeConfig(source_status="unmeasured")
    import autoeif.formal.config as cfg
    cfg.DEFAULT_CONFIG = patched["config"]
    status, _, reason = runner.formal_preflight()
    assert status == runner.FORMAL_LANE_UNAVAILABLE
    assert "matches_requested" in reason


def test_a_toolchain_mismatch_refuses(patched):
    patched["toolchain_error"] = "lean 4.28.0 != pinned v4.29.1"
    status, _, reason = runner.formal_preflight()
    assert status == runner.FORMAL_LANE_UNAVAILABLE
    assert "4.28.0" in reason


def test_lost_containment_refuses(patched):
    patched["containment"] = FakeContainment(False, "sandbox unavailable")
    status, _, reason = runner.formal_preflight()
    assert status == runner.FORMAL_LANE_UNAVAILABLE
    assert "containment" in reason


def test_the_refusal_is_infrastructure_not_a_mathematical_verdict(patched):
    """A missing compiler says nothing about any case, and the lane's exit
    status must not let a reader infer otherwise."""
    assert runner.EXIT_INFRASTRUCTURE == 2
    assert runner.EXIT_SCIENTIFIC != runner.EXIT_INFRASTRUCTURE


# --------------------------------------- real configuration, both directions


@pytest.fixture
def missing_lean(monkeypatch, tmp_path):
    """A REAL ``LeanConfig`` resolved against inputs that do not exist."""
    import autoeif.formal.config as cfg

    absent = tmp_path / "no-lean-here"
    for name in ("AUTOEIF_LEAN_BIN", "AUTOEIF_LEAN_PREBUILT",
                 "AUTOEIF_STATLEAN_SRC", "AUTOEIF_LEAN_LOCAL_BUILD"):
        monkeypatch.setenv(name, str(absent))
    config = cfg.LeanConfig()
    monkeypatch.setattr(cfg, "DEFAULT_CONFIG", config)
    return config


def test_a_missing_environment_refuses_with_the_real_configuration(missing_lean):
    assert not missing_lean.available()
    status, _, reason = runner.formal_preflight()
    assert status == runner.FORMAL_LANE_UNAVAILABLE
    assert "AUTOEIF_LEAN_BIN" in reason


def test_the_formal_cli_refuses_before_measuring_anything(missing_lean, monkeypatch,
                                                          tmp_path):
    """The command a gate would run: exit 2, and no shard that a later merge
    could mistake for a formal measurement."""
    shard = tmp_path / "A02_mean.json"
    called = []
    monkeypatch.setattr(runner, "run_one", lambda *a, **k: called.append(a) or 0)
    monkeypatch.setattr(sys, "argv", ["run", "--formal", "--only", "A02_mean",
                                      "--shard-out", str(shard)])
    assert runner.main() == runner.EXIT_INFRASTRUCTURE
    assert not called
    assert not shard.exists()


def test_a_ready_lane_measures_in_formal_mode(patched, monkeypatch, tmp_path):
    """READY is not the end of the lane: the case must be measured WITH Lean."""
    seen = {}

    def fake_run_one(bid, out, gate=False, formal=False):
        seen.update(bid=bid, out=out, formal=formal)
        return 0

    monkeypatch.setattr(runner, "run_one", fake_run_one)
    monkeypatch.setattr(sys, "argv", ["run", "--formal", "--only", "A02_mean",
                                      "--shard-out", str(tmp_path / "x.json")])
    assert runner.main() == runner.EXIT_OK
    assert seen == {"bid": "A02_mean", "out": tmp_path / "x.json", "formal": True}


from autoeif.formal.config import DEFAULT_CONFIG as _PINNED  # noqa: E402

lean_available = pytest.mark.skipif(
    not _PINNED.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


@lean_available
def test_a_configured_pinned_environment_is_ready():
    status, description, reason = runner.formal_preflight()
    assert status == runner.FORMAL_LANE_READY, reason
    assert description["statlean_source_status"] == "matches_requested"
    assert description["compiled_dependencies_authenticated"] is False


@lean_available
def test_the_formal_lane_certifies_the_mean_through_the_benchmark(tmp_path):
    """Positive control for the whole lane: A02 through the public typed
    surface, with Lean, produces a bound certificate recorded in its shard."""
    shard = tmp_path / "A02_mean.json"
    assert runner.run_one("A02_mean", shard, gate=True, formal=True) == 0
    row = json.loads(shard.read_text())
    assert row["lane"] == "formal"
    assert row["formal_status"] == "FORMALLY_VERIFIED", row["formal"]
    formal = row["formal"]
    assert formal["route"] == "representer_full_tangent"
    assert formal["certified_eif_relative_to_compiled_derivative"] is True
    assert formal["candidate_bound"] is True
    assert formal["lean"]["axioms"] == ["propext", "Classical.choice", "Quot.sound"]
    assert formal["candidate_sha"] and formal["candidate_sha"] in Path(
        formal["lean"]["artifact_path"]).read_text()
