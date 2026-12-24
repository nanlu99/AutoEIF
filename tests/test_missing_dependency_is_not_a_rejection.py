"""A Lean dependency this host cannot supply is not a Lean kernel saying no.

The sibling of `tests/test_timeout_is_not_rejection.py`, for the second guise
of the same category error. The sibling file separates "the run did not finish"
from "the proof was refused"; this file separates "the run never started, because the
library the statement is built from is not here".

The case it covers: a certificate whose statement uses identifiers
(`MARResponseKernel`, `marObsMeasure`, `marObservedTangent` from
`Examples/MARMean/Tangent`) that an older prebuilt StatLean tree does not define.
The certificate's single import `…MARMean.EIF` still resolves there, so the
kernel's first error would land at the theorem statement and look like a rejected
proof. The same certificate verifies with the pinned oleans on the search path.

A missing dependency is never reported as `FORMALLY_VERIFIED`, and a genuine
kernel rejection is unchanged; the assertions below check both.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from autoeif import bundle
from autoeif.formal.config import VERIFIED_IDENTICAL_MODULES, LeanConfig
from autoeif.formal.routes import ALL_ROUTES, GeneratedArtifact, Route
from autoeif.formal.runner import (
    MISSING_MODULE_MARK,
    LeanResult,
    audited_statlean_modules,
    check_artifact,
    classify_lean_failure,
    missing_statlean_modules,
    module_olean_relpath,
    unaudited_statlean_imports,
    unresolved_statlean_modules,
)
from autoeif.numeric import NumericalResult
from autoeif.pipeline import PipelineResult, Verdict, _adjudicate, run
from autoeif.spec import ProblemSpec

CORE_EIF = "StatLean.AsymptoticStatistics.Core.EIF"
MAR_EIF = "StatLean.AsymptoticStatistics.Examples.MARMean.EIF"
MAR_TANGENT = "StatLean.AsymptoticStatistics.Examples.MARMean.Tangent"
MAR_MODEL = "StatLean.AsymptoticStatistics.Examples.MARMean.Model"
NOWHERE = "StatLean.AsymptoticStatistics.Examples.NoSuchExample.Nowhere"

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


# ---------------------------------------------------------------------------
# A synthetic olean tree, so none of this depends on what is installed here
# ---------------------------------------------------------------------------
def _fake_tree(tmp_path: Path, monkeypatch, *, prebuilt=(), local=()) -> LeanConfig:
    """A real `LeanConfig` over a fabricated search path.

    `prebuilt` lands in the shared tree (the one `cmp_core.sh` has measured to
    have drifted outside the audited Core set); `local` lands in the pin-built
    root that `lean/scripts/build_pinned.sh` writes. The distinction is the
    whole point — an olean of the right NAME in the wrong tree is what made the
    failure look mathematical.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "lean").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    prebuilt_root = tmp_path / "prebuilt"
    shared_lib = prebuilt_root / ".lake" / "build" / "lib" / "lean"
    shared_lib.mkdir(parents=True, exist_ok=True)
    local_lib = tmp_path / "localbuild"
    local_lib.mkdir(parents=True, exist_ok=True)

    for root, mods in ((shared_lib, prebuilt), (local_lib, local)):
        for m in mods:
            p = root / module_olean_relpath(m)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"olean")

    monkeypatch.setenv("AUTOEIF_LEAN_LOCAL_BUILD", str(local_lib))
    return LeanConfig(lean_bin=bin_dir, prebuilt_root=prebuilt_root,
                      statlean_src=tmp_path / "src")


# ---------------------------------------------------------------------------
# (a) the predicate: which modules can this host actually supply
# ---------------------------------------------------------------------------
def test_a_module_name_maps_to_the_path_lean_looks_for():
    assert module_olean_relpath(CORE_EIF) == Path(
        "StatLean/AsymptoticStatistics/Core/EIF.olean")


def test_an_empty_module_name_is_refused_rather_than_resolved():
    with pytest.raises(ValueError):
        module_olean_relpath("")


def test_an_audited_core_module_in_the_shared_tree_resolves(tmp_path, monkeypatch):
    """The common case, and it must stay silent: nothing new fires here."""
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF])
    assert unresolved_statlean_modules([CORE_EIF], cfg) == []
    assert missing_statlean_modules([CORE_EIF], cfg) == []


def test_a_module_no_root_supplies_is_reported_absent(tmp_path, monkeypatch):
    """`…MARMean.Tangent` on the shared tree: there is no such olean at all."""
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF, MAR_EIF])
    unresolved = dict(unresolved_statlean_modules([MAR_TANGENT], cfg))
    assert MAR_TANGENT in unresolved
    assert "no olean" in unresolved[MAR_TANGENT]


def test_an_unaudited_module_present_only_in_the_shared_tree_is_reported(
        tmp_path, monkeypatch):
    """The subtle half, and the one that produced a line-156 kernel error.

    `…MARMean.EIF` EXISTS in the shared tree. The import resolves, the compile
    starts, and Lean is happy until the statement names an identifier the older
    revision does not have. `cmp_core.sh` has measured that this module differs
    from the pin, so resolving it there is not resolving it against the pin.
    """
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[MAR_EIF])
    unresolved = dict(unresolved_statlean_modules([MAR_EIF], cfg))
    assert MAR_EIF in unresolved
    assert "NOT audited" in unresolved[MAR_EIF]


def test_the_pin_built_root_satisfies_an_unaudited_module(tmp_path, monkeypatch):
    """`build_pinned.sh` is the remedy, so having run it must clear the report.

    The pin-built root satisfies the module, so a run with it reports no missing
    dependency.
    """
    cfg = _fake_tree(tmp_path, monkeypatch,
                     prebuilt=[MAR_EIF], local=[MAR_EIF, MAR_TANGENT])
    assert unresolved_statlean_modules([MAR_EIF, MAR_TANGENT], cfg) == []


def test_the_report_is_ordered_and_deduplicated(tmp_path, monkeypatch):
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF])
    got = missing_statlean_modules([MAR_TANGENT, NOWHERE, MAR_TANGENT], cfg)
    assert got == [MAR_TANGENT, NOWHERE]


# ---------------------------------------------------------------------------
# (b) the routes declare what their statements are built from
# ---------------------------------------------------------------------------
def test_every_registered_route_declares_its_statlean_modules():
    for route in ALL_ROUTES:
        mods = route.required_statlean_modules
        assert mods, f"{route.name} declares no StatLean modules"
        for m in mods:
            assert m.startswith("StatLean."), (route.name, m)


def test_the_mar_adapter_declares_the_module_the_drift_removed():
    """The certificate has one import line, `…MARMean.EIF`, which resolves on an older
    tree; `Tangent` is where `MARResponseKernel` lives, so the module must be
    declared as well as the import.
    """
    route = next(r for r in ALL_ROUTES if r.name == "mar_mean_library_adapter")
    assert MAR_TANGENT in route.required_statlean_modules
    assert MAR_EIF in route.required_statlean_modules


def test_the_schema_routes_need_only_the_audited_core_module():
    """`representer_full_tangent` and friends are proved from AutoEIF's own
    schemas, which is exactly why the arm0 and ATE routes need no extra module."""
    audited = audited_statlean_modules()
    for name in ("representer_full_tangent", "fixed_reference_selected_mean",
                 "nuisance_representer_full_tangent", "contrast_of_arms"):
        route = next(r for r in ALL_ROUTES if r.name == name)
        assert set(route.required_statlean_modules) <= audited, route.name


def test_the_audited_set_is_the_one_config_records():
    """The runner's translation of `VERIFIED_IDENTICAL_MODULES`, not a copy."""
    assert len(audited_statlean_modules()) == len(VERIFIED_IDENTICAL_MODULES)
    assert CORE_EIF in audited_statlean_modules()


def test_the_bundle_predicate_is_the_runner_predicate():
    """One definition of "this import needs the pinned build", not two.

    `bundle._needs_pinned_build` delegates to the runner predicate, so a bundle
    and a run cannot disagree.
    """
    src = f"import {CORE_EIF}\nimport {MAR_EIF}\nimport Mathlib.Order.Basic\n"
    assert bundle._needs_pinned_build(src) == [MAR_EIF]
    assert unaudited_statlean_imports(src) == [MAR_EIF]


# ---------------------------------------------------------------------------
# (c) the runner refuses BEFORE compiling, and says what is missing
# ---------------------------------------------------------------------------
def _no_toolchain_probe(monkeypatch):
    """Isolate the module gate from `lean --version`.

    The fake tree's `lean` is a shell stub, so asking it its version would
    answer a different question than the one under test. Nothing else about
    `check_artifact` is stubbed — in particular the gate below is the real one.
    """
    monkeypatch.setattr("autoeif.formal.runner.toolchain_matches",
                        lambda *a, **k: None)


def test_the_runner_refuses_before_compiling_and_names_the_module(
        tmp_path, monkeypatch):
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF, MAR_EIF])
    _no_toolchain_probe(monkeypatch)
    res = check_artifact(f"import {CORE_EIF}\ntheorem cert : True := trivial\n",
                         "cert", tmp_path / "out" / "c.lean", config=cfg,
                         required_modules=(CORE_EIF, MAR_TANGENT))
    assert res.status == "UNAVAILABLE", res.to_dict()
    assert res.missing_modules == [MAR_TANGENT]
    assert MAR_TANGENT in res.reason
    assert MISSING_MODULE_MARK in res.reason
    assert "build_pinned.sh" in res.reason
    # It never ran, so there is no kernel opinion to report either way.
    assert res.returncode is None
    assert res.axioms == []
    assert not res.ok


def test_a_missing_dependency_is_never_a_proof_failure(tmp_path, monkeypatch):
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF])
    _no_toolchain_probe(monkeypatch)
    res = check_artifact(f"import {CORE_EIF}\ntheorem cert : True := trivial\n",
                         "cert", tmp_path / "out" / "c.lean", config=cfg,
                         required_modules=(NOWHERE,))
    assert res.status not in ("PROOF_FAILED", "REJECTED", "VERIFIED")
    assert classify_lean_failure(res) == "ENVIRONMENT"
    assert "does not check" not in res.reason


def test_the_certificate_is_still_hashed_so_the_run_is_identifiable(
        tmp_path, monkeypatch):
    """Comparing certificate BYTES across runs separates a dependency difference from
    a codegen change, so a refusal must still record the hash.
    """
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF])
    _no_toolchain_probe(monkeypatch)
    res = check_artifact(f"import {CORE_EIF}\ntheorem cert : True := trivial\n",
                         "cert", tmp_path / "out" / "c.lean", config=cfg,
                         required_modules=(NOWHERE,))
    assert len(res.certificate_sha) == 64
    assert Path(res.artifact_path).is_file()


def test_an_undeclared_unaudited_import_is_caught_by_the_backstop(
        tmp_path, monkeypatch):
    """A route that forgets to declare is still caught, from the source text."""
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF, MAR_EIF])
    _no_toolchain_probe(monkeypatch)
    res = check_artifact(f"import {MAR_EIF}\ntheorem cert : True := trivial\n",
                         "cert", tmp_path / "out" / "c.lean", config=cfg,
                         required_modules=())
    assert res.status == "UNAVAILABLE"
    assert res.missing_modules == [MAR_EIF]


def test_a_resolvable_route_is_unaffected(tmp_path, monkeypatch):
    """The gate must not fire when the host CAN supply what is declared.

    Checked at the gate rather than through a compile, because a fake `lean`
    would answer a question this test is not asking. The compile path itself is
    exercised by `tests/test_ate.py` and `tests/test_hand_proofs.py`.
    """
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF],
                     local=[MAR_EIF, MAR_TANGENT, MAR_MODEL])
    route = next(r for r in ALL_ROUTES if r.name == "mar_mean_library_adapter")
    assert unresolved_statlean_modules(route.required_statlean_modules, cfg) == []
    other = next(r for r in ALL_ROUTES if r.name == "representer_full_tangent")
    assert unresolved_statlean_modules(other.required_statlean_modules, cfg) == []


# ---------------------------------------------------------------------------
# (d) the pipeline: the verdict, the reason, and who does NOT get consulted
# ---------------------------------------------------------------------------
class _SyntheticRoute(Route):
    """A route naming a module that does not exist anywhere.

    Deliberately not one of the registered routes: this pins the MECHANISM,
    independently of whether any real route happens to need a drifted module
    today.
    """

    name = "synthetic_missing_dependency"
    description = "test double"
    proof_latex = "test double"
    required_statlean_modules = (NOWHERE,)

    def __init__(self):
        self.explained = 0

    def applies(self, spec, candidate):
        return True

    def generate(self, spec, candidate):
        return GeneratedArtifact(
            route=self.name,
            source=f"import {CORE_EIF}\ntheorem cert : True := trivial\n",
            theorem_name="cert", module_name="Synthetic",
            assumptions=(), candidate_sha="0" * 64)

    def explain_proof_failure(self, spec, candidate):
        self.explained += 1
        return "the candidate is probably wrong"


def _spec() -> ProblemSpec:
    s = ProblemSpec.from_dict(MEAN_SPEC)
    s.validate()
    return s


def test_a_route_whose_dependency_is_absent_never_reports_a_proof_failure(
        tmp_path, monkeypatch):
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF])
    _no_toolchain_probe(monkeypatch)
    route = _SyntheticRoute()
    monkeypatch.setattr("autoeif.pipeline.select_route", lambda s, c: route)

    out = run(_spec(), artifact_dir=tmp_path / "art", lean_config=cfg,
              skip_continuous=True)

    assert out.verdict != Verdict.FORMAL_PROOF_FAILED
    assert out.verdict != Verdict.FORMALLY_VERIFIED
    assert out.formal.status == "UNAVAILABLE"
    assert out.formal.missing_modules == [NOWHERE]
    # The module is NAMED where a reader will meet it, not only in the JSON.
    joined = " ".join(out.warnings)
    assert NOWHERE in joined
    assert "NEVER COMPILED" in joined
    assert "not a rejection of the candidate" in joined


def test_the_route_is_not_asked_to_explain_a_proof_nothing_rejected(
        tmp_path, monkeypatch):
    """A confident paragraph about a candidate that nothing objected to."""
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF])
    _no_toolchain_probe(monkeypatch)
    route = _SyntheticRoute()
    monkeypatch.setattr("autoeif.pipeline.select_route", lambda s, c: route)

    out = run(_spec(), artifact_dir=tmp_path / "art", lean_config=cfg,
              skip_continuous=True)

    assert route.explained == 0
    assert not any("proof-failure diagnostic" in w for w in out.warnings)


def test_a_genuine_kernel_rejection_still_reaches_the_route_and_the_verdict(
        tmp_path, monkeypatch):
    """The control. Nothing above may soften a run the kernel actually refused."""
    cfg = _fake_tree(tmp_path, monkeypatch, prebuilt=[CORE_EIF])
    route = _SyntheticRoute()
    monkeypatch.setattr("autoeif.pipeline.select_route", lambda s, c: route)
    monkeypatch.setattr(
        "autoeif.pipeline.check_artifact",
        lambda *a, **k: LeanResult(
            status="PROOF_FAILED", theorem="cert", returncode=1,
            reason="theorem depends on sorryAx — it is not proved"))

    out = run(_spec(), artifact_dir=tmp_path / "art", lean_config=cfg,
              skip_continuous=True)

    assert out.verdict == Verdict.FORMAL_PROOF_FAILED
    assert route.explained == 1
    assert any("proof-failure diagnostic" in w for w in out.warnings)


# ---------------------------------------------------------------------------
# (e) adjudication, in isolation from any route
# ---------------------------------------------------------------------------
def _result(formal: LeanResult, *, numerical=None) -> PipelineResult:
    out = PipelineResult(spec=_spec(), verdict="", formal=formal,
                         route="demo_route")
    out.numerical = numerical if numerical is not None else NumericalResult(
        status="PASS", paths=("point_mass",), laws=("two_point",),
        n_directions=4)
    out.candidate_latex = r"Y - \psi"
    out.candidate_ir = "(sub Y psi)"
    out.candidate_sha = "0" * 64
    return out


def _missing() -> LeanResult:
    return LeanResult(status="UNAVAILABLE", theorem="cert",
                      missing_modules=[MAR_TANGENT],
                      reason=f"... {MAR_TANGENT} ... [{MISSING_MODULE_MARK}]")


def test_the_missing_dependency_state_is_never_a_pass():
    out = _result(_missing())
    out.verdict = _adjudicate(out)
    assert out.verdict != Verdict.FORMALLY_VERIFIED
    assert out.verdict != Verdict.FORMAL_PROOF_FAILED
    assert out.verdict in (Verdict.NUMERICALLY_VERIFIED_ONLY,
                           Verdict.FORMAL_VERIFICATION_UNSUPPORTED)


def test_without_numerical_evidence_it_is_unsupported_not_verified():
    out = _result(_missing(), numerical=NumericalResult(
        status="SKIP", paths=(), laws=(), n_directions=0))
    out.verdict = _adjudicate(out)
    assert out.verdict == Verdict.FORMAL_VERIFICATION_UNSUPPORTED


def test_a_numerical_refutation_still_wins_over_a_missing_dependency():
    """A missing library must not be allowed to mask a candidate that is wrong."""
    out = _result(_missing(), numerical=NumericalResult(
        status="FAIL", paths=("point_mass",), laws=("two_point",),
        n_directions=4))
    out.verdict = _adjudicate(out)
    assert out.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED
