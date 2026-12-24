"""End to end relative to the bounded-score affine paths (opt-in mode).

The opt-in route ``expression_target_derivative_full_tangent`` ends its headline
in StatLean's own vocabulary: Ψ is pathwise differentiable at P relative to the
bounded-score affine paths ``dP_t = (1 + t g) dP`` (whose scores are dense in
``L²₀(P)``), and the candidate is the efficient influence function of that
derivative. These tests pin, without a Lean toolchain:

* the proof-scope value ``PROVED_BOUNDED_SCORE_PATH_CLASS`` and when it is in
  force, and what ``--require-end-to-end`` accepts;
* the SHAPE of the declared statement: the affine-path derivative is a proved
  conclusion the final clause is derived from, never a hypothesis of it;
* that the default certificates are unchanged by any of this;
* that the two non-vacuity witnesses are assembled from the current generator.

The kernel checks themselves run under ``REQUIRE_LEAN=1`` on a machine with the pinned Lean environment.
"""
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from autoeif import cli, pipeline
from autoeif.formal import routes
from autoeif.formal.bounded_path_contract import (
    SCOPE_VALUE,
    bounded_path_clause,
    bounded_path_statement_violation,
    bridged_statement,
)
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS, LeanResult, _scan_source
from autoeif.formal.scope import (
    BOUNDED_SCORE_PATH_CLASS,
    BOUNDED_SCORE_PATH_CLASS_IN_MODEL,
    ProofScope,
    ScopeError,
)
from autoeif.formal.source_scope import source_scope_contract
from autoeif.pipeline import Verdict
from autoeif.spec import ProblemSpec

REPO = Path(__file__).resolve().parents[1]
SPECS = {
    "mean": "examples/specs/nonparametric_mean.json",
    "variance": "examples/specs/variance.json",
    "ratio_of_means": "examples/specs/ratio_of_means.json",
    "iterated_mean": "examples/specs/iterated_mean.json",
    "mar_mean": "examples/specs/mar_mean_aipw.json",
    "ate": "examples/specs/ate_aipw.json",
    "fixed_reference_selected_mean":
        "examples/specs/fixed_reference_selected_mean_discrete.json",
}
WITNESSES = {"mean": "mean.lean", "ate": "ate.lean"}
DIFFERENTIABLE = ("AsymptoticStatistics.Core.NondominatedPathwise."
                  "NondominatedPathwiseDifferentiableAt")
CONE = "(AutoEIF.BoundedScorePath.boundedScoreCone P)"


def _spec(name):
    return ProblemSpec.from_dict(json.loads((REPO / SPECS[name]).read_text(encoding="utf-8")))


def _generate(monkeypatch, tmp_path, name):
    """The opt-in artifact for one spec, as handed to the runner; no kernel."""
    seen = {}

    def unavailable(source, theorem, path, **kwargs):
        seen.update(source=source, theorem=theorem, **kwargs)
        return LeanResult(status="UNAVAILABLE", theorem=theorem,
                          reason="statement wiring only; no kernel run")

    monkeypatch.setattr(pipeline, "check_artifact", unavailable)
    result = pipeline.run(_spec(name), artifact_dir=tmp_path, skip_continuous=True,
                          prove_target_derivative=True)
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert seen, f"the opt-in artifact for {name} never reached the runner: {result.to_dict()}"
    return result, seen


# ---------------------------------------------------------------------------
# The scope value
# ---------------------------------------------------------------------------
def _bound_scope(**changes):
    base = dict(
        symbolic_derivative_numeric_check="PASS", candidate_representation="PROVED",
        tangent_connection="STRUCTURAL", candidate_membership="PROVED", axiom_audit="PASS",
        functional_derivative_lean=BOUNDED_SCORE_PATH_CLASS, lean_typechecked=True,
        functional_derivative_statement_bound=True, retained_derivative_binding="BOUND")
    base.update(changes)
    return ProofScope(**base)


def test_scope_value_name_is_the_public_one():
    assert SCOPE_VALUE == BOUNDED_SCORE_PATH_CLASS == "PROVED_BOUNDED_SCORE_PATH_CLASS"


def test_bound_scope_is_end_to_end_relative_to_the_path_class_and_says_which():
    scope = _bound_scope()
    assert scope.end_to_end_relative_to_bounded_score_paths
    headline = scope.headline()
    assert "bounded-score affine paths dP_t = (1 + t g) dP" in headline
    assert "dense in L2_0(P)" in headline and "under the certificate's hypotheses" in headline
    for excluded in ("exponential tilts", "unbounded-score paths", "restricted models"):
        assert excluded in headline
    assert "every path the declared model admits" not in headline
    assert ProofScope.from_dict(scope.to_dict()) == scope


@pytest.mark.parametrize("changes", [
    {"functional_derivative_statement_bound": False},
    {"tangent_connection": "DECLARED"},
    {"tangent_derivation": "FACTORISATION_COMPILER"},
    {"retained_derivative_binding": "NOT_RECORDED"},
    {"functional_derivative_lean": "PROVED_NAMED_PATH_CLASS"},
])
def test_end_to_end_needs_the_bound_statement_on_the_full_nonparametric_tangent(changes):
    assert not _bound_scope(**changes).end_to_end_relative_to_bounded_score_paths


def test_statement_bound_flag_still_refuses_an_unproved_value():
    with pytest.raises(ScopeError):
        _bound_scope(functional_derivative_lean="NONE")


def test_run_decides_the_value_not_the_route():
    declared = ProofScope(candidate_representation="PROVED", tangent_connection="STRUCTURAL",
                          candidate_membership="PROVED",
                          functional_derivative_lean=BOUNDED_SCORE_PATH_CLASS)
    ok = dict(kernel_status="VERIFIED", type_checked=True, axioms=sorted(STANDARD_AXIOMS),
              candidate_bound=True, derivative_bound=True)
    bound = declared.resolved(functional_derivative_statement_bound=True, **ok)
    assert bound.functional_derivative_lean == BOUNDED_SCORE_PATH_CLASS
    assert bound.functional_derivative_statement_bound
    # Verified but the stronger statement was not independently bound: the row
    # falls back to the route-reported named-path value.
    unbound = declared.resolved(**ok)
    assert unbound.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"
    assert not unbound.functional_derivative_statement_bound
    # A dirty axiom list cannot keep it either.
    dirty = declared.resolved(functional_derivative_statement_bound=True,
                              **{**ok, "axioms": ["sorryAx"]})
    assert dirty.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"
    # Candidate or derivative not bound: withdrawn entirely, like PROVED_DECLARED_MODEL.
    for missing in ("candidate_bound", "derivative_bound"):
        collapsed = declared.resolved(functional_derivative_statement_bound=True,
                                      **{**ok, missing: False})
        assert collapsed.functional_derivative_lean == "NONE"
    assert declared.resolved(kernel_status="PROOF_FAILED").functional_derivative_lean == "NONE"
    assert declared.resolved(kernel_status="VERIFIED").functional_derivative_lean == "NONE"


@pytest.mark.parametrize("value", [BOUNDED_SCORE_PATH_CLASS, BOUNDED_SCORE_PATH_CLASS_IN_MODEL])
@pytest.mark.parametrize("missing", ["candidate_bound", "derivative_bound"])
def test_every_candidate_eif_value_is_withdrawn_without_a_binding(value, missing):
    """Each bounded-score value states that the candidate is the EIF of the INPUT
    target, which rests on both binding equations; with either missing the row
    is withdrawn, never left beside the withdrawn candidate rows."""
    declared = ProofScope(candidate_representation="PROVED", tangent_connection="STRUCTURAL",
                          candidate_membership="PROVED", functional_derivative_lean=value)
    ok = dict(kernel_status="VERIFIED", type_checked=True, axioms=sorted(STANDARD_AXIOMS),
              candidate_bound=True, derivative_bound=True)
    collapsed = declared.resolved(functional_derivative_statement_bound=True,
                                  **{**ok, missing: False})
    assert collapsed.functional_derivative_lean == "NONE"
    assert collapsed.candidate_representation == "UNVERIFIED"
    assert any("target-derivative row was ALSO withdrawn" in n for n in collapsed.notes)
    assert "TARGET-DERIVATIVE CERTIFICATE OBTAINED" not in " ".join(
        prose for _, _, prose in collapsed.explain())


# ---------------------------------------------------------------------------
# --require-end-to-end
# ---------------------------------------------------------------------------
CERTIFICATE = LeanResult(
    status="VERIFIED", theorem="AutoEIF.Generated.autoeif_certificate",
    artifact_path="/tmp/x.lean", axioms=sorted(STANDARD_AXIOMS),
    certificate_sha="ab" * 32, statlean_rev="deadbeef", lean_toolchain="v4.x")


def _cli(monkeypatch, tmp_path, scope, *extra):
    real = cli.run

    def fake(spec, **kw):
        kw["skip_formal"] = True
        result = real(spec, **kw)
        result.formal, result.proof_scope = CERTIFICATE, scope
        result.verdict = Verdict.FORMALLY_VERIFIED
        return result

    monkeypatch.setattr(cli, "run", fake)
    spec_file = tmp_path / "spec.json"
    spec_file.write_text((REPO / SPECS["mean"]).read_text(encoding="utf-8"), encoding="utf-8")
    return cli.main(["derive-report", "--no-prove-target-derivative", "--spec", str(spec_file), "--out-dir",
                     str(tmp_path / "out"), "--format", "json", *extra])


def test_require_end_to_end_accepts_the_bound_bounded_score_scope(monkeypatch, tmp_path, capsys):
    assert _cli(monkeypatch, tmp_path, _bound_scope(), "--require-end-to-end") == 0
    err = capsys.readouterr().err
    assert "bounded-score" in err and "affine paths" in err
    assert "over the declared model, as" not in err, "the exit line must name the path class"


@pytest.mark.parametrize("changes", [
    {"functional_derivative_statement_bound": False},
    {"tangent_connection": "DECLARED"},
    {"functional_derivative_lean": "PROVED_NAMED_PATH_CLASS"},
    {"functional_derivative_lean": "NONE", "functional_derivative_statement_bound": False},
])
def test_require_end_to_end_still_refuses_everything_weaker(monkeypatch, tmp_path, changes):
    scope = _bound_scope(**changes)
    assert _cli(monkeypatch, tmp_path, scope) == 0, "the default gate is unchanged"
    assert _cli(monkeypatch, tmp_path, scope, "--require-end-to-end") == 23


# ---------------------------------------------------------------------------
# The statement: its shape, and the mechanical refusal of an assumed derivative
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(SPECS))
def test_optin_statement_ends_in_the_statlean_clause_about_psi_itself(
        monkeypatch, tmp_path, name):
    result, seen = _generate(monkeypatch, tmp_path, name)
    expected = seen["expected_type"]
    spec = _spec(name)
    assert routes.bounded_score_bridge_applies(spec)
    assert bounded_path_statement_violation(expected) == ""
    # It ENDS in the StatLean-vocabulary clause, and that clause is about the
    # source functional expanded at an arbitrary measure, not about a name.
    final = expected[expected.index(f"Nonempty ({DIFFERENTIABLE} P {CONE}"):]
    assert expected.rstrip().endswith("Submodule.mem_top⟩)")
    assert "fun Q : Measure Ω =>" in final and "∂(Q)" in final
    assert "psiFun" not in expected, "the declared statement expands the ORIGINAL source"
    assert final.count(f"{DIFFERENTIABLE} P {CONE}") == 2
    assert "tangentSpace (AutoEIF.BoundedScorePath.boundedScoreCone P) = ⊤" in final
    assert "hpd.derivative" in final and ".toL2ZeroMean" in final
    # The affine-path clause is still there, parenthesised, as a conclusion.
    assert " ∧\n  (∀ (g : ↥(⊤ : Submodule ℝ ↥(L2ZeroMean P))) (s : Ω → ℝ)" in expected
    # Scope: frozen from the specification, declared by the artifact.
    guard = source_scope_contract(routes.ExpressionTargetDerivativeFullTangent(), spec)
    assert guard.expected.functional_derivative_lean == SCOPE_VALUE
    # The certificate PROVES the affine-path clause and feeds it to the bridge:
    # the derivative is never a hypothesis of the headline.
    source = seen["source"]
    headline = source[source.index("\ntheorem autoeif_certificate "):]
    headline = headline[:headline.index("#print axioms autoeif_certificate")]
    signature, proof = headline.split(":= by", 1)
    assert "HasDerivAt" not in signature.split("Pathwise.IsEfficientInfluenceFunction", 1)[0]
    assert "AutoEIF.BoundedScorePath.and_of_imp" in proof
    assert "AutoEIF.BoundedScorePath.isEIF_relative_to_boundedScorePaths P" in proof
    assert "(hsecond g s hrep cM hpositive hbound hmeas hintegrable hzero" in proof
    assert "sorry" not in source and _scan_source(source, theorem=seen["theorem"]) is None
    # No Lean ran, so nothing is claimed.
    assert result.verdict != Verdict.FORMALLY_VERIFIED
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.end_to_end_relative_to_bounded_score_paths


def test_score_dependent_products_are_discharged_not_assumed(monkeypatch, tmp_path):
    _, seen = _generate(monkeypatch, tmp_path, "variance")
    expected = seen["expected_type"]
    final = expected[expected.rindex(" ∧\n  ("):]
    assert "(dK0 : Integrable (fun ω =>" in final and "(dK1 : Integrable (fun ω =>" in final
    assert "s ω" not in final and "dKs" not in final
    assert "AutoEIF.BoundedScorePath.integrable_mul_bounded bK0 hmeas hbound" in seen["source"]


def _statement(premises=(), hypotheses="", second=True):
    two = ("∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] "
           "(Y : Ω → ℝ)\n    (hh : MemLp (hRepr P Y) 2 P)" + hypotheses + ",\n"
           "  Pathwise.IsEfficientInfluenceFunction\n    P ⊤ (deriv P Y hh ⊤) "
           "(candidate P Y hh).toL2ZeroMean"
           " ∧\n  ∀ (g : ↥⊤) (s : Ω → ℝ),\n    "
           + ("HasDerivAt (fun t => (∫ ω, Y ω ∂(AutoEIF.PsiDeriv.affinePath P s t)))\n"
              "      (deriv P Y hh ⊤ g) 0" if second else "True"))
    return bridged_statement(two, bounded_path_clause(
        "fun Q : Measure Ω => (∫ ω, Y ω ∂(Q))", "(deriv P Y hh ⊤)",
        "(candidate P Y hh).toL2ZeroMean", premises))


def test_statement_check_accepts_score_free_regularity_only():
    assert bounded_path_statement_violation(_statement()) == ""
    assert bounded_path_statement_violation(_statement((
        ("dK0", "Integrable (fun ω => (Y ω)) P"), ("hsource_given", "Measurable Z"),
        ("hcden0", "psiDen0 P Y ≠ 0")))) == ""


@pytest.mark.parametrize("premise", [
    # The derivative itself, assumed: the forbidden statement.
    "∀ (g : ↥⊤) (s : Ω → ℝ), HasDerivAt (fun t => (∫ ω, Y ω ∂(AutoEIF.PsiDeriv.affinePath P s t))) (deriv P Y hh ⊤ g) 0",
    "HasDerivAt (fun t => (∫ ω, Y ω ∂(P.withDensity (fun ω => ENNReal.ofReal (1 + t * s ω))))) 0 0",
    "Nonempty (AsymptoticStatistics.Core.NondominatedPathwise.NondominatedPathwiseDifferentiableAt P C ψ)",
    "Pathwise.IsEfficientInfluenceFunction P ⊤ (deriv P Y hh ⊤) φ",
    "∀ s : Ω → ℝ, Integrable (fun ω => Y ω * s ω) P",
    "False",
])
def test_statement_check_refuses_an_assumed_derivative_or_any_other_premise(premise):
    assert bounded_path_statement_violation(_statement((("h", premise),)))


def test_statement_check_refuses_a_path_derivative_among_the_theorems_hypotheses():
    assumed = ("\n    (hpath : ∀ s : Ω → ℝ, HasDerivAt (fun t => (∫ ω, Y ω "
               "∂(AutoEIF.PsiDeriv.affinePath P s t))) 0 0)")
    assert "must be proved, not assumed" in bounded_path_statement_violation(
        _statement(hypotheses=assumed))


def test_statement_check_requires_the_affine_clause_as_a_conclusion_and_one_final_clause():
    assert bounded_path_statement_violation(_statement(second=False))
    assert bounded_path_statement_violation("∀ (P : Measure Ω), True")
    doubled = _statement() + " ∧\n  (" + bounded_path_clause("fun Q => 0", "d", "c") + ")"
    assert bounded_path_statement_violation(doubled)


def test_scope_guard_refuses_the_value_for_a_statement_that_does_not_license_it(
        monkeypatch, tmp_path):
    spec = _spec("mean")
    guard = source_scope_contract(routes.ExpressionTargetDerivativeFullTangent(), spec)
    _, seen = _generate(monkeypatch, tmp_path, "mean")
    assert guard.reason(guard.expected, seen["expected_type"]) == ""
    weakened = seen["expected_type"].split(" ∧\n  (∀ (g : ")[0]
    assert SCOPE_VALUE in guard.reason(guard.expected, weakened)
    # Any other proof-scope value, including a weaker or a stronger one, is refused too.
    for other in ("PROVED_NAMED_PATH_CLASS", "PROVED_DECLARED_MODEL", "NONE"):
        assert guard.reason(replace(guard.expected, functional_derivative_lean=other))


def test_conditional_square_families_keep_the_named_path_statement():
    """Not among the bridged families: their headline and scope are unchanged."""
    from test_joined_conditional_integration import _source as conditional_spec

    spec = conditional_spec()
    assert not routes.bounded_score_bridge_applies(spec)
    guard = source_scope_contract(routes.ExpressionTargetDerivativeFullTangent(), spec)
    assert guard.expected.functional_derivative_lean == "PROVED_NAMED_PATH_CLASS"


# ---------------------------------------------------------------------------
# Default behaviour is unchanged
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["mean", "variance", "ate", "mar_mean"])
def test_default_certificate_does_not_carry_the_bridge(monkeypatch, tmp_path, name):
    seen = {}

    def unavailable(source, theorem, path, **kwargs):
        seen.update(source=source, **kwargs)
        return LeanResult(status="UNAVAILABLE", theorem=theorem, reason="no kernel run")

    monkeypatch.setattr(pipeline, "check_artifact", unavailable)
    result = pipeline.run(_spec(name), artifact_dir=tmp_path, skip_continuous=True)
    assert result.route != routes.ExpressionTargetDerivativeFullTangent.name
    assert "BoundedScorePath" not in seen["source"]
    assert "NondominatedPathwise" not in seen["source"]
    assert "NondominatedPathwise" not in (seen.get("expected_type") or "")


def test_core_selected_certificate_does_not_carry_the_bridge():
    from autoeif.formal import selected_certificate_codegen as codegen

    source = Path(codegen.__file__).read_text(encoding="utf-8")
    assert source.count("if not core_only:") >= 2, (
        "the bridge prelude and its imports must stay out of the core certificate")


# ---------------------------------------------------------------------------
# The Lean bridge file and the witnesses
# ---------------------------------------------------------------------------
def test_bridge_file_states_its_path_class_and_takes_the_derivative_as_data():
    text = (REPO / "lean/proofs/BoundedScorePath.lean").read_text(encoding="utf-8")
    assert "sorry" not in text and "axiom " not in text
    for name in ("boundedScoreCone", "tangentSpace_boundedScoreCone",
                 "exists_bounded_representative", "tendsto_quotient_selectedPath",
                 "derivative_unique", "isEIF_relative_to_boundedScorePaths",
                 "isEIF_of_pathwiseDifferentiableAt", "affine_coordinateDensity_ne_zero"):
        assert f"{name}" in text and f"#print axioms {name}" in text
    assert "import StatLean.AsymptoticStatistics.Core.NondominatedPathwise" in text
    # No hypothesis quantified over all real t (such a hypothesis makes the
    # affine-path theorem vacuous).
    assert "∀ (t : ℝ) (ω : Ω), 0 ≤ 1 + t * s ω" not in text


@pytest.mark.parametrize("name", sorted(WITNESSES))
def test_witness_instantiates_the_current_headline(monkeypatch, tmp_path, name):
    _, seen = _generate(monkeypatch, tmp_path, name)
    witness = (REPO / "lean/witnesses/bounded_path" / WITNESSES[name]).read_text(
        encoding="utf-8")
    assert "theorem end_to_end :" in witness and "sorry" not in witness
    assert "AutoEIF.Generated.autoeif_certificate" in witness
    assert "AutoEIF.BoundedScorePath.boundedScoreCone" in witness
    # The witness names the generated objects it instantiates; all exist.
    for needed in ("theorem autoeif_certificate ", "noncomputable def psiFun ",
                   "noncomputable def hRepr ", "noncomputable def candidate ",
                   "noncomputable def deriv "):
        assert needed in seen["source"], needed


_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="bounded-score kernel checks run only with REQUIRE_LEAN=1 on a host that has the pinned Lean toolchain and StatLean build",
)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(SPECS))
def test_real_lean_bridged_headline_is_verified_and_bound(tmp_path, name):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    result = pipeline.run(_spec(name), artifact_dir=tmp_path, skip_continuous=True,
                          prove_target_derivative=True)
    assert result.verdict == Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.status == "VERIFIED" and result.formal.type_checked
    assert result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    scope = result.proof_scope
    assert scope.functional_derivative_lean == SCOPE_VALUE
    assert scope.functional_derivative_statement_bound
    assert scope.end_to_end_relative_to_bounded_score_paths
    assert bounded_path_statement_violation(result.formal.expected_type) == ""


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(WITNESSES))
def test_real_lean_witness_discharges_every_hypothesis(monkeypatch, tmp_path, name):
    """The certificate plus its witness section compiles with clean axioms."""
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    real = pipeline.check_artifact
    seen = {}

    def capture(source, theorem, path, **kwargs):
        seen["source"] = source
        return LeanResult(status="UNAVAILABLE", theorem=theorem, reason="witness assembly")

    monkeypatch.setattr(pipeline, "check_artifact", capture)
    pipeline.run(_spec(name), artifact_dir=tmp_path, skip_continuous=True,
                 prove_target_derivative=True)
    monkeypatch.setattr(pipeline, "check_artifact", real)
    witness = (REPO / "lean/witnesses/bounded_path" / WITNESSES[name]).read_text(
        encoding="utf-8")
    module = tmp_path / "BoundedPathWitness.lean"
    module.write_text(seen["source"] + witness, encoding="utf-8")
    env = dict(os.environ, LEAN_PATH=DEFAULT_CONFIG.lean_path())
    done = subprocess.run([str(DEFAULT_CONFIG.lean_exe), str(module)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=1800)
    out = done.stdout + done.stderr
    assert done.returncode == 0 and "error" not in out, out[-4000:]
    assert "sorryAx" not in out
    namespace = {"mean": "Mean", "ate": "ATE"}[name]
    line = f"'AutoEIF.BoundedPathWitness.{namespace}.end_to_end' depends on axioms:"
    assert line in out, out[-2000:]
    listed = out[out.index(line) + len(line):].split("]", 1)[0]
    assert {a.strip(" [\n") for a in listed.split(",")} <= set(STANDARD_AXIOMS), listed
