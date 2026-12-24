"""Formal trust controls on independent multivariate and nonlinear targets.

The proof-body interface has a fixed contract. Hash substitutions are refused
before checking; a changed proof or theorem must face the original external
type and equations. Artifact-supplied
contracts do not authenticate a buggy generator, and a scope payload is not evidence.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.formal.config import DEFAULT_CONFIG, LeanConfig
from autoeif.formal.proof_proposals import ProofTask, ProposalError
from autoeif.formal.routes import select_route
from autoeif.formal.runner import (
    STANDARD_AXIOMS,
    LeanResult,
    _scan_source,
    check_artifact,
    classify_lean_failure,
)
from autoeif.ir import Const, Mul, candidate_hash
from autoeif.numeric import DiscreteLaw
from autoeif.report import to_json, to_markdown
from autoeif.spec import ProblemSpec


def _moment(name, power=1):
    body = {"op": "coord", "name": name}
    if power != 1:
        body = {"op": "pow", "base": body, "power": power}
    return {"op": "expectation", "body": body, "over": [name], "law": "P"}


@pytest.fixture(params=["mixed_moments", "variance"])
def example(request, tmp_path):
    if request.param == "mixed_moments":
        observation = ["U", "V"]
        body = {"op": "add", "args": [
            {"op": "mul", "args": [{"op": "const", "value": "7/3"}, _moment("U")]},
            _moment("V")]}
        support = ((Fraction(-2), Fraction(5)), (Fraction(1), Fraction(-1)),
                   (Fraction(4), Fraction(2)))
    else:
        observation = ["W"]
        body = {"op": "add", "args": [_moment("W", 2),
            {"op": "mul", "args": [{"op": "const", "value": -1},
                {"op": "pow", "base": _moment("W"), "power": 2}]}]}
        support = ((Fraction(-3),), (Fraction(2),), (Fraction(7),))
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": body}},
        "model": {"kind": "nonparametric", "observation": observation}})
    law = DiscreteLaw(tuple(observation), support,
                      (Fraction(1, 6), Fraction(1, 3), Fraction(1, 2)))
    result = pipeline.run(spec, laws=[law], artifact_dir=tmp_path / "baseline",
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.derivative_sha == candidate_hash(result.derivative_node)
    route = select_route(spec, result.candidate_node)
    assert route.name == "expression_representer_full_tangent"
    artifact = route.generate_with_derivative(spec, result.candidate_node, result.derivative_node)
    return result, artifact


def _task(result, artifact, *, spec=None, derivative=None):
    record = spec_record(spec or result.spec)
    source_sha = hashlib.sha256(json.dumps(
        record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return ProofTask.from_artifact(
        artifact, derivative_sha256=derivative or result.derivative_sha,
        source_spec_sha256=source_sha)


def _check(artifact, path, **kwargs):
    options = dict(expected_type=artifact.expected_type,
                   candidate_binding=artifact.candidate_binding,
                   prelude_pins=artifact.prelude_pins,
                   statement_names=artifact.statement_names)
    options.update(kwargs)
    return check_artifact(artifact.source, artifact.theorem_name, path, **options)


@pytest.fixture
def lean_ready():
    if os.environ.get("AUTOEIF_REQUIRE_LEAN") != "1":
        pytest.skip("opt-in: set AUTOEIF_REQUIRE_LEAN=1 (real Lean controls need the pinned Lean environment)")
    assert DEFAULT_CONFIG.available(), "formal gate must supply the pinned toolchain"


def test_tampered_candidate_hash_cannot_reuse_a_frozen_proof_task(example):
    result, artifact = example
    task = _task(result, artifact)
    mutant_sha = candidate_hash(Mul((Const(Fraction(-1)), result.candidate_node)))
    assert mutant_sha != artifact.candidate_sha
    with pytest.raises(ProposalError, match="artifact contract changed"):
        task.apply(replace(artifact, candidate_sha=mutant_sha),
                   {"task_sha256": task.task_sha256, "proof_body": "rfl"})


def test_swapped_model_cannot_reuse_a_frozen_proof_task(example):
    result, artifact = example
    original = _task(result, artifact)
    record = spec_record(result.spec)
    # An additional observed coordinate changes the declared statistical model
    # while leaving this target, candidate and retained derivative unchanged.
    record["model"]["observation"].append("ancillary")
    swapped = _task(result, artifact, spec=ProblemSpec.from_dict(record))
    assert swapped.source_spec_sha256 != original.source_spec_sha256
    assert swapped.task_sha256 != original.task_sha256
    with pytest.raises(ProposalError, match="exact task"):
        swapped.apply(artifact, {"task_sha256": original.task_sha256, "proof_body": "rfl"})


def test_wrong_retained_derivative_cannot_reuse_a_frozen_proof_task(example):
    result, artifact = example
    original = _task(result, artifact)
    wrong = candidate_hash(Mul((Const(Fraction(-1)), result.derivative_node)))
    assert wrong != result.derivative_sha
    swapped = _task(result, artifact, derivative=wrong)
    with pytest.raises(ProposalError, match="exact task"):
        swapped.apply(artifact, {"task_sha256": original.task_sha256, "proof_body": "rfl"})


@pytest.mark.parametrize("body, token", [("sorry", "sorry"),
    ("exact True.intro\n\naxiom fabricated : False", "axiom")])
def test_sorry_and_nonstandard_axiom_are_rejected_before_environment(example, tmp_path, body, token):
    result, artifact = example
    task = _task(result, artifact)
    mutant = task.apply(artifact, {"task_sha256": task.task_sha256, "proof_body": body})
    checked = _check(mutant, tmp_path / "rejected.lean")
    assert checked.status == "REJECTED", checked.reason
    assert token in checked.reason
    assert not checked.type_checked and not checked.candidate_bound


@pytest.mark.parametrize("binder", ["assumed", "h₂", "«already proved»", "h x"])
@pytest.mark.parametrize("predicate", [
    "Pathwise.IsEfficientInfluenceFunction", "IsInfluenceFunction",
    "_root_.AsymptoticStatistics.Core.Pathwise.IsEfficientInfluenceFunction"])
def test_direct_conclusion_premises_ignore_binder_spelling(binder, predicate):
    for opening, closing in [("(", ")"), ("{", "}")]:
        source = f"theorem circular {opening}{binder} : {predicate} P T d phi{closing} := by assumption"
        assert _scan_source(source, theorem="circular") == "assumes the conclusion as a hypothesis (circular)"
    assert _scan_source("theorem regular (integrable : MemLp f 2 P) : True := by trivial") is None


@pytest.mark.parametrize("predicate", ["IsInfluenceFunction", "Pathwise.IsEfficientInfluenceFunction"])
def test_auxiliary_transport_premises_are_not_certificate_premises(predicate):
    # Composition and closure preludes transport IF claims to other candidates
    # or tangent spaces. Their premises must not be read as headline premises.
    source = (f"theorem transport (hφ : {predicate} P T d phi) : True := by trivial\n"
              "theorem certificate : True := by trivial\n")
    assert _scan_source(source, theorem="certificate") is None
    assert _scan_source(source, theorem="transport") == "assumes the conclusion as a hypothesis (circular)"


@pytest.mark.parametrize("relative", [
    "lean/proofs/Contrast.lean", "lean/proofs/CoxScoreOperator.lean",
    "lean/statlean_ext/StatLean/AsymptoticStatistics/Efficiency/TangentSpaceClosure.lean"])
def test_existing_transport_preludes_remain_admissible(relative):
    source = (Path(__file__).resolve().parents[2] / relative).read_text()
    # Their auxiliary premises are legitimate. The generated headline has no
    # IF premise, and generic hand-proof audits do not claim candidate bindings.
    source += "\ntheorem certificate : True := by trivial\n"
    assert _scan_source(source, theorem="certificate") is None


def test_declared_geometry_never_becomes_full_model_proof(example):
    _, artifact = example
    declared = replace(artifact.scope, tangent_connection="DECLARED")
    checked = declared.resolved(kernel_status="VERIFIED", type_checked=True,
        candidate_bound=True, derivative_bound=True, axioms=list(STANDARD_AXIOMS), numeric_check="PASS")
    checked = replace(checked, retained_derivative_binding="BOUND")
    assert checked.tangent_connection == "DECLARED"
    assert checked.certified_eif_relative_to_compiled_derivative
    assert "declared" in checked.headline().lower()
    assert "DECLARED" in checked.to_dict()["tangent_connection"]
    for status in ("PROOF_FAILED", "REJECTED", "UNAVAILABLE"):
        refused = declared.resolved(kernel_status=status, type_checked=True,
            candidate_bound=True, derivative_bound=True, axioms=list(STANDARD_AXIOMS))
        assert refused.candidate_representation == "UNVERIFIED"
        assert not refused.certified_eif_relative_to_compiled_derivative


def test_unavailable_infrastructure_is_not_reported_as_unsupported_math(example, tmp_path, monkeypatch):
    result, artifact = example
    for key in ("AUTOEIF_LEAN_BIN", "AUTOEIF_LEAN_PREBUILT",
                "AUTOEIF_STATLEAN_SRC", "AUTOEIF_LEAN_LOCAL_BUILD"):
        monkeypatch.setenv(key, str(tmp_path / "absent"))
    checked = _check(artifact, tmp_path / "unavailable.lean", config=LeanConfig())
    assert checked.status == "UNAVAILABLE", checked.reason
    assert classify_lean_failure(checked) == "ENVIRONMENT"
    result.formal = checked
    result.verdict = pipeline.Verdict.FORMAL_VERIFICATION_UNSUPPORTED
    payload = json.loads(to_json(result))
    assert payload["formal_verification"]["status"] == "UNAVAILABLE"
    assert "infrastructure was unavailable" in payload["verdict_meaning"]
    assert "No formal proof route covers" not in to_markdown(result)
    result.formal = None
    result.route = ""
    assert "No formal proof route covers" in to_markdown(result)
    result.formal = LeanResult(status="PROOF_FAILED")
    result.verdict = pipeline.Verdict.FORMAL_PROOF_FAILED
    assert classify_lean_failure(result.formal) == "KERNEL"
    assert "REFUSED" in json.loads(to_json(result))["verdict_meaning"]


@pytest.mark.formal_resource
def test_real_lean_positive_control(example, tmp_path, lean_ready):
    _, artifact = example
    checked = _check(artifact, tmp_path / "positive.lean")
    assert checked.status == "VERIFIED", checked.to_dict()
    assert checked.type_checked and checked.candidate_bound and checked.derivative_bound
    assert checked.contained and set(checked.axioms) <= STANDARD_AXIOMS


@pytest.mark.formal_resource
def test_real_lean_wrong_candidate_equation_is_rejected(example, tmp_path, lean_ready):
    _, artifact = example
    binding = artifact.candidate_binding[0]
    lhs, separator, _ = binding.rpartition(" = ")
    assert separator
    wrong = (lhs + " = (fun _ => (0 : ℝ))", *artifact.candidate_binding[1:])
    checked = _check(artifact, tmp_path / "candidate.lean", candidate_binding=wrong)
    assert checked.status == "REJECTED", checked.to_dict()
    assert "binding" in checked.reason or "replay" in checked.reason
    assert not checked.candidate_bound


@pytest.mark.formal_resource
def test_real_lean_wrong_derivative_equation_is_rejected(example, tmp_path, lean_ready):
    _, artifact = example
    # Keep the derivative operator equation and candidate equation honest;
    # substitute only the separately retained representer in its equation.
    assert len(artifact.candidate_binding) == 3
    lhs, separator, _ = artifact.candidate_binding[2].rpartition(" = ")
    assert separator and "hRepr" in lhs
    wrong = (*artifact.candidate_binding[:2], lhs + " = (fun _ => (0 : ℝ))")
    checked = _check(artifact, tmp_path / "derivative.lean", candidate_binding=wrong)
    assert checked.status == "REJECTED", checked.to_dict()
    assert "binding" in checked.reason or "replay" in checked.reason
    assert not checked.derivative_bound


@pytest.mark.formal_resource
def test_real_lean_wrong_proof_body_is_proof_failure(example, tmp_path, lean_ready):
    result, artifact = example
    task = _task(result, artifact)
    mutant = task.apply(artifact, {"task_sha256": task.task_sha256, "proof_body": "exact True.intro"})
    checked = _check(mutant, tmp_path / "wrong_body.lean")
    assert checked.status == "PROOF_FAILED", checked.to_dict()
    assert classify_lean_failure(checked) == "KERNEL"
    assert checked.returncode != 0 and not checked.type_checked


@pytest.mark.formal_resource
def test_real_lean_a_hypothesis_of_the_whole_goal_cannot_change_the_fixed_type(example, tmp_path, lean_ready):
    result, artifact = example
    task = _task(result, artifact)
    short_name = artifact.theorem_name.rsplit(".", 1)[-1]
    start = re.search(r"(?m)^theorem " + re.escape(short_name) + r"\b", artifact.source).start()
    # Arbitrary implication is beyond the source lint: the external fixed type
    # must reject this valid but vacuous theorem with its additional premise.
    # Two independently inferred Type* expressions can have different universes,
    # making even the tautology ill-typed before the external witness is checked.
    assert "Type*" in artifact.expected_type
    goal = artifact.expected_type.replace("Type*", "Type circular_control_u")
    source = (artifact.source[:start] + f"\ntheorem {short_name}\n"
        f"    (already_proved : ({goal})) :\n"
        f"    {goal} := already_proved\n\n" + artifact.source[task.body_end:])
    namespace = "namespace AutoEIF.Generated\n"
    assert source.count(namespace) == 1
    # Declare before the theorem's doc comment, which must attach to a declaration.
    source = source.replace(namespace, namespace + "\nuniverse circular_control_u\n", 1)
    assert _scan_source(source, theorem=artifact.theorem_name) is None
    preflight = check_artifact(source, artifact.theorem_name, tmp_path / "tautology.lean",
        prelude_pins=artifact.prelude_pins, statement_names=artifact.statement_names)
    assert preflight.status == "VERIFIED", (preflight.to_dict(), preflight.stdout, preflight.stderr)
    assert preflight.returncode == 0 and preflight.contained
    assert set(preflight.axioms) <= STANDARD_AXIOMS
    assert not preflight.type_checked and not preflight.candidate_bound and not preflight.derivative_bound

    # Keep the original expected_type and all structural bindings unchanged.
    checked = _check(replace(artifact, source=source), tmp_path / "circular.lean")
    diagnostic = checked.stdout + checked.stderr
    assert checked.status == "PROOF_FAILED", (checked.to_dict(), diagnostic)
    assert checked.returncode != 0 and checked.contained and not checked.type_checked
    assert classify_lean_failure(checked) == "KERNEL"
    assert "binds_declared_statement" in diagnostic
    errors = re.findall(r":(\d+):\d+: error: ([^\n]+)", diagnostic)
    assert errors and len(errors) == diagnostic.count(": error:"), diagnostic
    # Every error must be the intended type mismatch after the valid source,
    # never an earlier parser, elaboration, synthesis or resource failure.
    assert all(int(line) > source.count("\n") and message == "Type mismatch"
               for line, message in errors), diagnostic


@pytest.mark.formal_resource
def test_real_lean_computed_nonstandard_axiom_is_rejected(tmp_path, lean_ready):
    # Unlike an explicit axiom declaration this passes the lexical scan.
    source = "theorem cert : (2 : Nat) + 2 = 4 := by native_decide\n#print axioms cert\n"
    assert _scan_source(source) is None
    checked = check_artifact(source, "cert", tmp_path / "native.lean",
                             expected_type="(2 : Nat) + 2 = 4")
    assert checked.status == "REJECTED", checked.to_dict()
    assert checked.axioms and not set(checked.axioms) <= STANDARD_AXIOMS
    assert "non-standard axioms" in checked.reason


@pytest.mark.formal_resource
def test_real_lean_pipeline_authenticates_the_whole_ordinary_contract(example, tmp_path, lean_ready, monkeypatch):
    """Fault injection into a trusted generator, beyond the proof-body API.

    The proof-body boundary already freezes all metadata. Here the generator
    itself returns an unrelated true theorem together with replaced checker
    inputs, keeping the original candidate hash and declared scope. An
    independent request contract must prevent that from becoming EIF credit.
    """
    original, artifact = example
    route = select_route(original.spec, original.candidate_node)
    substituted = replace(artifact,
        source="theorem fake : True := by trivial\n#print axioms fake\n",
        theorem_name="fake", module_name="SubstitutedContract",
        expected_type="True", candidate_binding=("True = True", "True = True"),
        prelude_pins=(), statement_names=())
    monkeypatch.setattr(type(route), "generate_with_derivative",
                        lambda *args, **kwargs: substituted)
    checked = pipeline.run(original.spec, artifact_dir=tmp_path / "substituted",
                           skip_continuous=True)
    # Keep the full actual result as durable evidence, including the raw kernel
    # outcome, its claimed type/bindings and the independently retained inputs.
    (tmp_path / "generator_fault.json").write_text(to_json(checked), encoding="utf-8")
    assert checked.verdict != pipeline.Verdict.FORMALLY_VERIFIED, checked.to_dict()
    assert (checked.proof_scope is None
            or not checked.proof_scope.certified_eif_relative_to_compiled_derivative), checked.to_dict()
