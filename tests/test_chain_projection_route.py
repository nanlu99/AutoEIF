"""Bound chain geometry is a downstream claim under a declared tangent assumption."""
import json
from dataclasses import replace
from fractions import Fraction as F

import pytest

from autoeif import pipeline
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.routes import ALL_ROUTES
from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact
from autoeif.ir import Add, Const, Expectation, Mul, Obs
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.project_symbolic import project_symbolic
from autoeif.spec import ProblemSpec


def _spec(statuses=("unrestricted", "known"), order=("X", "Y")):
    return ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "factorized", "observation": list(order), "factors": [
            {"of": coordinate, "given": list(order[:j]), "status": statuses[j]}
            for j, coordinate in enumerate(order)]}})


def _derivative():
    return Add((Obs("Y"), Mul((Const(F(-1)), Expectation(Obs("Y"))))))


def _candidate(spec=None, derivative=None):
    return project_symbolic((spec or _spec()).model.tangent,
                            derivative or _derivative()).node


def _route():
    # Imported inside the function so an import error fails the test, not collection.
    from autoeif.formal.retained_projection_codegen import RetainedChainProjection

    return RetainedChainProjection()


def _law():
    return DiscreteLaw(("X", "Y"),
                       ((F(0), F(0)), (F(0), F(1)), (F(1), F(0)), (F(1), F(1))),
                       (F(1, 10), F(2, 10), F(3, 10), F(4, 10)))


def test_builder_binds_public_projection_and_keeps_model_gap(tmp_path):
    spec, law = _spec(), _law()
    result = pipeline.run(spec, artifact_dir=tmp_path, laws=[law],
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.derivative_node is not None
    artifact = _route().generate_with_derivative(spec, result.candidate_node,
                                                result.derivative_node)
    assert artifact.candidate_sha == result.candidate_sha
    assert artifact.expected_type
    assert len(artifact.candidate_binding) == 6
    assert {pin.source for pin in artifact.prelude_pins} == {
        "lean/proofs/Projection.lean", "lean/proofs/FactorizedTangent.lean",
        "lean/proofs/RetainedBlockProjection.lean"}
    assert artifact.scope.tangent_connection == "DECLARED"
    assert artifact.scope.functional_derivative_lean == "NONE"
    assert artifact.scope.candidate_representation == "PROVED"
    assert artifact.scope.candidate_membership == "PROVED"
    assert _route().name not in {route.name for route in ALL_ROUTES}
    values = [eval_ir(result.candidate_node, dict(zip(law.coords, point)), law)
              for point in law.support]
    assert values == [F(1, 15), F(1, 15), F(-1, 35), F(-1, 35)]
    assert any(values), "a zero projection would not discriminate a sign mutation"
    assert "model-score attainability" in " ".join(artifact.assumptions).lower()


def test_candidate_mutation_does_not_change_derivative_or_geometry_bindings():
    route, spec, h = _route(), _spec(), _derivative()
    candidate = _candidate(spec, h)
    good = route.generate_with_derivative(spec, candidate, h)
    bad = route.generate_with_derivative(spec, Mul((Const(F(-1)), candidate)), h)
    assert good.candidate_binding[0] != bad.candidate_binding[0]
    assert good.candidate_binding[1:] == bad.candidate_binding[1:]
    assert [(pin.source, pin.file_sha256, pin.block_sha256) for pin in good.prelude_pins] == [
        (pin.source, pin.file_sha256, pin.block_sha256) for pin in bad.prelude_pins]


def test_missing_derivative_never_uses_candidate_as_representer():
    with pytest.raises(ValueError, match="compiled derivative"):
        _route().generate_with_derivative(_spec(), _candidate(), None)
    with pytest.raises(ValueError, match="compiled derivative"):
        _route().generate(_spec(), _candidate())


def test_retained_indices_and_coordinates_have_external_bindings():
    route, h = _route(), _derivative()
    original = route.generate_with_derivative(_spec(), _candidate(), h)
    dropped = _spec(("known", "known"))
    swapped = _spec(order=("Y", "X"))
    dropped_artifact = route.generate_with_derivative(dropped, _candidate(dropped), h)
    swapped_artifact = route.generate_with_derivative(swapped, _candidate(swapped), h)
    assert original.candidate_binding[4] != dropped_artifact.candidate_binding[4]
    assert original.candidate_binding[3] != swapped_artifact.candidate_binding[3]


def test_dag_models_are_not_silently_treated_as_chains():
    dag = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "factorized", "observation": ["X", "Y"],
                  "conditional_independence": "declared",
                  "factors": [{"of": "X", "given": [], "status": "unrestricted"},
                              {"of": "Y", "given": [], "status": "known"}]}})
    assert not _route().applies(dag, _derivative())
    assert "chain" in _route().why_not(dag, _derivative())


lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(), reason="configured read-only Lean environment required")


def _check(artifact, path):
    result = check_artifact(
        artifact.source, artifact.theorem_name, path, timeout=3000,
        expected_type=artifact.expected_type, candidate_binding=artifact.candidate_binding,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
        prelude_pins=artifact.prelude_pins)
    path.with_suffix(".json").write_text(json.dumps(
        {**result.to_dict(), "stdout": result.stdout, "stderr": result.stderr},
        indent=2), encoding="utf-8")
    return result


def _diagnostic(result):
    return f"{result.to_dict()}\n{result.stdout}\n{result.stderr}"


@lean_available
def test_real_chain_projection_positive_and_wrong_sign(tmp_path):
    route, spec, h = _route(), _spec(), _derivative()
    candidate = _candidate(spec, h)
    good = route.generate_with_derivative(spec, candidate, h)
    result = _check(good, tmp_path / "positive.lean")
    assert result.status == "VERIFIED", _diagnostic(result)
    assert result.type_checked and result.candidate_bound and result.derivative_bound
    assert set(result.axioms) <= STANDARD_AXIOMS
    bad = route.generate_with_derivative(spec, Mul((Const(F(-1)), candidate)), h)
    result = _check(bad, tmp_path / "wrong_sign.lean")
    assert result.status == "PROOF_FAILED", _diagnostic(result)
    assert result.returncode != 0


@lean_available
@pytest.mark.parametrize("substitution", ["candidate", "derivative", "retained", "filtration"])
def test_self_consistent_controls_cannot_rebind_external_contract(tmp_path, substitution):
    route, spec, h = _route(), _spec(), _derivative()
    honest = route.generate_with_derivative(spec, _candidate(spec, h), h)
    if substitution in {"candidate", "derivative"}:
        # Preserve the same regularity-binder layout; rejection must concern
        # the bound function, rather than an extra integrability parameter.
        changed_h = Add((Mul((Const(F(-1)), Obs("Y"))), Expectation(Obs("Y"))))
        changed = route.generate_with_derivative(spec, _candidate(spec, changed_h), changed_h)
        index = 0 if substitution == "candidate" else 2
    elif substitution == "retained":
        changed_spec = _spec(("known", "known"))
        changed = route.generate_with_derivative(changed_spec, _candidate(changed_spec), h)
        index = 4
    else:
        changed_spec = _spec(order=("Y", "X"))
        changed = route.generate_with_derivative(changed_spec, _candidate(changed_spec), h)
        index = 3
    control = _check(changed, tmp_path / "control.lean")
    assert control.status == "VERIFIED", _diagnostic(control)
    bindings = list(changed.candidate_binding)
    bindings[index] = honest.candidate_binding[index]
    attack = replace(changed, candidate_binding=tuple(bindings))
    rejected = _check(attack, tmp_path / "attack.lean")
    assert rejected.status == "REJECTED", _diagnostic(rejected)
    assert "BINDS-ERROR" in rejected.reason, _diagnostic(rejected)
