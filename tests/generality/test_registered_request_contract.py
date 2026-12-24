"""Independent frozen-request controls for existing registered proof families.

Existing case builders are regression fixtures only. New smooth-score and
multivariate projection inputs exercise the same class APIs with changed
structure and coordinates. Production has no case names or reference answers.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
import json
import os
import sys
import tempfile
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _gate_access import checked_candidate, checked_derivative  # noqa: E402

from autoeif.formal import routes as R  # noqa: E402
from autoeif.formal.dag_projection_codegen import DAGBlockProjection  # noqa: E402
from autoeif.formal.request_contract import request_contract  # noqa: E402
from autoeif.formal.retained_projection_codegen import RetainedChainProjection  # noqa: E402
from autoeif.ir import Const, Mul  # noqa: E402
from autoeif.pipeline import run  # noqa: E402
from autoeif.spec import ProblemSpec  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = Path(tempfile.gettempdir()) / ("registered-contract-" + str(os.getpid()))


def _dict(module, factory="_d", **kwargs):
    return getattr(importlib.import_module(module), factory)(**kwargs)


def _example(name):
    return json.loads((ROOT / "examples/specs" / (name + ".json")).read_text())


def _smooth_new():
    # Different polynomial score from the corpus's moments/OLS: random slope
    # and a fixed offset, two coordinates, and a nonunit score multiplier.
    return {"estimand": {"kind": "estimating_equation", "parameter": "eta",
                         "bracket": [-10, 10], "score": [
                             {"coeff": 2, "monomial": {"V": 2}},
                             {"coeff": -1, "parameter_power": 1, "monomial": {"Q": 1}},
                             {"coeff": 3}]},
            "model": {"kind": "nonparametric", "observation": ["Q", "V"]}}


def _span_new():
    # The target's representer reads a coordinate outside a two-dimensional
    # declared tangent, so the projection/Gram obligations are substantive.
    return {"estimand": {"kind": "polynomial_moment", "terms": [
                {"coeff": "3/2", "moments": [{"U": 2}]},
                {"coeff": -2, "moments": [{"U": 1}, {"B": 1}]}]},
            "model": {"kind": "score_span", "observation": ["C", "U", "B"],
                      "generator": {"of": ["B", "C"]}}}


def _span_linear_new():
    return {"estimand": {"kind": "mean", "of": "U"},
            "model": {"kind": "score_span", "observation": ["C", "U", "B"],
                      "generator": {"of": ["B", "C"]}}}


ROWS = [
    ("constant", R.ConstantFunctionalFullTangent, lambda: _example("constant_functional")),
    ("mar", R.MARMeanLibraryAdapter, lambda: _example("mar_mean_aipw")),
    ("nuisance", R.NuisanceRepresenterFullTangent, lambda: _example("potential_outcome_mean")),
    ("self_span", R.RepresenterSpannedTangent, lambda: _example("restricted_score_span_mean")),
    ("projected_span", R.ProjectedSpannedTangent, _span_new),
    ("projected_span_linear", R.ProjectedSpannedTangent, _span_linear_new),
    ("contrast", R.ContrastOfArms, lambda: _example("ate_aipw")),
    ("fixed_reference", R.FixedReferenceSelectedMean, lambda: _example("fixed_reference_selected_mean_discrete")),
    ("threshold", R.ScalarEstimatingEquationThreshold, lambda: _example("quantile_estimating_equation")),
    ("smooth", R.ScalarEstimatingEquationSmooth, _smooth_new),
    ("strict_rule", R.OptimalRuleValueStrict, lambda: _dict("test_exceptional_law_regular_control")),
    ("incremental", R.IncrementalPropensityMean, lambda: _dict("test_incremental_propensity_intervention")),
    ("incremental_longitudinal", R.IncrementalPropensityLongitudinalRoute,
     lambda: _dict("test_longitudinal_incremental_propensity")),
    ("mtp_longitudinal", R.ModifiedTreatmentPolicyLongitudinalRoute,
     lambda: _dict("test_modified_treatment_policy_longitudinal")),
    ("mediation", R.StochasticMediationTiltRoute, lambda: _dict("test_stochastic_mediation")),
    ("transported", R.TransportedMediationRoute, lambda: _dict("test_transported_mediation")),
    ("mtp", R.ModifiedTreatmentPolicyMeanRoute, lambda: _dict("test_modified_treatment_policy")),
    ("shift", R.ShiftedPolicyMeanRoute, lambda: _dict("test_shifted_policy_mean")),
    ("dose", R.StochasticDoseResponseRoute, lambda: _dict("test_stochastic_dose_response")),
    ("cox_root", R.CoxScoreRootRoute, lambda: _dict("test_cox_score_root_implicit")),
    ("cox_operator", R.CoxScoreOperatorRoute, lambda: _dict("test_cox_score_operator_model")),
    ("trajectory_one", R.PolicyValueRoute, lambda: _dict("test_policy_value_one_stage")),
    ("trajectory_two_nonmarkov", R.PolicyValueRoute,
     lambda: _dict("test_policy_value_nonmarkov_two_stage", "_d2")),
    ("trajectory_two_markov", R.PolicyValueRoute,
     lambda: _dict("test_policy_value_nonmarkov_two_stage", "_d2", model="mdp")),
    ("trajectory_three_markov", R.PolicyValueRoute,
     lambda: _dict("test_markov_projection_three_stage", "typed_spec")),
    ("discounted", R.DiscountedPolicyValueRoute, lambda: _dict("test_discounted_policy_value")),
    ("retained_chain", RetainedChainProjection, lambda: _example("factorized_known_propensity")),
    ("dag", DAGBlockProjection, lambda: _dict("test_dag_models_expression_route", "_p1_spec")),
]
BY_NAME = {name: (cls, factory) for name, cls, factory in ROWS}


@lru_cache(maxsize=None)
def _request(name):
    cls, factory = BY_NAME[name]
    value = factory()
    spec = value if isinstance(value, ProblemSpec) else ProblemSpec.from_dict(value)
    spec.validate()
    artifact_dir = ARTIFACT_ROOT / "pipeline" / name
    result = run(spec, artifact_dir=artifact_dir, skip_formal=True, skip_continuous=True)
    if result.candidate_node is None:
        # The continuous layer is skipped here only for speed; for a kind whose
        # discrete layer is structurally inapplicable that leaves the derivative
        # check incomplete, and the output gate withholds the candidate. These
        # request-contract tests examine route codegen on the CHECKED candidate
        # (tests/_gate_access.py) -- but ONLY for that reason; any other withheld
        # reason still fails here.
        allowed = [["NUMERICAL_UNSUPPORTED"]]
        if getattr(spec.model.tangent, "finite_law_unavailable", ""):
            # A model with no finite law (Cox) also
            # leaves membership NOT_CHECKED, and is withheld without a Lean proof.
            allowed.append(["NUMERICAL_UNSUPPORTED", "TANGENT_NOT_CHECKED"])
        assert result.candidate_withheld.get("reason_codes") in allowed, result.to_dict()
    candidate, derivative = checked_candidate(result), checked_derivative(result)
    assert candidate is not None, result.to_dict()
    return spec, cls(), candidate, derivative


def _generate(spec, route, candidate, derivative):
    if getattr(route, "takes_compiled_derivative", False):
        return route.generate_with_derivative(spec, candidate, derivative)
    return route.generate(spec, candidate)


@pytest.mark.parametrize("name", BY_NAME)
def test_generator_metadata_matches_frozen_request(name):
    spec, route, candidate, derivative = _request(name)
    artifact = _generate(spec, route, candidate, derivative)
    contract = request_contract(spec, route, candidate, derivative)
    assert contract is not None, name
    assert contract.artifact_error(artifact) == "", name


@pytest.mark.parametrize("name", BY_NAME)
def test_no_proof_generation_in_request_reconstruction(name, monkeypatch):
    spec, route, candidate, derivative = _request(name)

    def forbidden(*args, **kwargs):
        raise AssertionError("request reconstruction called a proof generator")

    for cls in {type(r) for r in R.ALL_ROUTES} | {RetainedChainProjection, DAGBlockProjection}:
        monkeypatch.setattr(cls, "generate", forbidden)
        if hasattr(cls, "generate_with_derivative"):
            monkeypatch.setattr(cls, "generate_with_derivative", forbidden)
    monkeypatch.setattr(R, "span_certificate", forbidden)
    contract = request_contract(spec, route, candidate, derivative)
    assert contract is not None
    assert contract.expected_type


@pytest.mark.parametrize("name", BY_NAME)
def test_each_registered_family_refuses_fake_contract_and_semantic_mutants(name):
    spec, route, candidate, derivative = _request(name)
    contract = request_contract(spec, route, candidate, derivative)
    assert contract is not None
    artifact = _generate(spec, route, candidate, derivative)
    assert contract.artifact_error(artifact) == ""
    fake = dataclasses.replace(artifact, source="namespace AutoEIF.Generated\n"
                               "theorem autoeif_certificate : True := by trivial\n"
                               "end AutoEIF.Generated\n", expected_type="True",
                               candidate_binding=("True = True", "True = True"))
    assert "theorem type" in contract.artifact_error(fake)
    changes = [{"route": "unrelated"}, {"candidate_sha": "0" * 64},
               {"theorem_name": "AutoEIF.Generated.fake"}, {"expected_type": "True"},
               {"candidate_binding": None}, {"statement_names": None},
               {"candidate_binding": ("True = True",)}, {"statement_names": ("fake",)},
               {"scope": None}]
    for change in changes:
        assert contract.artifact_error(dataclasses.replace(artifact, **change)), (name, change)
    for field in dataclasses.fields(artifact.scope):
        if field.name == "notes":
            continue
        old = getattr(artifact.scope, field.name)
        changed_scope = copy.copy(artifact.scope)
        object.__setattr__(changed_scope, field.name, str(old) + "_CORRUPTED")
        assert "proof scope" in contract.artifact_error(dataclasses.replace(artifact, scope=changed_scope))
    # Notes/prose do not erase actual theorem premises or add mathematical credit.
    prose = dataclasses.replace(artifact, assumptions=(), scope=dataclasses.replace(artifact.scope, notes=()))
    assert contract.artifact_error(prose) == ""
    assert contract.expected_type == artifact.expected_type
    assert contract.bindings == tuple(artifact.candidate_binding)


@pytest.mark.parametrize("name", BY_NAME)
def test_candidate_mutation_changes_request_equations_without_redefining_derivative(name):
    spec, route, candidate, derivative = _request(name)
    correct = request_contract(spec, route, candidate, derivative)
    assert correct is not None
    wrong = Mul((Const(Fraction(-3)), candidate))
    if wrong == candidate:
        # A zero candidate still has an independently fixed raw equation.
        wrong = Const(Fraction(3))
    mutant = request_contract(spec, route, wrong, derivative)
    assert mutant is not None and mutant.candidate_sha != correct.candidate_sha
    artifact = _generate(spec, route, candidate, derivative)
    assert "candidate hash" in mutant.artifact_error(artifact)
    if name == "nuisance":
        assert len(correct.bindings) == len(mutant.bindings) == 3
        assert correct.bindings[0] != mutant.bindings[0]
        assert correct.bindings[1:] == mutant.bindings[1:]
    else:
        assert mutant.bindings[0] != correct.bindings[0], name
        # Every route's derivative equations retain the independently frozen
        # estimand/compiler derivative. Candidate-dependent coordinate binders
        # are unchanged for a scalar multiple of the same coordinates.
        if name == "cox_operator":
            # The model-form and observed-data headlines bind candidate twice.
            assert mutant.bindings[3] != correct.bindings[3]
            assert mutant.bindings[1:3] == correct.bindings[1:3]
        else:
            assert mutant.bindings[1:] == correct.bindings[1:], name


@pytest.mark.parametrize("name", ["retained_chain", "dag", "discounted"])
def test_actual_retained_derivative_mutation_is_separate(name):
    spec, route, candidate, derivative = _request(name)
    assert derivative is not None
    correct = request_contract(spec, route, candidate, derivative)
    wrong_derivative = Mul((Const(Fraction(-2)), derivative))
    mutant = request_contract(spec, route, candidate, wrong_derivative)
    assert correct is not None and mutant is not None
    assert mutant.candidate_sha == correct.candidate_sha
    assert mutant.bindings != correct.bindings
    assert "equations" in mutant.artifact_error(_generate(spec, route, candidate, derivative))
    with pytest.raises(ValueError, match="requires the retained derivative"):
        request_contract(spec, route, candidate, None)


def test_registered_class_inventory_and_custom_subclass_boundary():
    from autoeif.formal.ordinary_contract import ordinary_contract

    covered = {cls for _, cls, _ in ROWS} | {R.RepresenterFullTangent, R.ExpressionRepresenterFullTangent}
    excluded = {R.SelectedCompositionCore, R.ExpressionTargetDerivativeFullTangent}
    assert {type(route) for route in R.ALL_ROUTES} <= covered | excluded
    spec, _, candidate, derivative = _request("smooth")

    class CustomSmooth(R.ScalarEstimatingEquationSmooth):
        pass

    assert request_contract(spec, CustomSmooth(), candidate, derivative) is None
    assert ordinary_contract(spec, CustomSmooth(), candidate, derivative) is None


@pytest.mark.formal_resource
@pytest.mark.parametrize("name", ["smooth", "projected_span_linear"])
def test_new_examples_real_kernel_declarations(name, tmp_path):
    """Runs against the real kernel; skipped without the pinned Lean environment."""
    from autoeif.formal.config import DEFAULT_CONFIG
    from autoeif.formal.runner import check_artifact

    if not DEFAULT_CONFIG.available():
        pytest.skip("pinned Lean not available")
    spec, route, candidate, derivative = _request(name)
    contract = request_contract(spec, route, candidate, derivative)
    assert contract is not None
    artifact = _generate(spec, route, candidate, derivative)
    result = check_artifact(artifact.source, artifact.theorem_name, tmp_path / "positive.lean",
                            timeout=2400, expected_type=contract.expected_type,
                            candidate_binding=contract.bindings, prelude_pins=artifact.prelude_pins,
                            statement_names=contract.statement_names)
    (tmp_path / "positive.json").write_text(json.dumps(result.to_dict(), indent=2))
    (tmp_path / "positive.stdout").write_text(result.stdout)
    (tmp_path / "positive.stderr").write_text(result.stderr)
    assert result.status == "VERIFIED", result.to_dict()
    assert result.type_checked and result.candidate_bound and result.derivative_bound
    # A wrong externally required derivative equation retains the same source,
    # so failure must be at the replay binding rather than a malformed theorem.
    equations = list(contract.bindings)
    equations[1] = "True = False"
    bad = check_artifact(artifact.source, artifact.theorem_name, tmp_path / "wrong.lean",
                         timeout=2400, expected_type=contract.expected_type,
                         candidate_binding=tuple(equations), prelude_pins=artifact.prelude_pins,
                         statement_names=contract.statement_names)
    (tmp_path / "wrong.json").write_text(json.dumps(bad.to_dict(), indent=2))
    (tmp_path / "wrong.stdout").write_text(bad.stdout)
    (tmp_path / "wrong.stderr").write_text(bad.stderr)
    assert bad.status != "VERIFIED", bad.to_dict()
    assert not bad.derivative_bound
