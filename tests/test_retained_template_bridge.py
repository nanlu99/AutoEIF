"""The retained-derivative/template binding (a symbolic comparison, not Lean-proved): positives and mutation controls.

No Lean. These pin what the bridge accepts (exact equality, or equality up to a
constant that a mean-zero tangent direction cannot see) and that a corrupted
retained derivative is refused rather than silently bound.
"""
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoeif.formal.retained_template_bridge import (
    BOUND_STATUSES,
    TEMPLATE_RENDERERS,
    bind_retained_derivative,
    compare,
)
from autoeif.ir import Add, Const, Expectation, Mul, Obs
from autoeif.spec import ProblemSpec

MEAN = ProblemSpec.from_dict({
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
})
Y = Obs("Y")


def route(name, takes=False):
    return SimpleNamespace(name=name, takes_compiled_derivative=takes)


def test_identical_retained_derivative_and_template_are_equal():
    assert compare(Y, Y)[0] == "EQUAL"


def test_a_centred_retained_derivative_equals_the_template_up_to_a_constant():
    centred = Add((Y, Mul((Const(Fraction(-1)), Expectation(Y)))))
    status, difference = compare(centred, Y)
    assert status == "EQUAL_MOD_CONSTANT"
    assert "_star" not in difference


@pytest.mark.parametrize("mutant", [
    Mul((Const(Fraction(2)), Y)),          # scale
    Mul((Const(Fraction(-1)), Y)),         # sign
    Mul((Y, Y)),                           # wrong functional (second moment)
])
def test_an_observation_dependent_difference_is_refused(mutant):
    status, difference = compare(mutant, Y)
    assert status == "REFUSED"
    assert "Y_star" in difference


def test_the_mean_route_binds_its_retained_derivative_by_the_trusted_step():
    binding = bind_retained_derivative(MEAN, route("representer_full_tangent"), Y)
    assert binding.status == "EQUAL"
    assert binding.bound
    record = binding.to_dict()
    assert record["trusted_symbolic_step"] is True
    assert record["lean_proved"] is False
    assert record["template"] == "autoeif.formal.routes:representer_for"
    assert record["derivative_sha"] and record["template_sha"]


def test_a_corrupted_retained_derivative_is_not_bound():
    binding = bind_retained_derivative(
        MEAN, route("representer_full_tangent"), Mul((Const(Fraction(2)), Y)))
    assert binding.status == "REFUSED"
    assert not binding.bound
    assert "not shown equal" in binding.reason


def _nuisance_arm_binding_data():
    from autoeif.formal.routes import NuisanceRepresenterFullTangent, nuisance_representer_for
    from autoeif.ir import ScalarParam

    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "potential_outcome_mean", "outcome": "Y",
                     "treatment": "X", "covariate": "Z", "level": 0},
        "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"]}})
    h, _ = nuisance_representer_for(spec)
    derivative = Add((h, Mul((Const(Fraction(-1)), ScalarParam("psi_0")))))
    definitions = {"pi0": ("P", "Eq(X, 0)", frozenset({"Z"})),
                   "m0": ("E", "Y", frozenset({"Z", "Eq(X, 0)"}))}
    return spec, NuisanceRepresenterFullTangent(), derivative, definitions


def test_nuisance_arm_template_binds_only_the_retained_derivative():
    spec, selected, derivative, definitions = _nuisance_arm_binding_data()
    good = bind_retained_derivative(
        spec, selected, derivative, derivation_definitions=definitions)
    assert good.bound and good.status == "EQUAL_MOD_CONSTANT"
    assert good.to_dict()["trusted_symbolic_step"] and not good.to_dict()["lean_proved"]
    assert good.template.endswith(":nuisance_template")
    bad = bind_retained_derivative(
        spec, selected, Add((derivative, Obs("Y"))), derivation_definitions=definitions)
    assert bad.status == "REFUSED" and not bad.bound


@pytest.mark.parametrize("corruption", ["missing", "wrong_arm", "ambiguous"])
def test_nuisance_arm_template_refuses_unjustified_nuisance_definitions(corruption):
    spec, selected, derivative, definitions = _nuisance_arm_binding_data()
    if corruption == "missing":
        definitions = {}
    elif corruption == "wrong_arm":
        definitions["pi0"] = ("P", "Eq(X, 1)", frozenset({"Z"}))
    else:
        signature = definitions.pop("m0")
        definitions.update({"other_m": signature, "another_m": signature})
    refused = bind_retained_derivative(
        spec, selected, derivative, derivation_definitions=definitions)
    assert refused.status == "REFUSED" and not refused.bound


def test_nuisance_candidate_changes_do_not_change_the_derivative_expectation():
    spec, selected, derivative, _ = _nuisance_arm_binding_data()
    honest = selected.generate(spec, derivative)
    changed = selected.generate(spec, Add((derivative, Obs("Y"))))
    assert honest.candidate_binding[0] != changed.candidate_binding[0]
    assert honest.candidate_binding[1:] == changed.candidate_binding[1:]


def test_nuisance_request_freezes_all_equations_without_calling_the_generator(monkeypatch):
    from dataclasses import replace

    from autoeif.formal.request_contract import request_contract

    spec, selected, derivative, _ = _nuisance_arm_binding_data()
    artifact = selected.generate(spec, derivative)

    def forbidden(*args, **kwargs):
        raise AssertionError("request contract invoked proof generation")

    monkeypatch.setattr(type(selected), "generate", forbidden)
    contract = request_contract(spec, selected, derivative, derivative)
    assert contract is not None and len(contract.bindings) == 3
    assert contract.artifact_error(artifact) == ""
    for index in range(3):
        missing = artifact.candidate_binding[:index] + artifact.candidate_binding[index + 1:]
        assert contract.artifact_error(replace(artifact, candidate_binding=missing))


def test_a_route_rendering_the_retained_node_needs_no_bridge():
    binding = bind_retained_derivative(
        MEAN, route("discounted_policy_value", takes=True), Y,
        conditions=("source domain condition",))
    assert binding.status == "LEAN_RENDERED"
    assert binding.bound
    assert binding.to_dict()["trusted_symbolic_step"] is False
    assert "direct IR-to-Lean rendering" in binding.method
    assert "sympy" not in binding.method.lower()
    assert binding.conditions == ("source domain condition",)
    assert binding.lean_proved is False


def test_an_unmapped_route_is_refused_not_assumed():
    binding = bind_retained_derivative(MEAN, route("cox_score_operator"), Y)
    assert binding.status == "REFUSED"
    assert not binding.bound


def test_a_missing_retained_derivative_is_refused():
    binding = bind_retained_derivative(MEAN, route("representer_full_tangent"), None)
    assert binding.status == "REFUSED"
    assert "no compiled derivative" in binding.reason


def test_the_map_is_keyed_by_route_names_not_cases():
    import re

    assert BOUND_STATUSES == {"LEAN_RENDERED", "EQUAL", "EQUAL_MOD_CONSTANT",
                              "EQUAL_MOD_CONSTANT_ON_SUPPORT", "CERTIFIED_CANDIDATE_IDENTITY"}
    for name in TEMPLATE_RENDERERS:
        assert not re.search(r"\b[A-F]\d\d\b", name)


# ------------------------------------------------- definitional nuisance alias

MAR = ProblemSpec.from_dict({
    "estimand": {"kind": "mar_mean", "outcome": "Y", "indicator": "R", "covariate": "Z"},
    "model": {"kind": "nonparametric", "observation": ["Y", "R", "Z"]},
})


def _mar_definitions(pi=("P", "Eq(R, 1)", frozenset({"Z"})),
                     mu=("E", "Y", frozenset({"Eq(R, 1)", "Z"}))):
    return {"pi": pi, "mu1": mu, "fZ": ("E", "1", frozenset())}


def _mar_retained():
    """The MAR representer in the DERIVATION's vocabulary (pi, mu1)."""
    from autoeif.formal.retained_template_bridge import _rename_nuisances
    from autoeif.formal.routes import mar_representer_for

    return _rename_nuisances(mar_representer_for(MAR), {"pi1": "pi", "m1": "mu1"})


def test_a_template_in_its_own_vocabulary_binds_through_a_definitional_alias():
    binding = bind_retained_derivative(MAR, route("mar_mean_library_adapter"), _mar_retained(),
                                       derivation_definitions=_mar_definitions())
    assert binding.status == "EQUAL"
    assert dict(binding.aliases) == {"pi1": "pi", "m1": "mu1"}
    assert binding.to_dict()["definitional_aliases"]


def test_without_definitions_a_renamed_nuisance_is_not_identified():
    binding = bind_retained_derivative(MAR, route("mar_mean_library_adapter"), _mar_retained())
    assert binding.status == "REFUSED"


def test_a_nuisance_with_a_different_definition_is_never_aliased():
    wrong = _mar_definitions(mu=("E", "Y", frozenset({"Eq(R, 0)", "Z"})))  # the other arm
    binding = bind_retained_derivative(MAR, route("mar_mean_library_adapter"), _mar_retained(),
                                       derivation_definitions=wrong)
    assert binding.status == "REFUSED"
    assert not binding.aliases
    assert "no derivation nuisance with the same definition" in binding.reason


def test_an_ambiguous_definition_is_refused():
    defs = dict(_mar_definitions(), pi_copy=("P", "Eq(R, 1)", frozenset({"Z"})))
    binding = bind_retained_derivative(MAR, route("mar_mean_library_adapter"), _mar_retained(),
                                       derivation_definitions=defs)
    assert binding.status == "REFUSED"
    assert "several" in binding.reason


# ------------------------------------------------------ finite cell support

A = Obs("A")


def test_a_difference_constant_on_every_declared_cell_is_bound():
    # A**2 - A is not the zero polynomial, but it is 0 on A in {0, 1}.
    status, detail = compare(Mul((A, A)), A, {"A": (0, 1)})
    assert status == "EQUAL_MOD_CONSTANT_ON_SUPPORT"
    assert "2 cells" in detail


def test_without_the_declared_support_the_binary_identity_is_not_used():
    assert compare(Mul((A, A)), A)[0] == "REFUSED"


def test_a_difference_that_varies_between_cells_is_refused():
    status, _ = compare(Mul((Const(Fraction(2)), A)), A, {"A": (0, 1)})
    assert status == "REFUSED"


# --------------------------------------------- certified-candidate identity

def test_a_full_tangent_text_route_binds_the_retained_candidate_by_identity():
    binding = bind_retained_derivative(
        MEAN, route("scalar_estimating_equation_threshold"), Y, candidate=Y)
    assert binding.status == "CERTIFIED_CANDIDATE_IDENTITY"
    assert binding.bound
    # It rests on the symbolic implicit-function step, so it is labelled as a symbolic step, not Lean-proved.
    assert binding.to_dict()["trusted_symbolic_step"] is True
    assert "kernel VERIFIED" in binding.reason
    assert any("implicit-function" in c for c in binding.conditions)


def test_a_retained_derivative_other_than_the_candidate_is_refused_on_a_text_route():
    binding = bind_retained_derivative(
        MEAN, route("scalar_estimating_equation_threshold"), Y,
        candidate=Mul((Const(Fraction(2)), Y)))
    assert binding.status == "REFUSED"


# ------------------------------------------- through the production pipeline

def _no_kernel(monkeypatch):
    from autoeif import pipeline
    from autoeif.formal.runner import LeanResult

    def unavailable(source, theorem, path, **kwargs):
        return LeanResult(status="UNAVAILABLE", theorem=theorem,
                          reason="retained-derivative bridge wiring only; no kernel run")

    monkeypatch.setattr(pipeline, "check_artifact", unavailable)


def test_the_pipeline_records_its_retained_derivative_binding(monkeypatch, tmp_path):
    from autoeif import pipeline

    _no_kernel(monkeypatch)
    result = pipeline.run(MEAN, artifact_dir=tmp_path, skip_continuous=True)
    assert result.route == "representer_full_tangent"
    binding = result.retained_derivative_binding
    assert binding["bound"] and binding["status"] in ("EQUAL", "EQUAL_MOD_CONSTANT")
    assert binding["derivative_sha"] == result.derivative_sha
    assert result.to_dict()["retained_derivative_binding"] == binding
    assert result.verdict is not pipeline.Verdict.FORMALLY_VERIFIED


def test_a_corrupted_compiled_derivative_is_refused_by_the_pipeline(monkeypatch, tmp_path):
    from autoeif import pipeline

    build = pipeline._build_and_derive

    def corrupt(*args, **kwargs):
        raw, nuisances, parameters, result = build(*args, **kwargs)
        result.compiled_derivative = 2 * result.compiled_derivative
        return raw, nuisances, parameters, result

    monkeypatch.setattr(pipeline, "_build_and_derive", corrupt)
    _no_kernel(monkeypatch)
    result = pipeline.run(MEAN, artifact_dir=tmp_path, skip_continuous=True)
    assert result.route == "representer_full_tangent"
    binding = result.retained_derivative_binding
    assert binding["status"] == "REFUSED" and not binding["bound"]


# ----------------------------------------------------- refusal edge cases

from autoeif.ir import CondExp  # noqa: E402


def test_a_conditional_expectation_is_observation_dependent_not_a_constant():
    status, difference = compare(CondExp(Y, ("Z",)), Expectation(Y))
    assert status == "REFUSED"
    assert "Z_star" in difference


def test_metadata_alone_does_not_grant_the_template_interpretation():
    # A route that merely DECLARES a template derivative, without a registered,
    # validated template contract, is refused: a missing compiled derivative is
    # not an exemption.
    impostor = SimpleNamespace(name="cox_score_operator", takes_compiled_derivative=False,
                               derivative_binding="estimand_template")
    binding = bind_retained_derivative(MEAN, impostor, None)
    assert binding.status == "REFUSED"
    assert "no registered template contract" in binding.reason


def test_a_same_named_class_from_elsewhere_is_not_the_registered_route():
    # The registry is keyed by module.qualname: a real class merely NAMED like
    # the registered route, with the template declaration, earns nothing.
    CoxScoreOperatorRoute = type("CoxScoreOperatorRoute", (), {
        "name": "cox_score_operator", "takes_compiled_derivative": False,
        "derivative_binding": "estimand_template"})
    binding = bind_retained_derivative(MEAN, CoxScoreOperatorRoute(), None)
    assert binding.status == "REFUSED"
    assert "no registered template contract" in binding.reason


def test_the_template_registry_names_real_route_classes():
    from autoeif.formal.retained_template_bridge import (
        TEMPLATE_DERIVATIVE_CONTRACTS,
        template_contract_key,
    )
    from autoeif.formal.routes import ALL_ROUTES

    registered = {template_contract_key(r) for r in ALL_ROUTES}
    assert set(TEMPLATE_DERIVATIVE_CONTRACTS) <= registered
    for r in ALL_ROUTES:
        if template_contract_key(r) in TEMPLATE_DERIVATIVE_CONTRACTS:
            assert getattr(r, "derivative_binding", "") == "estimand_template"


def test_the_registered_template_route_is_pending_validation_never_bound():
    from autoeif.formal.routes import CoxScoreOperatorRoute

    binding = bind_retained_derivative(MEAN, CoxScoreOperatorRoute(), None)
    assert binding.status == "ESTIMAND_TEMPLATE_BY_DESIGN"
    assert not binding.bound
    assert any("hand-supplied library model" in c for c in binding.conditions)


def test_a_template_route_cannot_shadow_a_retained_compiled_derivative():
    from autoeif.formal.routes import CoxScoreOperatorRoute

    binding = bind_retained_derivative(MEAN, CoxScoreOperatorRoute(), Y)
    assert binding.status == "REFUSED"
    assert "cannot stand in" in binding.reason


def test_a_route_identifying_by_definition_refuses_without_definitions():
    binding = bind_retained_derivative(MAR, route("mar_mean_library_adapter"), _mar_retained(),
                                       derivation_definitions={})
    assert binding.status == "REFUSED"
    assert "no nuisance definitions" in binding.reason


def test_a_template_nuisance_the_derivation_never_registered_is_refused():
    from autoeif.ir import Nuisance

    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"]}})
    # The mean template has no nuisances; use a contrived template route instead.
    import autoeif.formal.retained_template_bridge as bridge

    bridge.TEMPLATE_RENDERERS["__test_named__"] = (
        "tests.test_retained_template_bridge:_named_template",)
    try:
        ok = bind_retained_derivative(spec, route("__test_named__"),
                                      Nuisance("g", (Obs("Y"),)),
                                      derivation_nuisances=("g",))
        bridge.TEMPLATE_RENDERERS["__test_ghost__"] = (
            "tests.test_retained_template_bridge:_ghost_template",)
        # The template names an atom 'g' that cancels; the retained derivative
        # never produces it and the derivation never declares it.
        missing = bind_retained_derivative(spec, route("__test_ghost__"), Obs("Y"),
                                           derivation_nuisances=("h",))
    finally:
        del bridge.TEMPLATE_RENDERERS["__test_named__"]
        bridge.TEMPLATE_RENDERERS.pop("__test_ghost__", None)
    assert ok.status == "EQUAL"
    assert any("BY NAME" in c for c in ok.conditions)
    assert missing.status == "REFUSED"
    assert "not registered" in missing.reason


def _ghost_template(spec):
    from autoeif.ir import Nuisance

    g = Nuisance("g", (Obs("Y"),))
    return Add((g, Mul((Const(Fraction(-1)), g)), Obs("Y")))


def _named_template(spec):
    from autoeif.ir import Nuisance

    return Nuisance("g", (Obs("Y"),))


def test_every_binding_records_its_premises():
    binding = bind_retained_derivative(MEAN, route("representer_full_tangent"), Y)
    assert any("mean-zero" in c for c in binding.conditions)
    assert any("nonzero" in c for c in binding.conditions)


def test_cell_bindings_name_the_declared_binary_coordinates():
    from autoeif.formal.retained_template_bridge import TEMPLATE_SUPPORTS

    assert set(TEMPLATE_SUPPORTS) == {
        "modified_treatment_policy_longitudinal", "stochastic_mediation_tilt",
        "transported_mediation", "incremental_propensity_longitudinal",
        "incremental_propensity_mean"}


# ------------------------------------------------------------- proof scope

def _proved_scope(**kw):
    from autoeif.formal.scope import ProofScope

    return ProofScope(lean_typechecked=True, axiom_audit="PASS", candidate_representation="PROVED",
                      candidate_membership="PROVED", tangent_connection="STRUCTURAL", **kw)


@pytest.mark.parametrize("binding,compiled,template,basis", [
    ("BOUND", True, False, "COMPILED_DERIVATIVE"),
    ("REFUSED", False, False, "NONE"),
    ("NOT_RECORDED", False, False, "NONE"),
    ("ESTIMAND_TEMPLATE_BY_DESIGN", False, True, "ESTIMAND_TEMPLATE"),
])
def test_each_binding_status_decides_certification_strictly(binding, compiled, template, basis):
    from autoeif.formal.scope import ProofScope

    scope = _proved_scope(retained_derivative_binding=binding)
    assert scope.certified_eif_relative_to_compiled_derivative is compiled
    assert scope.certified_eif_relative_to_estimand_template is template
    assert scope.certification_basis == basis
    again = ProofScope.from_dict(scope.to_dict())
    assert again.retained_derivative_binding == binding
    assert again.certified_eif_relative_to_compiled_derivative is compiled
    assert again.certified_eif_relative_to_estimand_template is template
    if binding != "BOUND":
        assert "relative to that compiled derivative" not in scope.headline()
        expected = {
            "REFUSED": "the retained-derivative binding was refused",
            "NOT_RECORDED": "No retained-derivative binding was recorded",
            "ESTIMAND_TEMPLATE_BY_DESIGN": "No independently compiled derivative exists",
        }[binding]
        assert any(expected in u for u in scope.undischarged())


def test_a_scope_without_a_recorded_binding_is_never_certified():
    # The loophole this pins: an otherwise fully proved scope with no binding
    # (the default, or a payload without the field) must not be certified relative to anything.
    from autoeif.formal.scope import ProofScope

    assert not _proved_scope().certified_eif_relative_to_compiled_derivative
    legacy = _proved_scope().to_dict()
    assert "retained_derivative_binding" not in legacy
    assert ProofScope.from_dict(legacy).certification_basis == "NONE"


def test_a_forged_payload_cannot_assert_certification():
    from autoeif.formal.scope import ProofScope

    forged = _proved_scope(retained_derivative_binding="REFUSED").to_dict()
    forged["certified_eif_relative_to_compiled_derivative"] = True
    forged["certified_eif_relative_to_estimand_template"] = True
    forged["certification_basis"] = "COMPILED_DERIVATIVE"
    parsed = ProofScope.from_dict(forged)
    assert parsed.certification_basis == "NONE"


def test_a_bound_derivative_does_not_rescue_an_unchecked_kernel():
    from autoeif.formal.scope import ProofScope

    scope = ProofScope(axiom_audit="PASS", candidate_representation="PROVED",
                       candidate_membership="PROVED", tangent_connection="STRUCTURAL",
                       retained_derivative_binding="BOUND")
    assert scope.certification_basis == "NONE"


def test_the_template_headline_never_claims_a_compiled_derivative():
    headline = _proved_scope(retained_derivative_binding="ESTIMAND_TEMPLATE_BY_DESIGN").headline()
    assert "TEMPLATE-DEFINED" in headline and "NO independently" in headline
    assert "relative to that compiled derivative" not in headline


def test_the_binding_round_trips_and_is_omitted_when_not_recorded():
    import pytest as _pytest

    from autoeif.formal.scope import ProofScope, ScopeError

    assert "retained_derivative_binding" not in ProofScope().to_dict()
    scope = ProofScope(retained_derivative_binding="ESTIMAND_TEMPLATE_BY_DESIGN")
    again = ProofScope.from_dict(scope.to_dict())
    assert again.retained_derivative_binding == "ESTIMAND_TEMPLATE_BY_DESIGN"
    with _pytest.raises(ScopeError):
        ProofScope(retained_derivative_binding="MAYBE")


def test_the_real_mar_derivation_binds_through_its_own_definitions(monkeypatch, tmp_path):
    import json
    from pathlib import Path as _Path

    from autoeif import pipeline

    _no_kernel(monkeypatch)
    root = _Path(__file__).resolve().parents[1]
    spec = ProblemSpec.from_dict(json.loads((root / "examples/specs/mar_mean_aipw.json").read_text()))
    result = pipeline.run(spec, artifact_dir=tmp_path, skip_continuous=True)
    assert result.route == "mar_mean_library_adapter"
    binding = result.retained_derivative_binding
    assert binding["bound"], binding
    assert sorted(map(tuple, binding["definitional_aliases"])) == [("m1", "mu1"), ("pi1", "pi")]
    assert result.proof_scope.retained_derivative_binding == "BOUND"


def test_an_atom_the_retained_derivative_itself_contains_counts_as_registered():
    import autoeif.formal.retained_template_bridge as bridge
    from autoeif.ir import Nuisance

    spec = MEAN
    bridge.TEMPLATE_RENDERERS["__test_named__"] = (
        "tests.test_retained_template_bridge:_named_template",)
    try:
        # 'g' is not declared by the derivation, but its own retained derivative
        # contains it (introduced by a symbolic closure step): identified by name.
        ok = bind_retained_derivative(spec, route("__test_named__"),
                                      Nuisance("g", (Obs("Y"),)), derivation_nuisances=("h",))
    finally:
        del bridge.TEMPLATE_RENDERERS["__test_named__"]
    assert ok.status == "EQUAL", ok.reason


# ------------------------------------- end to end: adjudication and template

def _kernel_verified(monkeypatch, *, derivative_bound=True):
    from autoeif import pipeline
    from autoeif.formal.runner import STANDARD_AXIOMS, LeanResult

    def verified(source, theorem, path, **kwargs):
        return LeanResult(status="VERIFIED", theorem=theorem, candidate_bound=True,
                          derivative_bound=derivative_bound, axioms=sorted(STANDARD_AXIOMS),
                          type_checked=True, expected_type=kwargs.get("expected_type", ""))

    monkeypatch.setattr(pipeline, "check_artifact", verified)


def test_a_bound_certificate_is_formally_verified(monkeypatch, tmp_path):
    from autoeif import pipeline

    _kernel_verified(monkeypatch)
    result = pipeline.run(MEAN, artifact_dir=tmp_path, skip_continuous=True)
    assert result.proof_scope.retained_derivative_binding == "BOUND"
    assert result.proof_scope.certification_basis == "COMPILED_DERIVATIVE"
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED


def test_a_kernel_pass_with_a_refused_binding_is_not_formally_verified(monkeypatch, tmp_path):
    from autoeif import pipeline

    build = pipeline._build_and_derive

    def corrupt(*args, **kwargs):
        raw, nuisances, parameters, result = build(*args, **kwargs)
        result.compiled_derivative = 2 * result.compiled_derivative
        return raw, nuisances, parameters, result

    monkeypatch.setattr(pipeline, "_build_and_derive", corrupt)
    _kernel_verified(monkeypatch)
    result = pipeline.run(MEAN, artifact_dir=tmp_path, skip_continuous=True)
    assert result.formal.status == "VERIFIED"           # the kernel's answer stays on record
    assert result.proof_scope.retained_derivative_binding == "REFUSED"
    assert result.proof_scope.certification_basis == "NONE"
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert any("not reported as FORMALLY_VERIFIED" in w for w in result.warnings)


def _c02(tmp_path):
    sys_path = str(Path(__file__).resolve().parents[1])
    import sys

    for extra in (sys_path, sys_path + "/scripts"):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    from run_literature_eif_benchmarks import load_manifest

    from autoeif.lift import lift_dsl_estimand, run_lifted
    from benchmarks.literature_eif.harness.runner import _derive_dsl, load_case

    row = next(r for r in load_manifest().rows if r.benchmark_id.startswith("C02_"))
    derived = _derive_dsl(load_case(row))
    lift = lift_dsl_estimand(derived["bundle"].estimand,
                             density_bindings=dict(derived["eif_result"].density_bindings or {}))
    # C02's finite-law layer is inapplicable, so its continuous verifier is the
    # only independent corroboration: without it the proof is uncorroborated.
    return run_lifted(lift, skip_formal=False, artifact_dir=tmp_path)


def test_the_validated_template_route_is_certified_as_a_template(monkeypatch, tmp_path):
    from autoeif import pipeline

    _kernel_verified(monkeypatch)
    pres = _c02(tmp_path)
    assert pres.route == "cox_score_operator"
    assert pres.retained_derivative_binding["template_contract"].startswith("tamper-checked")
    scope = pres.proof_scope
    assert scope.retained_derivative_binding == "ESTIMAND_TEMPLATE_BY_DESIGN"
    assert scope.certification_basis == "ESTIMAND_TEMPLATE"
    assert not scope.certified_eif_relative_to_compiled_derivative
    assert pres.verdict == pipeline.Verdict.FORMALLY_VERIFIED


def test_tampered_template_bindings_are_refused(monkeypatch, tmp_path):
    from dataclasses import replace

    from autoeif import pipeline
    from autoeif.formal.routes import CoxScoreOperatorRoute

    real = CoxScoreOperatorRoute.generate

    def tampered(self, spec, candidate):
        artifact = real(self, spec, candidate)
        return replace(artifact, candidate_binding=tuple(artifact.candidate_binding)[:2])

    monkeypatch.setattr(CoxScoreOperatorRoute, "generate", tampered)
    _kernel_verified(monkeypatch)
    pres = _c02(tmp_path)
    assert pres.retained_derivative_binding["status"] == "REFUSED"
    assert "template contract" in pres.retained_derivative_binding["reason"]
    assert pres.proof_scope.certification_basis == "NONE"
    assert pres.verdict != pipeline.Verdict.FORMALLY_VERIFIED


def test_template_bindings_the_kernel_did_not_elaborate_are_refused(monkeypatch, tmp_path):
    from autoeif import pipeline

    _kernel_verified(monkeypatch, derivative_bound=False)
    pres = _c02(tmp_path)
    assert pres.proof_scope.retained_derivative_binding == "REFUSED"
    assert pres.verdict != pipeline.Verdict.FORMALLY_VERIFIED
