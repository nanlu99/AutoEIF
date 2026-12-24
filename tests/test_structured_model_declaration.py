"""Prose cannot establish a tangent space, and a label cannot make a term fixed.

``DSLModelDeclaration`` holds a free-text description. That is fine as an echoed
premise and useless as geometry: nothing downstream can tell a nonparametric
joint model from a restricted one by reading a sentence, so no step may reason
as if the tangent space were full.

Separately, B01's whole argument rests on ``G_0`` not moving with ``F``. The
pipeline expresses "fixed" by leaving ``p_0`` unregistered so no perturbation
rule touches it -- but an unregistered atom is also indistinguishable from an
unknown one, which is why a case report stops at ``p_0`` until it is declared. Declaring it
supplies what the name cannot; checking the declaration is what stops the label
from being applied to something the derivation actually perturbs.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from autoeif import derive_report
from autoeif.dsl_report import (
    FIXED_REFERENCE_DENSITY,
    NONPARAMETRIC_JOINT,
    RESTRICTED,
    UNDECLARED_TANGENT,
    DSLFixedFunction,
    DSLModelDeclaration,
    DSLReproduction,
    DSLVariable,
)
from autoeif.symbols import reset_registry

OBS = (DSLVariable("X", True), DSLVariable("R", False), DSLVariable("Y", True))
DESC = "Locally nonparametric joint-density model for (X, R, Y)."
P_0 = DSLFixedFunction(
    name="p_0", coordinates=("X",), role=FIXED_REFERENCE_DENSITY,
    definition="Lebesgue density of the fixed, known reference population G_0.")


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _b01_builder():
    mod = __import__(
        "benchmarks.literature_eif.specs.B01_reference_population_mean",
        fromlist=["CASE"])
    return lambda: mod.CASE.build().estimand


def _report(tmp_path, *, model, builder=None):
    report = derive_report(
        builder or _b01_builder(), model=model,
        reproduction=DSLReproduction(("python", "-c", "pass"), str(tmp_path)))
    return report.to_dict()


# --------------------------------------------------------------------------
# tangent geometry is declared, or it is undeclared -- never inferred
# --------------------------------------------------------------------------

def test_an_undeclared_model_records_undeclared_not_full():
    model = DSLModelDeclaration(OBS, DESC)
    assert model.tangent_geometry() == UNDECLARED_TANGENT
    assert model.tangent is None


def test_a_restricted_declaration_is_kept_as_restricted():
    model = DSLModelDeclaration(OBS, DESC, tangent=RESTRICTED)
    assert model.tangent_geometry() == RESTRICTED
    assert model.tangent_geometry() != NONPARAMETRIC_JOINT


def test_an_unknown_tangent_word_is_refused():
    with pytest.raises(ValueError, match="unknown tangent declaration"):
        DSLModelDeclaration(OBS, DESC, tangent="full")


def test_the_declared_geometry_reaches_the_report(tmp_path):
    payload = _report(tmp_path,
                      model=DSLModelDeclaration(OBS, DESC,
                                                tangent=NONPARAMETRIC_JOINT,
                                                fixed_functions=(P_0,)))
    assert payload["tangent_geometry"] == NONPARAMETRIC_JOINT
    # Declaring geometry is not a verification result.
    assert payload["outcome"] == "DERIVED_UNVERIFIED"
    assert payload["formal_status"] == "NOT_ATTEMPTED"


# --------------------------------------------------------------------------
# a fixed function must actually be fixed
# --------------------------------------------------------------------------

def test_declaring_a_perturbed_atom_as_fixed_is_refused(tmp_path):
    """``y`` is a registered nuisance: the derivation moves it with the law.
    Calling it fixed would make the report contradict the derivation."""
    liar = DSLFixedFunction(name="y", coordinates=("X",),
                            role=FIXED_REFERENCE_DENSITY,
                            definition="pretend this does not move with F")
    payload = _report(tmp_path,
                      model=DSLModelDeclaration(OBS, DESC,
                                                tangent=NONPARAMETRIC_JOINT,
                                                fixed_functions=(liar,)))
    assert payload["outcome"] == "FAILED"
    assert payload["error"]["stage"] == "model_validation"
    assert "moves with the law" in payload["error"]["message"]


def test_a_coordinate_outside_the_observation_is_refused():
    with pytest.raises(ValueError, match="not observation coordinates"):
        DSLModelDeclaration(OBS, DESC, fixed_functions=(
            DSLFixedFunction("p_0", ("W",), FIXED_REFERENCE_DENSITY, "on W"),))


def test_an_undefined_or_unnamed_fixed_object_is_refused():
    with pytest.raises(ValueError, match="state what"):
        DSLFixedFunction("p_0", ("X",), FIXED_REFERENCE_DENSITY, "   ")
    with pytest.raises(ValueError, match="declare the coordinates"):
        DSLFixedFunction("p_0", (), FIXED_REFERENCE_DENSITY, "a density")
    with pytest.raises(ValueError, match="unknown fixed-function role"):
        DSLFixedFunction("p_0", ("X",), "whatever", "a density")


def test_domination_is_recorded_as_an_open_condition_not_discharged(tmp_path):
    """Declaring the reference density does not establish that it is dominated
    by the selected measure. That is exactly the premise a proof must carry."""
    payload = _report(tmp_path,
                      model=DSLModelDeclaration(OBS, DESC,
                                                tangent=NONPARAMETRIC_JOINT,
                                                fixed_functions=(P_0,)))
    declared = [c for c in payload["conditions"]
                if c["origin"] == "declared_fixed_function"]
    assert declared, "the declaration recorded no obligation at all"
    assert all(c["discharged"] is False for c in declared)
    assert any("absolutely continuous" in c["statement"] for c in declared)
    assert any("does not establish domination" in c["statement"] for c in declared)


# --------------------------------------------------------------------------
# the blocker the declaration exists to clear
# --------------------------------------------------------------------------

def test_b01_encodes_to_verification_ir_with_a_sealed_density_table(tmp_path):
    payload = _report(tmp_path,
                      model=DSLModelDeclaration(OBS, DESC,
                                                tangent=NONPARAMETRIC_JOINT,
                                                fixed_functions=(P_0,)))
    ir = payload["verification_ir"]
    assert ir["status"] == "ENCODED_NOT_VERIFIED", ir.get("reason")
    assert ir["candidate_sha256"]
    # The table the IR was encoded against is identified, not merely present.
    assert ir["density_table_sha256"] == payload["density_bindings"]["table_sha256"]
    assert set(payload["density_bindings"]["bindings"]) >= {"f_X_R", "p_0"}
    assert [f["name"] for f in payload["fixed_functions"]] == ["p_0"]

    # Encoding is an encoding fact. It is not verification.
    assert payload["outcome"] == "DERIVED_UNVERIFIED"
    assert payload["eif_claim"] != "PROVED"


def test_without_the_fixed_declaration_the_report_still_stops_at_p_0(tmp_path):
    """The declaration is load-bearing: removing it must restore the refusal,
    not silently fall back to treating an unknown atom as a nuisance."""
    payload = _report(tmp_path, model=DSLModelDeclaration(
        OBS, DESC, tangent=NONPARAMETRIC_JOINT))
    ir = payload["verification_ir"]
    assert ir["status"] == "UNSUPPORTED"
    assert "p_0" in ir["reason"]
    assert payload["fixed_functions"] == []


def test_a_fixed_name_colliding_with_a_generated_head_is_refused(tmp_path):
    """One symbol cannot be both the fixed reference density and a density the
    derivation generates and perturbs."""
    collide = DSLFixedFunction("f_X_R", ("X",), FIXED_REFERENCE_DENSITY,
                               "claim the generated joint density is fixed")
    payload = _report(tmp_path,
                      model=DSLModelDeclaration(OBS, DESC,
                                                tangent=NONPARAMETRIC_JOINT,
                                                fixed_functions=(collide,)))
    assert payload["outcome"] == "FAILED"
    assert "cannot be both fixed and perturbed" in payload["error"]["message"]


def test_the_written_bundle_carries_the_table(tmp_path):
    report = derive_report(
        _b01_builder(),
        model=DSLModelDeclaration(OBS, DESC, tangent=NONPARAMETRIC_JOINT,
                                  fixed_functions=(P_0,)),
        reproduction=DSLReproduction(("python", "-c", "pass"), str(tmp_path)))
    out = Path(tmp_path) / "bundle"
    report.write_bundle(out)
    written = json.loads((out / "report.json").read_text())
    assert written["density_bindings"]["table_sha256"] == \
        report.to_dict()["density_bindings"]["table_sha256"]


# --------------------------------------------------------------------------
# a declared scalar parameter is not an escaped binder
# --------------------------------------------------------------------------

def _e07_builder():
    mod = __import__(
        "benchmarks.literature_eif.specs.E07_dose_response_point_negative",
        fromlist=["CASE"])
    return lambda: mod.CASE.build().estimand


E_OBS = (DSLVariable("Y", True), DSLVariable("A", True), DSLVariable("L", False))


def test_an_undeclared_free_symbol_is_refused_as_possibly_an_escaped_binder(tmp_path):
    """E07's candidate legitimately depends on the dose ``c``. Undeclared, the
    IR cannot tell that from an integration variable that escaped its binder --
    two situations with opposite meanings -- so it refuses."""
    payload = _report(tmp_path, builder=_e07_builder(),
                      model=DSLModelDeclaration(E_OBS, DESC,
                                                tangent=NONPARAMETRIC_JOINT))
    reason = payload["verification_ir"]["reason"]
    assert "free symbol 'c'" in reason
    assert "declared scalar parameter" in reason


def test_declaring_the_parameter_moves_the_refusal_to_the_real_blocker(tmp_path):
    """Declaring ``c`` must not make the case encode -- E07 still conditions on
    an event, which the IR refuses for its own documented reason. The point is
    that the refusal names the actual obstruction instead of a spurious one."""
    from autoeif.dsl_report import DSLScalarParameter
    payload = _report(tmp_path, builder=_e07_builder(),
                      model=DSLModelDeclaration(
                          E_OBS, DESC, tangent=NONPARAMETRIC_JOINT,
                          scalar_parameters=(DSLScalarParameter(
                              "c", "the dose at which the curve is evaluated"),)))
    reason = payload["verification_ir"]["reason"]
    assert "free symbol 'c'" not in reason
    # The conditioning on the event Eq(A, c) encodes (EventCondExp); the
    # obstruction underneath it is the surviving DiracDelta -- which the IR
    # refuses on principle (a distribution, not an L2 element). The invariant
    # this test protects is only that the refusal is about the target, never
    # about the declared parameter.
    assert "DiracDelta" in reason
    assert "not a claim" in reason or "L2" in reason or "L\u00b2" in reason
    assert payload["scalar_parameters"] == [
        {"name": "c", "definition": "the dose at which the curve is evaluated"}]


def test_a_parameter_may_not_be_declared_as_a_coordinate_too():
    from autoeif.dsl_report import DSLScalarParameter
    with pytest.raises(ValueError, match="a coordinate is not a parameter"):
        DSLModelDeclaration(E_OBS, DESC, scalar_parameters=(
            DSLScalarParameter("A", "the exposure, wrongly called a parameter"),))


def test_an_undefined_parameter_is_refused():
    from autoeif.dsl_report import DSLScalarParameter
    with pytest.raises(ValueError, match="state what the parameter"):
        DSLScalarParameter("c", "  ")
