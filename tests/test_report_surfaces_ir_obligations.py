"""An obligation the encoding needs must reach the report, marked open.

Two IR nodes are not *defined* without a side condition: ``EventCondExp``
needs positivity/overlap at the fixed level, and ``ModifiedMeasureIntegral``
needs integrability against the modified measure plus domination under any
shift. Both nodes carry those statements, and ``ir.obligations()`` collects
them. Without that, a report could show ``ENCODED_NOT_VERIFIED`` for a candidate whose encoding silently
presupposed conditions the run had not established, which is exactly the
failure mode the typed-evidence rules exist to prevent.

The tests below pin that the obligations arrive, that they arrive as OPEN, and
-- the part that matters most -- that a case whose IR needs none does not
acquire an empty section or a spurious reassurance.
"""
from __future__ import annotations

import pytest

from autoeif import derive_report
from autoeif.dsl_report import (
    FIXED_REFERENCE_DENSITY,
    NONPARAMETRIC_JOINT,
    DSLFixedFunction,
    DSLModelDeclaration,
    DSLReproduction,
    DSLScalarParameter,
    DSLVariable,
)
from autoeif.symbols import reset_registry

E_OBS = (DSLVariable("Y", True), DSLVariable("A", True), DSLVariable("L", False))
B_OBS = (DSLVariable("X", True), DSLVariable("R", False), DSLVariable("Y", True))
DESC = "Locally nonparametric joint-density model."


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _case(name):
    return __import__("benchmarks.literature_eif.specs." + name,
                      fromlist=["CASE"]).CASE


def _report(tmp_path, case_name, model):
    case = _case(case_name)
    report = derive_report(
        lambda: case.build().estimand, model=model,
        reproduction=DSLReproduction(("python", "-c", "pass"), str(tmp_path)))
    return report


def _e06_model():
    return DSLModelDeclaration(
        E_OBS, DESC, tangent=NONPARAMETRIC_JOINT,
        scalar_parameters=(DSLScalarParameter("delta", "additive shift"),))


def _b01_model():
    return DSLModelDeclaration(
        B_OBS, DESC, tangent=NONPARAMETRIC_JOINT,
        fixed_functions=(DSLFixedFunction(
            "p_0", ("X",), FIXED_REFERENCE_DENSITY,
            "Lebesgue density of the fixed reference population G_0."),))


def test_a_modified_measure_encoding_reports_what_it_presupposes(tmp_path):
    payload = _report(tmp_path, "E06_lmtp_shift_continuous", _e06_model()).to_dict()
    ir = payload["verification_ir"]
    assert ir["status"] == "ENCODED_NOT_VERIFIED", ir.get("reason")

    obligations = ir["identification_obligations"]
    assert obligations, "the encoding presupposes conditions and reported none"
    text = " ".join(obligations)
    assert "integrability" in text
    assert "not the ambient law P" in text          # the whole point of the node
    assert "domination under the shift" in text     # delta moves the support
    assert ir["identification_obligations_discharged"] is False


def test_event_conditioning_reports_its_positivity_obligation(tmp_path):
    payload = _report(tmp_path, "E01_lmtp_single_time",
                      DSLModelDeclaration(
                          (DSLVariable("Y", True), DSLVariable("A", False),
                           DSLVariable("L", False)),
                          DESC, tangent=NONPARAMETRIC_JOINT)).to_dict()
    ir = payload["verification_ir"]
    assert ir["status"] == "ENCODED_NOT_VERIFIED", ir.get("reason")
    text = " ".join(ir["identification_obligations"])
    assert "positivity/overlap" in text
    assert "not discharged by encoding" in text


def test_a_case_whose_ir_needs_nothing_gains_no_empty_reassurance(tmp_path):
    """The negative control. B01's IR has neither node kind; it must not grow a
    section saying 'obligations: none', which would read as a discharge."""
    report = _report(tmp_path, "B01_reference_population_mean", _b01_model())
    payload = report.to_dict()
    assert payload["verification_ir"]["status"] == "ENCODED_NOT_VERIFIED"
    assert payload["verification_ir"]["identification_obligations"] == []
    assert "Identification obligations" not in report.to_markdown()


def test_the_obligations_are_rendered_when_they_exist(tmp_path):
    md = _report(tmp_path, "E06_lmtp_shift_continuous", _e06_model()).to_markdown()
    assert "## Identification obligations carried by the encoding" in md
    assert "does not discharge them" in md


def test_encoding_still_upgrades_no_claim(tmp_path):
    """Surfacing an obligation must not be mistaken for progress on the claim."""
    payload = _report(tmp_path, "E06_lmtp_shift_continuous", _e06_model()).to_dict()
    assert payload["outcome"] == "DERIVED_UNVERIFIED"
    assert payload["formal_status"] == "NOT_ATTEMPTED"
    assert payload["certified_eif"] is False
