"""Certificates are counted per basis.

A native ``CONDITIONAL_CERTIFICATE`` (relative to a DECLARED score tangent) and a
scalar certificate relative to a compiled derivative or an estimand template are
different claims. The failure taxonomy keeps the ``CERTIFIED`` category but
labels the basis and scope. A
``NUMERICALLY_VERIFIED_ONLY`` on a restricted tangent is counted as a success
only with a PASS complete-basis record. Synthetic records only: no pipeline,
Lean or model run.
"""
from __future__ import annotations

import pytest

from autoeif import failure_taxonomy as taxonomy


def _selected(verdict: str, *, basis: str | None = None, tangent: str = "STRUCTURAL",
              restricted: dict | None = None, is_full: bool | None = True) -> dict:
    numerical = {"status": "PASS"}
    if restricted is not None:
        numerical["restricted_model_efficiency"] = restricted
    return {"verdict": verdict,
            "proof_scope": None if basis is None else {"certification_basis": basis,
                                                       "tangent_connection": tangent},
            "numerical_verification": numerical,
            "tangent_verification": None if is_full is None else {"is_full": is_full}}


def _scalar_envelope(status: str, selected: dict) -> dict:
    return {"family": "scalar", "status": status, "request_sha256": "scalar-" + status,
            "provider_calls": 0, "selection": {"basis": "scalar_executor", "status": status},
            "result": {"status": status, "result": selected},
            "attempts": [{"stage": "deterministic", "result": selected,
                          **taxonomy.classify_pipeline_result(selected)}]}


def _native_envelope() -> dict:
    formal = {"status": "CONDITIONAL_CERTIFICATE", "accepted": True}
    return {"family": "lowrank_gaussian", "status": "CONDITIONAL_CERTIFICATE", "request_sha256": "native",
            "provider_calls": 0,
            "selection": {"basis": "deterministic", "status": "CONDITIONAL_CERTIFICATE", "formal": formal},
            "result": {"status": "CONDITIONAL_CERTIFICATE", "formal": formal}, "attempts": []}


# -- the taxonomy labels --------------------------------------------------------

@pytest.mark.parametrize("basis,tangent,scope", [
    ("COMPILED_DERIVATIVE", "STRUCTURAL", "FULL_MODEL_ROUTE"),
    ("COMPILED_DERIVATIVE", "PROVED", "FULL_MODEL_ROUTE"),
    ("ESTIMAND_TEMPLATE", "PROVED", "FULL_MODEL_ROUTE"),
    ("COMPILED_DERIVATIVE", "DECLARED", "CONDITIONAL"),
])
def test_scalar_certified_rows_name_basis_and_scope(basis, tangent, scope):
    row = taxonomy.classify_pipeline_result(_selected("FORMALLY_VERIFIED", basis=basis, tangent=tangent))
    # Category and detail are unchanged; the basis/scope are additive labels.
    assert (row["failure_category"], row["failure_detail_code"]) == ("CERTIFIED", basis)
    assert (row["certification_basis"], row["certification_scope"]) == (basis, scope)


def test_native_accepted_record_is_a_conditional_certificate_not_a_compiled_one():
    row = taxonomy.classify_native_formal({"accepted": True, "status": "CONDITIONAL_CERTIFICATE"})
    assert (row["failure_category"], row["failure_detail_code"]) == ("CERTIFIED", "CONDITIONAL_CERTIFICATE")
    assert row["certification_basis"] == "CONDITIONAL_DECLARED_TANGENT"
    assert row["certification_scope"] == "CONDITIONAL"


def test_uncertified_rows_carry_no_certification_fields():
    for row in (taxonomy.classify_pipeline_result(_selected("NUMERICALLY_VERIFIED_ONLY")),
                taxonomy.classify_pipeline_result(_selected("FORMALLY_VERIFIED", basis="NONE")),
                taxonomy.classify_native_formal({"accepted": False, "status": "UNAVAILABLE",
                                                 "runner": {"status": "UNAVAILABLE"}})):
        assert row["failure_category"] != "CERTIFIED"
        assert not set(taxonomy.CERTIFICATION_FIELDS) & set(row)


def test_certified_label_refuses_unknown_basis_or_scope_and_copy_keeps_them():
    with pytest.raises(ValueError):
        taxonomy.certified("NUMERICAL", "FULL_MODEL_ROUTE", "X")
    with pytest.raises(ValueError):
        taxonomy.certified("COMPILED_DERIVATIVE", "EVERYTHING", "X")
    label = taxonomy.certified("ESTIMAND_TEMPLATE", "FULL_MODEL_ROUTE", "ESTIMAND_TEMPLATE")
    assert taxonomy.copy_failure({**label, "stage": "x"}) == label


def test_envelope_certification_reads_the_selected_record():
    compiled = _scalar_envelope("FORMALLY_VERIFIED", _selected("FORMALLY_VERIFIED", basis="COMPILED_DERIVATIVE"))
    assert taxonomy.envelope_certification(compiled) == {
        "certification_basis": "COMPILED_DERIVATIVE", "certification_scope": "FULL_MODEL_ROUTE"}
    assert taxonomy.envelope_certification(_native_envelope()) == {
        "certification_basis": "CONDITIONAL_DECLARED_TANGENT", "certification_scope": "CONDITIONAL"}
    numeric = _scalar_envelope("NUMERICALLY_VERIFIED_ONLY", _selected("NUMERICALLY_VERIFIED_ONLY"))
    assert taxonomy.envelope_certification(numeric) == {}


@pytest.mark.parametrize("restricted,is_full,status,success", [
    (None, True, "NOT_APPLICABLE_FULL_TANGENT", True),
    ({"status": "PASS"}, False, "PASS", True),
    ({"status": "FAIL"}, False, "FAIL", False),
    ({"status": "ERROR"}, False, "ERROR", False),
    ({"status": "NOT_CHECKED"}, False, "NOT_CHECKED", False),
    (None, False, "NOT_RECORDED", False),
    (None, None, "TANGENT_UNKNOWN", False),
])
def test_restricted_numeric_only_counts_only_with_a_pass_record(restricted, is_full, status, success):
    report = _selected("NUMERICALLY_VERIFIED_ONLY", restricted=restricted, is_full=is_full)
    assert taxonomy.restricted_efficiency_status(report) == status
    assert taxonomy.numeric_only_success("NUMERICALLY_VERIFIED_ONLY", status) is success
    assert taxonomy.numeric_only_success("FORMALLY_VERIFIED", status) is False
