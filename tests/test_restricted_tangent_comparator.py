"""The restricted-tangent comparison (layer 4R, ``harness/restricted.py``).

Synthetic controls, NOT taken from the generalisation benchmark items:

* P1, a product model ``O = (W, A)``, ``W ⟂ A``, on ternary supports, ``Ψ = E[AW]``;
  the reference is the UNPROJECTED nonparametric influence function
  ``AW − Ψ``, the candidate the efficient one ``W·E[A] + A·E[W] − 2Ψ``;
* P2, a three-state Markov chain ``X1 → X2 → X3``, ``Ψ = P(X1 = 0, X3 = 2)``; the
  reference is again the unprojected ``1{X1 = 0, X3 = 2} − Ψ``, the candidate the
  three-block projection written in the typed printed alphabet.

Each must reach the new class only through the projection of its reference onto
the DECLARED tangent space (it never equals the reference itself). Negative
controls: the unprojected influence function as the candidate fails (it is not in
the tangent space); a candidate equal to the projection on one law but not on
another fails; a candidate equal to the projection on EVERY declared law but not
as an identity is caught by the generic law; a mutated independence declaration
changes the projection and fails the comparison; nothing changes for a case that
declares no restricted model. End to end, the real pipeline's P1/P2 candidates
and the generalisation-benchmark items H15/H16 (benchmarks/generalisation/dev)
reach the class through ``run_case``.

The expected efficient influence functions are written HERE by hand in the
printed alphabet; nothing in ``src`` or the harness sees them as references.
"""
from __future__ import annotations

import json
import sys
import textwrap
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest
import sympy as sp

from benchmarks.literature_eif.harness.case import NumericPlan, case
from benchmarks.literature_eif.harness.dgp import FiniteLaw
from benchmarks.literature_eif.harness.restricted import (
    ESTABLISHED,
    FAILED,
    NOT_ATTEMPTED,
    NOT_ESTABLISHED,
    ExactFieldLaw,
    restricted_comparison,
    score_restricted,
)
from benchmarks.literature_eif.harness.runner import CaseResult
from benchmarks.literature_eif.harness.status import (
    PASS_SEVERITIES,
    ComparisonStatus,
    EquivalenceLevel,
    FormalStatus,
    NumericalStatus,
    Severity,
)
from benchmarks.literature_eif.harness.typed_atoms import typed_atom_values

REPO = Path(__file__).resolve().parents[1]
F = Fraction
E = sp.Function("Expectation")
KD = sp.KroneckerDelta


def _sym(name):
    return sp.Symbol(name)


# ---------------------------------------------------------------------------
# P1: product model W ⟂ A, Ψ = E[AW]
# ---------------------------------------------------------------------------
W_VALUES = (F(-1), F(0), F(2))
A_VALUES = (F(0), F(1), F(3))


def _coord(name):
    return {"op": "coord", "name": name}


def _p1_spec(factors=None):
    return {"estimand": {"kind": "expression", "program": {
                "version": 1, "definitions": {},
                "body": {"op": "expectation", "law": "P", "over": ["W", "A"],
                         "body": {"op": "mul", "args": [_coord("A"), _coord("W")]}}}},
            "model": {"kind": "factorized", "observation": ["W", "A"],
                      "conditional_independence": "declared",
                      "factors": factors or [
                          {"of": "W", "given": [], "status": "unrestricted"},
                          {"of": "A", "given": [], "status": "unrestricted"}]}}


def _p1_law(pw, pa, name):
    return FiniteLaw.from_mapping(("W", "A"), {(w, a): pw[i] * pa[j]
                                               for i, w in enumerate(W_VALUES)
                                               for j, a in enumerate(A_VALUES)}, name)


P1_LAWS = [
    _p1_law((F(1, 6), F(1, 3), F(1, 2)), (F(2, 5), F(1, 5), F(2, 5)), "p1-0"),
    _p1_law((F(1, 2), F(1, 4), F(1, 4)), (F(1, 7), F(2, 7), F(4, 7)), "p1-1"),
]


def _p1_psi(L):
    return L.expect(lambda o: o["A"] * o["W"])


def _p1_if_np(L, o):
    """The UNPROJECTED reference: the nonparametric influence function."""
    return o["A"] * o["W"] - _p1_psi(L)


W, A, W_S, A_S = _sym("W"), _sym("A"), _sym("W_star"), _sym("A_star")
P1_EIF = W_S * E(A) + A_S * E(W) - 2 * E(A * W)
P1_IF_NP = A_S * W_S - E(A * W)


def _plan(laws, psi, phi_ref):
    return NumericPlan(laws=list(laws), psi=psi, phi_ref=phi_ref,
                       atom_values=typed_atom_values, point_mass_path_legal=False,
                       rational_model_evaluation=True)


def _case(tmp_path, spec, name="P1_case"):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return case(benchmark_id=name, surface="typed_spec", spec_path=path.name,
                restricted_model="typed_spec")


def _compare(tmp_path, spec, laws, psi, phi_ref, candidate, name="P1_case"):
    return restricted_comparison(_case(tmp_path, spec, name), _plan(laws, psi, phi_ref),
                                 candidate, tmp_path)


def test_p1_efficient_candidate_reaches_the_class_against_an_unprojected_reference(tmp_path):
    rec = _compare(tmp_path, _p1_spec(), P1_LAWS, _p1_psi, _p1_if_np, P1_EIF)
    assert rec["status"] == ESTABLISHED, rec
    assert rec["level"] == "B" and rec["tangent_scope"] == "DECLARED"
    assert rec["full_model_claim"] is False and rec["certificate"] is False
    assert rec["declared_independences"] and rec["scope"]["connection"] == "DECLARED"
    finite = rec["finite_laws"]
    assert finite["status"] == ESTABLISHED
    for entry in finite["per_law"]:
        # the reference is NOT in T: equality is with its projection, not with it
        assert entry["reference_in_tangent"] is False
        assert entry["candidate_equals_projected_reference"] is True
        assert entry["candidate_in_tangent"] and entry["mean_zero"]
        assert entry["membership_verifier"]["membership"] == "IN_TANGENT"
        assert entry["derivative_identity"] and entry["basis_dimension"] == 4
        assert entry["projection_geometry_ok"]
    generic = rec["generic_law"]
    assert generic["status"] == ESTABLISHED, generic
    assert generic["grid_points"] == 9 and len(generic["parameters"]) == 4
    assert generic["reference_in_tangent"] is False
    assert generic["derivative_identity"] and generic["derivative_directions"] == 4
    sev, level, note, extra = score_restricted(
        rec, Severity.REFERENCE_MISMATCH, EquivalenceLevel.E, "numbers differ")
    assert sev is Severity.PASS_RESTRICTED_TANGENT_EQUIVALENT and level is EquivalenceLevel.B
    assert "DECLARED" in note and "not a full-model" in note and extra == ""


def test_p1_unprojected_influence_function_as_candidate_fails_membership(tmp_path):
    rec = _compare(tmp_path, _p1_spec(), P1_LAWS, _p1_psi, _p1_if_np, P1_IF_NP)
    assert rec["status"] == FAILED, rec
    entry = rec["finite_laws"]["per_law"][0]
    assert entry["candidate_in_tangent"] is False
    assert entry["candidate_equals_projected_reference"] is False
    assert rec["generic_law"]["status"] == NOT_ATTEMPTED
    sev, level, _note, extra = score_restricted(
        rec, Severity.REPRESENTATION_FAILURE, EquivalenceLevel.D, "numbers agree")
    assert (sev, level) == (Severity.REFERENCE_MISMATCH, EquivalenceLevel.E)
    assert "FAILED" in extra


def test_a_candidate_right_on_one_law_but_not_another_fails(tmp_path):
    # In T, mean zero, equal to the projection at p1-0 only: the extra term
    # (E[W] - E_{p1-0}[W])·(A - E[A]) vanishes there and nowhere else.
    w0 = P1_LAWS[0].expect(lambda o: o["W"])
    wrong = P1_EIF + (E(W) - sp.Rational(w0.numerator, w0.denominator)) * (A_S - E(A))
    rec = _compare(tmp_path, _p1_spec(), P1_LAWS, _p1_psi, _p1_if_np, wrong)
    assert rec["status"] == FAILED, rec
    first, second = rec["finite_laws"]["per_law"]
    assert first["candidate_equals_projected_reference"] is True
    assert first["derivative_identity"] is True
    assert second["candidate_equals_projected_reference"] is False
    assert second["derivative_identity"] is False


def test_equality_on_every_declared_law_is_not_an_identity(tmp_path):
    # The same candidate with ONLY the law it is right on: tier 1 passes, and the
    # generic law of the declared model refutes it. Finitely many laws never promote.
    w0 = P1_LAWS[0].expect(lambda o: o["W"])
    wrong = P1_EIF + (E(W) - sp.Rational(w0.numerator, w0.denominator)) * (A_S - E(A))
    rec = _compare(tmp_path, _p1_spec(), P1_LAWS[:1], _p1_psi, _p1_if_np, wrong)
    assert rec["finite_laws"]["status"] == ESTABLISHED
    assert rec["generic_law"]["status"] == FAILED
    assert rec["generic_law"]["candidate_equals_projected_reference"] is False
    assert rec["status"] == FAILED and "level" not in rec
    sev, level, _n, _e = score_restricted(rec, Severity.REPRESENTATION_FAILURE,
                                          EquivalenceLevel.D, "")
    assert (sev, level) == (Severity.REFERENCE_MISMATCH, EquivalenceLevel.E)


def test_the_projection_of_a_wrong_reference_is_not_accepted(tmp_path):
    # A reference that is NOT a gradient (twice the influence function): the
    # candidate equal to its projection is in T and equals Pi_T(reference), and
    # only the derivative identity refutes it.
    def doubled(L, o):
        return 2 * _p1_if_np(L, o)

    rec = _compare(tmp_path, _p1_spec(), P1_LAWS, _p1_psi, doubled, 2 * P1_EIF)
    assert rec["status"] == FAILED, rec
    for entry in rec["finite_laws"]["per_law"]:
        assert entry["candidate_equals_projected_reference"] and entry["candidate_in_tangent"]
        assert entry["derivative_identity"] is False
    assert "level" not in rec


def test_a_law_outside_the_declared_model_is_refused_never_passed(tmp_path):
    support = list(product(W_VALUES, A_VALUES))
    weights = [F(2 + k * k) for k in range(len(support))]
    dependent = FiniteLaw.from_mapping(("W", "A"), {pt: w / sum(weights)
                                                    for pt, w in zip(support, weights)},
                                       "p1-dependent")
    rec = _compare(tmp_path, _p1_spec(), [P1_LAWS[0], dependent], _p1_psi, _p1_if_np, P1_EIF)
    assert rec["status"] == NOT_ESTABLISHED, rec
    refused = rec["finite_laws"]["per_law"][1]
    assert refused["in_model"] is False and refused["checked"] is False


# ---------------------------------------------------------------------------
# P2: Markov chain X1 → X2 → X3, Ψ = P(X1 = 0, X3 = 2)
# ---------------------------------------------------------------------------
X_VALUES = (F(0), F(1), F(2))
MARKOV = [{"of": "X1", "given": [], "status": "unrestricted"},
          {"of": "X2", "given": ["X1"], "status": "unrestricted"},
          {"of": "X3", "given": ["X2"], "status": "unrestricted"}]


def _lagrange(name, level):
    others = [u for u in (0, 1, 2) if u != level]
    scale = F(1)
    for u in others:
        scale /= (level - u)
    return {"op": "mul", "args": [{"op": "const", "value": str(scale)}] + [
        {"op": "sub", "args": [_coord(name), {"op": "const", "value": str(u)}]}
        for u in others]}


def _p2_spec(factors=MARKOV):
    indicator = {"op": "mul", "args": [_lagrange("X1", 0), _lagrange("X3", 2)]}
    return {"estimand": {"kind": "expression", "program": {
                "version": 1, "definitions": {},
                "body": {"op": "expectation", "law": "P", "over": ["X1", "X3"],
                         "body": indicator}}},
            "model": {"kind": "factorized", "observation": ["X1", "X2", "X3"],
                      "conditional_independence": "declared", "factors": factors}}


def _markov_law(p1, k12, k23, name):
    return FiniteLaw.from_mapping(
        ("X1", "X2", "X3"),
        {(a, b, c): p1[int(a)] * k12[int(a)][int(b)] * k23[int(b)][int(c)]
         for a, b, c in product(X_VALUES, X_VALUES, X_VALUES)}, name)


P2_LAWS = [
    _markov_law((F(1, 2), F(1, 3), F(1, 6)),
                ((F(1, 2), F(1, 4), F(1, 4)), (F(1, 5), F(2, 5), F(2, 5)),
                 (F(1, 3), F(1, 3), F(1, 3))),
                ((F(3, 5), F(1, 5), F(1, 5)), (F(1, 4), F(1, 4), F(1, 2)),
                 (F(1, 6), F(1, 2), F(1, 3))), "p2-0"),
    _markov_law((F(1, 4), F(1, 4), F(1, 2)),
                ((F(2, 3), F(1, 6), F(1, 6)), (F(1, 7), F(2, 7), F(4, 7)),
                 (F(1, 2), F(1, 4), F(1, 4))),
                ((F(1, 3), F(1, 3), F(1, 3)), (F(1, 5), F(3, 5), F(1, 5)),
                 (F(1, 8), F(3, 8), F(1, 2))), "p2-1"),
]
#: Markov laws on which X1 ⟂ X2 as well (the transition X1 → X2 ignores X1): in
#: the Markov model AND in the mutated model p(X1) p(X2) p(X3 | X1, X2).
P2_BOTH_LAWS = [
    _markov_law((F(1, 2), F(1, 3), F(1, 6)), ((F(1, 4), F(1, 4), F(1, 2)),) * 3,
                ((F(3, 5), F(1, 5), F(1, 5)), (F(1, 4), F(1, 4), F(1, 2)),
                 (F(1, 6), F(1, 2), F(1, 3))), "p2-both-0"),
    _markov_law((F(1, 3), F(1, 3), F(1, 3)), ((F(1, 2), F(1, 3), F(1, 6)),) * 3,
                ((F(1, 3), F(1, 3), F(1, 3)), (F(1, 5), F(3, 5), F(1, 5)),
                 (F(1, 8), F(3, 8), F(1, 2))), "p2-both-1"),
]


def _p2_h(o):
    return F(int(o["X1"] == 0 and o["X3"] == 2))


def _p2_psi(L):
    return L.expect(_p2_h)


def _p2_if_np(L, o):
    return _p2_h(o) - _p2_psi(L)


X1, X2, X3 = (_sym(f"X{i}") for i in (1, 2, 3))
X1S, X2S, X3S = (_sym(f"X{i}_star") for i in (1, 2, 3))
H = KD(X1, 0) * KD(X3, 2)
P2_EIF = ((E(H, X1S) - E(H)) + (E(H, X1S, X2S) - E(H, X1S))
          + (E(H, X2S, X3S) - E(H, X2S)))


def test_p2_markov_projection_reaches_the_class(tmp_path):
    rec = _compare(tmp_path, _p2_spec(), P2_LAWS, _p2_psi, _p2_if_np, P2_EIF, "P2_case")
    assert rec["status"] == ESTABLISHED, rec
    assert rec["declared_independences"] == ["X3 ⟂ X1 | X2"]
    for entry in rec["finite_laws"]["per_law"]:
        assert entry["reference_in_tangent"] is False
        assert entry["candidate_equals_projected_reference"] and entry["candidate_in_tangent"]
        assert entry["derivative_identity"] and entry["basis_dimension"] == 14
    generic = rec["generic_law"]
    assert generic["status"] == ESTABLISHED, generic
    assert generic["grid_points"] == 27 and generic["derivative_directions"] == 14


def test_mutating_the_declared_independence_changes_the_projection_and_fails(tmp_path):
    # Laws in BOTH models, so neither declaration refuses them.
    true_rec = _compare(tmp_path, _p2_spec(), P2_BOTH_LAWS, _p2_psi, _p2_if_np, P2_EIF,
                        "P2_true")
    assert true_rec["status"] == ESTABLISHED, true_rec
    mutated = [{"of": "X1", "given": [], "status": "unrestricted"},
               {"of": "X2", "given": [], "status": "unrestricted"},
               {"of": "X3", "given": ["X1", "X2"], "status": "unrestricted"}]
    rec = _compare(tmp_path, _p2_spec(mutated), P2_BOTH_LAWS, _p2_psi, _p2_if_np, P2_EIF,
                   "P2_mutated")
    assert rec["declared_independences"] == ["X2 ⟂ X1 | ∅"]
    assert rec["status"] == FAILED, rec
    entry = rec["finite_laws"]["per_law"][0]
    assert entry["in_model"] is True
    assert entry["candidate_equals_projected_reference"] is False


# ---------------------------------------------------------------------------
# Scope: unrestricted cases and the scoring rule
# ---------------------------------------------------------------------------
def test_no_restricted_model_declared_means_no_record_and_unchanged_rows():
    res = CaseResult(benchmark_id="X", severity=Severity.REPRESENTATION_FAILURE,
                     equivalence_level=EquivalenceLevel.D,
                     comparison_status=ComparisonStatus.REFERENCE_NOT_MACHINE_READABLE,
                     numerical_status=NumericalStatus.PASS,
                     formal_status=FormalStatus.NOT_ATTEMPTED, entry_surface="typed_spec")
    assert "restricted_comparison" not in res.to_dict()
    plain = case(benchmark_id="X", surface="typed_spec", spec_path="x.json")
    assert plain.restricted_model == ""
    with pytest.raises(ValueError, match="restricted_model"):
        case(benchmark_id="X", surface="typed_spec", spec_path="x.json",
             restricted_model="nonparametric")
    with pytest.raises(ValueError, match="typed_spec surface"):
        case(benchmark_id="X", surface="dsl", build=lambda: None,
             restricted_model="typed_spec")


def test_a_full_tangent_is_not_compared(tmp_path):
    chain = [{"of": "W", "given": [], "status": "unrestricted"},
             {"of": "A", "given": ["W"], "status": "unrestricted"}]
    spec = _p1_spec(chain)
    del spec["model"]["conditional_independence"]
    rec = _compare(tmp_path, spec, P1_LAWS, _p1_psi, _p1_if_np, P1_IF_NP)
    assert rec["status"] == NOT_ATTEMPTED and "nonparametric" in rec["reason"]


def test_symbolic_pass_cannot_bypass_restricted_scope_or_checks(tmp_path):
    rec = _compare(tmp_path, _p1_spec(), P1_LAWS, _p1_psi, _p1_if_np, P1_EIF)
    for sev, lvl in ((Severity.PASS_REFERENCE_MATCH, EquivalenceLevel.A),
                     (Severity.PASS_EQUIVALENT_FORM, EquivalenceLevel.B)):
        out = score_restricted(rec, sev, lvl, "n")
        assert out[:2] == (Severity.PASS_RESTRICTED_TANGENT_EQUIVALENT, EquivalenceLevel.B)
        for status in (FAILED, NOT_ESTABLISHED, NOT_ATTEMPTED):
            rejected = score_restricted({"status": status}, sev, lvl, "n")
            assert rejected[0] not in PASS_SEVERITIES and rejected[1] == EquivalenceLevel.E
    assert score_restricted(rec, Severity.HARNESS_ERROR, EquivalenceLevel.E, "n")[:2] == (
        Severity.HARNESS_ERROR, EquivalenceLevel.E)
    assert Severity.PASS_RESTRICTED_TANGENT_EQUIVALENT in PASS_SEVERITIES
    assert score_restricted({"status": NOT_ESTABLISHED}, Severity.REFERENCE_MISMATCH,
                            EquivalenceLevel.E, "n")[:2] == (Severity.REFERENCE_MISMATCH,
                                                             EquivalenceLevel.E)


def test_nonfinite_plan_is_declined_without_reading_laws(tmp_path):
    from types import SimpleNamespace

    rec = restricted_comparison(_case(tmp_path, _p1_spec()), SimpleNamespace(laws=P1_LAWS),
                                P1_EIF, tmp_path)
    assert rec["status"] == NOT_ATTEMPTED
    assert "finite-law numeric plan" in rec["reason"]


def test_generic_claim_requires_reviewed_rational_evaluation_contract(tmp_path):
    plan = _plan(P1_LAWS, _p1_psi, _p1_if_np)
    plan.rational_model_evaluation = False
    rec = restricted_comparison(_case(tmp_path, _p1_spec()), plan, P1_EIF, tmp_path)
    assert rec["finite_laws"]["status"] == ESTABLISHED
    assert rec["generic_law"]["status"] == NOT_ATTEMPTED
    assert rec["status"] == NOT_ESTABLISHED


def test_law_dependent_indicator_cannot_hide_an_interior_exception(tmp_path):
    # E[W]=1/3 on a uniform W law, but neither declared law has that mean.
    # Generic field inequality must not silently discard this extra term.
    wrong = P1_EIF + KD(E(W), sp.Rational(1, 3)) * (A_S - E(A))
    rec = _compare(tmp_path, _p1_spec(), P1_LAWS, _p1_psi, _p1_if_np, wrong)
    assert rec["finite_laws"]["status"] == ESTABLISHED
    assert rec["generic_law"]["status"] == NOT_ESTABLISHED
    assert "law-dependent event" in rec["reason"]
    uniform = _p1_law((F(1, 3),) * 3, (F(1, 3),) * 3, "interior-exception")
    witness = _compare(tmp_path, _p1_spec(), [uniform], _p1_psi, _p1_if_np, wrong)
    assert witness["status"] == FAILED
    assert witness["finite_laws"]["per_law"][0]["candidate_equals_projected_reference"] is False


def test_changed_functional_at_tilt_origin_cannot_pass(tmp_path):
    def inconsistent(law):
        return _p1_psi(law) + (1 if isinstance(law, ExactFieldLaw) else 0)

    rec = _compare(tmp_path, _p1_spec(), P1_LAWS, inconsistent, _p1_if_np, P1_EIF)
    assert rec["status"] == NOT_ESTABLISHED
    assert "tilted functional at zero differs" in rec["reason"]


def test_geometry_exception_is_incomplete_not_a_pass(tmp_path, monkeypatch):
    from autoeif.model_compiler import FactorizedTangent

    def broken(*args):
        raise ValueError("geometry unavailable control")

    monkeypatch.setattr(FactorizedTangent, "verify_orthogonality", broken)
    rec = _compare(tmp_path, _p1_spec(), P1_LAWS, _p1_psi, _p1_if_np, P1_EIF)
    assert rec["status"] == NOT_ESTABLISHED
    assert "geometry unavailable control" in rec["reason"]


def test_generic_derivative_exception_is_incomplete_not_a_pass(tmp_path, monkeypatch):
    from benchmarks.literature_eif.harness import restricted

    original = restricted._derivative

    def broken(value, generator):
        if str(generator).startswith("theta"):
            raise TypeError("generic derivative unavailable control")
        return original(value, generator)

    monkeypatch.setattr(restricted, "_derivative", broken)
    rec = _compare(tmp_path, _p1_spec(), P1_LAWS, _p1_psi, _p1_if_np, P1_EIF)
    assert rec["finite_laws"]["status"] == ESTABLISHED
    assert rec["generic_law"]["derivative_identity"] is None
    assert rec["status"] == NOT_ESTABLISHED


def test_exact_field_law_reads_like_a_finite_law():
    K, x = sp.field("x", sp.QQ)
    law = ExactFieldLaw(("Y",), ((F(0),), (F(1),)), (1 - x, x), "bernoulli")
    assert law.expect(lambda o: o["Y"]) == x
    assert law.cond_expect(lambda o: o["Y"], lambda o: o["Y"] == 1) == 1
    assert law.marginal_prob({"Y": 0}) == 1 - x and law.values("Y") == [F(0), F(1)]
    # the typed-atom interpreter reads it through the exact-support hook
    values = typed_atom_values(law, {"Y": F(1)}, [E(_sym("Y"))])
    assert values["Expectation(Y)"] == x
    with pytest.raises(ValueError):
        ExactFieldLaw(("Y",), ((F(0),), (F(1),)), (1 - x, 2 * x), "bad")


# ---------------------------------------------------------------------------
# End to end: the real pipeline's candidates through run_case and the scorer
# ---------------------------------------------------------------------------
_MODULE = '''
from fractions import Fraction
from benchmarks.literature_eif.harness.case import NumericPlan, case
from benchmarks.literature_eif.harness.typed_atoms import typed_atom_values
import {tests} as T


def _numeric():
    return NumericPlan(laws=list(T.{laws}), psi=T.{psi}, phi_ref=T.{phi},
                       atom_values=typed_atom_values, point_mass_path_legal=False,
                       rational_model_evaluation=True)


CASE = case(benchmark_id="{bid}", surface="typed_spec", spec_path="{spec}",
            numeric_factory=_numeric, restricted_model="typed_spec")
'''


def _run_synthetic(tmp_path, monkeypatch, bid, spec, laws, psi, phi):
    from benchmarks.generalisation.dev._common import DevItem, make_row
    from benchmarks.literature_eif.harness.runner import run_case

    (tmp_path / f"{bid}.json").write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / f"{bid}.py").write_text(textwrap.dedent(_MODULE.format(
        tests=__name__, laws=laws, psi=psi, phi=phi, bid=bid, spec=f"{bid}.json")),
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    item = DevItem(item_id=bid.split("_")[0], slug=bid.split("_", 1)[1],
                   category="model_restriction", citation="synthetic control",
                   source_location="synthetic control", estimand_text="",
                   model_text="", reference_eif_text="", expected_label="PASS-EQUIVALENT")
    row = make_row(item, bid, "typed_spec")
    res = run_case(row, tmp_path, with_profile=False).to_dict()
    sys.modules.pop(bid, None)
    return item, res


@pytest.mark.parametrize("bid,spec,laws,psi,phi", [
    ("P1_product_control", _p1_spec(), "P1_LAWS", "_p1_psi", "_p1_if_np"),
    ("P2_markov_control", _p2_spec(), "P2_LAWS", "_p2_psi", "_p2_if_np"),
])
def test_pipeline_candidates_reach_the_class_end_to_end(tmp_path, monkeypatch, bid, spec,
                                                        laws, psi, phi):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import run_generalisation_dev as dev
    finally:
        sys.path.remove(str(REPO / "scripts"))
    item, res = _run_synthetic(tmp_path, monkeypatch, bid, spec, laws, psi, phi)
    assert res["autoeif_verdict"] == "NUMERICALLY_VERIFIED_ONLY", res.get("error")
    # Layer 4 compares with the UNPROJECTED reference and must disagree...
    assert res["numerical_status"] == "FAIL"
    # ...layer 4R compares with its projection onto the declared tangent space.
    assert res["restricted_comparison"]["status"] == ESTABLISHED, res["restricted_comparison"]
    assert res["severity"] == "PASS_RESTRICTED_TANGENT_EQUIVALENT"
    assert res["equivalence_level"] == "B"
    m = dev.metrics(item, res, len(globals()[laws]))
    assert m["label_actual"] == "PASS-EQUIVALENT" and not m["false_acceptance"]
    assert dev.restricted_summary(res)["tangent_scope"] == "DECLARED"


@pytest.mark.parametrize("item_id,registered", [("H15", "PASS-A"), ("H16", "PASS-EQUIVALENT")])
def test_generalisation_items_reach_the_class_with_declared_scope(item_id, registered):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import run_generalisation_dev as dev
    finally:
        sys.path.remove(str(REPO / "scripts"))
    from benchmarks.generalisation.dev import load

    name = {"H15": "H15_dag_ate_efficient_adjustment", "H16": "H16_markov_chain_mean"}[item_id]
    module = load(f"benchmarks.generalisation.dev.{name}")
    assert module.ITEM.expected_label == registered       # labels are untouched
    assert module.CASE.restricted_model == "typed_spec"
    row = dev.run_item(f"benchmarks.generalisation.dev.{name}", formal=False, budget=600)
    harness = row["harness"]
    assert harness["severity"] == "PASS_RESTRICTED_TANGENT_EQUIVALENT", row
    assert harness["equivalence_level"] == "B"
    assert row["metrics"]["label_actual"] == "PASS-EQUIVALENT"
    assert row["label_match"] is (registered == "PASS-EQUIVALENT")
    summary = row["restricted_comparison"]
    assert summary["status"] == ESTABLISHED and summary["tangent_scope"] == "DECLARED"
    assert summary["full_model_claim"] is False and summary["certificate"] is False
    assert summary["generic_law"]["status"] == ESTABLISHED
    # the published formula is already the projection on these items
    assert summary["generic_law"]["reference_in_tangent"] is True
    assert row["metrics"]["false_acceptance"] is False
