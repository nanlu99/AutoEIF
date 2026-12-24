"""the regular control for B05/B06 -- the optimal-rule value under the
DECLARED hypothesis ``unique_argmax_almost_surely``.

The regular control is a conditional theorem under the declared hypothesis; it is
not an exceptional-case proof. The exceptional-law obstruction is a separate,
statement-bound axis (tests/test_exceptional_law_obstruction.py). The route reuses
``lean/proofs/SelectedMaximum.lean`` (strict-convention headline, ``hUnique``
explicit) and binds candidate, representer and derivative outside the artifact.
Audits here: unique optimum (certified), missing uniqueness (no route; the
statement; a numerical refutation at a tied law), wrong arm / centring / sign /
tie convention (kernel-rejected), a tampered derivative binding (refused).
"""
from __future__ import annotations

import dataclasses
import tempfile
from fractions import Fraction

import pytest
from _gate_access import checked_candidate

from autoeif.formal import routes as R
from autoeif.formal import selected_maximum_codegen as smc
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Add, Const, IRNode, Mul, Step, StrictStep
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec, SpecError

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _d(hyps=("unique_argmax_almost_surely",), levels=(1, 0)):
    return {"estimand": {"kind": "optimal_rule_value", "outcome": "Y",
                         "treatment": "R", "covariate": "X", "levels": list(levels),
                         "hypotheses": list(hyps)},
            "model": {"kind": "nonparametric", "observation": ["X", "R", "Y"]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _run(d, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(d), artifact_dir=tmp, skip_formal=kw.pop("skip_formal", True), **kw)


def _map(node: IRNode, fn) -> IRNode:
    """Rebuild ``node`` bottom-up, applying ``fn`` to every node."""
    if dataclasses.is_dataclass(node):
        ch = {}
        for f in dataclasses.fields(node):
            v = getattr(node, f.name)
            if isinstance(v, IRNode):
                ch[f.name] = _map(v, fn)
            elif isinstance(v, tuple) and v and all(isinstance(x, IRNode) for x in v):
                ch[f.name] = tuple(_map(x, fn) for x in v)
        if ch:
            node = dataclasses.replace(node, **ch)
    return fn(node)


def _swap_arms(n):
    """Each arm selected where the OTHER arm wins."""
    return StrictStep(Mul((Const(Fraction(-1)), n.arg))) if isinstance(n, StrictStep) else n


def _non_strict(n):
    """`Step` (1{gap ≥ 0}) where the engine emits `StrictStep` (1{gap > 0})."""
    return Step(n.arg) if isinstance(n, StrictStep) else n


MUTANTS = {
    "wrong_arm": lambda node: _map(node, _swap_arms),
    "tie_convention": lambda node: _map(node, _non_strict),
    "centring": lambda node: Add((node, Const(Fraction(1, 5)))),
    "sign": lambda node: Mul((Const(Fraction(-1)), node)),
}


# ---------------------------------------------------------------------------
# input surface
# ---------------------------------------------------------------------------
def test_the_hypothesis_is_a_closed_name_not_text():
    with pytest.raises(SpecError, match="closed set"):
        _spec(_d(hyps=("ties are rare",)))


def test_identical_levels_are_refused():
    with pytest.raises(SpecError, match="identical"):
        _spec(_d(levels=(1, 1)))


def test_the_declaration_is_reported_and_its_absence_is_too():
    declared = _spec(_d()).estimand
    assert "declared: unique_argmax_almost_surely" in declared.describe()
    assert "binder hUnique" in declared.assumptions()[0]
    bare = _spec(_d(hyps=())).estimand
    assert "no tie-excluding hypothesis" in bare.describe()
    assert "no gradient" in bare.assumptions()[0]


# ---------------------------------------------------------------------------
# route gating: the conditional theorem never covers the undeclared model
# ---------------------------------------------------------------------------
def test_the_route_applies_only_under_the_declared_hypothesis():
    r = _run(_d())
    assert R.select_route(_spec(_d()), r.candidate_node).name == "optimal_rule_value_strict"
    bare = _run(_d(hyps=()))
    # Without the hypothesis the exact layer refutes the formula at a tie (see the
    # next test), so the output gate withholds it; route selection is examined on
    # the CHECKED candidate (tests/_gate_access.py).
    bare_node = checked_candidate(bare)
    assert R.select_route(_spec(_d(hyps=())), bare_node) is None
    why = R.OptimalRuleValueStrict().why_not(_spec(_d(hyps=())), bare_node)
    assert "unique_argmax_almost_surely is not declared" in why


def test_missing_uniqueness_states_the_obstruction_and_is_refuted_at_a_tie():
    """The symmetric default law ties at a covariate value: there the
    derivative does not exist, and the exact layer refutes the formula."""
    r = _run(_d(hyps=()))
    assert r.target_obstruction.get("established") is True
    assert r.target_obstruction["kind"] == "EXCEPTIONAL_LAW_TIE"
    assert r.numerical.status == "FAIL"
    assert r.verdict == "NUMERICAL_VERIFICATION_FAILED"
    assert any(w.startswith("exceptional-law obstruction") for w in r.warnings)


def test_declared_uniqueness_skips_tied_laws_and_tests_both_branches():
    from autoeif.numeric import _selector_laws, psi_evaluator

    r = _run(_d())
    assert r.numerical.status == "PASS"
    assert not r.target_obstruction
    assert any("skipped" in w and "tie" in w for w in r.numerical.warnings)
    s = _spec(_d())
    psi = psi_evaluator(s)
    laws = _selector_laws(s, s.model.observation,
                          [[Fraction(0), Fraction(1), Fraction(2)]] * 3)
    assert [law.label for law in laws] == ["arms-alternate", "arms-alternate-reversed"]
    for law in laws:
        psi(law)                    # no tie anywhere: it would raise


def test_the_derivative_side_is_built_from_the_estimand():
    s = _spec(_d())
    node = _run(_d()).candidate_node
    art = R.OptimalRuleValueStrict().generate(s, node)
    wrong = R.OptimalRuleValueStrict().generate(s, MUTANTS["sign"](node))
    assert wrong.candidate_binding[1:] == art.candidate_binding[1:]
    assert "(hUnique : ∀ᵐ ω ∂P, m1 (X ω) ≠ m0 (X ω))" in art.expected_type
    assert "SelectedMaximumLaw P mSub" in art.expected_type
    assert "(max (m0 (X ω)) (m1 (X ω)))" in smc.hrepr_binding(s)
    assert any("not exceptional laws" in n for n in art.scope.notes)


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name="c.lean", binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=2400,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


@lean_available
def test_the_regular_control_verifies_bound(tmp_path):
    """The regular control is VERIFIED, using standard axioms only."""
    s = _spec(_d())
    art = R.OptimalRuleValueStrict().generate(s, _run(_d()).candidate_node)
    res = _check(art, tmp_path)
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("mutation", sorted(MUTANTS))
def test_a_wrong_candidate_is_rejected_by_the_kernel(mutation, tmp_path):
    """Wrong arm, the non-strict tie convention, a shifted centring and a sign
    flip each fail the a.e. candidate equation. The tie-convention mutant is
    a.e. equal under hUnique, and is rejected on purpose: the candidate
    equation does not use hUnique, so Step and StrictStep stay distinct."""
    s = _spec(_d())
    art = R.OptimalRuleValueStrict().generate(s, MUTANTS[mutation](_run(_d()).candidate_node))
    res = _check(art, tmp_path, f"{mutation}.lean")
    assert res.status != "VERIFIED", (mutation, res.to_dict())


@lean_available
def test_a_tampered_derivative_binding_is_refused(tmp_path):
    s = _spec(_d())
    art = R.OptimalRuleValueStrict().generate(s, _run(_d()).candidate_node)
    tampered = (art.candidate_binding[0], smc.deriv_binding(s, scale="2"),
                art.candidate_binding[2])
    res = _check(art, tmp_path, "tamper.lean", binding=tampered)
    assert res.status != "VERIFIED" or not res.derivative_bound, res.to_dict()


@lean_available
def test_the_public_run_certifies_the_regular_control():
    r = _run(_d(), skip_formal=False)
    assert r.verdict == "FORMALLY_VERIFIED", r.to_dict()
    assert r.route == "optimal_rule_value_strict"
    assert r.formal.candidate_bound and r.formal.derivative_bound


# ---------------------------------------------------------------------------
# non-vacuity: the route's hypotheses are inhabited by a stated law
# ---------------------------------------------------------------------------
def test_the_hypotheses_are_satisfiable_by_a_stated_non_degenerate_law():
    """`SelectedMaximumWitness.lean` discharges all eighteen fields of
    `SelectedMaximumLaw` AND `hUnique` at one law, with a real conditioning, a
    non-constant selector and a non-zero selected residual -- so the certificate
    is not true merely because nothing satisfies its premises. The route's law
    arguments are `μ_r ∘ X`, `π_r ∘ X` and the arm indicators, which the
    witness's covariate map instantiates with `μ_r`, `π_r` the identity-indexed
    tables."""
    from pathlib import Path

    witness = (Path(__file__).resolve().parents[1] / "lean" / "proofs"
               / "SelectedMaximumWitness.lean").read_text().split("-/", 1)[1]
    for name in ("hypotheses_satisfiable", "unique_argmax", "mXR_strictly_intermediate",
                 "selector_not_constant", "representer_not_constant",
                 "selected_residual_ne_zero"):
        assert f"theorem {name}" in witness, name
    for bad in ("IsEfficientInfluenceFunction", "CandidateIF", "candidate_isEIF",
                "sorry", "admit"):
        assert bad not in witness, f"the witness mentions {bad}"
