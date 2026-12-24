"""the scalar estimating-equation route, CDF-threshold subclass (A09).

The certificate is relative to the COMPILED derivative ``−L/A``: the
representer ``−U(θ,·)/A`` is built from the declared score, ``A`` is bound to
``∂θ E_P[U(θ,O)]`` by the hypothesis ``hA`` and is non-zero, and the
candidate's density is spelled as the slope of the CDF -- a term fixed by
``P`` -- whose value the proof DERIVES from ``hA``. No hypothesis equates the
candidate's denominator with ``A``, so a wrong denominator cannot pass. The
implicit-function step (that ``−L/A`` is the pathwise derivative of the root)
is not proved, and the scope says so.
"""
from __future__ import annotations

import dataclasses
import tempfile
from fractions import Fraction

import pytest
from _gate_access import checked_candidate

from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Const, IRNode, Mul, Step, StrictStep
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _score(*terms):
    return list(terms)


def _ee(score, parameter="q", obs=("Y",)):
    return {"estimand": {"kind": "estimating_equation", "parameter": parameter,
                         "bracket": [-2, 2], "score": score},
            "model": {"kind": "nonparametric", "observation": list(obs)}}


QUANTILE = _ee(_score({"indicators": [{"of": "Y", "op": "<=", "at": "parameter"}]},
                      {"coeff": "-1/3"}))
STRICT = _ee(_score({"indicators": [{"of": "Y", "op": "<", "at": "parameter"}]},
                    {"coeff": "-1/3"}))
MEAN_AS_Z = _ee(_score({"monomial": {"Y": 1}}, {"coeff": -1, "parameter_power": 1}),
                parameter="theta")


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _node(d):
    # Continuous layer skipped for speed => the output gate withholds the
    # candidate; route/codegen tests use the CHECKED candidate (tests/_gate_access.py).
    with tempfile.TemporaryDirectory() as tmp:
        return checked_candidate(run(_spec(d), artifact_dir=tmp, skip_formal=True,
                                     skip_continuous=True))


@pytest.fixture(scope="module")
def quantile():
    spec = _spec(QUANTILE)
    node = _node(QUANTILE)
    return spec, node, R.ScalarEstimatingEquationThreshold().generate(spec, node)


# ---------------------------------------------------------------------------
# Static
# ---------------------------------------------------------------------------
def test_the_route_claims_only_the_threshold_subclass():
    assert R.ee_threshold_form(_spec(QUANTILE)) == ("Y", Fraction(1), Fraction(-1, 3))
    assert R.select_route(_spec(QUANTILE), _node(QUANTILE)).name == \
        "scalar_estimating_equation_threshold"
    for d, why in ((STRICT, "CDF-threshold"), (MEAN_AS_Z, "CDF-threshold")):
        route = R.ScalarEstimatingEquationThreshold()
        assert R.ee_threshold_form(_spec(d)) is None
        assert not route.applies(_spec(d), _node(d))
        assert why in route.why_not(_spec(d), _node(d))


def test_the_statement_carries_root_slope_and_nonzero_slope(quantile):
    _spec_, _node_, art = quantile
    t = art.expected_type
    assert "(hroot : ∫ ω, scoreU Y q ω ∂P = 0)" in t
    assert "(hA : HasDerivAt (fun t => ∫ ω, scoreU Y t ω ∂P) A q)" in t
    assert "(hA0 : A ≠ 0)" in t
    assert "(hY : Measurable Y)" in t
    assert t not in art.source


def test_four_outside_equations_and_the_density_is_the_cdf_slope(quantile):
    spec, node, art = quantile
    cand, hrepr, deriv, score = art.candidate_binding
    assert ").raw =" in cand and "_root_.deriv (fun ξ => ∫ ω₀," in cand
    assert "hRepr P Y q A = fun ω => -(" in hrepr and "/ A" in hrepr
    assert "deriv P Y q A hh T = (_root_.innerSL" in deriv
    assert "scoreU Y t = fun ω =>" in score
    # The derivative-side equations come from the SCORE, not the candidate.
    wrong = R.ScalarEstimatingEquationThreshold().generate(
        spec, Mul((Const(Fraction(-1)), node)))
    assert wrong.candidate_binding[0] != cand
    assert wrong.candidate_binding[1:] == art.candidate_binding[1:]


def test_the_scope_says_relative_to_the_compiled_derivative(quantile):
    _s, _n, art = quantile
    assert art.scope.functional_derivative_lean == "NONE"
    assert any("not proved" in n and "implicit-function" in n for n in art.scope.notes)
    assert any("A ≠ 0" in a and "density" in a for a in art.assumptions)


def test_a_density_still_has_no_default_lean_rendering(quantile):
    """The CDF-slope spelling belongs to this route, which states the
    hypotheses that make it the density; every other route still refuses."""
    from autoeif.formal.lean_codegen import LeanRenderError, lean_lambda
    _s, node, _a = quantile
    with pytest.raises(LeanRenderError):
        lean_lambda(node)


# ---------------------------------------------------------------------------
# Lean
# ---------------------------------------------------------------------------
def _strict(node: IRNode) -> IRNode:
    if isinstance(node, Step):
        return StrictStep(_strict(node.arg))
    if not dataclasses.is_dataclass(node):
        return node
    changes = {}
    for f in dataclasses.fields(node):
        v = getattr(node, f.name)
        if isinstance(v, IRNode):
            changes[f.name] = _strict(v)
        elif isinstance(v, tuple) and v and all(isinstance(x, IRNode) for x in v):
            changes[f.name] = tuple(_strict(x) for x in v)
    return dataclasses.replace(node, **changes) if changes else node


@lean_available
def test_the_quantile_certificate_verifies_bound(quantile, tmp_path):
    from autoeif.formal.runner import check_artifact
    _s, _n, art = quantile
    res = check_artifact(art.source, art.theorem_name, tmp_path / "q.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert "sorryAx" not in res.axioms


@lean_available
@pytest.mark.parametrize("name", ["double_density", "sign", "strict_threshold"])
def test_a_wrong_candidate_is_rejected_by_the_kernel(name, quantile, tmp_path):
    """The first two are rejected at
    `candidate_raw_eq`. The strict threshold differs from the declared closed
    one exactly at Y = q, which the pointwise identity does not ignore."""
    from autoeif.formal.runner import check_artifact
    spec, node, _a = quantile
    mutant = {"double_density": Mul((Const(Fraction(1, 2)), node)),
              "sign": Mul((Const(Fraction(-1)), node)),
              "strict_threshold": _strict(node)}[name]
    assert mutant != node
    art = R.ScalarEstimatingEquationThreshold().generate(spec, mutant)
    res = check_artifact(art.source, art.theorem_name, tmp_path / f"{name}.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", res.to_dict()
    assert res.returncode != 0 or "candidate_raw_eq" in (res.stdout or ""), res.to_dict()


@lean_available
def test_a_false_representer_equation_is_refused(quantile, tmp_path):
    from autoeif.formal.runner import check_artifact
    spec, _n, art = quantile
    binding = (art.candidate_binding[0], R.ee_hrepr_binding(spec, scale="2")) \
        + art.candidate_binding[2:]
    res = check_artifact(art.source, art.theorem_name, tmp_path / "h.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", res.to_dict()
    # Lean prints the introduced binders as `P✝ Y✝ …`; match the head only.
    assert "hRepr P" in res.reason and "not definitionally equal" in res.reason, res.reason


@lean_available
def test_a09_reaches_a_bound_certificate_through_the_benchmark(tmp_path):
    """The case itself, through the public typed surface, in proof mode."""
    import json
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "scripts"))
    import run_literature_eif_benchmarks as runner

    shard = tmp_path / "A09.json"
    assert runner.run_one("A09_quantile", shard, gate=True, formal=True) == 0
    row = json.loads(shard.read_text())
    assert row["entry_surface"] == "typed_spec"
    assert row["severity"] == "PASS_REFERENCE_MATCH", row["comparison"]
    assert row["numerical_status"] == "PASS" and row["numerical"]["kind"] == "continuous"
    assert row["formal_status"] == "FORMALLY_VERIFIED", row["formal"]
    assert row["formal"]["bound_certificate"] is True
    assert row["formal"]["route"] == "scalar_estimating_equation_threshold"
