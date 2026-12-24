"""the scalar estimating-equation route, SMOOTH subclass.

``U(t, O) = Σ c_k t^{p_k} m_k(O)`` with fixed thresholds. Lean computes
``A``: ``t ↦ E_P[U(t,O)]`` is a polynomial (linearity, with each ``m_k``
integrable), its slope at ``θ`` is ``E_P[∂_tU(θ,O)]``, and the hypothesis
``hA`` forces ``A`` to equal it by uniqueness of derivatives. Each
expectation in the candidate is then checked to be a constant multiple of that
integral. Certified relative to the compiled derivative ``−L/A``; the
implicit-function step is not proved.
"""
from __future__ import annotations

import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_estimating_equation as T  # noqa: E402

from autoeif.formal import routes as R  # noqa: E402
from autoeif.formal.config import DEFAULT_CONFIG  # noqa: E402
from autoeif.ir import Const, Mul  # noqa: E402
from autoeif.pipeline import run  # noqa: E402
from autoeif.spec import ProblemSpec  # noqa: E402

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

SMOOTH = ["MEAN_AS_Z", "OLS_ORIGIN", "CUBIC_MOM", "FIXED_THRESHOLD"]


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _node(d):
    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(d), artifact_dir=tmp, skip_formal=True,
                   skip_continuous=True).candidate_node


@pytest.mark.parametrize("name", SMOOTH)
def test_the_smooth_scores_reach_the_smooth_route(name):
    d = getattr(T, name)
    route = R.select_route(_spec(d), _node(d))
    assert route is not None and route.name == "scalar_estimating_equation_smooth"


@pytest.mark.parametrize("name", ["EXPECTILE", "HUBER", "QUANTILE"])
def test_a_moving_threshold_is_not_the_smooth_subclass(name):
    d = getattr(T, name)
    assert not R.ScalarEstimatingEquationSmooth().applies(_spec(d), _node(d))
    assert "moves with the parameter" in R.ScalarEstimatingEquationSmooth().why_not(
        _spec(d), _node(d))


def test_the_statement_and_equations(tmp_path):
    spec, node = _spec(T.OLS_ORIGIN), _node(T.OLS_ORIGIN)
    art = R.ScalarEstimatingEquationSmooth().generate(spec, node)
    t = art.expected_type
    assert "(hk0 : Integrable (fun ω => ((X ω) * (Y ω))) P)" in t
    assert "(hk1 : Integrable (fun ω => (((X ω)) ^ (2 : ℕ))) P)" in t
    assert "(hA : HasDerivAt (fun t => ∫ ω, scoreU X Y t ω ∂P) A beta)" in t
    assert "(hA0 : A ≠ 0)" in t
    assert len(art.candidate_binding) == 5
    cand, hrepr, deriv, score, dscore = art.candidate_binding
    assert ").raw =" in cand and "hRepr P X Y beta A = fun ω =>" in hrepr
    assert "scoreU X Y t = fun ω =>" in score and "dscoreU X Y t = fun ω =>" in dscore
    # The derivative-side equations come from the SCORE, not the candidate.
    wrong = R.ScalarEstimatingEquationSmooth().generate(spec, Mul((Const(Fraction(-1)), node)))
    assert wrong.candidate_binding[1:] == art.candidate_binding[1:]
    assert any("not proved" in n for n in art.scope.notes)


@lean_available
@pytest.mark.parametrize("name", SMOOTH)
def test_the_smooth_certificate_verifies_bound(name, tmp_path):
    from autoeif.formal.runner import check_artifact
    d = getattr(T, name)
    spec, node = _spec(d), _node(d)
    art = R.ScalarEstimatingEquationSmooth().generate(spec, node)
    res = check_artifact(art.source, art.theorem_name, tmp_path / "s.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound


@lean_available
@pytest.mark.parametrize("mutation", ["half", "sign"])
def test_a_wrong_smooth_candidate_is_rejected_by_the_kernel(mutation, tmp_path):
    """Both mutants are rejected inside `candidate_raw_eq`."""
    from autoeif.formal.runner import check_artifact
    spec, node = _spec(T.OLS_ORIGIN), _node(T.OLS_ORIGIN)
    c = {"half": Fraction(1, 2), "sign": Fraction(-1)}[mutation]
    art = R.ScalarEstimatingEquationSmooth().generate(spec, Mul((Const(c), node)))
    res = check_artifact(art.source, art.theorem_name, tmp_path / "m.lean",
                         timeout=2400, expected_type=art.expected_type,
                         candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", res.to_dict()
