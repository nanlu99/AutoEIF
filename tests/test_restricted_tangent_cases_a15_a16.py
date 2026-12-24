"""Restricted-tangent case gates: restricted tangent geometry for A15 and A16.

A15 (mean on the declared span of its own coordinate) needs a BOUND
certificate whose tangent space is the model's, not the candidate's:
``T`` is the span of the declared generator, not the span of the candidate itself.
The Gram-projection route (genuine projections) is bound too.

A16 (mean under a known propensity) keeps its model-specific rejection of the
full-model gradient ``Y − E[Y]``, and gains a genuinely accepted control: the
projection of that gradient onto ``T = T_X ⊕ T_{Y|X,A}``,
``φ* = Y − E[Y|X,A] + E[Y|X] − E[Y]``.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_model_compiler import KNOWN_A, factorized, law_xay  # noqa: E402

from autoeif.formal import routes as R  # noqa: E402
from autoeif.formal.config import DEFAULT_CONFIG  # noqa: E402
from autoeif.formal.prelude_pin import binding_heads  # noqa: E402
from autoeif.formal.span_codegen import span_bindings  # noqa: E402
from autoeif.ir import Add, CondExp, Const, Expectation, Mul, Obs  # noqa: E402
from autoeif.numeric import eval_ir  # noqa: E402
from autoeif.pipeline import Verdict, run  # noqa: E402
from autoeif.spec import ProblemSpec  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

A15 = json.loads((REPO / "examples/specs/restricted_score_span_mean.json").read_text())
SPAN_Z = {"estimand": {"kind": "mean", "of": "Y"},
          "model": {"kind": "score_span", "observation": ["Y", "Z"], "generator": {"of": "Z"}}}
SPAN_ZW = {"estimand": {"kind": "mean", "of": "Y"},
           "model": {"kind": "score_span", "observation": ["Y", "Z", "W"],
                     "generator": {"of": ["Z", "W"]}}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _node(d, tmp_path):
    return run(_spec(d), artifact_dir=tmp_path, skip_formal=True,
               skip_continuous=True).candidate_node


def _neg(g):
    return Mul((Const(Fraction(-1)), g))


# ---------------------------------------------------------------------------
# A15: the tangent space is the model's
# ---------------------------------------------------------------------------
def test_a15_tangent_space_is_built_from_the_declared_generator(tmp_path):
    spec, node = _spec(A15), _node(A15, tmp_path)
    art = R.select_route(spec, node).generate(spec, node)
    assert "Submodule.span ℝ {(gen P Y hY).toL2ZeroMean}" in art.source
    assert "span ℝ {(candidate" not in art.source
    cand, deriv, gen, T = art.candidate_binding
    assert ").raw =" in cand and "deriv P Y hY = (_root_.innerSL" in deriv
    assert "(gen P Y hY).raw = fun ω => Y ω - ∫ ω', Y ω' ∂P" in gen
    assert "T P Y hY = Submodule.span ℝ" in T
    wrong = R.RepresenterSpannedTangent().generate(spec, Mul((Const(Fraction(2)), node)))
    assert wrong.candidate_binding[1:] == art.candidate_binding[1:]


def test_the_projected_route_pins_generators_and_gram_entries(tmp_path):
    spec, node = _spec(SPAN_ZW), _node(SPAN_ZW, tmp_path)
    art = R.select_route(spec, node).generate(spec, node)
    assert art.route == "projected_spanned_tangent"
    eqs = art.candidate_binding
    assert len(eqs) == 4 + 2 + 3                # cand, hRepr, deriv, T, 2 gens, 3 Gram
    assert sum("gram" in e and "= " in e for e in eqs[6:]) == 3
    unprojected = Add((Obs("Y"), _neg(Expectation(Obs("Y")))))
    other = R.ProjectedSpannedTangent().generate(spec, unprojected)
    assert other.candidate_binding[1:] == eqs[1:]


# ---------------------------------------------------------------------------
# A16: the rejection stays, and a projected control is genuinely accepted
# ---------------------------------------------------------------------------
def _efficient_known_propensity():
    """Π_T(Y − E[Y]) = Y − E[Y|X,A] + E[Y|X] − E[Y] for T = T_X ⊕ T_{Y|X,A}."""
    return Add((Obs("Y"), _neg(CondExp(Obs("Y"), ("X", "A"))),
                CondExp(Obs("Y"), ("X",)), _neg(Expectation(Obs("Y")))))


def test_a16_rejects_the_full_model_gradient(tmp_path):
    r = run(factorized(KNOWN_A), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, project_onto_tangent=False)
    assert r.numerical.status == "PASS"           # it IS an influence function
    assert r.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    assert r.tangent.membership == "NOT_IN_TANGENT"


def test_a16_accepts_the_projected_control(tmp_path):
    r = run(factorized(KNOWN_A), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, laws=[law_xay()],
            candidate_override=_efficient_known_propensity())
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    assert r.tangent.membership == "IN_TANGENT", r.tangent.to_dict()
    assert r.verdict != Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY, r.verdict


def _values(node, law, psi):
    return [eval_ir(node, dict(zip(law.coords, pt)), law, params={"psi_plug": psi})
            for pt in law.support]


def _inner(law, a, b):
    return sum((p * x * y for p, x, y in zip(law.probs, a, b)), Fraction(0))


def test_same_derivative_action_smaller_variance_off_tangent_component():
    """Same derivative action, smaller variance, and a nonzero off-tangent component,
    on one law with genuine dependence in both links."""
    law = law_xay()
    spec = factorized(KNOWN_A)
    psi = sum((p * pt[2] for p, pt in zip(law.probs, law.support)), Fraction(0))
    full = _values(Add((Obs("Y"), _neg(Expectation(Obs("Y"))))), law, psi)
    eff = _values(_efficient_known_propensity(), law, psi)
    off = [a - b for a, b in zip(full, eff)]
    # Off-tangent component: nonzero variance, orthogonal to every legal score.
    assert _inner(law, off, off) > 0
    dirs = spec.model.tangent.score_directions(law)
    assert dirs
    for _name, s in dirs:
        assert _inner(law, off, s) == 0
        assert _inner(law, full, s) == _inner(law, eff, s)   # same derivative action
    # The projection strictly decreases the norm (the efficiency gain).
    assert _inner(law, eff, eff) < _inner(law, full, full)


def test_known_factors_receive_no_forbidden_score_perturbation():
    law = law_xay()
    t = factorized(KNOWN_A).model.tangent
    excluded = t.excluded_directions(law)
    assert excluded, "the known factor's block must be non-trivial on this law"
    for _n, s in t.score_directions(law):
        for _m, e in excluded:
            assert _inner(law, s, e) == 0


def test_declared_geometry_selects_retained_chain_route(tmp_path):
    """A16's declared retained blocks have a downstream proof route."""
    spec = factorized(KNOWN_A)
    node = _efficient_known_propensity()
    route = R.select_route(spec, node)
    assert route is not None and route.name == "retained_chain_projection_geometry"


# ---------------------------------------------------------------------------
# Lean
# ---------------------------------------------------------------------------
@lean_available
def test_a15_certificate_is_bound(tmp_path):
    from autoeif.formal.runner import check_artifact
    spec, node = _spec(A15), _node(A15, tmp_path)
    art = R.select_route(spec, node).generate(spec, node)
    res = check_artifact(art.source, art.theorem_name, tmp_path / "a15.lean", timeout=2400,
                         expected_type=art.expected_type, candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status == "VERIFIED", res.to_dict()
    assert res.candidate_bound and res.derivative_bound and res.type_checked


@lean_available
def test_a15_candidate_spanned_tangent_is_refused_by_the_tangent_equation(tmp_path):
    """With T := span{candidate} restored and no equations the file is VERIFIED;
    with the four equations it is refused by `T = span{gen}`."""
    from autoeif.formal.runner import check_artifact
    spec, node = _spec(A15), _node(A15, tmp_path)
    art = R.RepresenterSpannedTangent().generate(spec, node)
    src = art.source.replace("  Submodule.span ℝ {(gen P Y hY).toL2ZeroMean}\n",
                             "  Submodule.span ℝ {(candidate P Y hY).toL2ZeroMean}\n")
    src = src.replace("    rw [candidate_eq_gen P Y hY]\n    exact Submodule.mem_span_singleton_self _\n",
                      "    exact Submodule.mem_span_singleton_self _\n")
    assert src != art.source
    old = check_artifact(src, art.theorem_name, tmp_path / "old.lean", timeout=2400,
                         expected_type=art.expected_type, candidate_binding=(),
                         statement_names=binding_heads(art.candidate_binding))
    assert old.status == "VERIFIED", old.to_dict()
    new = check_artifact(src, art.theorem_name, tmp_path / "new.lean", timeout=2400,
                         expected_type=art.expected_type, candidate_binding=art.candidate_binding)
    assert new.status != "VERIFIED", new.to_dict()
    assert "T P" in new.reason and "not definitionally equal" in new.reason, new.reason


@lean_available
def test_a15_wrong_candidate_is_rejected_by_the_kernel(tmp_path):
    from autoeif.formal.runner import check_artifact
    spec, node = _spec(A15), _node(A15, tmp_path)
    art = R.RepresenterSpannedTangent().generate(spec, Mul((Const(Fraction(2)), node)))
    res = check_artifact(art.source, art.theorem_name, tmp_path / "w.lean", timeout=2400,
                         expected_type=art.expected_type, candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", res.to_dict()


@lean_available
@pytest.mark.parametrize("which", ["SPAN_Z", "SPAN_ZW"])
def test_projected_certificates_are_bound(which, tmp_path):
    from autoeif.formal.runner import check_artifact
    d = {"SPAN_Z": SPAN_Z, "SPAN_ZW": SPAN_ZW}[which]
    spec, node = _spec(d), _node(d, tmp_path)
    art = R.select_route(spec, node).generate(spec, node)
    assert art.route == "projected_spanned_tangent"
    res = check_artifact(art.source, art.theorem_name, tmp_path / "p.lean", timeout=2400,
                         expected_type=art.expected_type, candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status == "VERIFIED", res.to_dict()
    assert res.candidate_bound and res.derivative_bound


@lean_available
def test_a_false_gram_entry_is_refused(tmp_path):
    """The determinant hypothesis is stated through the Gram names; a false
    entry equation must not pass, or the headline could be made vacuous."""
    from autoeif.formal.runner import check_artifact
    spec, node = _spec(SPAN_Z), _node(SPAN_Z, tmp_path)
    art = R.select_route(spec, node).generate(spec, node)
    h, proj = R._span_projection(spec)
    coords = sorted({n.name for n in R._obs_names(h)} | set(proj.coords))
    res = check_artifact(art.source, art.theorem_name, tmp_path / "g.lean", timeout=2400,
                         expected_type=art.expected_type,
                         candidate_binding=span_bindings(node, proj, h, coords, gram_scale="2"),
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", res.to_dict()
    assert "gram00" in res.reason, res.reason


@lean_available
def test_the_unprojected_gradient_is_rejected_on_the_span(tmp_path):
    from autoeif.formal.runner import check_artifact
    spec = _spec(SPAN_Z)
    unprojected = Add((Obs("Y"), _neg(Expectation(Obs("Y")))))
    art = R.ProjectedSpannedTangent().generate(spec, unprojected)
    res = check_artifact(art.source, art.theorem_name, tmp_path / "u.lean", timeout=2400,
                         expected_type=art.expected_type, candidate_binding=art.candidate_binding,
                         prelude_pins=getattr(art, "prelude_pins", ()))
    assert res.status != "VERIFIED", res.to_dict()
