"""The Cox score root states, and certifies, ONE scale: w = e^β by default, β = log w on request.

C01 ("Cox beta, implicit-function route") certifies the HAZARD RATIO w = e^β, not the Cox
coefficient β: its candidate is φ_w = w·φ_β, which
is the grader's own wrong-target control ``C01_w_scale`` (llm-alone-lit40). These tests pin
what each scale is:

* the lifted C01 problem and the default typed spec say the hazard-ratio scale, in the
  description, the assumptions and the certificate's assumptions;
* ``estimand.scale = "log"`` is the Cox coefficient: its candidate is φ_w / w (exactly, at
  C01's laws where w = 2), equals the grader's reference for C01 at every support point,
  and the w-scale candidate is NOT accepted as the β-scale influence function (numerically,
  and by the Lean kernel where Lean is available);
* the log-scale certificate composes the hazard-ratio one (the add-on prelude).
"""
from __future__ import annotations

import importlib
import json
import re
import sys
import tempfile
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import pytest
import sympy as sp

from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import serialize
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator, verify_candidate
from autoeif.pipeline import Verdict
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _d(scale=None, parameter="w"):
    est = {"kind": "cox_score_root", "time": "T", "event": "Delta", "covariate": "X",
           "parameter": parameter}
    if scale is not None:
        est["scale"] = scale
    return {"estimand": est,
            "model": {"kind": "nonparametric", "observation": ["T", "Delta", "X"]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


@lru_cache(maxsize=None)
def _run_json(dj):
    from autoeif.pipeline import run

    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(json.loads(dj)), artifact_dir=tmp, skip_formal=True)


def _run(d):
    return _run_json(json.dumps(d, sort_keys=True))


def _c01_laws():
    from benchmarks.literature_eif.specs import C02_cox_beta_score_operator as C02

    return [DiscreteLaw(tuple(fl.coords), tuple(fl.atoms), tuple(fl.masses), f"survC{i}")
            for i, fl in enumerate(C02._laws())]


# ---------------------------------------------------------------------------
# the scale is stated
# ---------------------------------------------------------------------------
def test_the_lifted_c01_problem_states_the_hazard_ratio_scale():
    """C01's reference problem (the DSL lifted to the typed kind) is on the w = e^β scale,
    and every text a reader sees says so."""
    from autoeif.lift import lift_dsl_estimand
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import C01_cox_beta_ift as c01

    reset_registry()
    lift = lift_dsl_estimand(c01.build().estimand)
    assert lift.kind == "cox_score_root"
    assert "scale" not in lift.spec_dict["estimand"]          # the default: hazard ratio
    s = _spec(lift.spec_dict)
    assert s.estimand.scale == "hazard_ratio"
    assert s.estimand.parameter_name == "w"
    text = s.estimand.describe()
    assert "hazard ratio" in text and "NOT on the scale of β" in text
    assumptions = " ".join(s.estimand.assumptions())
    assert "hazard ratio" in assumptions and "NOT the Cox coefficient β" in assumptions


def test_the_hazard_ratio_certificate_says_it_is_not_a_certificate_for_beta():
    s = _spec(_d())
    art = R.CoxScoreRootRoute().generate(s, _run(_d()).candidate_node)
    scale = [a for a in art.assumptions if a.startswith("[target_scale]")]
    assert len(scale) == 1
    assert "hazard ratio" in scale[0] and "NOT for the Cox coefficient" in scale[0]
    assert [p.source for p in art.prelude_pins] == ["lean/proofs/CoxScoreRoot.lean"]


def test_the_default_spec_is_unchanged_by_the_scale_field():
    """Absent and explicit 'hazard_ratio' are the same spec (same params, so the same
    serialisation and hashes); only 'log' is stored."""
    assert _spec(_d()).estimand.params == _spec(_d("hazard_ratio")).estimand.params
    assert "scale" not in _spec(_d("hazard_ratio")).estimand.params
    assert _spec(_d("log")).estimand.params["scale"] == "log"


@pytest.mark.parametrize("bad", ["beta", "w", "", None, 1])
def test_an_unknown_scale_is_refused(bad):
    d = _d()
    d["estimand"]["scale"] = bad
    with pytest.raises(SpecError, match="scale"):
        _spec(d)


def test_scale_belongs_to_the_cox_score_root_only():
    d = {"estimand": {"kind": "mean", "of": "Y", "scale": "log"},
         "model": {"kind": "nonparametric", "observation": ["Y"]}}
    with pytest.raises(SpecError, match="belongs to the 'cox_score_root' kind only"):
        _spec(d)


def test_the_log_scale_spec_states_beta():
    s = _spec(_d("log"))
    assert s.estimand.scale == "log"
    assert s.estimand.parameter_name == "psi_plug"       # Ψ = log w is not named w
    assert "LOG scale" in s.estimand.describe() and "β(P) = log w(P)" in s.estimand.describe()
    assert "β = log w" in " ".join(s.estimand.assumptions())


# ---------------------------------------------------------------------------
# the delta method, exactly
# ---------------------------------------------------------------------------
def test_the_log_candidate_is_the_hazard_ratio_candidate_over_w():
    """φ_β = φ_w / w pointwise, exactly, at C01's laws (root w = 2); no w remains."""
    from autoeif.numeric import _cox_root_evaluator
    from autoeif.pipeline import _nuisance_impls

    s_w, s_b = _spec(_d()), _spec(_d("log"))
    node_w, node_b = _run(_d()).candidate_node, _run(_d("log")).candidate_node
    assert "(param" not in serialize(node_b)
    impls = _nuisance_impls(s_w)
    assert impls.keys() == _nuisance_impls(s_b).keys()
    for law in _c01_laws():
        w = _cox_root_evaluator(s_w)(law)
        assert w == 2
        for pt in law.support:
            obs = dict(zip(law.coords, pt))
            phi_w = eval_ir(node_w, obs, law, params={"w": w}, nuisances=impls)
            phi_b = eval_ir(node_b, obs, law, params={}, nuisances=impls)
            assert phi_b == phi_w / w, (law.label, pt)


def test_the_log_scale_target_is_the_log_of_the_root():
    psi = psi_evaluator(_spec(_d("log")))
    for law in _c01_laws():
        assert abs(float(psi(law)) - float(sp.log(2))) < 1e-12


def test_the_log_candidate_passes_the_numerical_layer_and_the_hazard_ratio_one_does_not():
    from autoeif.numeric import _cox_root_evaluator
    from autoeif.pipeline import _nuisance_impls

    s_w, s_b = _spec(_d()), _spec(_d("log"))
    assert _run(_d("log")).numerical.status == "PASS", _run(_d("log")).numerical.to_dict()
    impls = _nuisance_impls(s_b)
    # the w-scale candidate, told the root as its parameter, is refuted as the β-scale EIF
    laws = _c01_laws()

    node_w = _run(_d()).candidate_node
    v = verify_candidate(s_b, node_w, laws=laws, params={"w": Fraction(2)}, nuisances=impls)
    assert v.status == "FAIL", v.to_dict()
    assert _cox_root_evaluator(s_w)(laws[0]) == 2


def test_the_delta_method_equals_the_engines_own_derivation_on_the_beta_scale():
    """An independent check of the delta method: the implicit-function route differentiates
    the SAME score written in beta (risk sets E[X^k exp(beta X) 1{T >= t}]) directly, and,
    closed by the definitions of S2 and kappa in exp form, gives exactly the candidate the
    typed log scale reports (the w-derivation divided by w, w absorbed into the Jacobian)."""
    from autoeif import RV, E, ImplicitEstimand, Nuisance
    from autoeif.conditional_closure import NuisanceDefinition, close_conditional_means
    from autoeif.pipeline import _build_and_derive, _derive
    from autoeif.symbols import all_nuisance_atoms, reset_registry

    reset_registry()
    T, D, X = (RV(n, continuous=False) for n in ("T", "Delta", "X"))
    beta = sp.Symbol("beta", real=True)
    t, tl, xl = (sp.Symbol(n, real=True) for n in ("t", "t_lvl", "x_lvl"))
    x, T_, d = X.symbol(), T.symbol(), D.symbol()
    at_risk = sp.Heaviside(T_ - t, 1)
    S0 = Nuisance("S0", E(sp.exp(beta * x) * at_risk), params=(t,))
    S1 = Nuisance("S1", E(x * sp.exp(beta * x) * at_risk), params=(t,))
    res = _derive(ImplicitEstimand(parameter=beta, equation=E(d * (x - S1(T_) / S0(T_)))))
    S0f, S1f = sp.Function("S0"), sp.Function("S1")
    defs = [
        NuisanceDefinition(name="S2", target=x ** 2 * sp.exp(beta * x) * sp.Heaviside(T_ - tl, 1),
                           free=(), fixed=(), params=(tl,)),
        NuisanceDefinition(name="kappa",
                           target=d * sp.exp(beta * xl) * sp.Heaviside(tl - T_, 1)
                           * (S1f(T_) / S0f(T_) ** 2 - xl / S0f(T_)),
                           free=(), fixed=(), params=(tl, xl))]
    nuis = [n for n in all_nuisance_atoms().values() if n.name in ("S0", "S1")]
    closed = close_conditional_means(res.raw, nuisances=nuis, definitions=defs)
    assert "held_family" in closed.rules
    raw, *_ = _build_and_derive(_spec(_d("log")))

    def by_name(e):
        return e.xreplace({a: sp.Symbol(a.name) for a in e.free_symbols})
    assert sp.cancel(sp.together(by_name(closed.expr) - by_name(raw))) == 0


# ---------------------------------------------------------------------------
# against the grader's reference for C01
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _grader_case():
    study = str(REPO / "benchmarks" / "llm_alone_lit40")
    sys.path.insert(0, study)
    try:
        return importlib.import_module("grading.refs").load_case("C01_cox_beta_ift")
    finally:
        sys.path.remove(study)


def _grader_atoms(law, w, o):
    """The grader's canonical atoms at observation ``o = (T, Δ, X)`` from the finite law, by
    direct summation (Breslow increments dΛ0(t) = P(Δ=1, T=t)/S0(t)); no AutoEIF code."""
    cells = [(pt[0], pt[1], pt[2], pr) for pt, pr in zip(law.support, law.probs) if pr != 0]

    def S(k, t):
        return sum((pr * x ** k * w ** int(x) for tt, _d, x, pr in cells if tt >= t),
                   Fraction(0))

    times = sorted({tt for tt, d, _x, _pr in cells if d == 1})
    jump = {t: sum((pr for tt, d, _x, pr in cells if d == 1 and tt == t), Fraction(0))
            for t in times}
    T, _D, _X = o
    return {
        "E_T": S(1, T) / S(0, T),
        "Lam_T": sum((jump[t] / S(0, t) for t in times if t <= T), Fraction(0)),
        "K_T": sum((jump[t] / S(0, t) * S(1, t) / S(0, t) for t in times if t <= T),
                   Fraction(0)),
        "I_eff": sum((jump[t] * (S(2, t) / S(0, t) - (S(1, t) / S(0, t)) ** 2)
                      for t in times), Fraction(0)),
    }


def _grader_value(expr, law, w, o):
    case = _grader_case()
    sym = {a.name: a.symbol for a in case.atoms}
    vals = _grader_atoms(law, w, o)
    sub = {sym["E_T"]: sp.Rational(vals["E_T"].numerator, vals["E_T"].denominator),
           sym["Lam_T"]: sp.Rational(vals["Lam_T"].numerator, vals["Lam_T"].denominator),
           sym["K_T"]: sp.Rational(vals["K_T"].numerator, vals["K_T"].denominator),
           sym["I_eff"]: sp.Rational(vals["I_eff"].numerator, vals["I_eff"].denominator),
           sym["X"]: sp.Integer(int(o[2])), sym["Delta"]: sp.Integer(int(o[1])),
           sym["beta_cox"]: sp.log(sp.Integer(int(w)))}
    val = sp.simplify(expr.subs(sub))
    assert val.is_Rational, val
    return Fraction(int(val.p), int(val.q))


def test_the_log_candidate_equals_the_graders_reference_and_the_w_candidate_is_its_wrong_target_control():
    """C01's grader reference is the β-scale EIF; its control ``C01_w_scale`` is e^β times it.
    At every support point of C01's laws, exactly: the log-scale candidate IS the reference,
    the hazard-ratio candidate IS the control, and the control is not the reference."""
    from autoeif.numeric import _cox_root_evaluator
    from autoeif.pipeline import _nuisance_impls

    case = _grader_case()
    control = next(c for c in case.controls if c.name == "C01_w_scale")
    s_w, s_b = _spec(_d()), _spec(_d("log"))
    node_w, node_b = _run(_d()).candidate_node, _run(_d("log")).candidate_node
    impls = _nuisance_impls(s_w)
    differs = False
    for law in _c01_laws():
        w = _cox_root_evaluator(s_w)(law)
        for pt in law.support:
            obs = dict(zip(law.coords, pt))
            o = (obs["T"], obs["Delta"], obs["X"])
            ref = _grader_value(case.reference, law, w, o)
            ctl = _grader_value(control.expr, law, w, o)
            phi_b = eval_ir(node_b, obs, law, params={}, nuisances=impls)
            phi_w = eval_ir(node_w, obs, law, params={"w": w}, nuisances=impls)
            assert phi_b == ref, ("beta-scale candidate != grader reference", law.label, pt)
            assert phi_w == ctl, ("w-scale candidate != the w-scale control", law.label, pt)
            differs |= ctl != ref
    assert differs            # not vacuous: the control really is a different function


# ---------------------------------------------------------------------------
# the route and the add-on prelude (no kernel)
# ---------------------------------------------------------------------------
def test_the_log_route_inlines_the_prelude_the_contrast_lemmas_and_the_add_on():
    s = _spec(_d("log"))
    node = _run(_d("log")).candidate_node
    route = R.select_route(s, node)
    assert isinstance(route, R.CoxScoreRootRoute)
    art = route.generate(s, node)
    assert [p.source for p in art.prelude_pins] == [
        "lean/proofs/CoxScoreRoot.lean", "lean/proofs/Contrast.lean",
        "lean/proofs/CoxScoreRootLog.lean"]
    src = art.source
    for name in ("cox_log_score_root_isEIF", "hasDerivAt_scoreFunLog",
                 "hReprLog_eq_deriv_log_mul", "representer_ift_binding_log",
                 "isEfficientInfluenceFunction_smul"):
        assert name in src, name
    assert "jacobianLog" in src and "Real.log obs_w" in src
    target = [a for a in art.assumptions if a.startswith("[target_scale]")]
    assert len(target) == 1 and "β(P) = log w(P)" in target[0]
    # the w-scale artifact has none of the log declarations
    w_art = R.CoxScoreRootRoute().generate(_spec(_d()), _run(_d()).candidate_node)
    assert "hReprLog" not in w_art.source and "jacobianLog" not in w_art.source


def test_the_representer_built_from_the_log_estimand_is_the_log_candidate():
    from autoeif.formal.cox_codegen import representer_for
    from autoeif.pipeline import _nuisance_impls

    s = _spec(_d("log"))
    node, rep, impls = _run(_d("log")).candidate_node, representer_for(s), _nuisance_impls(s)
    for law in _c01_laws():
        for pt in law.support:
            obs = dict(zip(law.coords, pt))
            assert (eval_ir(rep, obs, law, params={}, nuisances=impls)
                    == eval_ir(node, obs, law, params={}, nuisances=impls))


def test_the_add_on_is_not_a_standalone_file_and_has_no_gaps():
    text = (PROOFS / "CoxScoreRootLog.lean").read_text(encoding="utf-8")
    assert "ADD-ON, NOT A STANDALONE FILE" in text
    body = text.split("-/", 1)[1]
    for bad in ("sorry", "admit", "axiom"):
        assert not re.search(rf"(?<![A-Za-z_]){bad}(?![A-Za-z_])", body), bad
    for thm in ("theorem hasDerivAt_scoreFunLog", "theorem hReprLog_eq_deriv_log_mul",
                "theorem representer_ift_binding_log", "theorem cox_log_score_root_isEIF",
                "theorem jacobianLog_eq_mul"):
        assert thm in body, thm
    # the headline is by composition with the hazard-ratio certificate
    assert "isEfficientInfluenceFunction_smul" in body and "cox_score_root_isEIF h" in body


def test_a_wrong_scale_candidate_does_not_render_into_the_log_certificate():
    """The w-scale candidate mentions the parameter w; rendered under the log spec it is
    still a different function, so the generated equation is not a ring identity (the
    kernel refuses it: see the Lean-gated test)."""
    s_b = _spec(_d("log"))
    node_w = _run(_d()).candidate_node
    art = R.CoxScoreRootRoute().generate(s_b, node_w)
    assert "obs_w" in art.candidate_binding[0]


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


@lean_available
@pytest.mark.parametrize("names,parameter", [(("T", "Delta", "X"), "w"),
                                             (("Tg", "h", "jac"), "at")],
                         ids=["default", "renamed_reserved"])
def test_the_log_certificate_verifies_bound(names, parameter, tmp_path):
    t, e, x = names
    d = {"estimand": {"kind": "cox_score_root", "time": t, "event": e, "covariate": x,
                      "parameter": parameter, "scale": "log"},
         "model": {"kind": "nonparametric", "observation": list(names)}}
    s = _spec(d)
    art = R.CoxScoreRootRoute().generate(s, _run(d).candidate_node)
    res = _check(art, tmp_path, "log.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
def test_the_hazard_ratio_candidate_is_refused_as_the_beta_scale_influence_function(tmp_path):
    s_b = _spec(_d("log"))
    art = R.CoxScoreRootRoute().generate(s_b, _run(_d()).candidate_node)
    res = _check(art, tmp_path, "w_as_beta.lean")
    assert res.status == "PROOF_FAILED", res.to_dict()


@lean_available
def test_the_beta_scale_candidate_is_refused_as_the_hazard_ratio_influence_function(tmp_path):
    s_w = _spec(_d())
    art = R.CoxScoreRootRoute().generate(s_w, _run(_d("log")).candidate_node)
    res = _check(art, tmp_path, "beta_as_w.lean")
    assert res.status == "PROOF_FAILED", res.to_dict()


@lean_available
def test_the_log_pipeline_run_is_formally_verified():
    from autoeif.pipeline import run

    with tempfile.TemporaryDirectory() as tmp:
        res = run(_spec(_d("log")), artifact_dir=tmp)
    assert res.verdict == Verdict.FORMALLY_VERIFIED, (res.verdict, res.warnings)
    assert res.numerical.status == "PASS"
