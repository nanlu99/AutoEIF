"""C01 -- the Cox partial-likelihood score root, through implicit differentiation.

C01's target is the hazard ratio ``w = e^β`` solving ``E[Δ(X − S1(T; w)/S0(T; w))] = 0``
with the CLOSED risk sets ``S_k(t; w) = E[X^k w^X 1{T ≥ t}]``; its candidate is
reported on the ``w`` scale (``φ_w = w·φ_β``).

The score depends on P through the risk sets, so the derivative carries the
risk-set compensator ``κ`` and the Jacobian carries ``S2``; the derivation prints
both in held form, which the canonical IR cannot carry. They are named by their DEFINITIONS
through the generic ``held_family`` closure rule. Audits here:
nontrivial risk sets and censoring, the frozen nuisance (``κ`` dropped), an
incorrect Jacobian sign, the wrong risk-set boundary (``1{T > t}`` nuisances),
singular information refused, and C01's own input lifted.
"""
from __future__ import annotations

import dataclasses
import json
import re
import tempfile
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import pytest
import sympy as sp

from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Const, Expectation, IRNode, Mul, Nuisance, serialize
from autoeif.numeric import DiscreteLaw, EstimandUndefined, psi_evaluator, verify_candidate
from autoeif.pipeline import Verdict
from autoeif.spec import ProblemSpec, SpecError

REPO = Path(__file__).resolve().parents[1]
PROOFS = REPO / "lean" / "proofs"

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)


def _d(names=("T", "Delta", "X"), parameter="w", observation=None):
    t, e, x = names
    return {"estimand": {"kind": "cox_score_root", "time": t, "event": e, "covariate": x,
                         "parameter": parameter},
            "model": {"kind": "nonparametric", "observation": list(observation or names)}}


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


def _remap(node, fn):
    new = fn(node)
    if new is not node:
        return new
    kw = {}
    for f in dataclasses.fields(node):
        v = getattr(node, f.name)
        if isinstance(v, IRNode):
            kw[f.name] = _remap(v, fn)
        elif isinstance(v, tuple):
            kw[f.name] = tuple(_remap(x, fn) if isinstance(x, IRNode) else x for x in v)
        else:
            kw[f.name] = v
    return type(node)(**kw)


def _mutant(node, which):
    if which == "kappa_dropped":                           # the frozen nuisance
        return _remap(node, lambda m: Const(Fraction(0))
                      if isinstance(m, Nuisance) and m.name == "kappa" else m)
    if which == "jacobian_sign":
        return _remap(node, lambda m: Mul((Const(Fraction(-1)), m))
                      if isinstance(m, Expectation) else m)
    raise ValueError(which)


# ---------------------------------------------------------------------------
# the typed input
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d,match", [
    (_d(names=("T", "T", "X")), "distinct"),
    (_d(parameter="X"), "names a coordinate"),
    (_d(observation=("T", "Delta", "X", "Z")), "observes exactly"),
])
def test_the_typed_input_is_validated(d, match):
    with pytest.raises(SpecError, match=match):
        _spec(d)


def test_the_candidate_is_on_the_w_scale_and_names_its_parameter():
    s = _spec(_d())
    assert s.estimand.parameter_name == "w"
    assert "w = exp(β)" in s.estimand.describe() or "exp(β)" in s.estimand.describe()


# ---------------------------------------------------------------------------
# the closure
# ---------------------------------------------------------------------------
def test_the_derivation_closes_to_named_risk_set_functions():
    """The compensator and S2 are named; the Jacobian stays an average of named
    atoms; nothing starred remains inside an average."""
    ir = _run(_d()).candidate_ir
    assert "(nuisance kappa (obs T) (obs X))" in ir
    assert "(nuisance S2 (obs T))" in ir
    assert "_star" not in ir and "Held" not in ir


def test_held_family_needs_an_exact_match_and_never_binds_an_integrated_coordinate():
    from autoeif.conditional_closure import NuisanceDefinition, close_conditional_means
    from autoeif.symbols import Expectation as SymE

    T, X = sp.Symbol("T", real=True), sp.Symbol("X", real=True)
    T_star = sp.Symbol("T_star", real=True)
    w = sp.Symbol("w", positive=True)
    t = sp.Symbol("t_lvl", real=True)
    N = NuisanceDefinition(name="N", target=w ** X * sp.Heaviside(T - t, 1), free=(),
                           fixed=(), params=(t,))
    named = close_conditional_means(SymE(w ** X * sp.Heaviside(T - T_star, 1)),
                                    definitions=[N])
    assert named.expr == sp.Function("N")(T_star) and "held_family" in named.rules
    # a different integrand (the open risk set) is not the family
    other = close_conditional_means(SymE(w ** X * sp.Heaviside(T - T_star, 0)),
                                    definitions=[N])
    assert "held_family" not in other.rules
    # an integrated coordinate is never read off as the parameter
    integrated = close_conditional_means(SymE(w ** X * sp.Heaviside(T - X, 1)),
                                         definitions=[N])
    assert "held_family" not in integrated.rules


# ---------------------------------------------------------------------------
# the exact discrete layer
# ---------------------------------------------------------------------------
def test_the_typed_candidate_passes_the_exact_layer():
    num = _run(_d()).numerical
    assert num.status == "PASS", num.to_dict()
    assert num.n_directions >= 60 and num.max_mean_zero_error < 1e-30


@pytest.mark.parametrize("which", ["kappa_dropped", "jacobian_sign"])
def test_each_mutant_fails_the_exact_layer(which):
    from autoeif.pipeline import _nuisance_impls

    s = _spec(_d())
    v = verify_candidate(s, _mutant(_run(_d()).candidate_node, which), params={},
                         nuisances=_nuisance_impls(s))
    assert v.status == "FAIL", v.to_dict()


def test_the_open_risk_set_is_not_the_closed_one():
    """The candidate's formula is the same in the named atoms either way; a wrong
    boundary lives in the nuisances' DEFINITIONS. Implementations of the open
    risk set 1{T > t} make the falsifier fail against the case's closed set."""
    from autoeif.numeric import _cox_cells, _cox_root_evaluator
    from autoeif.pipeline import _nuisance_impls

    s = _spec(_d())
    good = _nuisance_impls(s)

    def strict(name):
        def fn(*args, law):
            cells = _cox_cells(s, law)
            w = _cox_root_evaluator(s)(law)

            def S(k, t):
                return sum((pr * x ** k * w ** int(x) for tt, _d, x, pr in cells
                            if tt > t), Fraction(0))
            if name == "kappa":
                t, x = Fraction(args[0]), Fraction(args[1])
                return sum((pr * w ** int(x) * (S(1, tt) / S(0, tt) ** 2 - x / S(0, tt))
                            for tt, d, _x, pr in cells if d == 1 and tt < t
                            and S(0, tt) != 0), Fraction(0))
            k = {"S0": 0, "S1": 1, "S2": 2}[name]
            return S(k, Fraction(args[0]))
        return fn
    bad = {n: strict(n) for n in good}
    v = verify_candidate(s, _run(_d()).candidate_node, params={}, nuisances=bad)
    assert v.status != "PASS", v.to_dict()


def test_a_constant_covariate_is_singular_information_and_refused():
    pts, prs = [], []
    for t in (0, 1, 2):
        for dlt in (0, 1):
            pts.append((Fraction(t), Fraction(dlt), Fraction(1)))
            prs.append(Fraction(1, 6))
    law = DiscreteLaw(("T", "Delta", "X"), tuple(pts), tuple(prs), "constant-X")
    with pytest.raises(EstimandUndefined, match="information vanishes"):
        psi_evaluator(_spec(_d()))(law)


def _c01_laws():
    """C01's own numerical laws (built by C02's module): T in {1, 2, 3}, binary event
    and covariate, censoring, and the root pinned to exactly w = 2."""
    from benchmarks.literature_eif.specs import C02_cox_beta_score_operator as C02

    return [DiscreteLaw(tuple(fl.coords), tuple(fl.atoms), tuple(fl.masses), f"survC{i}")
            for i, fl in enumerate(C02._laws())]


def test_c01s_own_laws_have_root_two_exactly():
    psi = psi_evaluator(_spec(_d()))
    laws = _c01_laws()
    assert len(laws) == 3
    for law in laws:
        assert psi(law) == Fraction(2)


def test_the_typed_candidate_passes_on_c01s_own_laws_in_exact_arithmetic():
    from autoeif.pipeline import _nuisance_impls

    s = _spec(_d())
    v = verify_candidate(s, _run(_d()).candidate_node, laws=_c01_laws(), params={},
                         nuisances=_nuisance_impls(s))
    assert v.status == "PASS", v.to_dict()
    assert v.max_mean_zero_error == 0


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def _c01():
    from autoeif.symbols import reset_registry
    from benchmarks.literature_eif.specs import C01_cox_beta_ift as c01

    reset_registry()
    return c01.build()


def test_c01_lifts_with_its_roles():
    from autoeif.lift import lift_dsl_estimand

    lift = lift_dsl_estimand(_c01().estimand)
    assert lift.kind == "cox_score_root"
    assert lift.spec_dict["estimand"] == {"kind": "cox_score_root", "time": "T",
                                          "event": "Delta", "covariate": "X",
                                          "parameter": "w"}


def test_c01s_derivation_aligns_with_the_typed_candidate():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive

    b = _c01()
    lift = lift_dsl_estimand(b.estimand)
    res = _derive(b.estimand, nuisances=None)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings or {}),
                             pres.candidate_sympy)
    assert align["aligned"], align
    assert serialize(pres.candidate_node) == _run(_d()).candidate_ir


# ---------------------------------------------------------------------------
# the reference, under the same threshold and censoring conventions
# ---------------------------------------------------------------------------
def _reference_w(cells, w, obs, closed=True):
    """``benchmarks/literature_eif/references/C01_cox_beta_ift.py``'s discrete transcription, summed literally:
    ``dΛ0(t) = P(Δ=1, T=t)/S0(t)``, ``dM(t) = Δ1{T=t} − Y(t) w^X dΛ0(t)``,
    ``I_β = Σ_t P(Δ=1, T=t)(S2/S0 − (S1/S0)²)``, ``φ_w = w I_β^{-1} Σ_t (X −
    S1/S0)(t) dM(t)`` with ``Y(t) = 1{T ≥ t}`` -- or the OPEN ``1{T > t}`` when
    ``closed`` is false. Built from the law; no derivation, no C02 code."""
    def at_risk(tt, t):
        return tt >= t if closed else tt > t

    def S(k, t):
        return sum((pr * x ** k * w ** int(x) for tt, _d, x, pr in cells if at_risk(tt, t)),
                   Fraction(0))

    T, D, X = obs
    times = sorted({tt for tt, d, _x, _pr in cells if d == 1} | {T})
    jump = {t: sum((pr for tt, d, _x, pr in cells if d == 1 and tt == t), Fraction(0))
            for t in times}
    live = [t for t in times if S(0, t) != 0]      # the open set can empty a risk set
    info = sum((jump[t] * (S(2, t) / S(0, t) - (S(1, t) / S(0, t)) ** 2)
                for t in live), Fraction(0))
    total = Fraction(0)
    for t in live:
        dM = (D if T == t else 0) - (1 if at_risk(T, t) else 0) * w ** int(X) * jump[t] / S(0, t)
        total += (X - S(1, t) / S(0, t)) * dM
    return w * total / info if info != 0 else None


def test_the_reference_formula_equals_the_candidate_under_the_closed_risk_set():
    """The reference is verified under the case's own conventions --
    the closed risk set and the event semantics -- pointwise and exactly, on
    C01's laws (root w = 2) and the kind's default laws; the open boundary is
    not the same function."""
    from autoeif.numeric import _cox_cells, _cox_root_evaluator, default_laws, eval_ir
    from autoeif.pipeline import _nuisance_impls

    s = _spec(_d())
    node, impls = _run(_d()).candidate_node, _nuisance_impls(s)
    differs_open = False
    for law in _c01_laws() + default_laws(s):
        cells, w = _cox_cells(s, law), _cox_root_evaluator(s)(law)
        for pt in law.support:
            obs = dict(zip(law.coords, pt))
            o = (obs["T"], obs["Delta"], obs["X"])
            phi = eval_ir(node, obs, law, params={"w": w}, nuisances=impls)
            assert phi == _reference_w(cells, w, o), (law.label, pt)
            differs_open |= phi != _reference_w(cells, w, o, closed=False)
    assert differs_open


# ---------------------------------------------------------------------------
# the route (no kernel)
# ---------------------------------------------------------------------------
def test_the_representer_built_from_the_estimand_is_the_candidate():
    """``cox_codegen.representer_for`` -- written from the score, the compensator's
    definition and the quotient rule, never from the derivation -- equals the
    derivation's candidate exactly at every support point of C01's laws."""
    from autoeif.formal.cox_codegen import representer_for
    from autoeif.numeric import _cox_root_evaluator, eval_ir
    from autoeif.pipeline import _nuisance_impls

    s = _spec(_d())
    node, rep, impls = _run(_d()).candidate_node, representer_for(s), _nuisance_impls(s)
    for law in _c01_laws():
        w = _cox_root_evaluator(s)(law)
        for pt in law.support:
            obs = dict(zip(law.coords, pt))
            assert (eval_ir(rep, obs, law, params={"w": w}, nuisances=impls)
                    == eval_ir(node, obs, law, params={"w": w}, nuisances=impls))


def test_the_route_is_selected_only_for_its_kind_and_declines_a_name_clash(monkeypatch):
    """Every user name is spelled obs_<name>, so h and obs_h are
    obs_h and obs_obs_h: distinct. Two spellings meet only through a reservation that
    itself starts with obs_ -- that genuine collision is still declined."""
    from autoeif import nl
    from autoeif.formal import cox_codegen as cc
    from autoeif.formal.cox_codegen import name_clash
    from autoeif.formal.lean_names import Reservations

    s = _spec(_d())
    node = _run(_d()).candidate_node
    assert isinstance(R.select_route(s, node), R.CoxScoreRootRoute)
    other = ProblemSpec.from_dict(nl.EXAMPLE_SPECS["mar_mean"])
    assert not R.CoxScoreRootRoute().applies(other, node)
    assert "not the Cox score root" in R.CoxScoreRootRoute().why_not(other, node)
    assert name_clash(s) is None
    clash = _spec(_d(names=("T", "Delta", "obs_h"), observation=("T", "Delta", "obs_h")))
    assert name_clash(clash) is None
    twin = _spec(_d(names=("h", "obs_h", "X"), observation=("h", "obs_h", "X")))
    assert name_clash(twin) is None
    assert (cc.names(twin)["lean"]["t"], cc.names(twin)["lean"]["d"]) == ("obs_h",
                                                                        "obs_obs_h")
    monkeypatch.setattr(cc, "_NAMES", Reservations(
        cc._placeholder_text, cc._PLACEHOLDERS.values(), extra=cc._RESERVED | {"obs_h"},
        patterns=(r"jac_\d+",)))
    assert "both render" in name_clash(twin)
    assert not R.CoxScoreRootRoute().applies(twin, node)


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=3000,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


_RENAMED = _d(names=("Tg", "h", "jac"), parameter="at")
_GENERATED = _d(names=("jac_0", "hRepr_memLp", "Pathwise"), parameter="s")


@lean_available
@pytest.mark.parametrize("d", [_d(), _RENAMED, _GENERATED],
                         ids=["default", "renamed_reserved", "generated_identifiers"])
def test_the_certificate_verifies_bound(d, tmp_path):
    s = _spec(d)
    art = R.CoxScoreRootRoute().generate(s, _run(d).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ("correct", "kappa_dropped", "jacobian_sign"))
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    s = _spec(_d())
    node = _run(_d()).candidate_node
    art = R.CoxScoreRootRoute().generate(s, node if which == "correct"
                                         else _mutant(node, which))
    res = _check(art, tmp_path, f"{which}.lean")
    if which == "correct":
        assert res.status == "VERIFIED" and res.candidate_bound and res.derivative_bound, \
            res.to_dict()
    else:
        assert res.status == "PROOF_FAILED", (which, res.to_dict())


@lean_available
@pytest.mark.parametrize("tamper", ["deriv", "hrepr"])
def test_a_tampered_binding_is_refused(tamper, tmp_path):
    s = _spec(_d())
    art = R.CoxScoreRootRoute().generate(s, _run(_d()).candidate_node)
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = b[1].replace("(_root_.innerSL ℝ", "(2 : ℝ) • (_root_.innerSL ℝ", 1)
    else:
        b[2] = b[2].replace("(kappa (obs_T ω) (obs_X ω))", "(0 : ℝ)", 1)
    assert tuple(b) != art.candidate_binding
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
def test_c01_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import lift_dsl_estimand, run_lifted

    lift = lift_dsl_estimand(_c01().estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    assert pres.verdict == Verdict.FORMALLY_VERIFIED, (pres.verdict, pres.warnings)
    assert pres.numerical.status == "PASS"
    assert serialize(pres.candidate_node) == _run(_d()).candidate_ir


# ---------------------------------------------------------------------------
# the prelude, its witness, and the tie to the Python definitions
# ---------------------------------------------------------------------------
_ANCHOR = "import Mathlib.Analysis.SpecialFunctions.Pow.Deriv\n"
_WITNESS_IMPORTS = ("import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure\n"
                    "import Mathlib.MeasureTheory.Measure.Count\n")


def test_the_witness_includes_the_prelude_byte_for_byte():
    """The witness instantiates the very CoxLaw the certificate quantifies over: the
    prelude, verbatim, with two extra imports, then the witness."""
    prelude = (PROOFS / "CoxScoreRoot.lean").read_text(encoding="utf-8")
    witness = (PROOFS / "CoxScoreRootWitness.lean").read_text(encoding="utf-8")
    header, body = witness.split("\n", 1)
    assert header.startswith("-- CoxScoreRoot.lean verbatim (+2 imports), then the witness")
    assert prelude.count(_ANCHOR) == 1
    assert body.startswith(prelude.replace(_ANCHOR, _ANCHOR + _WITNESS_IMPORTS, 1))


def test_the_hypotheses_are_andersen_and_gills_not_a_bounded_covariate():
    """C01's law hypotheses follow its reference paper,
    Andersen and Gill (1982), Theorem 4.1, plus the influence function's
    square-integrability; the bounded covariate is only a special case, proved."""
    prelude = (PROOFS / "CoxScoreRoot.lean").read_text(encoding="utf-8")
    struct = prelude.split("structure CoxLaw", 1)[1].split("risk_lb", 1)[0]
    for field in ("ag_moments :", "DX_L2 :", "exp_L2 :"):
        assert field in struct, field
    assert "X_bdd" not in struct
    # The hypothesis is E[Δ X²] < ∞, not E[X²] < ∞.
    assert re.search(r"(?<![A-Za-z_])X_L2 :", struct) is None
    assert "MemLp (fun ω => Delta ω * X ω) 2 P" in struct
    for thm in ("theorem of_bounded_covariate", "theorem ag_moments_of_sq"):
        assert thm in prelude, thm
    art = R.CoxScoreRootRoute().generate(_spec(_d()), _run(_d()).candidate_node)
    text = "\n".join(art.assumptions)
    for field in ("`ag_moments`", "`DX_L2`", "`exp_L2`", "`risk_lb`", "`info_ne`"):
        assert field in text, field
    assert "X_bdd" not in text and "INTERIM" not in text
    assert "Andersen and Gill" in text and "Theorem 4.1" in text


def test_the_witness_proves_satisfiability_and_the_audit_mutations():
    tail = (PROOFS / "CoxScoreRootWitness.lean").read_text(
        encoding="utf-8").split("end AutoEIF.CoxScoreRoot\n", 1)[1]
    for name in ("witness_coxLaw", "witness_isEIF", "jacobianW", "kappaW_not_ae_const",
                 "frozen_fails", "sign_fails", "open_nuisance_not_registered",
                 "open_boundary_root_moves", "open_compensator_fails",
                 "distribution_derivative_W", "frozen_not_distribution_derivative",
                 "open_compensator_not_distribution_derivative",
                 "singular_of_const_covariate", "scoreFun_flat_of_zero_covariate",
                 "audit_mutations_fail"):
        assert f"theorem {name}" in tail, name
    body = tail.split("-/", 1)[1]
    for bad in ("sorry", "admit", "axiom"):
        assert not re.search(rf"(?<![A-Za-z_]){bad}(?![A-Za-z_])", body), bad


def _lean_field(name: str) -> str:
    """The body of a `CoxLaw` definitional field, `<name> : ∀ …, … = ∫ ω, BODY ∂P`."""
    prelude = (PROOFS / "CoxScoreRoot.lean").read_text(encoding="utf-8")
    struct = prelude.split("structure CoxLaw", 1)[1].split("risk_lb", 1)[0]
    m = re.search(rf"\n  {re.escape(name)} :[^=]*=\s*∫ ω,(.*?)∂P", struct, re.S)
    assert m, name
    return m.group(1)


def _lean_to_sympy(text: str) -> sp.Expr:
    t = " ".join(text.split())
    for c in ("Delta", "X", "T"):
        t = t.replace(f"{c} ω", c)
    t = re.sub(r"step \(([^()]*)\)", r"Heaviside(\1, 1)", t)
    t = re.sub(r"\b(S[012]) \(", r"\1(", t).replace("^", "**").replace("w0", "w")
    names = {n: sp.Symbol(n) for n in ("T", "Delta", "X", "t", "x", "w")}
    names.update({f: sp.Function(f) for f in ("S0", "S1", "S2")})
    names["Heaviside"] = sp.Heaviside
    return sp.sympify(t, locals=names)


def _canon(e: sp.Expr, rename=None) -> sp.Expr:
    rename = rename or {}
    e = e.xreplace({s: sp.Symbol(rename.get(s.name, s.name)) for s in e.free_symbols})
    funcs = {f: sp.Function(type(f).__name__)(*f.args) for f in e.atoms(sp.Function)
             if isinstance(f, sp.core.function.AppliedUndef)}
    return sp.expand(e.xreplace(funcs))


def test_the_python_definitions_are_the_lean_definitions():
    """The closure names `S2` and `kappa`, and the builder registers `S0`, `S1`, by
    Python definitions; the certificate reads the same atoms through `CoxLaw`'s
    `S0_def` … `κ_def`. Read off the prelude's own text and compared exactly, so an
    edit on either side (a boundary, a sign, a power) fails here."""
    from autoeif import RV
    from autoeif.conditional_closure import _symbol_of
    from autoeif.survival_targets import cox_closure_definitions, cox_score_root_target
    from autoeif.symbols import reset_registry

    reset_registry()
    T, D, X = (RV(n, continuous=False) for n in ("T", "Delta", "X"))
    w = sp.Symbol("w", positive=True)
    _, (S0, S1) = cox_score_root_target(T, D, X, w)
    defs = {d.name: d for d in cox_closure_definitions(T, D, X, w)}
    python = {
        "S0_def": _canon(_symbol_of(S0.expr.target)),
        "S1_def": _canon(_symbol_of(S1.expr.target)),
        "S2_def": _canon(defs["S2"].target, {"t_lvl": "t"}),
        "κ_def": _canon(defs["kappa"].target, {"t_lvl": "t", "x_lvl": "x"}),
    }
    reset_registry()
    for field, py in python.items():
        lean = _canon(_lean_to_sympy(_lean_field(field)))
        assert sp.simplify(lean - py) == 0, (field, lean, py)
    # not vacuous: the open risk set 1{T > t} is a different definition
    Tc, tc = sp.Symbol("T"), sp.Symbol("t")
    lean_s0 = _canon(_lean_to_sympy(_lean_field("S0_def")))
    open_s0 = python["S0_def"].xreplace({sp.Heaviside(Tc - tc, 1): sp.Heaviside(Tc - tc, 0)})
    assert open_s0 != python["S0_def"] and sp.simplify(lean_s0 - open_s0) != 0


_STRICT_IMPORTS = ("import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure\n"
                   "import Mathlib.MeasureTheory.Measure.Count\n"
                   "import Mathlib.MeasureTheory.Integral.Lebesgue.Countable\n"
                   "import Mathlib.Analysis.SpecificLimits.Basic\n")


def test_the_strictness_law_includes_the_prelude_byte_for_byte():
    """The law showing E[Δ X²] < ∞ strictly weakens E[X²] < ∞ instantiates the very
    CoxLaw the certificate quantifies over: the prelude verbatim, four imports, then
    the law."""
    prelude = (PROOFS / "CoxScoreRoot.lean").read_text(encoding="utf-8")
    strict = (PROOFS / "CoxScoreRootStrict.lean").read_text(encoding="utf-8")
    header, body = strict.split("\n", 1)
    assert header.startswith("-- CoxScoreRoot.lean verbatim (+4 imports), then the strictness law")
    assert body.startswith(prelude.replace(_ANCHOR, _ANCHOR + _STRICT_IMPORTS, 1))
    tail = body.split("end AutoEIF.CoxScoreRoot\n", 1)[1]
    for name in ("strict_coxLaw", "not_memLp_XS", "coxLaw_strictly_weaker", "strict_isEIF"):
        assert f"theorem {name}" in tail, name


@lean_available
def test_the_weaker_moment_condition_admits_strictly_more_laws(tmp_path):
    """The kernel checks a law satisfying every CoxLaw
    field, including E[Δ X²] < ∞, at which E[X²] = ∞, and the headline applies there."""
    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms

    source = (PROOFS / "CoxScoreRootStrict.lean").read_text(encoding="utf-8")
    res = check_artifact(source, "AutoEIF.CoxScoreRootStrict.coxLaw_strictly_weaker",
                         tmp_path / "strict.lean", timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr}"
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in ("strict_coxLaw", "not_memLp_XS", "coxLaw_strictly_weaker", "strict_isEIF"):
        axioms = parse_axioms(out, f"AutoEIF.CoxScoreRootStrict.{thm}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (thm, axioms)


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact, parse_axioms

    source = (PROOFS / "CoxScoreRootWitness.lean").read_text(encoding="utf-8")
    res = check_artifact(source, "AutoEIF.CoxScoreRootWitness.witness_coxLaw",
                         tmp_path / "witness.lean", timeout=3000)
    assert res.status == "VERIFIED", f"{res.status} — {res.reason}\n{res.stderr}"
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for thm in ("witness_coxLaw", "witness_isEIF", "audit_mutations_fail",
                "distribution_derivative_W", "singular_of_const_covariate"):
        axioms = parse_axioms(out, f"AutoEIF.CoxScoreRootWitness.{thm}")
        assert axioms is not None and set(axioms) <= STANDARD_AXIOMS, (thm, axioms)


def test_held_family_never_reads_a_held_value_as_an_integrated_coordinate():
    """`Held(X)` holds X under its own name: E[X² w^X 1{T ≥ T*} | Held(X)] is
    X² w^X P(T ≥ T*), not S2(T*); E[Δ w^X (S1/S0² − X/S0)(T) | Held(T), Held(X)]
    is not kappa(T, X). The legitimate held form -- a FRESH copy of T integrated
    while t holds the outer T -- still closes."""
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.survival_targets import cox_closure_definitions
    from autoeif.symbols import Expectation as SymE
    from autoeif.symbols import Held

    T, D, X = (sp.Symbol(n, real=True) for n in ("T", "Delta", "X"))
    T_star, t = sp.Symbol("T_star", real=True), sp.Symbol("t", real=True)
    w = sp.Symbol("w", positive=True)
    S0, S1 = sp.Function("S0"), sp.Function("S1")
    defs = cox_closure_definitions(T, D, X, w)
    s2_held = close_conditional_means(
        SymE(X ** 2 * w ** X * sp.Heaviside(T - T_star, 1), Held(X)), definitions=defs)
    assert "held_family" not in s2_held.rules, s2_held.expr
    kappa_held = close_conditional_means(
        SymE(D * w ** X * (S1(T) / S0(T) ** 2 - X / S0(T)), Held(T), Held(X)),
        definitions=defs)
    assert "held_family" not in kappa_held.rules, kappa_held.expr
    legit = close_conditional_means(
        SymE(X ** 2 * w ** X * sp.Heaviside(T - t, 1), Held(t, T)), definitions=defs)
    assert legit.expr == sp.Function("S2")(T) and "held_family" in legit.rules


@pytest.mark.parametrize("names,parameter", [(("t", "Delta", "X"), "w"),
                                             (("T", "Delta", "x_lvl"), "w"),
                                             (("T", "Delta", "X"), "t_lvl")])
def test_the_builders_own_symbols_are_refused_with_the_reason(names, parameter):
    """A role named like the builder's risk-set level is refused with the
    reason, not failed unexplained."""
    with pytest.raises(SpecError, match="Cox builder's own symbols"):
        _spec(_d(names=names, parameter=parameter))


def test_generated_identifiers_are_never_a_user_spelling():
    """A coordinate named like one of the certificate's own
    identifiers (a helper theorem, an opened name, a keyword, an indexed jac lemma)
    is respelled, never captured; the reserved set is MEASURED from the generator."""
    from autoeif.formal.cox_codegen import _NAMES, _ln, names

    for taken in ("hRepr_memLp", "jac_0", "jac_7", "MemLp", "Pathwise", "at", "s", "M"):
        assert _ln(taken) != taken and _NAMES.taken(taken), taken
        assert not _NAMES.taken(_ln(taken))
    n = names(_spec(_d(names=("jac_0", "hRepr_memLp", "Pathwise"), parameter="at")))
    assert set(n["lean"].values()) | {n["W"]} == {"obs_jac_0", "obs_hRepr_memLp",
                                                  "obs_Pathwise", "obs_at"}
