"""E02 -- the longitudinal modified treatment policy at two time points.

Stagewise pushforwards, backward regressions and the actual history
model; a symbolic reference; the telescoping residual structure proved with the
policy explicit at every stage; the sequential machinery reused. Audits: the
H = 1 reduction, identity policies, multiple preimages at a later stage,
non-independent histories, a lost residual block, an incorrect normaliser or
history binding, and renamed/indexed variants -- not only the literal E02.
"""
from __future__ import annotations

import tempfile
from fractions import Fraction

import pytest
import sympy as sp

from autoeif.formal import mtp_longitudinal_codegen as mlc
from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Add, Const, Mul, Nuisance, Pow, ScalarParam, from_sympy, to_sympy
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec, SpecError
from autoeif.symbols import reset_registry

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

NUIS = ("m_1", "m_2", "g_1", "g_2")
E02 = [[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]]          # d(a, l) = l + (1 − l) a
IDENTITY = [[0, 0, 0], [1, 0, 1], [0, 1, 0], [1, 1, 1]]     # d(a, l) = a
ALWAYS_TREAT = [[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]  # both levels -> 1
DYNAMIC = [[0, 0, 0], [0, 1, 1], [1, 0, 0], [1, 1, 1]]       # d(a, l) = l


def _table(images):
    """The stage's table from the images at the cells ``(a, l)`` = (0, 0), (1, 0), (0, 1), (1, 1)."""
    return [[a, lv, img] for (a, lv), img in zip(((0, 0), (1, 0), (0, 1), (1, 1)), images)]


#: Regimes of one stage, as images at the cells of ``(a, l)`` above.
REGIMES = {
    "never_treat": (0, 0, 0, 0), "always_treat": (1, 1, 1, 1),
    "treat_iff_l": (0, 0, 1, 1), "treat_iff_not_l": (1, 1, 0, 0),
    "keep_treatment": (0, 1, 0, 1), "switch_treatment": (1, 0, 1, 0),
    "a_and_l": (0, 0, 0, 1), "a_or_l": (0, 1, 1, 1), "a_equals_l": (1, 0, 0, 1),
}
#: The same regime at both stages, and two stages with different regimes.
REGIME_PAIRS = {**{k: (_table(v), _table(v)) for k, v in REGIMES.items()},
                "l_then_never": (_table(REGIMES["treat_iff_l"]), _table(REGIMES["never_treat"])),
                "never_then_not_l": (_table(REGIMES["never_treat"]),
                                     _table(REGIMES["treat_iff_not_l"]))}


def _d(policy=(E02, E02), stages=(("L1", "A1"), ("L2", "A2")), outcome="Y"):
    obs = [n for st in stages for n in st] + [outcome]
    return {"estimand": {"kind": "modified_treatment_policy_longitudinal", "outcome": outcome,
                         "stages": [list(st) for st in stages],
                         "policy": [list(t) for t in policy]},
            "model": {"kind": "nonparametric", "observation": obs}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _run(d, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(d), artifact_dir=tmp, skip_formal=kw.pop("skip_formal", True), **kw)


def _verify(spec, node):
    from autoeif.numeric import verify_candidate
    from autoeif.pipeline import _mtp2_nuisance_impls

    return verify_candidate(spec, node, nuisances=_mtp2_nuisance_impls(spec))


def _mutant(spec, which):
    """``K − θ`` from the estimand's pieces (the codegen's own builder, which
    reads only the estimand and the policy tables), or with ONE piece broken."""
    p = mlc._pieces(spec)
    neg = Const(Fraction(-1))

    def sub(x, y):
        return Add((x, Mul((neg, y))))
    r1, M2, M2d = p["r1"], p["M2"], p["M2d"]
    if which == "wrong_normaliser":      # r₁ over g₁(1 | L₁) whatever A₁ was
        gd = next(f for f in r1.args if not isinstance(f, Pow))   # g₁ᵈ(A₁ | L₁)
        r1 = Mul((gd, Pow(p["g1"], -1)))
    if which == "wrong_history":         # m₂ called with A₁ and L₁ swapped

        def swap(m):
            a = m.args
            return Nuisance("m_2", (a[0], a[2], a[1], a[3]))
        M2, M2d = swap(M2), swap(M2d)
    blocks = {"t1": Mul((r1, sub(M2d, p["M1"]))),
              "t2": Mul((r1, p["r2"], sub(p["Y"], M2))),
              "plug": p["M1d"], "psi": Mul((neg, ScalarParam("psi_plug")))}
    drop = {"lost_stage1_block": "t1", "lost_stage2_block": "t2"}.get(which)
    return Add(tuple(v for k, v in blocks.items() if k != drop))


def _normal(spec, node):
    """``node`` in the pipeline's binary normal form over the two treatments --
    the shape the route's cell split is written for -- so a rejection is the
    kernel refusing the VALUE, not the layout."""
    from autoeif.pipeline import binary_normal_form

    n = mlc.names(spec)
    expr = to_sympy(node)
    stars = [next(s for s in expr.free_symbols if s.name == f"{n[k]}_star") for k in ("a1", "a2")]
    linear = [a for a in expr.atoms(sp.Function) if type(a).__name__ in ("m_1", "m_2")]
    linear += [s for s in expr.free_symbols if s.name in ("psi_plug", f"{n['y']}_star")]
    return from_sympy(binary_normal_form(expr, stars, linear), nuisance_names=NUIS,
                      param_names={"psi_plug"})


# ---------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["estimand"].update(stages=[["L1", "A1"]]), "TWO-stage"),
    (lambda d: d["estimand"].update(policy=[E02]), "two tables"),
    (lambda d: d["estimand"].update(policy=[E02[:3], E02]), "every cell"),
    (lambda d: d["estimand"].update(policy=[E02, [[0, 0, 2]] + E02[1:]]), "binary support"),
])
def test_the_input_is_validated(mutate, match):
    d = _d()
    mutate(d)
    with pytest.raises(SpecError, match=match):
        _spec(d)


# ---------------------------------------------------------------------------
# the reference
# ---------------------------------------------------------------------------
def test_the_reference_equals_the_cases_executable_theorem():
    """E02_REFERENCE (SymPy) against E02's own phi_ref, at every support point
    of both benchmark laws, with the atoms filled in from the law directly."""
    from benchmarks.literature_eif.references import E_modern as ref
    from benchmarks.literature_eif.specs import E02_lmtp_longitudinal as e02

    plan = e02._numeric()
    for law in plan.laws:
        theta = plan.psi(law)

        def p(**c):
            return law.marginal_prob(c)

        def m2(a2, l1, a1, l2):
            return law.cond_expect(lambda o: o["Y"], lambda o: (
                o["A2"] == a2 and o["L1"] == l1 and o["A1"] == a1 and o["L2"] == l2))

        def m1(a1, l1):
            tot = Fraction(0)
            for l2 in (0, 1):
                for a2 in (0, 1):
                    w = p(L1=l1, A1=a1, L2=l2, A2=a2) / p(L1=l1, A1=a1)
                    tot += w * m2(e02.d(a2, l2), l1, a1, l2)
            return tot
        for pt in law.atoms:
            o = dict(zip(e02.COORDS, pt))
            vals = {}
            for b in (0, 1):
                vals[sp.Function("m_1")(b, ref._E02["L1"])] = m1(b, o["L1"])
                vals[sp.Function("g_1")(b, ref._E02["L1"])] = \
                    p(L1=o["L1"], A1=b) / p(L1=o["L1"])
                for a1 in (0, 1):
                    vals[sp.Function("m_2")(b, ref._E02["L1"], a1, ref._E02["L2"])] = \
                        m2(b, o["L1"], a1, o["L2"])
                    vals[sp.Function("g_2")(b, ref._E02["L1"], a1, ref._E02["L2"])] = \
                        p(L1=o["L1"], A1=a1, L2=o["L2"], A2=b) / p(L1=o["L1"], A1=a1, L2=o["L2"])
            sub = {ref._E02[k]: Fraction(o[k]) for k in ("L1", "A1", "L2", "A2", "Y")}
            sub[ref.E02_THETA] = theta
            got = ref.E02_REFERENCE.xreplace(vals).xreplace(sub)
            assert sp.Rational(got) == plan.phi_ref(law, o)


def test_the_reference_is_the_eif_on_a_three_level_outcome():
    from benchmarks.literature_eif.references import E_modern as ref

    s = _spec(_d())
    e = ref.E02_REFERENCE.xreplace({ref.E02_THETA: sp.Symbol("psi_plug", real=True)})
    assert _verify(s, from_sympy(e, nuisance_names=NUIS, param_names={"psi_plug"})).status == "PASS"


def _phi_reading(law, o, shifted):
    """Theorem 2 at τ = 2 on E02's policy, with ``m₂`` read at the OBSERVED
    history (Díaz et al.'s φ) or at the SHIFTED one, ``A₁`` replaced by
    ``d(A₁, L₁)`` -- in the recursion (Theorem 1) and in φ alike."""
    from benchmarks.literature_eif.specs import E02_lmtp_longitudinal as e02

    d = e02.d

    def p(**c):
        return law.marginal_prob(c)

    def m2(a2, a1, l1, l2):
        return law.cond_expect(lambda w: w["Y"], lambda w: (
            w["A2"] == a2 and w["A1"] == a1 and w["L1"] == l1 and w["L2"] == l2))

    def g1(s, l1):
        return p(L1=l1, A1=s) / p(L1=l1)

    def g2(s, a1, l1, l2):
        return p(L1=l1, A1=a1, L2=l2, A2=s) / p(L1=l1, A1=a1, L2=l2)

    def h(a1, l1):                       # the stage-one value inside H₂
        return d(a1, l1) if shifted else a1

    def m1(a1, l1):
        return sum((p(L1=l1, A1=a1, L2=l2, A2=s) / p(L1=l1, A1=a1)
                    * m2(d(s, l2), h(a1, l1), l1, l2) for l2 in (0, 1) for s in (0, 1)),
                   Fraction(0))
    theta = sum((p(L1=l1) * g1(s, l1) * m1(d(s, l1), l1) for l1 in (0, 1) for s in (0, 1)),
                Fraction(0))
    l1, a1, l2, a2, y = (o["L1"], o["A1"], o["L2"], o["A2"], Fraction(o["Y"]))
    r1 = sum((g1(s, l1) for s in (0, 1) if d(s, l1) == a1), Fraction(0)) / g1(a1, l1)
    r2 = (sum((g2(s, a1, l1, l2) for s in (0, 1) if d(s, l2) == a2), Fraction(0))
          / g2(a2, a1, l1, l2))
    return (r1 * (m2(d(a2, l2), h(a1, l1), l1, l2) - m1(a1, l1))
            + r1 * r2 * (y - m2(a2, a1, l1, l2)) + m1(d(a1, l1), l1) - theta)


def test_history_readings_coincide():
    """Díaz et al. write ``a_t^d = d(a_t, h_t^d)`` with the SHIFTED history but
    ``m_{s+1}(a^d_{s+1}, h_{s+1})`` with the OBSERVED one. For E02's policy the
    two readings give the same influence-function value at every support point
    of both corpus laws (the observed one is the case's ``phi_ref``)."""
    from benchmarks.literature_eif.specs import E02_lmtp_longitudinal as e02

    plan = e02._numeric()
    for law in plan.laws:
        for pt in law.atoms:
            o = dict(zip(e02.COORDS, pt))
            obs = _phi_reading(law, o, shifted=False)
            assert obs == plan.phi_ref(law, o)
            assert _phi_reading(law, o, shifted=True) == obs


# ---------------------------------------------------------------------------
# the closure
# ---------------------------------------------------------------------------
def _e02_derivation():
    from autoeif.pipeline import _derive
    from benchmarks.literature_eif.specs import E02_lmtp_longitudinal as e02

    reset_registry()
    b = e02.build()
    return b, _derive(b.estimand, nuisances=b.nuisances)


def test_e02s_own_derivation_closes_to_its_reference():
    from autoeif.conditional_closure import close_conditional_means
    from benchmarks.literature_eif.references import E_modern as ref

    b, res = _e02_derivation()
    cr = close_conditional_means(res.raw - ref.E02_REFERENCE, nuisances=b.nuisances,
                                 bindings=res.density_bindings,
                                 binary=("L1", "A1", "L2", "A2"),
                                 target=b.estimand.expr.target, psi=ref.E02_THETA)
    assert cr.complete, cr.unrecognised[:4]
    assert cr.expr == 0
    reset_registry()


def test_the_closure_reduces_to_one_stage():
    """H = 1: one stage through the same constructor and the same closure gives
    r(A, L)(Y − m(A, L)) + m(d(A, L), L) − θ (Díaz et al., the τ = 1 case)."""
    from autoeif import RV, Stage, sequential_intervention_model
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.pipeline import _derive

    reset_registry()
    L, A, Y = RV("L", continuous=False), RV("A", continuous=False), RV("Y", continuous=True)
    model = sequential_intervention_model(
        stages=[Stage(covariates=(L,), action=A,
                      intervention=lambda a, h: h["L"] + (1 - h["L"]) * a)],
        outcome=Y)
    res = _derive(model.estimand, nuisances=model.nuisances)
    th = sp.Symbol("theta", real=True)
    cr = close_conditional_means(res.raw, nuisances=model.nuisances,
                                 bindings=res.density_bindings, binary=("L", "A"),
                                 target=model.estimand.expr.target, psi=th)
    assert cr.complete, cr.unrecognised[:4]
    plain = {x: sp.Symbol(x.name) for x in cr.expr.free_symbols}
    got = cr.expr.xreplace(plain)
    Ls, As, Ys, T = (sp.Symbol(n) for n in ("L_star", "A_star", "Y_star", "theta"))
    g, m = sp.Function("g_1"), sp.Function("m_1")
    want = -T
    for a in (0, 1):
        gd = Ls * (g(0, Ls) + g(1, Ls)) if a == 1 else 0
        gd += (1 - Ls) * g(a, Ls)
        md = Ls * m(1, Ls) + (1 - Ls) * m(a, Ls)
        want += (As if a else 1 - As) * (gd / g(a, Ls) * (Ys - m(a, Ls)) + md)
    heads = {type(f).__name__: f.func for f in got.atoms(sp.Function)}
    want = want.replace(lambda f: isinstance(f, sp.Function) and type(f).__name__ in heads,
                        lambda f: heads[type(f).__name__](*f.args))
    gh = heads["g_1"]
    norm = {gh(0, Ls): 1 - gh(1, Ls)}
    num = sp.expand(sp.fraction(sp.together((got - want).xreplace(norm)))[0])
    num = sp.expand(num.xreplace({q: q.base for q in num.atoms(sp.Pow)
                                  if q.base in (Ls, As) and q.exp > 1}))
    assert num == 0
    reset_registry()



def _one_stage_closed(intervention, psi):
    from autoeif import RV, Stage, sequential_intervention_model
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.pipeline import _derive

    reset_registry()
    L, A, Y = RV("L", continuous=False), RV("A", continuous=False), RV("Y", continuous=True)
    model = sequential_intervention_model(
        stages=[Stage(covariates=(L,), action=A, intervention=intervention)], outcome=Y)
    res = _derive(model.estimand, nuisances=model.nuisances)
    cr = close_conditional_means(res.raw, nuisances=model.nuisances,
                                 bindings=res.density_bindings, binary=("L", "A"),
                                 target=model.estimand.expr.target, psi=psi)
    reset_registry()
    return cr


@pytest.mark.parametrize("img,label", [(1, "always_treat"), (None, "identity")])
def test_one_stage_is_e01s_eif_on_the_shared_design(img, label):
    """H = 1 reduction to E01: on a binary design with a covariate-independent
    policy -- the class the modified-treatment-policy route's typed kind ``modified_treatment_policy_mean``
    (E01's route) states -- the one-stage closure's candidate passes THAT
    kind's exact EIF check, so it is E01's influence function (unique in the
    nonparametric model); without its residual block it fails."""
    from autoeif.numeric import verify_candidate

    psi = sp.Symbol("psi_plug", real=True)
    d = (lambda a, h: sp.Integer(1)) if img == 1 else (lambda a, h: a)
    cr = _one_stage_closed(d, psi)
    assert cr.complete, cr.unrecognised[:4]
    table = [[0, 1], [1, 1]] if img == 1 else [[0, 0], [1, 1]]
    spec = _spec({"estimand": {"kind": "modified_treatment_policy_mean", "outcome": "Y",
                               "treatment": "A", "covariate": "L", "levels": [0, 1],
                               "covariate_levels": [0, 1], "policy": table},
                  "model": {"kind": "nonparametric", "observation": ["Y", "A", "L"]}})

    def mass(law, **c):
        idx = [(law.coords.index(k), v) for k, v in c.items()]
        return sum((pr for pt, pr in zip(law.support, law.probs)
                    if all(pt[i] == v for i, v in idx)), Fraction(0))

    def g_1(a, lv, *, law):
        return mass(law, A=a, L=lv) / mass(law, L=lv)

    def m_1(a, lv, *, law):
        yi = law.coords.index("Y")
        num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                   if pt[law.coords.index("A")] == a and pt[law.coords.index("L")] == lv),
                  Fraction(0))
        return num / mass(law, A=a, L=lv)
    impls = {"g_1": g_1, "m_1": m_1}
    node = from_sympy(cr.expr, nuisance_names=("m_1", "g_1"), param_names={"psi_plug"})
    assert verify_candidate(spec, node, nuisances=impls).status == "PASS", label
    # Y replaced by m(A, L) zeroes the weighted residual r(A, L)(Y − m(A, L)):
    # only the plug-in m(d(A, L), L) − θ is left, which is not the EIF
    a, lv, y = (sp.Symbol(f"{c}_star", real=True) for c in ("A", "L", "Y"))
    assert y in cr.expr.free_symbols
    bad = from_sympy(cr.expr.xreplace({y: sp.Function("m_1")(a, lv)}),
                     nuisance_names=("m_1", "g_1"), param_names={"psi_plug"})
    assert verify_candidate(spec, bad, nuisances=impls).status == "FAIL", label


# ---------------------------------------------------------------------------
# the typed kind and the exact layer
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("policy", [(E02, E02), (IDENTITY, IDENTITY), (E02, ALWAYS_TREAT)],
                         ids=["e02", "identity", "multiple_preimages_at_stage_two"])
def test_the_derived_candidate_passes(policy):
    r = _run(_d(policy=policy))
    assert r.numerical.status == "PASS", r.numerical.to_dict()


@pytest.mark.parametrize("policy", list(REGIME_PAIRS.values()), ids=list(REGIME_PAIRS))
def test_the_derived_candidate_passes_for_every_regime(policy):
    r = _run(_d(policy=policy))
    assert r.numerical.status == "PASS", r.numerical.to_dict()


def _cells(text):
    """``{(l1, a1, l2, a2): the cell's lines}`` of the generated ``candidate_raw_eq``."""
    out, cur = {}, None
    for line in text.splitlines():
        if line.startswith("  · -- "):
            nums = [int(x.split(" = ")[1]) for x in line[len("  · -- "):].split(", ")]
            cur = out.setdefault(tuple(nums), [])
        elif cur is not None:
            cur.append(line)
    return out


def _complement_facts(cell):
    return [ln.split()[1] for ln in cell if ln.startswith("    have hq") and "'" in ln.split()[1]]


def test_a_complement_denominator_gets_its_nonzero_fact():
    """The regime `d(a, l) = l` leaves `(-1 + g_t)⁻¹` in the cells with `A_t = 0`:
    those cells carry `-1 + G_t ≠ 0` for exactly the stages that keep one, and the
    cells with both treatments at 1 carry none."""
    spec = _spec(_d(policy=(DYNAMIC, DYNAMIC)))
    cells = _cells(mlc.body(spec, _run(_d(policy=(DYNAMIC, DYNAMIC))).candidate_node))
    assert len(cells) == 16
    allowed = {(1, 1): set(), (1, 0): {"hq2'"}, (0, 1): {"hq1'"}, (0, 0): {"hq1'", "hq2'"}}
    for (l1, a1, l2, a2), cell in cells.items():
        assert set(_complement_facts(cell)) <= allowed[(a1, a2)], (l1, a1, l2, a2)
    assert _complement_facts(cells[(0, 0, 0, 0)]) == ["hq1'", "hq2'"]
    assert _complement_facts(cells[(1, 1, 0, 0)]) == ["hq2'"]
    assert _complement_facts(cells[(0, 0, 0, 1)]) == ["hq1'"]
    assert _complement_facts(cells[(0, 1, 0, 1)]) == []
    # the fact is derived from the cell's own `1 - G ≠ 0`
    assert any("have hq1' : -1 + G1 ≠ 0 := fun hh => hq1 (by linarith)" in ln
               for c in cells.values() for ln in c)


@pytest.mark.parametrize("name", list(REGIME_PAIRS))
def test_the_nonzero_facts_are_the_only_addition(name, monkeypatch):
    """Switching the nonzero facts off changes only the facts themselves; the rest
    of the certificate text is identical. A regime whose cells keep no
    complement denominator (`E02`, the identity, always treating) gets none."""
    policy = REGIME_PAIRS[name]
    spec = _spec(_d(policy=policy))
    node = _run(_d(policy=policy)).candidate_node
    with_facts = mlc.body(spec, node)
    monkeypatch.setattr(mlc, "_shifted_denominator_stages", lambda *a: ())
    without = mlc.body(spec, node)
    extra = [ln for ln in with_facts.splitlines() if ln not in without.splitlines()]
    assert all(ln.startswith("    have hq") and ln.endswith("(by linarith)") for ln in extra)
    kept = [ln for ln in with_facts.splitlines() if ln not in extra]
    assert kept == without.splitlines()


@pytest.mark.parametrize("policy", [(E02, E02), (IDENTITY, IDENTITY), (E02, ALWAYS_TREAT)],
                         ids=["e02", "identity", "multiple_preimages_at_stage_two"])
def test_a_certificate_that_needs_no_complement_fact_is_unchanged(policy, monkeypatch):
    """Regimes whose cells need no nonzero fact give the same certificate text
    with the facts on or off."""
    spec = _spec(_d(policy=policy))
    node = _run(_d(policy=policy)).candidate_node
    with_facts = mlc.body(spec, node)
    assert "have hq1'" not in with_facts and "have hq2'" not in with_facts
    monkeypatch.setattr(mlc, "_shifted_denominator_stages", lambda *a: ())
    assert mlc.body(spec, node) == with_facts


def test_the_evaluation_laws_include_dependent_histories():
    """Non-independent histories: on some law the derived candidate is checked
    on, L₂ depends on (L₁, A₁), A₂ on H₂ and Y's mean on the whole history, so a
    candidate that treated the stages as independent would be exercised."""
    from autoeif.numeric import default_laws

    def cond(law, target, given):
        idx = {c: law.coords.index(c) for c in law.coords}
        out = {}
        for pt, pr in zip(law.support, law.probs):
            key = tuple(pt[idx[c]] for c in given)
            num, den = out.get(key, (Fraction(0), Fraction(0)))
            out[key] = (num + pr * pt[idx[target]], den + pr)
        return {k: n / d for k, (n, d) in out.items() if d}
    dependent = [law.label for law in default_laws(_spec(_d()))
                 if len(set(cond(law, "L2", ("L1", "A1")).values())) > 1
                 and len(set(cond(law, "A2", ("L1", "A1", "L2")).values())) > 1
                 and len(set(cond(law, "Y", ("L1", "A1", "L2", "A2")).values())) > 1]
    assert dependent


def test_identity_policies_give_y_minus_the_mean():
    r = _run(_d(policy=(IDENTITY, IDENTITY)))
    y, psi = sp.Symbol("Y_star", real=True), sp.Symbol("psi_plug", real=True)
    assert sp.cancel(r.candidate_sympy - (y - psi)) == 0


RENAMED = ((("W1", "T1"), ("W2", "T2")), "Z")
INDEXED = ((("L_0", "A_0"), ("L_1", "A_1")), "Y_2")


@pytest.mark.parametrize("stages,outcome", [RENAMED, INDEXED], ids=["renamed", "indexed"])
def test_renamed_and_indexed_coordinates_bind_by_name(stages, outcome):
    r = _run(_d(stages=stages, outcome=outcome))
    assert r.numerical.status == "PASS", r.numerical.to_dict()


def test_the_built_candidate_matches_the_exact_layer():
    s = _spec(_d())
    assert _verify(s, _mutant(s, "correct")).status == "PASS"
    assert _verify(s, _normal(s, _mutant(s, "correct"))).status == "PASS"


@pytest.mark.parametrize("which", ["lost_stage1_block", "lost_stage2_block",
                                   "wrong_normaliser", "wrong_history"])
def test_a_broken_piece_is_refuted_by_the_exact_layer(which):
    s = _spec(_d())
    assert _verify(s, _mutant(s, which)).status == "FAIL", which


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def test_e02_lifts_with_its_own_tables():
    from autoeif.lift import lift_dsl_estimand
    from benchmarks.literature_eif.specs import E02_lmtp_longitudinal as e02

    reset_registry()
    lift = lift_dsl_estimand(e02.build().estimand)
    assert lift.kind == "modified_treatment_policy_longitudinal"
    assert [sorted(t) for t in lift.spec_dict["estimand"]["policy"]] == [sorted(E02)] * 2
    reset_registry()


def test_a_non_policy_weight_is_not_lifted():
    """A stage weight that is not a {0,1} indicator (a stochastic 1/2 mix) is
    not a deterministic policy table, so it is not read as one."""
    from autoeif import RV, Stage, sequential_intervention_model
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    reset_registry()
    L1, A1 = RV("L1", continuous=False), RV("A1", continuous=False)
    L2, A2 = RV("L2", continuous=False), RV("A2", continuous=False)
    Y = RV("Y")
    model = sequential_intervention_model(
        stages=[Stage(covariates=(L1,), action=A1, kernel=lambda lv, h, g: sp.Rational(1, 2)),
                Stage(covariates=(L2,), action=A2, intervention=lambda a, h: a)],
        outcome=Y)
    with pytest.raises(LiftRefused, match=r"\{0,1\} indicator"):
        lift_dsl_estimand(model.estimand)
    reset_registry()


def _dsl(coords=("L1", "A1", "L2", "A2", "Y"), *, name="m", mechanism_name="g",
         continuous=(), stage_two=None):
    """E02's input through the public constructor, with every name and the
    stage-two policy open to variation."""
    from autoeif import RV, Stage, sequential_intervention_model

    reset_registry()
    l1, a1, l2, a2, y = coords
    rv = {c: RV(c, continuous=(c == y or c in continuous)) for c in coords}

    def lmtp(cov):
        return lambda a, h: h[cov] + (1 - h[cov]) * a
    return sequential_intervention_model(
        stages=[Stage(covariates=(rv[l1],), action=rv[a1], intervention=lmtp(l1)),
                Stage(covariates=(rv[l2],), action=rv[a2],
                      intervention=stage_two or lmtp(l2))],
        outcome=rv[y], name=name, mechanism_name=mechanism_name)


def _dsl_reordered():
    """E02 written by hand with the stage-two history listed as (L₂, L₁, A₁):
    the same functional, a different argument order for m₂ and g₂."""
    from autoeif import RV, E, Estimand, Nuisance, Prob

    reset_registry()
    L1, A1, L2, A2 = (RV(n, continuous=False) for n in ("L1", "A1", "L2", "A2"))
    Y = RV("Y", continuous=True)
    l1, a1, l2, a2, y = (v.symbol() for v in (L1, A1, L2, A2, Y))
    p1, p2, q1, q2 = (sp.Symbol(n, real=True) for n in ("A1_lv", "A2_lv", "A1_q", "A2_q"))
    g1 = Nuisance("g_1", Prob(sp.Eq(a1, q1), given=(l1,)), params=(q1,))
    g2 = Nuisance("g_2", Prob(sp.Eq(a2, q2), given=(l2, l1, a1)), params=(q2,))
    m2 = Nuisance("m_2", E(y, given=(sp.Eq(a2, p2), l2, l1, a1)), params=(p2,))
    d2 = l2 + (1 - l2) * a2
    m1 = Nuisance("m_1", E(m2(1) * d2 + m2(0) * (1 - d2), given=(sp.Eq(a1, p1), l1)),
                  params=(p1,))
    d1 = l1 + (1 - l1) * a1
    return Estimand(E(m1(1) * d1 + m1(0) * (1 - d1))), [m1, m2, g1, g2]


@pytest.mark.parametrize("continuous", [("L1", "L2"), ("L1", "A1", "L2", "A2")],
                         ids=["covariates", "everything"])
def test_continuous_stage_coordinates_are_not_lifted(continuous):
    """The typed kind is the binary-support class; a continuous coordinate is a
    different model, so the lift refuses rather than restating it."""
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    model = _dsl(continuous=continuous)
    with pytest.raises(LiftRefused, match="continuous"):
        lift_dsl_estimand(model.estimand)
    reset_registry()


def test_a_stage_two_policy_reading_l1_is_not_lifted():
    """``d₂`` may look only at ``(A₂, L₂)`` in the typed kind; one that reads
    ``L₁`` has no table over ``{0,1}²`` and is refused."""
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    model = _dsl(stage_two=lambda a, h: h["L1"] + (1 - h["L1"]) * a)
    with pytest.raises(LiftRefused, match=r"\{0,1\} indicator"):
        lift_dsl_estimand(model.estimand)
    reset_registry()


def _lift_and_align(estimand, nuisances):
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive

    lift = lift_dsl_estimand(estimand)
    res = _derive(estimand, nuisances=nuisances)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=True, artifact_dir=tmp)
    return lift, pres, align_candidates(lift, res.raw, dict(res.density_bindings),
                                        pres.candidate_sympy)


def test_renamed_heads_and_coordinates_lift_and_align():
    """Heads called ``Q_t``/``pi_t`` and coordinates ``C, T, Out``: the lift finds
    the heads by structure, and the typed candidate is the DSL's after the same
    closure."""
    model = _dsl(("C1", "T1", "C2", "T2", "Out"), name="Q", mechanism_name="pi")
    lift, pres, align = _lift_and_align(model.estimand, model.nuisances)
    assert dict(lift.extra)["heads"] == "g_1=pi_1,g_2=pi_2,m_1=Q_1,m_2=Q_2"
    assert lift.spec_dict["estimand"]["stages"] == [["C1", "T1"], ["C2", "T2"]]
    assert pres.numerical.status == "PASS", pres.numerical.to_dict()
    assert align["aligned"], align
    reset_registry()


def test_a_reordered_history_lifts_and_aligns():
    """The stage-two history listed as (L₂, L₁, A₁): the same functional, so it
    is lifted, and alignment respells each head in the typed kind's order from
    the head's own definition."""
    est, nuis = _dsl_reordered()
    _lift, pres, align = _lift_and_align(est, nuis)
    assert align["aligned"], align
    reset_registry()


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
@pytest.mark.parametrize("policy", [(E02, E02), (IDENTITY, IDENTITY), (E02, ALWAYS_TREAT),
                                    *REGIME_PAIRS.values()],
                         ids=["e02", "identity", "multiple_preimages_at_stage_two", *REGIME_PAIRS])
def test_the_certificate_verifies_bound(policy, tmp_path):
    s = _spec(_d(policy=policy))
    art = R.ModifiedTreatmentPolicyLongitudinalRoute().generate(
        s, _run(_d(policy=policy)).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
def test_the_dynamic_regime_is_formally_verified_end_to_end():
    """`d(a, l) = l` at both stages, through the pipeline with Lean on."""
    r = _run(_d(policy=(DYNAMIC, DYNAMIC)), skip_formal=False)
    assert r.formal is not None and r.formal.status == "VERIFIED", r.formal.to_dict()
    assert not {"sorryAx"} & set(r.formal.axioms)


@lean_available
@pytest.mark.parametrize("which", ["correct", "lost_stage1_block", "wrong_history"])
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    """The mutants in the derived candidate's own layout fail as PROOFS (not as
    an unavailable or timed-out run); the same layout of the correct candidate,
    built the same way, is the positive control."""
    s = _spec(_d())
    art = R.ModifiedTreatmentPolicyLongitudinalRoute().generate(
        s, _normal(s, _mutant(s, which)))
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
    art = R.ModifiedTreatmentPolicyLongitudinalRoute().generate(s, _run(_d()).candidate_node)
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = mlc.deriv_binding(s, scale="2")
    else:
        b[2] = b[2].replace("(m_1 (A1 ω) (L1 ω))", "(m_1 (L1 ω) (A1 ω))", 1)
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
@pytest.mark.parametrize("stages,outcome", [RENAMED, INDEXED], ids=["renamed", "indexed"])
def test_renamed_and_indexed_coordinates_verify_bound(stages, outcome, tmp_path):
    d = _d(stages=stages, outcome=outcome)
    s = _spec(d)
    art = R.ModifiedTreatmentPolicyLongitudinalRoute().generate(s, _run(d).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound


@lean_available
def test_a_renamed_variant_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted
    from autoeif.pipeline import _derive

    model = _dsl(("C1", "T1", "C2", "T2", "Out"), name="Q", mechanism_name="pi")
    lift = lift_dsl_estimand(model.estimand)
    res = _derive(model.estimand, nuisances=model.nuisances)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert align["aligned"], align
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    reset_registry()


@lean_available
def test_e02_reaches_a_bound_certificate_through_the_lift():
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted

    b, res = _e02_derivation()
    lift = lift_dsl_estimand(b.estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert align["aligned"], align
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    reset_registry()


# ---------------------------------------------------------------------------
# the nonvacuity witness (lean/proofs/ModifiedTreatmentPolicyLongitudinalWitness.lean)
# ---------------------------------------------------------------------------
_PRELUDE = "ModifiedTreatmentPolicyLongitudinal.lean"
_WITNESS = "ModifiedTreatmentPolicyLongitudinalWitness.lean"
#: The 32-atom law: every field of `MTP2Law`, the true propensities and regressions
#: (conditional expectations, fibre by fibre), the headline applied, non-degeneracy,
#: and the four audit mutants of `_mutant` failing at the same law.
_WITNESS_THEOREMS = (
    "nuis_m2", "nuis_m1", "g1_is_propensity", "g2_is_propensity", "witness_law",
    "witness_isEIF", "psiW_eq", "candidate_not_ae_zero", "ratios_nontrivial",
    "Y_not_history_measurable", "policy_moves", "lost_stage1_block_fails",
    "lost_stage2_block_fails", "wrong_normaliser_fails", "wrong_history_fails")


def test_the_witness_embeds_the_prelude_and_proves_its_claims():
    """The witness instantiates the very `MTP2Law` the certificate quantifies over
    (the prelude embedded byte for byte), proves every claim its header lists, and
    stays inside the runner's restricted certificate language."""
    from _lean_witness import assert_witness_code, witness_tail

    tail = witness_tail(_PRELUDE, _WITNESS)
    assert "namespace AutoEIF.ModifiedTreatmentPolicyLongitudinalWitness" in tail
    assert_witness_code(_WITNESS, tail, _WITNESS_THEOREMS)


@lean_available
def test_the_witness_compiles_with_standard_axioms(tmp_path):
    from _lean_witness import check_witness_kernel

    check_witness_kernel(_WITNESS, "AutoEIF.ModifiedTreatmentPolicyLongitudinalWitness."
                         "witness_isEIF", _WITNESS_THEOREMS, tmp_path)
