"""D02 -- Kennedy's incremental propensity score intervention at T = 2.

An independently checked machine-readable reference; the derivation
through binder-aware identities without dropping either stage's chain term and
without a benchmark-specific stored formula; a finite-horizon telescoping /
representation lemma bound to the public output. Audits: the H = 1 reduction to
D01, all increments one giving the observed mean, correlated histories with
heterogeneous stage effects, one frozen stage policy, a wrong time index,
captured / renamed dummy variables, and the reference's ``Y·∏W`` against the
display's ``∏(Y·W)`` on a NON-binary outcome.
"""
from __future__ import annotations

import tempfile
from fractions import Fraction

import pytest
import sympy as sp

from autoeif.formal import incremental_longitudinal_codegen as ilc
from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Add, Const, Mul, Nuisance, Obs, Pow, ScalarParam, from_sympy, to_sympy
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec, SpecError
from autoeif.symbols import reset_registry

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

NUIS = ("pi1", "pi2", "mu", "m11", "m10")


def _d(delta="7/4", stages=(("X1", "A1"), ("X2", "A2")), outcome="Y"):
    obs = [n for st in stages for n in st] + [outcome]
    return {"estimand": {"kind": "incremental_propensity_longitudinal", "outcome": outcome,
                         "stages": [list(st) for st in stages], "delta": delta},
            "model": {"kind": "nonparametric", "observation": obs}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _run(d, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(d), artifact_dir=tmp, skip_formal=kw.pop("skip_formal", True), **kw)


def _pieces(spec, *, y_power=1, stage1_pi="pi1"):
    """Theorem 2's three terms from the estimand's pieces, as IR."""
    n = ilc.names(spec)
    X1, A1, X2, A2, Y = (Obs(n[r]) for r in ("x1", "a1", "x2", "a2", "y"))
    d = ScalarParam(n["delta"]) if n["symbolic"] else Const(Fraction(n["delta_value"]))
    one, neg = Const(Fraction(1)), Const(Fraction(-1))

    def call(name, vals):
        return Nuisance(name, tuple(vals[r] for r in sorted(vals, key=lambda r: n[r])))
    p2 = call("pi2", {"a1": A1, "x1": X1, "x2": X2})
    p1 = p2 if stage1_pi == "pi2" else Nuisance("pi1", (X1,))
    mu1 = call("mu", {"a1": A1, "a2": Const(Fraction(1)), "x1": X1, "x2": X2})
    mu0 = call("mu", {"a1": A1, "a2": Const(Fraction(0)), "x1": X1, "x2": X2})
    m11, m10 = Nuisance("m11", (X1,)), Nuisance("m10", (X1,))
    k = (Mul((Add((one, Mul((neg, d)))), Pow(d, -1))) if n["symbolic"]
         else Const((1 - Fraction(n["delta_value"])) / Fraction(n["delta_value"])))

    def iD(p):
        return Pow(Add((Mul((d, p)), one, Mul((neg, p)))), -1)

    def W(p, A):
        return Mul((Add((Mul((d, A)), one, Mul((neg, A)))), iD(p)))

    def V(p, A):
        return Mul((Add((Mul((A, Add((one, Mul((neg, p)))))),
                         Mul((neg, Add((one, Mul((neg, A)))), d, p)))), k))

    def Rr(p, g1, g0):
        return Mul((Add((Mul((d, p, g1)), Mul((Add((one, Mul((neg, p)))), g0)))), iD(p)))
    W1, W2 = W(p1, A1), W(p2, A2)
    ipw = Mul((W1, W2) + (Y,) * y_power)
    return {"t1": Mul((W1, V(p1, A1), Rr(p1, m11, m10))),
            "t2": Mul((W1, W2, V(p2, A2), Rr(p2, mu1, mu0))),
            "ipw": ipw, "psi": Mul((neg, ScalarParam("psi_plug")))}


def _mutant(spec, which):
    """The correct candidate, or the candidate with ONE piece broken."""
    if which == "y_inside_the_product":
        p = _pieces(spec, y_power=2)
    elif which == "wrong_time_index":
        p = _pieces(spec, stage1_pi="pi2")
    else:
        p = _pieces(spec)
    keep = {"correct": ("t1", "t2", "ipw", "psi"),
            "frozen_stage2_policy": ("t1", "ipw", "psi"),
            "frozen_stage1_policy": ("t2", "ipw", "psi"),
            "y_inside_the_product": ("t1", "t2", "ipw", "psi"),
            "wrong_time_index": ("t1", "t2", "ipw", "psi"),
            "two_centring_constants": ("t1", "t2", "ipw", "psi", "psi")}[which]
    return Add(tuple(p[k] for k in keep))


def _verify(spec, node):
    from autoeif.numeric import verify_candidate
    from autoeif.pipeline import _ipsi2_nuisance_impls

    return verify_candidate(spec, node, nuisances=_ipsi2_nuisance_impls(spec))


# ---------------------------------------------------------------------------
# the input surface
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stages,match", [
    ([["X1", "A1"]], "TWO-stage"),
    ([["X1", "A1"], ["X2", "A2"], ["X3", "A3"]], "TWO-stage"),
    ([["X1", "A1"], ["X1", "A2"]], "distinct"),
])
def test_the_stages_are_validated(stages, match):
    d = _d()
    d["estimand"]["stages"] = stages
    with pytest.raises(SpecError, match=match):
        _spec(d)


def test_delta_must_be_positive():
    with pytest.raises(SpecError, match="positive"):
        _spec(_d(delta=0))


# ---------------------------------------------------------------------------
# the reference: primary source, executable form, the Y^T display
# ---------------------------------------------------------------------------
def test_the_reference_multiplies_y_once_and_says_why():
    from benchmarks.literature_eif.references import D_kennedy as ref

    assert "Y^T" in ref.__doc__ or "Y^T" in open(ref.__file__).read()
    assert r"\right\} Y" in ref.THEOREM_2_T2_LATEX
    ys = [t for t in sp.Add.make_args(sp.expand(ref.THEOREM_2_T2)) if t.has(ref.Y_obs)]
    assert ys and all(sp.degree(t, ref.Y_obs) == 1 for t in ys)


def test_the_reference_equals_the_benchmarks_executable_theorem():
    """THEOREM_2_T2 (SymPy) against D02's own Algorithm-2 evaluator, at every
    support point of both benchmark laws."""
    from benchmarks.literature_eif.references import D_kennedy as ref
    from benchmarks.literature_eif.specs import D02_ipsi_longitudinal as d02

    for law in d02._laws():
        dval = d02._delta_of(law)
        for pt in law.atoms:
            o = dict(zip(d02.COORDS, pt))
            x1, a1, x2, a2, y = (Fraction(o[c]) for c in d02.COORDS)
            sub = {ref.X1_obs: x1, ref.X2_obs: x2, ref.A1_obs: a1, ref.A2_obs: a2,
                   ref.Y_obs: y, ref.delta: dval, ref.PSI_T2: d02._psi(law, dval)}
            vals = {}
            for b in (0, 1):
                vals[sp.Function("pi2")(b, ref.X1_obs, ref.X2_obs)] = d02._pi2(law, x1, b, x2)
                vals[sp.Function("m11" if b else "m10")(ref.X1_obs)] = d02._m1(law, x1, b, dval)
                for c in (0, 1):
                    vals[sp.Function("mu")(b, c, ref.X1_obs, ref.X2_obs)] = \
                        d02._mu(law, x1, b, x2, c)
            vals[sp.Function("pi1")(ref.X1_obs)] = d02._pi1(law, x1)
            got = ref.THEOREM_2_T2.xreplace(vals).xreplace(sub)
            assert sp.Rational(got) == d02._phi_theorem_2(law, o, dval)


def test_a_nonbinary_outcome_separates_y_once_from_the_display():
    """Exact EIF check on the typed kind's laws (Y ∈ {0, 1, 2}): Y·∏W passes,
    ∏(Y·W) = Y²·∏W fails. On binary-Y laws the two are indistinguishable."""
    s = _spec(_d())
    assert _verify(s, _mutant(s, "correct")).status == "PASS"
    assert _verify(s, _mutant(s, "y_inside_the_product")).status == "FAIL"


def test_the_reference_itself_is_the_eif_and_its_y_squared_reading_is_not():
    """THEOREM_2_T2 -- not a test-built copy -- checked as an influence function
    on the typed kind's laws, whose outcome has THREE levels: it passes; the
    display's literal reading (Y² at T = 2 in place of Y) fails."""
    from autoeif.numeric import verify_candidate
    from autoeif.pipeline import _ipsi2_nuisance_impls
    from benchmarks.literature_eif.references import D_kennedy as ref

    s = _spec(_d())
    psi = sp.Symbol("psi_plug", real=True)

    def node(e):
        e = e.xreplace({ref.PSI_T2: psi, ref.delta: sp.Rational(7, 4)})
        return from_sympy(e, nuisance_names=NUIS, param_names={"psi_plug"})
    impls = _ipsi2_nuisance_impls(s)
    assert verify_candidate(s, node(ref.THEOREM_2_T2), nuisances=impls).status == "PASS"
    y_twice = ref.THEOREM_2_T2.xreplace({ref.Y_obs: ref.Y_obs ** 2})
    assert verify_candidate(s, node(y_twice), nuisances=impls).status == "FAIL"


# ---------------------------------------------------------------------------
# the closure: generic, complete on D02, refuses what it cannot justify
# ---------------------------------------------------------------------------
def _d02_derivation():
    from autoeif.pipeline import _derive
    from benchmarks.literature_eif.specs import D02_ipsi_longitudinal as d02

    reset_registry()
    b = d02.build()
    return b, _derive(b.estimand, nuisances=b.nuisances)


def test_d02s_own_derivation_closes_to_theorem_2():
    """The DSL derivation of the benchmark's OWN input, closed by its own
    registered definitions, IS Theorem 2 (A² = A for the binary treatments)."""
    from autoeif.conditional_closure import close_conditional_means
    from benchmarks.literature_eif.references import D_kennedy as ref

    b, res = _d02_derivation()
    cr = close_conditional_means(res.raw, nuisances=b.nuisances,
                                 bindings=res.density_bindings, binary=("A1", "A2"),
                                 target=b.estimand.expr.target, psi=ref.PSI_T2)
    assert cr.complete, cr.unrecognised[:4]
    assert set(cr.rules) == {"leaf", "binary", "refine", "linear", "recognise"}
    by_name = {s: sp.Symbol(s.name) for s in (cr.expr - ref.THEOREM_2_T2).free_symbols}
    num = sp.expand(sp.fraction(sp.together((cr.expr - ref.THEOREM_2_T2).xreplace(by_name)))[0])
    a1, a2 = sp.Symbol("A1_star"), sp.Symbol("A2_star")
    num = sp.expand(num.xreplace({p: p.base for p in num.atoms(sp.Pow)
                                  if p.base in (a1, a2) and p.exp > 1}))
    assert num == 0
    reset_registry()


def test_the_closure_reduces_to_d01_at_one_stage():
    """H = 1: the same closure on D01's DSL derivation gives the incremental-propensity route's candidate."""
    from autoeif.conditional_closure import close_conditional_means
    from autoeif.pipeline import _derive, binary_treatment_identities, incremental_plug_in
    from benchmarks.literature_eif.specs import D01_ipsi_single as d01

    reset_registry()
    b = d01.CASE.build()
    res = _derive(b.estimand, nuisances=b.nuisances)
    psi = sp.Symbol("psi_plug", real=True)
    cr = close_conditional_means(res.raw, nuisances=b.nuisances, bindings=res.density_bindings,
                                 binary=("A",), target=b.estimand.expr.target, psi=psi)
    assert cr.complete, cr.unrecognised[:4]
    heads = {type(f).__name__: type(f) for f in res.raw.atoms(sp.Function)}
    xs = next(s for s in sp.preorder_traversal(res.raw)
              if isinstance(s, sp.Symbol) and s.name == "X")
    m08 = binary_treatment_identities(res.raw, res.density_bindings, "A", "X", heads["pi"])
    d = next(s for s in res.raw.free_symbols if s.name == "delta")
    m08 = incremental_plug_in(m08, d, heads["pi"], heads["mu1"], heads["mu0"], xs)
    a = next(s for s in cr.expr.free_symbols if s.name == "A_star")
    diff = sp.expand(sp.fraction(sp.together(cr.expr - m08))[0])
    diff = sp.expand(diff.xreplace({p: p.base for p in diff.atoms(sp.Pow)
                                    if p.base == a and p.exp > 1}))
    assert diff == 0
    reset_registry()


def test_a_coefficient_that_captures_a_bound_variable_is_not_merged():
    """Linearity is refused when the coefficient mentions the atom's own
    integration variable: the atom stays, and the closure says it is incomplete."""
    from autoeif.conditional_closure import close_conditional_means

    b, res = _d02_derivation()
    x2 = next(s for s in sp.preorder_traversal(res.raw)
              if isinstance(s, sp.Symbol) and s.name == "X2")
    from autoeif.symbols import Expectation
    atoms = [a for a in sp.preorder_traversal(res.raw)
             if isinstance(a, Expectation) and any(
                 isinstance(c, sp.Eq) and c.rhs.free_symbols and
                 next(iter(c.rhs.free_symbols)).name == "X1_star" for c in a.args[1:])
             and len(a.args) == 3]
    assert atoms
    poisoned = x2 * atoms[0]
    cr = close_conditional_means(poisoned, nuisances=b.nuisances,
                                 bindings=res.density_bindings, binary=("A1", "A2"))
    assert not cr.complete
    reset_registry()


def test_a_missing_definition_leaves_the_closure_incomplete():
    from autoeif.pipeline import close_incremental_two_stage

    b, res = _d02_derivation()
    without_m10 = [n for n in b.nuisances if n.name != "m10"]
    with pytest.raises(ValueError, match="unrecognised"):
        close_incremental_two_stage(res.raw, res.density_bindings, b.estimand,
                                    without_m10, ("A1", "A2"))
    reset_registry()


# ---------------------------------------------------------------------------
# the typed kind and the exact layer
# ---------------------------------------------------------------------------
def test_the_derived_candidate_passes_with_no_positivity_and_varying_effects():
    from autoeif.numeric import default_laws

    s = _spec(_d())
    labels = [law.label for law in default_laws(s)]
    assert "no-positivity-two-stage" in labels
    r = _run(_d())
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    names = {type(f).__name__ for f in r.candidate_sympy.atoms(sp.Function)}
    assert names <= set(NUIS)


def test_the_built_candidate_matches_the_exact_layer():
    s = _spec(_d())
    assert _verify(s, _mutant(s, "correct")).status == "PASS"


@pytest.mark.parametrize("which", ["frozen_stage2_policy", "frozen_stage1_policy",
                                   "wrong_time_index", "two_centring_constants"])
def test_a_broken_piece_is_refuted_by_the_exact_layer(which):
    s = _spec(_d())
    assert _verify(s, _mutant(s, which)).status == "FAIL", which


def test_all_increments_one_give_y_minus_the_mean():
    r = _run(_d(delta=1))
    y = sp.Symbol("Y_star", real=True)
    psi = sp.Symbol("psi_plug", real=True)
    assert sp.cancel(r.candidate_sympy - (y - psi)) == 0


def test_renamed_coordinates_bind_by_sorted_name():
    """The call order is the nuisances' conditioning coordinates SORTED BY
    NAME; names that sort differently from D02's must still pass exactly."""
    d = _d(stages=(("L1", "T1"), ("L2", "T2")), outcome="Z")
    r = _run(d)
    assert r.numerical.status == "PASS", r.numerical.to_dict()


# ---------------------------------------------------------------------------
# the lift
# ---------------------------------------------------------------------------
def test_the_production_builder_reproduces_d02s_input():
    from autoeif.dsl import RV
    from autoeif.policy_targets import two_stage_ipsi_target
    from benchmarks.literature_eif.specs import D02_ipsi_longitudinal as d02

    reset_registry()
    bench = sp.srepr(d02.build().estimand.expr.target)
    reset_registry()
    rv = {n: RV(n, continuous=not n.startswith("A")) for n in d02.COORDS}
    est, _ = two_stage_ipsi_target(rv["Y"], ((rv["X1"], rv["A1"]), (rv["X2"], rv["A2"])),
                                   sp.Symbol("delta", positive=True))
    assert sp.srepr(est.expr.target) == bench
    reset_registry()


def test_d02_lifts_with_its_own_stages_and_delta():
    from autoeif.lift import lift_dsl_estimand
    from benchmarks.literature_eif.specs import D02_ipsi_longitudinal as d02

    reset_registry()
    lift = lift_dsl_estimand(d02.build().estimand)
    assert lift.kind == "incremental_propensity_longitudinal"
    assert lift.spec_dict["estimand"]["stages"] == [["X1", "A1"], ["X2", "A2"]]
    assert lift.spec_dict["estimand"]["delta"] == "delta"
    reset_registry()


def test_a_misbound_stage_two_call_is_not_lifted():
    """D02's spelling with π₂'s positional arguments in the WRONG order
    (``pi2(x1, a1val, x2)``): a different functional, so the lowering check
    refuses it."""
    from autoeif import RV, E, Estimand, IncrementalPropensityShift, Nuisance
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    reset_registry()
    X1, A1 = RV("X1", continuous=True), RV("A1", continuous=False)
    X2, A2 = RV("X2", continuous=True), RV("A2", continuous=False)
    Y = RV("Y", continuous=True)
    x1, a1, x2, a2 = (v.symbol() for v in (X1, A1, X2, A2))
    d = sp.Symbol("delta", positive=True)
    pi1 = Nuisance("pi1", E(A1 | x1))
    pi2 = Nuisance("pi2", E(A2 | (x1, a1, x2)))
    mu = Nuisance("mu", E(Y | (x1, a1, x2, a2)))

    def stage_two(v):
        p2 = pi2(x1, v, x2)                    # wrong order: should be (v, x1, x2)
        return (mu(v, 1, x1, x2) * IncrementalPropensityShift(propensity=p2, delta=d, level=1)
                + mu(v, 0, x1, x2) * IncrementalPropensityShift(propensity=p2, delta=d, level=0))
    m11 = Nuisance("m11", E(stage_two(1), given=(sp.Eq(a1, 1), x1)))
    m10 = Nuisance("m10", E(stage_two(0), given=(sp.Eq(a1, 0), x1)))
    outer = (m11(x1) * IncrementalPropensityShift(propensity=pi1(x1), delta=d, level=1)
             + m10(x1) * IncrementalPropensityShift(propensity=pi1(x1), delta=d, level=0))
    with pytest.raises(LiftRefused):
        lift_dsl_estimand(Estimand(E(outer, over=(X1,))))
    reset_registry()


def test_the_witness_restates_every_field_in_order_and_no_conclusion():
    """The satisfiability witness names IPSI2Law's fields in the prelude's own
    order (read from the structure, not a hand-kept list) and asserts nothing
    about influence functions."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "lean" / "proofs"
    prelude = (root / "IncrementalPropensityLongitudinal.lean").read_text()
    block = prelude.split("structure IPSI2Law", 1)[1].split("variable {P", 1)[0]
    fields = re.findall(r"^  ([A-Za-z0-9_]+) :", block, flags=re.M)
    assert len(fields) == 26, fields
    witness = (root / "IncrementalPropensityLongitudinalWitness.lean").read_text()
    listed = re.findall(r"`([A-Za-z0-9_]+)`", witness.split("WHY THE HYPOTHESES", 1)[1]
                        .split("-/", 1)[0])
    assert [f for f in listed if f in fields] == fields
    body = witness.split("-/", 1)[1]
    for name in ("hypotheses_satisfiable", "levels_strict", "stage1_chain_ne_zero",
                 "stage2_chain_ne_zero"):
        assert f"theorem {name}" in body, name
    for bad in ("IsEfficientInfluenceFunction", "CandidateIF", "sorry", "admit"):
        assert bad not in body, bad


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
@pytest.mark.parametrize("delta", ["7/4", "delta", 1])
def test_the_certificate_verifies_bound(delta, tmp_path):
    s = _spec(_d(delta=delta))
    art = R.IncrementalPropensityLongitudinalRoute().generate(s, _run(_d(delta=delta)).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ["correct", "frozen_stage2_policy", "y_inside_the_product",
                                   "two_centring_constants"])
def test_a_wrong_candidate_is_rejected_by_the_kernel(which, tmp_path):
    """The mutants, in the pipeline's own layout (the binary normal form over
    both treatments, collected in the outcome-level atoms), fail as PROOFS; the
    correct candidate in the same layout is the positive control. (A split over
    A₁ alone is not the route's layout: there even the correct candidate fails,
    so a rejection would say nothing about the value.)"""
    from autoeif.pipeline import binary_normal_form

    s = _spec(_d())
    expr = to_sympy(_mutant(s, which))
    stars = [next(x for x in expr.free_symbols if x.name == f"{t}_star") for t in ("A1", "A2")]
    linear = [f for f in expr.atoms(sp.Function) if type(f).__name__ in ("mu", "m11", "m10")]
    linear += [x for x in expr.free_symbols if x.name in ("Y_star", "psi_plug")]
    if which == "y_inside_the_product":          # the mutant's own outcome atom
        linear.append(next(x for x in expr.free_symbols if x.name == "Y_star") ** 2)
    node = from_sympy(binary_normal_form(expr, stars, linear), nuisance_names=NUIS,
                      param_names={"psi_plug"})
    art = R.IncrementalPropensityLongitudinalRoute().generate(s, node)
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
    art = R.IncrementalPropensityLongitudinalRoute().generate(s, _run(_d()).candidate_node)
    b = list(art.candidate_binding)
    if tamper == "deriv":
        b[1] = ilc.deriv_binding(s, scale="2")
    else:
        b[2] = b[2].replace("(m11 (X1 ω))", "(m10 (X1 ω))", 1)
    res = _check(art, tmp_path, f"tamper_{tamper}.lean", binding=tuple(b))
    assert res.status != "VERIFIED" or not res.derivative_bound or not res.candidate_bound, \
        res.to_dict()


@lean_available
def test_d02_reaches_a_bound_certificate_through_the_lift():
    """D02's own DSL input → lift → typed pipeline with Lean → the candidate is
    aligned with the DSL derivation's (closed by the same function)."""
    from autoeif.lift import align_candidates, lift_dsl_estimand, run_lifted

    b, res = _d02_derivation()
    lift = lift_dsl_estimand(b.estimand)
    with tempfile.TemporaryDirectory() as tmp:
        pres = run_lifted(lift, skip_formal=False, artifact_dir=tmp)
    align = align_candidates(lift, res.raw, dict(res.density_bindings), pres.candidate_sympy)
    assert align["aligned"], align
    f = pres.formal
    assert f is not None and f.status == "VERIFIED", getattr(f, "to_dict", lambda: f)()
    reset_registry()
