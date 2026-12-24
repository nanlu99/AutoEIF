"""D01/D03 -- Kennedy's incremental propensity score intervention.

Besides the weighted residuals and ``m_δ − ψ_δ`` the derivative must
carry the propensity term ``δ(μ₁ − μ₀)(A − π)/D²``; at ``δ = 1`` the WHOLE
candidate must reduce to ``Y − E[Y]``. Audits: heterogeneous contrast and
nonconstant π, δ ≠ 1, exact δ = 1, the permitted parameter domain, a frozen
policy (the chain term deleted), the wrong squared denominator, a tampered
derivative binding; both cases bound through the shared prelude
``lean/proofs/IncrementalPropensity.lean`` and its witness.
"""
from __future__ import annotations

import tempfile
from fractions import Fraction
from pathlib import Path

import pytest

from autoeif.formal import incremental_propensity_codegen as ipc
from autoeif.formal import routes as R
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.ir import Add, Const, Mul, Nuisance, Obs, Pow, ScalarParam
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec, SpecError
from autoeif.symbols import reset_registry

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)

REPO = Path(__file__).resolve().parents[1]


def _d(delta="delta"):
    return {"estimand": {"kind": "incremental_propensity_mean", "outcome": "Y",
                         "treatment": "A", "covariate": "X", "delta": delta},
            "model": {"kind": "nonparametric", "observation": ["Y", "A", "X"]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _run(d, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        return run(_spec(d), artifact_dir=tmp, skip_formal=kw.pop("skip_formal", True), **kw)


def _mutant(spec, which):
    """A candidate built from the estimand's pieces with ONE piece broken."""
    n = ipc.names(spec)
    x = Obs("X")
    pi, m1, m0 = Nuisance("pi", (x,)), Nuisance("mu1", (x,)), Nuisance("mu0", (x,))
    d = ScalarParam(n["delta"]) if n["symbolic"] else Const(Fraction(n["delta_value"]))
    neg, one = Const(Fraction(-1)), Const(Fraction(1))
    D = Add((Mul((d, pi)), one, Mul((neg, pi))))
    a, y = Obs("A"), Obs("Y")
    arm1 = Mul((d, Pow(D, -1), a, Add((y, Mul((neg, m1))))))
    arm0 = Mul((Pow(D, -1), Add((one, Mul((neg, a)))), Add((y, Mul((neg, m0))))))
    contrast = Add((m1, Mul((neg, m0))))
    resid = Add((a, Mul((neg, pi))))
    chain = Mul((d, Pow(D, -2), contrast, resid))
    plug = Mul((Pow(D, -1), Add((Mul((d, pi, m1)), Mul((Add((one, Mul((neg, pi)))), m0))))))
    psi = Mul((neg, ScalarParam("psi_plug")))
    terms = {"correct": (arm1, arm0, chain, plug, psi),
             "frozen_policy": (arm1, arm0, plug, psi),
             "wrong_square": (arm1, arm0, Mul((d, Pow(D, -1), contrast, resid)), plug, psi),
             "chain_sign": (arm1, arm0, Mul((neg, chain)), plug, psi)}[which]
    return Add(terms)


# ---------------------------------------------------------------------------
# input and the parameter domain
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0, -1, "-1/2"])
def test_delta_must_be_positive(bad):
    with pytest.raises(SpecError, match="positive"):
        _spec(_d(bad))


def test_a_symbolic_delta_is_declared_positive():
    s = _spec(_d("delta"))
    assert s.estimand.params["delta_symbolic"] is True
    assert "symbolic, > 0" in s.estimand.describe()
    assert "No positivity" in s.estimand.assumptions()[0]


# ---------------------------------------------------------------------------
# the derived candidate
# ---------------------------------------------------------------------------
def test_at_delta_one_the_whole_candidate_is_y_minus_psi():
    """Not term matching: the derived IR IS `Y − ψ` at δ = 1."""
    r = _run(_d(1))
    assert r.candidate_ir == "(+ (* (const -1/1) (param psi_plug)) (obs Y))"
    assert r.numerical.status == "PASS"


@pytest.mark.parametrize("delta", ["delta", "3/2"])
def test_the_candidate_divides_only_by_D(delta):
    """No density head survives the binary-treatment identities, so the
    candidate is defined at every π ∈ [0, 1] -- including π = 0 and 1."""
    r = _run(_d(delta))
    assert "density" not in r.candidate_ir and "f_" not in r.candidate_ir
    bases = ipc._neg_pow_bases(r.candidate_node, [])
    for b in bases:
        ipc._power_of_D(b, ipc.names(_spec(_d(delta))))      # raises if not c·D^k
    assert r.numerical.status == "PASS", r.numerical.to_dict()


def test_symbolic_delta_is_tested_across_a_stated_family_and_without_positivity():
    r = _run(_d("delta"))
    assert r.numerical.status == "PASS"
    assert any("δ ∈ ['1/2', '1', '2', '5']" in w for w in r.numerical.warnings)
    assert "no-positivity" in r.numerical.laws


def test_the_laws_have_a_nonconstant_propensity_and_a_heterogeneous_contrast():
    from autoeif.numeric import default_laws
    from autoeif.pipeline import _ipsi_nuisance_impls

    s = _spec(_d("3/2"))
    nu = _ipsi_nuisance_impls(s)
    seen = False
    for law in default_laws(s):
        xs = sorted({pt[law.coords.index("X")] for pt in law.support})
        pis = {nu["pi"](x, law=law) for x in xs}
        contrasts = {nu["mu1"](x, law=law) - nu["mu0"](x, law=law) for x in xs}
        seen = seen or (len(pis) > 1 and len(contrasts) > 1)
    assert seen


@pytest.mark.parametrize("which", ["frozen_policy", "wrong_square", "chain_sign"])
@pytest.mark.parametrize("delta", [Fraction(3, 2), Fraction(5)])
def test_a_broken_chain_term_is_refuted_by_the_exact_layer(which, delta):
    from autoeif.numeric import verify_candidate
    from autoeif.pipeline import _ipsi_nuisance_impls

    s = _spec(_d(str(delta)))
    nu = _ipsi_nuisance_impls(s)
    ok = verify_candidate(s, _mutant(s, "correct"), nuisances=nu)
    assert ok.status == "PASS", ok.to_dict()
    bad = verify_candidate(s, _mutant(s, which), nuisances=nu)
    assert bad.status == "FAIL", (which, bad.to_dict())


# ---------------------------------------------------------------------------
# the DSL cases lift into the kind
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cid,delta", [("D01_ipsi_single", "delta"),
                                       ("D03_ipsi_delta_one", "1")])
def test_the_case_lifts_with_its_own_delta(cid, delta):
    from autoeif.lift import lift_dsl_estimand

    reset_registry()
    mod = __import__(f"benchmarks.literature_eif.specs.{cid}", fromlist=["CASE"])
    lift = lift_dsl_estimand(mod.CASE.build().estimand)
    assert lift.kind == "incremental_propensity_mean"
    assert lift.spec_dict["estimand"]["delta"] == delta
    assert any(c.startswith("functional:") for c in lift.checks)
    reset_registry()


def test_a_non_odds_ratio_weighting_does_not_lift():
    import sympy as sp

    from autoeif import RV, E, Estimand
    from autoeif import Nuisance as DNuisance
    from autoeif.lift import LiftRefused, lift_dsl_estimand

    reset_registry()
    Y, A, X = RV("Y"), RV("A", continuous=False), RV("X")
    x, a = X.symbol(), A.symbol()
    pi = DNuisance("pi", E(A | x))
    m1 = DNuisance("mu1", E(Y | (sp.Eq(a, 1), x)))
    m0 = DNuisance("mu0", E(Y | (sp.Eq(a, 0), x)))
    # A fixed 50/50 mixture is not an odds-ratio shift of π.
    with pytest.raises(LiftRefused):
        lift_dsl_estimand(Estimand(E(m1(x) / 2 + m0(x) / 2 + 0 * pi(x), over=(X,))))
    reset_registry()


# ---------------------------------------------------------------------------
# the route and its derivative side
# ---------------------------------------------------------------------------
def test_the_derivative_side_is_built_from_the_estimand():
    s = _spec(_d("delta"))
    node = _run(_d("delta")).candidate_node
    art = R.IncrementalPropensityMean().generate(s, node)
    wrong = R.IncrementalPropensityMean().generate(s, _mutant(s, "frozen_policy"))
    assert wrong.candidate_binding[1:] == art.candidate_binding[1:]
    assert "(h : AutoEIF.IncrementalPropensity.IPSILaw P mXA mX delta" in art.expected_type
    assert "positivity" not in art.expected_type


def test_the_delta_one_artifact_states_the_whole_reduction():
    s = _spec(_d(1))
    art = R.IncrementalPropensityMean().generate(s, _run(_d(1)).candidate_node)
    assert "theorem whole_candidate_at_one" in art.source
    assert "= fun ω => Y ω - ∫ ω', Y ω' ∂P" in art.source


def test_the_witness_restates_every_field_and_mentions_no_conclusion():
    code = (REPO / "lean" / "proofs" / "IncrementalPropensityWitness.lean").read_text()
    body = code.split("-/", 1)[1]
    for name in ("hypotheses_satisfiable", "levels_strict", "chain_term_ne_zero",
                 "h_nuisance_pi", "h_nuisance1", "h_nuisance0"):
        assert f"theorem {name}" in body, name
    for field in ("sigmaXA_le", "sigmaX_le", "A_meas", "pi_meas", "mu1_meas",
                  "mu0_meas", "A_binary", "pi_unit", "delta_pos", "armY1_L2",
                  "armY0_L2", "mu1_L2", "mu0_L2", "nuisance_pi", "nuisance1",
                  "nuisance0"):
        assert f"`{field}`" in code, field
    for bad in ("IsEfficientInfluenceFunction", "CandidateIF", "sorry", "admit"):
        assert bad not in body, bad


# ---------------------------------------------------------------------------
# the kernel
# ---------------------------------------------------------------------------
def _check(art, tmp_path, name, binding=None):
    from autoeif.formal.runner import check_artifact

    return check_artifact(art.source, art.theorem_name, tmp_path / name, timeout=2400,
                          expected_type=art.expected_type,
                          candidate_binding=binding or art.candidate_binding,
                          prelude_pins=getattr(art, "prelude_pins", ()))


@lean_available
@pytest.mark.parametrize("delta", ["delta", 1, "3/2"])
def test_the_certificate_verifies_bound(delta, tmp_path):
    """Symbolic δ, δ = 1 and δ = 3/2 are all VERIFIED."""
    s = _spec(_d(delta))
    art = R.IncrementalPropensityMean().generate(s, _run(_d(delta)).candidate_node)
    res = _check(art, tmp_path, "c.lean")
    assert res.status == "VERIFIED", res.to_dict()
    assert res.type_checked and res.candidate_bound and res.derivative_bound
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


@lean_available
@pytest.mark.parametrize("which", ["correct", "frozen_policy", "wrong_square"])
def test_a_broken_chain_term_is_rejected_by_the_kernel(which, tmp_path):
    """The mutants fail as PROOFS; the correct candidate built the same way is
    the positive control."""
    s = _spec(_d("delta"))
    art = R.IncrementalPropensityMean().generate(s, _mutant(s, which))
    res = _check(art, tmp_path, f"{which}.lean")
    if which == "correct":
        assert res.status == "VERIFIED" and res.candidate_bound and res.derivative_bound, \
            res.to_dict()
    else:
        assert res.status == "PROOF_FAILED", (which, res.to_dict())


@lean_available
def test_a_tampered_derivative_binding_is_refused(tmp_path):
    s = _spec(_d("delta"))
    art = R.IncrementalPropensityMean().generate(s, _run(_d("delta")).candidate_node)
    tampered = (art.candidate_binding[0], ipc.deriv_binding(s, scale="2"),
                art.candidate_binding[2])
    res = _check(art, tmp_path, "tamper.lean", binding=tampered)
    assert res.status != "VERIFIED" or not res.derivative_bound, res.to_dict()


@lean_available
@pytest.mark.parametrize("cid", ["D01_ipsi_single", "D03_ipsi_delta_one"])
def test_the_case_reaches_a_bound_certificate_through_the_harness(cid):
    """Both cases are FORMALLY_VERIFIED, bound, through the lift."""
    from benchmarks.literature_eif.harness.paths import MANIFEST, REPO_ROOT
    from benchmarks.literature_eif.harness.runner import run_case
    from benchmarks.literature_eif.harness.schema import Manifest

    reset_registry()
    row = Manifest.load(Path(MANIFEST)).by_id(cid)
    r = run_case(row, REPO_ROOT, with_profile=False, formal=True)
    f = r.formal or {}
    assert r.severity.value == "PASS_REFERENCE_MATCH"
    assert f.get("route") == "incremental_propensity_mean"
    assert f.get("certified_eif_relative_to_compiled_derivative") is True
    assert f.get("candidate_bound") is True and f.get("derivative_bound") is True
    reset_registry()
