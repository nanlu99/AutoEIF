"""Declared conditional independence in the model compiler.

A factor ``p(v | pa)`` whose parents are a strict subset of the coordinates before
it declares ``v ⟂ (earlier coordinates not in pa) | pa``. The compiled tangent
space is ``⊕_j B(v_j | pa_j)`` with ``B(v | pa) = {u(v, pa) : E[u | pa] = 0}`` and
the block projection ``E[f | v, pa] − E[f | pa]`` -- correct only at laws of the
model, which the compiler checks.

Every test runs on exact finite laws. The shapes are the two the compiler targets:

* Kallus and Uehara's Markov decision process M2 at two stages:
  ``p(s0) p(a0 | s0) p(s1 | s0, a0) p(a1 | s1) p(R | s1, a1)``;
* their transition model M3: ``p(s) p(a | s) p(r | s, a) p(s' | s, a)``,
  ``r ⟂ s' | (s, a)``.

The compiled projection is checked against an INDEPENDENT construction: the
orthogonal projection onto the span of the scores of one-factor tilts (the
finite-support submodels of the declared factorisation), computed here by
Gram--Schmidt and sharing no code with the compiler.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from autoeif.model_compiler import (
    Factor,
    LawOutsideModelError,
    ModelCompileError,
    compile_factorized,
    law_from_conditionals,
)
from autoeif.numeric import DiscreteLaw, default_laws
from autoeif.pipeline import Verdict, run
from autoeif.projection import (
    conditional_expectation,
    inner,
    tangent_diagnostics,
)
from autoeif.spec import ProblemSpec, SpecError
from autoeif.tangent_verify import verify_tangent

F = Fraction

# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------
M2_ORDER = ("S0", "A0", "S1", "A1", "R")
M2_FACTORS = (
    Factor("S0", ()),
    Factor("A0", ("S0",)),
    Factor("S1", ("S0", "A0")),
    Factor("A1", ("S1",)),            # Markov behaviour policy
    Factor("R", ("S1", "A1")),        # Markov emission
)
M2_VALUES = {"S0": (F(0), F(1)), "A0": (F(0), F(1)), "S1": (F(0), F(1)),
             "A1": (F(0), F(1)), "R": (F(0), F(1), F(2))}

M3_ORDER = ("S", "A", "R", "S_next")
M3_FACTORS = (
    Factor("S", ()),
    Factor("A", ("S",)),
    Factor("R", ("S", "A")),
    Factor("S_next", ("S", "A")),     # r ⟂ s' | (s, a)
)
M3_VALUES = {"S": (F(0), F(1)), "A": (F(0), F(1)), "R": (F(0), F(1), F(2)),
             "S_next": (F(0), F(1))}


def _weight(v, x, pa):
    """A positive weight that genuinely depends on the value and on every parent."""
    k = 1 + sum((m + 2) * int(y) for m, y in enumerate(pa.values()))
    return 1 + (int(x) + 1) * k + (int(x) * k) % 3


def _law(order, values, factors, weight=_weight, label="model"):
    support, probs = law_from_conditionals(order, values, factors, weight)
    return DiscreteLaw(tuple(order), support, probs, label)


def _chain(order):
    return tuple(Factor(c, tuple(order[:j])) for j, c in enumerate(order))


def m2():
    return compile_factorized(M2_ORDER, M2_FACTORS, declared_independence=True)


def m3():
    return compile_factorized(M3_ORDER, M3_FACTORS, declared_independence=True)


def m2_law():
    return _law(M2_ORDER, M2_VALUES, M2_FACTORS, label="markovH2")


def m3_law():
    return _law(M3_ORDER, M3_VALUES, M3_FACTORS, label="transition")


def history_law():
    """In the chain (non-Markov) model, outside M2: the stage-1 behaviour policy
    reads a0, and the reward reads s0."""
    def w(v, x, pa):
        base = _weight(v, x, {k: y for k, y in pa.items() if k in ("S1", "A1")})
        if v == "A1":
            return base + 3 * int(x) * int(pa["A0"])
        if v == "R":
            return base + 2 * int(x) * int(pa["S0"])
        return base
    return _law(M2_ORDER, M2_VALUES, _chain(M2_ORDER), weight=w, label="history")


# ---------------------------------------------------------------------------
# An independent reference: projection onto the span of one-factor tilt scores
# ---------------------------------------------------------------------------
def _factor_scores(law, factors):
    """For every factor and every (value, parent-cell): the score of the tilt
    p(v | pa) → p(v | pa)(1 + t·(1{v = x} − p(x | pa))) on that cell,
    i.e. 1{V = x, PA = pa} − P(V = x | PA = pa)·1{PA = pa}."""
    out = []
    for f in factors:
        vi = law.coords.index(f.of)
        pis = [law.coords.index(c) for c in f.given]
        cells = sorted({tuple(pt[i] for i in pis) for pt in law.support})
        values = sorted({pt[vi] for pt in law.support})
        for cell in cells:
            in_cell = [F(1) if tuple(pt[i] for i in pis) == cell else F(0)
                       for pt in law.support]
            for x in values:
                ind = [F(1) if (c == 1 and pt[vi] == x) else F(0)
                       for pt, c in zip(law.support, in_cell)]
                mass_cell = sum(p * c for p, c in zip(law.probs, in_cell))
                mass_x = sum(p * a for p, a in zip(law.probs, ind))
                px = mass_x / mass_cell
                out.append([a - px * c for a, c in zip(ind, in_cell)])
    return out


def _orthogonal_basis(law, vecs):
    basis = []
    for v in vecs:
        r = list(v)
        for q in basis:
            c = inner(law, r, q) / inner(law, q, q)
            r = [a - c * b for a, b in zip(r, q)]
        if inner(law, r, r) != 0:
            basis.append(r)
    return basis


def _span_projection(law, basis, f):
    out = [F(0)] * len(f)
    for q in basis:
        c = inner(law, f, q) / inner(law, q, q)
        out = [a + c * b for a, b in zip(out, q)]
    return out


def _probe_functions(law):
    n = len(law.support)
    probes = []
    for k in range(n):
        e = [F(0)] * n
        e[k] = F(1)
        probes.append(e)
    for i in range(len(law.coords)):
        probes.append([pt[i] for pt in law.support])
        probes.append([pt[i] * pt[(i + 1) % len(law.coords)] for pt in law.support])
    return probes


# ===========================================================================
# M2 (Kallus and Uehara's Markov decision process, two stages)
# ===========================================================================
def test_m2_compiles_with_its_declared_independences():
    t = m2()
    assert t.declares_independence
    assert t.independences == (("A1", ("S0", "A0"), ("S1",)),
                               ("R", ("S0", "A0"), ("S1", "A1")))
    assert not t.is_full
    assert not t.is_zero
    assert t.formal_entry_point() == "candidate_isEIF_of_membership"
    assert t.status == "TANGENT_UNVERIFIED"
    text = t.describe()
    for block in ("B(S0 | ∅)", "B(A0 | S0)", "B(S1 | S0, A0)", "B(A1 | S1)",
                  "B(R | S1, A1)"):
        assert block in text, text
    assert "A1 ⟂ S0, A0 | S1" in text and "R ⟂ S0, A0 | S1, A1" in text
    joined = " ".join(t.obligations())
    assert "AT LAWS OF THE MODEL" in joined
    assert "part of the MODEL" in joined


def test_m2_law_is_in_the_model_and_the_projection_obeys_the_projection_laws():
    t, law = m2(), m2_law()
    assert t.in_model(law), t.law_violations(law)
    diag = tangent_diagnostics(t, law)
    assert not diag.checked and not diag.ok  # 48 atoms exceed the complete cap.
    assert not diag.failures, diag.failures
    assert "only probes checked" in diag.reason


def test_m2_block_projection_is_the_parents_conditional_difference():
    """Π_{B(A1|S1)} f = E[f | S1, A1] − E[f | S1] -- not the chain block's
    E[f | S0, A0, S1, A1] − E[f | S0, A0, S1]."""
    t, law = m2(), m2_law()
    f = [pt[0] * pt[4] + pt[1] * pt[3] + pt[2] for pt in law.support]
    upper = conditional_expectation(law, f, ("S1", "A1"))
    lower = conditional_expectation(law, f, ("S1",))
    assert t.block_projections["A1"](law, list(f)) == [a - b for a, b in zip(upper, lower)]
    chain = [a - b for a, b in zip(conditional_expectation(law, f, M2_ORDER[:4]),
                                   conditional_expectation(law, f, M2_ORDER[:3]))]
    assert t.block_projections["A1"](law, list(f)) != chain


def test_m2_projection_equals_the_projection_onto_the_factor_tilt_scores():
    """The compiled Π_T against an independent construction: the span of the scores
    of every one-factor tilt of the declared factorisation (Gram--Schmidt here)."""
    t, law = m2(), m2_law()
    basis = _orthogonal_basis(law, _factor_scores(law, M2_FACTORS))
    for f in _probe_functions(law):
        assert t.project(law, f) == _span_projection(law, basis, f)


def test_m2_dimension_and_basis():
    """dim T_M2 = Σ_j Σ_{parent cells} (|values of v_j| − 1) = 1 + 2 + 4 + 2 + 8 = 17,
    against dim L²₀ = 2⁴·3 − 1 = 47 for the chain model."""
    t, law = m2(), m2_law()
    blocks = t.block_basis(law)
    assert {k: len(v) for k, v in blocks.items()} == {"S0": 1, "A0": 2, "S1": 4,
                                                       "A1": 2, "R": 8}
    assert len(t.tangent_basis(law)) == 17
    chain = compile_factorized(M2_ORDER, _chain(M2_ORDER))
    assert chain.is_full
    assert len(chain.tangent_basis(law)) == 47
    # Every basis direction lies in T (its projection is itself).
    for _name, s in t.tangent_basis(law):
        assert t.project(law, s) == s


def test_m2_tilts_along_the_basis_stay_in_the_model():
    """Finite-support attainability: a tilt 1 + t·s along any block direction is a
    law of the model (it rescales one factor), with score s."""
    t, law = m2(), m2_law()
    for name, s in t.tangent_basis(law):
        bound = max(abs(x) for x in s)
        step = F(1, 4) / bound
        tilted = law.tilted(s, step)
        assert tilted is not None, name
        assert t.in_model(tilted), (name, t.law_violations(tilted))


def test_m2_is_strictly_smaller_than_the_chain_model():
    """The excluded directions (what the chain model without the declared
    independences would also allow) are wholly outside T."""
    t, law = m2(), m2_law()
    excluded = t.excluded_directions(law)
    names = {n.split(":")[0] for n, _ in excluded}
    assert names == {"A1⟂S0,A0", "R⟂S0,A0"}, names
    for name, e in excluded:
        res = [a - b for a, b in zip(e, t.project(law, e))]
        assert inner(law, e, e) > 0
        assert inner(law, res, res) == inner(law, e, e), name


def test_a_law_outside_m2_is_refused_with_the_violated_statement():
    t, law = m2(), history_law()
    bad = t.law_violations(law)
    assert len(bad) == 2
    assert bad[0].startswith("A1 ⟂ S0, A0 | S1 fails")
    assert bad[1].startswith("R ⟂ S0, A0 | S1, A1 fails")
    assert not t.in_model(law)
    with pytest.raises(LawOutsideModelError, match="outside the declared model"):
        t.project(law, [F(1)] * len(law.support))
    with pytest.raises(LawOutsideModelError):
        t.score_directions(law)


def test_outside_the_model_the_blockwise_sum_is_not_a_projection():
    """The reason for the refusal, exhibited: at a law that violates the declared
    independences two blocks are no longer orthogonal, and the blockwise sum is not
    idempotent."""
    t, law = m2(), history_law()
    blocks = t.block_projections
    nonorth = False
    for f in _probe_functions(law)[:12]:
        a = blocks["S1"](law, list(f))
        b = blocks["A1"](law, list(f))
        c = blocks["R"](law, list(f))
        if inner(law, a, b) != 0 or inner(law, b, c) != 0 or inner(law, a, c) != 0:
            nonorth = True
            break
    assert nonorth
    f = [pt[1] * pt[4] for pt in law.support]
    once = t.blockwise_sum(law, f)
    assert t.blockwise_sum(law, once) != once


def test_an_undeclared_strict_subset_is_still_refused():
    with pytest.raises(ModelCompileError, match="conditional independence"):
        compile_factorized(M2_ORDER, M2_FACTORS)


def test_a_factor_conditioning_on_a_later_coordinate_is_refused_even_when_declared():
    factors = list(M2_FACTORS)
    factors[1] = Factor("A0", ("S0", "S1"))
    with pytest.raises(ModelCompileError, match="do not precede"):
        compile_factorized(M2_ORDER, factors, declared_independence=True)


def test_a_chain_declared_with_the_flag_is_still_the_full_chain():
    """The flag permits a declaration; it changes nothing for a factorisation that
    makes none."""
    t = compile_factorized(M2_ORDER, _chain(M2_ORDER), declared_independence=True)
    assert t.is_full and not t.declares_independence
    assert t.status == "TANGENT_PROVED"


def test_a_known_factor_in_a_ci_model_drops_its_block():
    factors = list(M2_FACTORS)
    factors[3] = Factor("A1", ("S1",), "known")
    t = compile_factorized(M2_ORDER, factors, declared_independence=True)
    law = m2_law()
    assert set(t.block_projections) == {"S0", "A0", "S1", "R"}
    assert len(t.tangent_basis(law)) == 15
    for name, e in t.excluded_directions(law):
        res = [a - b for a, b in zip(e, t.project(law, e))]
        assert inner(law, res, res) == inner(law, e, e), name
    assert any(n.startswith("A1:") for n, _ in t.excluded_directions(law))


def test_a_parametric_factor_in_a_ci_model_stays_inside_its_block():
    factors = list(M2_FACTORS)
    factors[4] = Factor("R", ("S1", "A1"), "parametric",
                        generators=(("r_a1", (("R", 1), ("A1", 1))),))
    t = compile_factorized(M2_ORDER, factors, declared_independence=True)
    free = m2()
    law = m2_law()
    for k in range(len(law.support)):
        probe = [F(0)] * len(law.support)
        probe[k] = F(1)
        s = t.block_projections["R"](law, list(probe))
        assert free.block_projections["R"](law, list(s)) == s
    assert len(t.block_basis(law)["R"]) == 1


# ===========================================================================
# M3 (Kallus and Uehara's transition model)
# ===========================================================================
def test_m3_compiles_with_reward_and_next_state_independent_given_s_a():
    t = m3()
    assert t.independences == (("S_next", ("R",), ("S", "A")),)
    assert "S_next ⟂ R | S, A" in t.describe()
    assert not t.is_full
    law = m3_law()
    assert t.in_model(law)
    diag = tangent_diagnostics(t, law)
    assert diag.ok, diag.failures
    assert {k: len(v) for k, v in t.block_basis(law).items()} == {
        "S": 1, "A": 2, "R": 8, "S_next": 4}


def test_m3_projection_equals_the_projection_onto_the_factor_tilt_scores():
    t, law = m3(), m3_law()
    basis = _orthogonal_basis(law, _factor_scores(law, M3_FACTORS))
    for f in _probe_functions(law):
        assert t.project(law, f) == _span_projection(law, basis, f)


def test_m3_does_not_depend_on_which_topological_order_is_listed():
    """(s, a, r, s') with s' ⟂ r | s, a and (s, a, s', r) with r ⟂ s' | s, a are the
    same model: same tangent space, same projection."""
    other = compile_factorized(
        ("S", "A", "S_next", "R"),
        (Factor("S", ()), Factor("A", ("S",)), Factor("S_next", ("S", "A")),
         Factor("R", ("S", "A"))),
        declared_independence=True)
    law = m3_law()
    assert other.in_model(law)
    for f in _probe_functions(law):
        assert other.project(law, f) == m3().project(law, f)


def test_m3_law_with_reward_dependent_transition_is_refused():
    def w(v, x, pa):
        return _weight(v, x, pa) + (3 * int(x) * int(pa["R"]) if v == "S_next" else 0)
    chain = _chain(M3_ORDER)
    law = _law(M3_ORDER, M3_VALUES, chain, weight=w, label="r-dependent")
    t = m3()
    bad = t.law_violations(law)
    assert len(bad) == 1 and bad[0].startswith("S_next ⟂ R | S, A fails")
    with pytest.raises(LawOutsideModelError):
        t.project(law, [F(0)] * len(law.support))


def test_m3_transition_scores_lie_in_the_compiled_tangent_space():
    """The four directions used for M3 (one per block) are in T."""
    t, law = m3(), m3_law()
    sup = law.support

    def centred(vals, given):
        m = conditional_expectation(law, vals, given)
        return [a - b for a, b in zip(vals, m)]

    dirs = [
        centred([pt[0] for pt in sup], ()),
        centred([pt[1] * (1 + pt[0]) for pt in sup], ("S",)),
        centred([pt[2] * (1 + pt[1]) for pt in sup], ("S", "A")),
        centred([pt[3] * (2 + pt[0]) for pt in sup], ("S", "A")),
    ]
    for s in dirs:
        assert t.project(law, s) == s
    # …and a direction coupling R and S_next given (S, A) is not.
    e = centred([pt[2] * pt[3] for pt in sup], ("S", "A"))
    e = [a - b for a, b in zip(e, t.project(law, e))]
    assert inner(law, e, e) > 0


# ===========================================================================
# Through the typed spec and the pipeline
# ===========================================================================
def _ci_spec(estimand, order, factors, declared=True):
    model = {"kind": "factorized", "observation": list(order),
             "factors": [{"of": f.of, "given": list(f.given), "status": f.status}
                         for f in factors]}
    if declared:
        model["conditional_independence"] = "declared"
    spec = ProblemSpec.from_dict({"estimand": estimand, "model": model})
    spec.validate()
    return spec


def test_the_spec_declares_conditional_independence_explicitly():
    spec = _ci_spec({"kind": "mean", "of": "S_next"}, M3_ORDER, M3_FACTORS)
    assert spec.model.conditional_independence == "declared"
    assert spec.model.tangent.independences == (("S_next", ("R",), ("S", "A")),)
    # Undeclared: the compiler refuses it, and `validate` turns that refusal into
    # the ordinary spec rejection (never a raw ModelCompileError out of validate/run).
    with pytest.raises(SpecError, match="conditional independence"):
        _ci_spec({"kind": "mean", "of": "S_next"}, M3_ORDER, M3_FACTORS, declared=False)
    undeclared = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "S_next"},
        "model": {"kind": "factorized", "observation": list(M3_ORDER),
                  "factors": [{"of": f.of, "given": list(f.given), "status": f.status}
                              for f in M3_FACTORS]}})
    with pytest.raises(ModelCompileError, match="conditional independence"):
        undeclared.model.tangent
    with pytest.raises(SpecError, match="must be"):
        ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                               "model": {"kind": "factorized", "observation": ["Y"],
                                         "factors": [{"of": "Y", "given": []}],
                                         "conditional_independence": "yes"}})
    with pytest.raises(SpecError, match="only meaningful for kind 'factorized'"):
        ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                               "model": {"kind": "nonparametric", "observation": ["Y"],
                                         "conditional_independence": "declared"}})


XZY_ORDER = ("X", "Z", "Y")
XZY_FACTORS = (Factor("X", ()), Factor("Z", ()), Factor("Y", ("X", "Z")))


def test_default_laws_of_a_ci_model_are_laws_of_the_model():
    spec = _ci_spec({"kind": "mean", "of": "Y"}, XZY_ORDER, XZY_FACTORS)
    laws = default_laws(spec)
    assert [law.label for law in laws] == ["uniform", "skewed", "near-degenerate"]
    t = spec.model.tangent
    for law in laws:
        assert law.coords == XZY_ORDER
        assert sum(law.probs) == 1
        assert t.in_model(law), t.law_violations(law)
    res = verify_tangent(spec, laws=laws)
    assert res.projection_laws == "OK", res.to_dict()
    assert res.excluded_directions_checked > 0 and res.ok, res.failures


def test_verify_tangent_skips_a_law_outside_the_model_and_says_why():
    spec = _ci_spec({"kind": "mean", "of": "Y"}, XZY_ORDER, XZY_FACTORS)
    dependent = _law(XZY_ORDER, {"X": (F(0), F(1)), "Z": (F(0), F(1)),
                                 "Y": (F(0), F(1))}, _chain(XZY_ORDER), label="dependent")
    res = verify_tangent(spec, laws=[dependent])
    assert res.projection_laws == "NOT_CHECKED"
    assert any("outside the declared model" in w for w in res.warnings), res.warnings
    assert not res.failures


@pytest.mark.parametrize("project_candidate", (False, True))
def test_pipeline_mean_under_independent_parents(tmp_path, project_candidate):
    """E[Y] with X ⟂ Z (both parents of Y): Y − E[Y] still represents the
    derivative along the model's scores, but it is NOT in T = B(X) ⊕ B(Z) ⊕
    B(Y | X, Z) -- the efficient one adds E[m|X] + E[m|Z] − 2ψ for m = E[Y|X, Z] --
    so the opt-out run says "not efficient for the model", not "wrong".
    The default run projects it with the existing conditional IR."""
    spec = _ci_spec({"kind": "mean", "of": "Y"}, XZY_ORDER, XZY_FACTORS)
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True,
            project_onto_tangent=project_candidate)
    assert r.tangent.projection_laws == "OK", r.tangent.to_dict()
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    if project_candidate:
        assert r.tangent.membership == "IN_TANGENT"
        assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
        assert r.projection.ok and r.contract_binding["projected"]
        assert r.tangent.status == "TANGENT_UNVERIFIED"
    else:
        assert r.tangent.membership == "NOT_IN_TANGENT"
        assert r.verdict == Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL


def test_pipeline_mean_of_the_markov_reward_is_efficient(tmp_path):
    """E[Y] for Z → X → Y with Y ⟂ Z | X: Y − E[Y] = (Y − E[Y|X]) + (E[Y|X] −
    E[Y|Z]) + (E[Y|Z] − E[Y]) lies in B(Y | X) ⊕ B(X | Z) ⊕ B(Z)."""
    spec = _ci_spec({"kind": "mean", "of": "Y"}, ("Z", "X", "Y"),
                    (Factor("Z", ()), Factor("X", ("Z",)), Factor("Y", ("X",))))
    r = run(spec, artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert r.tangent.projection_laws == "OK", r.tangent.to_dict()
    assert r.numerical.status == "PASS", r.numerical.to_dict()
    assert r.tangent.membership == "IN_TANGENT", r.tangent.to_dict()
