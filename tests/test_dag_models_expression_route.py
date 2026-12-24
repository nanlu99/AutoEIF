"""Declared conditional-independence (DAG) models on the typed expression route.

Positive controls are synthetic and appear in no benchmark corpus:

* P1, a product model ``O = (W, A)`` with ``W ⟂ A`` on ternary supports and
  ``Ψ = E[AW]``;
* P2, a three-state Markov chain ``X1 → X2 → X3`` and ``Ψ = P(X1 = 0, X3 = 2)``,
  written as ``E[1{X1=0}·1{X3=2}]`` with the indicators as Lagrange polynomials on
  the declared ternary support (exact on every law used here).

Every expected efficient influence function is computed HERE, by direct finite
sums over the law (and, for P2, independently again by an exact Gram solve on
the scores of one-factor tilts). Nothing in ``src`` sees these formulas; the
pipeline must reach them from the declared model alone.

The negative controls pin what the route does and does not claim: the
complete-basis efficiency record is REPORT-ONLY, so a candidate it refutes keeps
its existing verdict (recorded explicitly below).
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest

from autoeif import pipeline
from autoeif.formal.routes import declared_dag_reason, select_route, unsupported_reason
from autoeif.ir import Add, CondExp, Const, Expectation, Mul, Obs
from autoeif.model_compiler import (
    Factor,
    FactorizedTangent,
    LawOutsideModelError,
    compile_factorized,
)
from autoeif.numeric import DiscreteLaw, eval_ir, restricted_model_efficiency
from autoeif.project_symbolic import project_symbolic
from autoeif.spec import ModelSpec, ProblemSpec, SpecError

F = Fraction
VERIFIED = (pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, pipeline.Verdict.FORMALLY_VERIFIED)


# ---------------------------------------------------------------------------
# Independent finite-sum helpers (no autoeif.projection, no compiler)
# ---------------------------------------------------------------------------
def _dot(law, a, b):
    return sum((p * x * y for p, x, y in zip(law.probs, a, b)), F(0))


def _cond(law, values, given):
    """E[values | given] at every support point, by direct cell sums."""
    idx = [law.coords.index(c) for c in given]
    num, den = {}, {}
    for pt, p, v in zip(law.support, law.probs, values):
        key = tuple(pt[i] for i in idx)
        num[key] = num.get(key, F(0)) + p * v
        den[key] = den.get(key, F(0)) + p
    return [num[k] / den[k] for k in (tuple(pt[i] for i in idx) for pt in law.support)]


def _tilt_scores(law, factors):
    """Scores 1{pa=u}(1{v=x} - P(v=x | pa=u)) of one-factor tilts, by mass sums."""
    out = []
    for of, given in factors:
        vi = law.coords.index(of)
        pidx = [law.coords.index(c) for c in given]
        cells = sorted({tuple(pt[i] for i in pidx) for pt in law.support})
        for u in cells:
            inside = [tuple(pt[i] for i in pidx) == u for pt in law.support]
            mass = sum((p for p, hit in zip(law.probs, inside) if hit), F(0))
            for x in sorted({pt[vi] for pt in law.support}):
                joint = sum((p for pt, p, hit in zip(law.support, law.probs, inside)
                             if hit and pt[vi] == x), F(0))
                out.append([F(hit) * (F(pt[vi] == x) - joint / mass)
                            for pt, hit in zip(law.support, inside)])
    return out


def _orthogonalise(law, vectors):
    """Exact Gram-Schmidt in L2(law); dependent vectors are dropped."""
    basis = []
    for v in vectors:
        r = list(v)
        for b in basis:
            c = _dot(law, r, b) / _dot(law, b, b)
            r = [x - c * y for x, y in zip(r, b)]
        if _dot(law, r, r):
            basis.append(r)
    return basis


def _gram_projection(law, values, scores):
    basis = _orthogonalise(law, scores)
    out = [F(0)] * len(values)
    for b in basis:
        c = _dot(law, values, b) / _dot(law, b, b)
        out = [x + c * y for x, y in zip(out, b)]
    return out


def _values(node, law, psi):
    memo: dict = {}
    return [eval_ir(node, dict(zip(law.coords, pt)), law, params={"psi_plug": psi}, cache=memo)
            for pt in law.support]


def _interpolant(law, values):
    """An IR polynomial equal to ``values`` on the law's grid (Lagrange)."""
    levels = {c: sorted({pt[i] for pt in law.support}) for i, c in enumerate(law.coords)}
    terms = []
    for pt, v in zip(law.support, values):
        if v == 0:
            continue
        factors = [Const(v)]
        for c, x in zip(law.coords, pt):
            for u in levels[c]:
                if u != x:
                    factors += [Add((Obs(c), Const(-u))), Const(1 / (x - u))]
        terms.append(Mul(tuple(factors)))
    return terms[0] if len(terms) == 1 else Add(tuple(terms))


# ---------------------------------------------------------------------------
# P1: product model W ⟂ A, Ψ = E[AW]
# ---------------------------------------------------------------------------
W_VALUES = (F(-1), F(0), F(2))
A_VALUES = (F(0), F(1), F(3))
P1_FACTORS = (("W", ()), ("A", ()))


def _coord(name):
    return {"op": "coord", "name": name}


def _p1_input(structured=None, factors=None, declared=True):
    model = {"kind": "factorized", "observation": ["W", "A"],
             "factors": factors or [{"of": "W", "given": [], "status": "unrestricted"},
                                    {"of": "A", "given": [], "status": "unrestricted"}]}
    if declared:
        model["conditional_independence"] = "declared"
    if structured is not None:
        model["structured_assumptions"] = structured
    return {"estimand": {"kind": "expression", "program": {
                "version": 1, "definitions": {},
                "body": {"op": "expectation", "law": "P", "over": ["W", "A"],
                         "body": {"op": "mul", "args": [_coord("A"), _coord("W")]}}}},
            "model": model}


def _p1_spec():
    spec = ProblemSpec.from_dict(_p1_input())
    spec.validate()
    return spec


def _product_law(pw, pa, label):
    support = tuple(product(W_VALUES, A_VALUES))
    probs = tuple(pw[i] * pa[j] for i in range(3) for j in range(3))
    return DiscreteLaw(("W", "A"), support, probs, label)


P1_LAWS = (
    _product_law((F(1, 6), F(1, 3), F(1, 2)), (F(2, 5), F(1, 5), F(2, 5)), "p1-product-0"),
    _product_law((F(1, 2), F(1, 4), F(1, 4)), (F(1, 7), F(2, 7), F(4, 7)), "p1-product-1"),
)


def _dependent_law():
    support = tuple(product(W_VALUES, A_VALUES))
    weights = [F(2 + k * k) for k in range(len(support))]
    return DiscreteLaw(("W", "A"), support, tuple(w / sum(weights) for w in weights),
                       "p1-dependent")


def _p1_oracle(law):
    ew = sum((p * w for (w, _a), p in zip(law.support, law.probs)), F(0))
    ea = sum((p * a for (_w, a), p in zip(law.support, law.probs)), F(0))
    psi = sum((p * w * a for (w, a), p in zip(law.support, law.probs)), F(0))
    return psi, [w * ea + a * ew - 2 * psi for (w, a) in law.support]


def _run(spec, laws, tmp_path, **options):
    return pipeline.run(spec, laws=list(laws), artifact_dir=tmp_path,
                        skip_formal=True, skip_continuous=True, **options)


def test_p1_product_model_projects_to_the_oracle_eif(tmp_path):
    spec = _p1_spec()
    assert spec.model.tangent.declares_independence
    result = _run(spec, P1_LAWS, tmp_path)
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, result.to_dict()
    assert result.contract_binding["projected"] and result.projection.ok
    assert result.numerical.status == "PASS", result.numerical.to_dict()
    assert result.tangent.membership == "IN_TANGENT", result.tangent.to_dict()
    for law in P1_LAWS:
        psi, eif = _p1_oracle(law)
        assert _values(result.candidate_node, law, psi) == eif
        raw = [w * a - psi for (w, a) in law.support]
        assert eif != raw, "the product restriction must change the influence function"
        assert _gram_projection(law, raw, _tilt_scores(law, P1_FACTORS)) == eif
    scope = result.tangent.tangent_scope
    assert scope["tangent"] == "declared_dag" and scope["connection"] == "DECLARED"
    assert scope["status"] == "TANGENT_UNVERIFIED" and scope["full_model_claim"] is False
    assert "not a full-model" in scope["claim"]
    assert result.to_dict()["tangent_verification"]["tangent_scope"] == scope
    eff = result.numerical.restricted_model_efficiency
    assert eff["status"] == "PASS", eff
    assert eff["verdict_input"] is False and eff["reference_is_candidate"] is False
    assert eff["ii_difference_orthogonal_to_tangent"] is True
    assert eff["iii_derivative_identity_complete_basis"] is True
    assert eff["projection_geometry_ok"] is True
    assert eff["laws"] == [law.label for law in P1_LAWS]
    for entry in eff["per_law"]:
        assert entry["basis_dimension"] == 4 and entry["iii_directions"] == 4
        geometry = entry["projection_geometry"]
        assert geometry["ok"] and geometry["range_rank"] == geometry["model_tangent_rank"] == 4
    assert "restricted_model_efficiency" in result.to_dict()["numerical_verification"]


def test_p1_nonparametric_if_without_projection_is_not_efficient(tmp_path):
    result = _run(_p1_spec(), P1_LAWS, tmp_path, project_onto_tangent=False)
    assert result.verdict == pipeline.Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL, result.to_dict()
    assert result.numerical.status == "PASS"
    assert result.tangent.membership == "NOT_IN_TANGENT"
    eff = result.numerical.restricted_model_efficiency
    # IF_np represents the derivative on T, so (ii)/(iii) hold; only membership fails.
    assert eff["reference_is_candidate"] is True
    assert eff["ii_difference_orthogonal_to_tangent"] is True
    assert eff["iii_derivative_identity_complete_basis"] is True


def test_off_model_laws_are_refused_never_passed(tmp_path):
    dependent = _dependent_law()
    spec = _p1_spec()
    assert spec.model.tangent.law_violations(dependent)
    only = _run(spec, [dependent], tmp_path / "only")
    assert only.verdict not in VERIFIED, only.to_dict()
    assert only.numerical.status == "ERROR"
    assert "outside the declared model" in only.numerical.reason
    (refusal,) = only.numerical.model_law_refusals
    assert refusal["law"] == "p1-dependent" and refusal["exception"] == "LawOutsideModelError"
    assert only.to_dict()["numerical_verification"]["model_law_refusals"]
    # The off-model law is refused, so membership cannot be checked on it; a
    # skipped law never yields IN_TANGENT.
    assert only.tangent.membership == "NOT_CHECKED", only.tangent.to_dict()
    mixed = _run(spec, [P1_LAWS[0], dependent], tmp_path / "mixed")
    assert mixed.numerical.status == "PASS", mixed.numerical.to_dict()
    assert mixed.numerical.laws == (P1_LAWS[0].label,)
    assert [r["law"] for r in mixed.numerical.model_law_refusals] == ["p1-dependent"]
    assert any("p1-dependent" in w and "refused" in w for w in mixed.numerical.warnings)
    eff = mixed.numerical.restricted_model_efficiency
    assert eff["laws"] == [P1_LAWS[0].label]
    assert [r["law"] for r in eff["law_refusals"]] == ["p1-dependent"]


# ---------------------------------------------------------------------------
# P2: Markov chain X1 → X2 → X3, Ψ = P(X1 = 0, X3 = 2)
# ---------------------------------------------------------------------------
X_VALUES = (F(0), F(1), F(2))
P2_FACTORS = (("X1", ()), ("X2", ("X1",)), ("X3", ("X2",)))


def _const(value):
    return {"op": "const", "value": str(value)}


def _lagrange(name, level):
    """1{name = level} on {0, 1, 2} as a TargetProgram polynomial."""
    others = [u for u in (0, 1, 2) if u != level]
    scale = F(1)
    for u in others:
        scale /= (level - u)
    args = [{"op": "sub", "args": [_coord(name), _const(u)]} for u in others]
    return {"op": "mul", "args": [_const(scale), *args]}


def _p2_input():
    indicator = {"op": "mul", "args": [_lagrange("X1", 0), _lagrange("X3", 2)]}
    return {"estimand": {"kind": "expression", "program": {
                "version": 1, "definitions": {},
                "body": {"op": "expectation", "law": "P", "over": ["X1", "X3"],
                         "body": indicator}}},
            "model": {"kind": "factorized", "observation": ["X1", "X2", "X3"],
                      "conditional_independence": "declared",
                      "factors": [{"of": "X1", "given": [], "status": "unrestricted"},
                                  {"of": "X2", "given": ["X1"], "status": "unrestricted"},
                                  {"of": "X3", "given": ["X2"], "status": "unrestricted"}]}}


def _p2_spec():
    spec = ProblemSpec.from_dict(_p2_input())
    spec.validate()
    return spec


def _markov_law(p1, k12, k23, label):
    support = tuple(product(X_VALUES, X_VALUES, X_VALUES))
    probs = tuple(p1[int(a)] * k12[int(a)][int(b)] * k23[int(b)][int(c)]
                  for a, b, c in support)
    return DiscreteLaw(("X1", "X2", "X3"), support, probs, label)


P2_LAWS = (
    _markov_law((F(1, 2), F(1, 3), F(1, 6)),
                ((F(1, 2), F(1, 4), F(1, 4)), (F(1, 5), F(2, 5), F(2, 5)),
                 (F(1, 3), F(1, 3), F(1, 3))),
                ((F(3, 5), F(1, 5), F(1, 5)), (F(1, 4), F(1, 4), F(1, 2)),
                 (F(1, 6), F(1, 2), F(1, 3))), "p2-markov-0"),
    _markov_law((F(1, 4), F(1, 4), F(1, 2)),
                ((F(2, 3), F(1, 6), F(1, 6)), (F(1, 7), F(2, 7), F(4, 7)),
                 (F(1, 2), F(1, 4), F(1, 4))),
                ((F(1, 3), F(1, 3), F(1, 3)), (F(1, 5), F(3, 5), F(1, 5)),
                 (F(1, 8), F(3, 8), F(1, 2))), "p2-markov-1"),
)


def _p2_oracle(law):
    h = [F(x1 == 0 and x3 == 2) for x1, _x2, x3 in law.support]
    psi = _dot(law, h, [F(1)] * len(h))
    e1, e12, e2, e23 = (_cond(law, h, g) for g in (("X1",), ("X1", "X2"), ("X2",),
                                                   ("X2", "X3")))
    eif = [(a - psi) + (b - a) + (d - c) for a, b, c, d in zip(e1, e12, e2, e23)]
    return psi, h, eif


def test_p2_markov_chain_projects_to_the_three_block_oracle(tmp_path):
    spec = _p2_spec()
    assert spec.model.tangent.independences == (("X3", ("X1",), ("X2",)),)
    result = _run(spec, P2_LAWS, tmp_path)
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, result.to_dict()
    assert result.projection.ok and result.contract_binding["projected"]
    assert result.tangent.membership == "IN_TANGENT"
    for law in P2_LAWS:
        psi, h, eif = _p2_oracle(law)
        raw = [x - psi for x in h]
        # Two independent oracles agree: the block sum and the tilt-score Gram solve.
        assert _gram_projection(law, raw, _tilt_scores(law, P2_FACTORS)) == eif
        assert eif != raw
        assert _values(result.candidate_node, law, psi) == eif
    eff = result.numerical.restricted_model_efficiency
    assert eff["status"] == "PASS", eff
    for entry in eff["per_law"]:
        assert entry["basis_dimension"] == 14 and entry["iii_directions"] == 14
        assert entry["projection_geometry"]["ok"], entry["projection_geometry"]


def test_p2_nonparametric_if_without_projection_is_not_efficient(tmp_path):
    result = _run(_p2_spec(), P2_LAWS, tmp_path, project_onto_tangent=False)
    assert result.verdict == pipeline.Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL, result.to_dict()
    assert result.numerical.status == "PASS"


def _truncated_probes(tangent, law):
    """Truncated probe directions (a few unit-vector projections per block), used as a control."""
    out = []
    for name, projector in tangent.block_projections.items():
        kept = []
        for k in range(min(len(law.support), 5)):
            probe = [F(j == k) for j in range(len(law.support))]
            s = projector(law, probe)
            ns = _dot(law, s, s)
            if ns == 0 or any(_dot(law, s, t) ** 2 == ns * _dot(law, t, t)
                              for t in kept):
                continue
            kept.append(s)
            out.append((f"{name}:e{k}", s))
            if len(kept) == 3:
                break
    return out


def _unsampled_tangent_direction(tangent, law):
    """A direction IN T, orthogonal to every truncated probe direction
    at ``law``, scaled so its largest basis pairing is 1."""
    ortho = _orthogonalise(law, [s for _name, s in _truncated_probes(tangent, law)])
    basis = [b for _name, b in tangent.tangent_basis(law)]
    for b in basis:
        r = list(b)
        for q in ortho:
            c = _dot(law, r, q) / _dot(law, q, q)
            r = [x - c * y for x, y in zip(r, q)]
        if _dot(law, r, r):
            scale = max(abs(_dot(law, r, v)) for v in basis)
            return [x / scale for x in r]
    raise AssertionError("every tangent direction is sampled; the control needs a larger T")


def test_mutant_orthogonal_to_truncated_probes_is_refuted_by_the_ordinary_falsifier(tmp_path):
    spec, law = _p2_spec(), P2_LAWS[0]
    good = _run(spec, [law], tmp_path / "good")
    assert good.numerical.restricted_model_efficiency["status"] == "PASS"
    # Control: a PASS record adds no restricted-efficiency warning.
    assert not any(w.startswith("restricted-model efficiency:") for w in good.numerical.warnings)
    tangent = spec.model.tangent
    r = _unsampled_tangent_direction(tangent, law)
    assert tangent.project(law, r) == r, "the perturbation lies in T"
    assert all(_dot(law, r, s) == 0 for _n, s in _truncated_probes(tangent, law))
    assert any(_dot(law, r, s) != 0 for _n, s in tangent.score_directions(law))
    mutant = Add((good.candidate_node, _interpolant(law, r)))
    psi = _p2_oracle(law)[0]
    assert _values(mutant, law, psi) == [a + b for a, b in
                                         zip(_values(good.candidate_node, law, psi), r)]
    bad = _run(spec, [law], tmp_path / "bad", candidate_override=mutant)
    # Membership alone is insufficient; the complete score basis refutes it.
    # The mutant is interpolated at this one law only; membership is also judged on
    # the default laws, where it is NOT_IN_TANGENT.
    assert bad.tangent.membership == "NOT_IN_TANGENT", bad.tangent.to_dict()
    assert bad.numerical.status == "FAIL", bad.numerical.to_dict()
    eff = bad.numerical.restricted_model_efficiency
    assert eff["status"] == "FAIL", eff
    assert eff["ii_difference_orthogonal_to_tangent"] is False
    assert eff["iii_derivative_identity_complete_basis"] is False
    assert eff["projection_geometry_ok"] is True
    # The supplementary record remains report-only; ordinary falsification
    # sees the wrong tangent component hidden from the truncated probes.
    assert bad.verdict == pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED
    # The supplementary FAIL reaches readers with the actual ordinary status.
    warned = [w for w in bad.numerical.warnings if w.startswith("restricted-model efficiency:")]
    assert len(warned) == 1, bad.numerical.warnings
    assert "complete-basis check" in warned[0] and "returned FAIL" in warned[0]
    assert "status FAIL" in warned[0] and "report-only" in warned[0]
    assert "sampled directions only" not in warned[0]
    assert warned[0] in bad.numerical.to_dict()["warnings"]
    from autoeif.report import to_markdown

    assert f"  - {warned[0]}" in to_markdown(bad)


# ---------------------------------------------------------------------------
# Mutations of the projection IR and of the compiled tangent
# ---------------------------------------------------------------------------
def _p2_tangent():
    return compile_factorized(("X1", "X2", "X3"), tuple(Factor(of, given)
                                                         for of, given in P2_FACTORS),
                              declared_independence=True)


def _p2_candidate_ir():
    # 1{X1 = 0} · 1{X3 = 2} on the ternary grid: (X1-1)(X1-2)/2 · X3(X3-1)/2.
    g = Mul((Const(F(1, 4)), Add((Obs("X1"), Const(-1))), Add((Obs("X1"), Const(-2))),
             Obs("X3"), Add((Obs("X3"), Const(-1)))))
    return Add((g, Mul((Const(F(-1)), Expectation(g)))))


def _membership_or_ii_detects(tangent, law, values, reference):
    in_t = tangent.project(law, values) == values
    diff = [a - b for a, b in zip(values, reference)]
    ii = all(_dot(law, diff, b) == 0 for _n, b in tangent.tangent_basis(law))
    return not (in_t and ii)


def test_projection_ir_mutations_are_detected_by_membership_or_complete_basis():
    tangent, law = _p2_tangent(), P2_LAWS[0]
    candidate = _p2_candidate_ir()
    proj = project_symbolic(tangent, candidate)
    assert proj.ok and len(proj.block_nodes) == 3
    reference = _values(candidate, law, F(0))
    good = _values(proj.node, law, F(0))
    assert good == _p2_oracle(law)[2]
    assert not _membership_or_ii_detects(tangent, law, good, reference)
    dropped = Add(proj.block_nodes[:2])
    swapped_block = Add((CondExp(candidate, ("X1", "X3")),
                         Mul((Const(F(-1)), CondExp(candidate, ("X2",))))))
    swapped = Add((proj.block_nodes[0], proj.block_nodes[1], swapped_block))
    for mutant in (dropped, swapped):
        values = _values(mutant, law, F(0))
        assert values != good
        assert _membership_or_ii_detects(tangent, law, values, reference)


class _DroppedBlock(FactorizedTangent):
    @property
    def block_projections(self):
        out = dict(super().block_projections)
        out.pop("X2")
        return out


class _SwappedGiven(FactorizedTangent):
    def _block_sets(self, j):
        if self.factors[j].of == "X3":
            return ("X1", "X3"), ("X1",)
        return super()._block_sets(j)


def _rebuild(cls, tangent):
    return cls(factors=tangent.factors, order=tangent.order, status=tangent.status,
               independences=tangent.independences)


def test_verify_orthogonality_accepts_the_compiled_dag_and_chain():
    for law in P2_LAWS:
        geometry = _p2_tangent().verify_orthogonality(law)
        assert geometry.ok, geometry.to_dict()
        assert geometry.range_rank == geometry.model_tangent_rank == geometry.joint_rank == 14
    chain = compile_factorized(("X1", "X2", "X3"), (
        Factor("X1", ()), Factor("X2", ("X1",), "known"), Factor("X3", ("X1", "X2"))))
    geometry = chain.verify_orthogonality(P2_LAWS[1])
    assert geometry.ok and geometry.range_rank == 2 + 18
    assert geometry.to_dict()["blocks"] == ["X1", "X3"]


def test_verify_orthogonality_detects_a_dropped_block_and_a_swapped_given_set():
    law = P2_LAWS[0]
    dropped = _rebuild(_DroppedBlock, _p2_tangent()).verify_orthogonality(law)
    # Still an orthogonal projection -- the probes cannot see it -- onto too little.
    assert dropped.idempotent and dropped.self_adjoint and dropped.residual_orthogonal
    assert not dropped.range_equals_model_tangent and not dropped.ok
    assert dropped.range_rank == 8 and dropped.model_tangent_rank == 14
    swapped = _rebuild(_SwappedGiven, _p2_tangent()).verify_orthogonality(law)
    assert not swapped.ok
    assert not (swapped.range_equals_model_tangent and swapped.blocks_orthogonal
                and swapped.self_adjoint and swapped.idempotent)


def test_verify_orthogonality_refuses_a_law_outside_the_model():
    tangent = compile_factorized(("W", "A"), (Factor("W", ()), Factor("A", ())),
                                 declared_independence=True)
    with pytest.raises(LawOutsideModelError):
        tangent.verify_orthogonality(_dependent_law())
    with pytest.raises(LawOutsideModelError):
        tangent.model_tangent_scores(_dependent_law())


def test_efficiency_record_is_not_checked_for_full_tangents():
    spec = ProblemSpec.from_dict({**_p1_input(), "model": {
        "kind": "nonparametric", "observation": ["W", "A"]}})
    spec.validate()
    record = restricted_model_efficiency(spec, Obs("W"), Obs("W"), laws=P1_LAWS)
    assert record["status"] == "NOT_CHECKED" and "L²₀" in record["reason"]


# ---------------------------------------------------------------------------
# Admission, formal reason and the structured-CI gap
# ---------------------------------------------------------------------------
def test_dag_expression_admission_keeps_other_refusals():
    _p1_spec()
    _p2_spec()
    data = _p1_input()
    data["model"]["factors"][1]["status"] = "parametric"
    data["model"]["factors"][1]["generators"] = [{"name": "s", "monomial": {"A": 1}}]
    with pytest.raises(SpecError, match="a 'parametric' factor is not supported"):
        ProblemSpec.from_dict(data).validate()
    with pytest.raises(SpecError, match="preceding coordinates"):
        ProblemSpec.from_dict(_p1_input(declared=False)).validate()


def test_formal_layer_reports_dag_tangents_as_unsupported_with_a_reason():
    spec = _p2_spec()
    node = _p2_candidate_ir()
    assert select_route(spec, node) is None
    reason = unsupported_reason(spec, node)
    assert reason.startswith("declared conditional-independence (DAG) tangent")
    assert "X3 ⟂ X1 | X2" in reason and "TANGENT_UNVERIFIED" in reason
    assert "retained_chain_projection_geometry: only a full conditioning chain" in reason
    chain = ProblemSpec.from_dict({**_p2_input(), "model": {
        "kind": "factorized", "observation": ["X1", "X2", "X3"],
        "factors": [{"of": "X1", "given": [], "status": "unrestricted"},
                    {"of": "X2", "given": ["X1"], "status": "known"},
                    {"of": "X3", "given": ["X1", "X2"], "status": "unrestricted"}]}})
    chain.validate()
    assert declared_dag_reason(chain) == ""


@pytest.mark.parametrize("entry", [
    {"kind": "conditional_independence", "left": ["A"], "right": ["W"]},
    {"kind": "conditional_independence", "left": ["W"], "right": ["A"]},
])
def test_an_implied_conditional_independence_is_accepted(entry):
    spec = ProblemSpec.from_dict(_p1_input(structured=[entry]))
    spec.validate()
    assert spec.model.structured_assumptions[0].kind == "conditional_independence"


def test_implied_independence_in_a_markov_chain_and_mdp_is_accepted():
    data = _p2_input()
    data["model"]["structured_assumptions"] = [
        {"kind": "conditional_independence", "left": ["X3"], "right": ["X1"],
         "given": ["X2"]}]
    ProblemSpec.from_dict(data).validate()
    ModelSpec.from_dict({"kind": "mdp", "observation": ["S0", "A0", "S1", "A1", "R"],
                         "structured_assumptions": [
                             {"kind": "conditional_independence", "left": ["R"],
                              "right": ["S0", "A0"], "given": ["S1", "A1"]}]})


@pytest.mark.parametrize("model, entry, match", [
    # contradictory: the factors make A depend on W
    ({"factors": [{"of": "W", "given": []}, {"of": "A", "given": ["W"]}]},
     {"kind": "conditional_independence", "left": ["A"], "right": ["W"]}, "does not imply"),
    # a Markov chain does not make X3 independent of X1 marginally
    ("p2", {"kind": "conditional_independence", "left": ["X3"], "right": ["X1"]},
     "does not imply"),
    # implied only by an undeclared strict-subset factorisation
    ({"declared": False},
     {"kind": "conditional_independence", "left": ["A"], "right": ["W"]},
     "requires model.conditional_independence"),
    # malformed: overlapping left/right, undeclared coordinate
    ({}, {"kind": "conditional_independence", "left": ["W"], "right": ["W"]}, "both as"),
    ({}, {"kind": "conditional_independence", "left": ["Z"], "right": ["W"]},
     "not among model.observation"),
])
def test_a_conditional_independence_the_factors_do_not_imply_is_refused(model, entry, match):
    if model == "p2":
        data = _p2_input()
        data["model"]["structured_assumptions"] = [entry]
    else:
        factors = model.get("factors")
        data = _p1_input(structured=[entry], declared=model.get("declared", True),
                         factors=([{**f, "status": "unrestricted"} for f in factors]
                                  if factors else None))
    with pytest.raises(SpecError, match=match):
        ProblemSpec.from_dict(data).validate()


@pytest.mark.parametrize("model", [
    {"kind": "score_span", "observation": ["W", "A"], "generator": {"of": "W"}},
    {"kind": "nmdp", "observation": ["S0", "A0", "R"]},
    {"kind": "cox_proportional_hazards", "observation": ["T", "D", "Z"]},
])
def test_a_conditional_independence_no_parent_set_implies_is_refused(model):
    left, right = model["observation"][-1], model["observation"][0]
    entry = {"kind": "conditional_independence", "left": [left], "right": [right]}
    with pytest.raises(SpecError, match="does not imply|no factor parent sets"):
        ModelSpec.from_dict({**model, "structured_assumptions": [entry]})
