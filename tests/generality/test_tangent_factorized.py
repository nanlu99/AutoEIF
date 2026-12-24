"""Finite-law tangent contracts outside the benchmark corpora."""
from fractions import Fraction as F
from itertools import product

import pytest

from autoeif.ir import Add, CondExp, Const, Mul, Obs
from autoeif.model_compiler import Factor, LawOutsideModelError, compile_factorized
from autoeif.numeric import DiscreteLaw, eval_ir, verify_candidate
from autoeif.project_symbolic import project_symbolic
from autoeif.projection import inner, orthogonal_basis, tangent_diagnostics
from autoeif.spec import ProblemSpec
from autoeif.tangent_space import FullTangent
from autoeif.tangent_verify import verify_tangent


def _law(names, parents):
    """Independent direct product of nonconstant conditional binary tables."""
    support = tuple(product((F(-1), F(2)), repeat=len(names)))
    probs = []
    for pt in support:
        p = F(1)
        for j, pa in enumerate(parents):
            q = F(2 + sum(pt[k] == 2 for k in pa), 5 + len(pa))
            p *= q if pt[j] == 2 else 1 - q
        probs.append(p)
    return DiscreteLaw(names, support, tuple(probs), "independent-table-builder")


def _oracle_scores(law, factors):
    """One-factor tilt scores by mass sums, independent of the compiler."""
    out = []
    for factor in factors:
        if factor.status == "known":
            continue
        vi = law.coords.index(factor.of)
        pi = [law.coords.index(c) for c in factor.given]
        for cell in {tuple(pt[k] for k in pi) for pt in law.support}:
            hit = [tuple(pt[k] for k in pi) == cell for pt in law.support]
            mass = sum(p for p, yes in zip(law.probs, hit) if yes)
            q = sum(p for pt, p, yes in zip(law.support, law.probs, hit)
                    if yes and pt[vi] == 2) / mass
            out.append([F(yes) * (F(pt[vi] == 2) - q)
                        for pt, yes in zip(law.support, hit)])
    return out


def _oracle_projection(law, values, scores):
    # Independent exact normal equations, without the production Gram solver.
    import sympy as sp

    if not scores:
        return [F(0)] * len(values)
    matrix = sp.Matrix([[inner(law, a, b) for b in scores] for a in scores])
    rhs = sp.Matrix([inner(law, values, a) for a in scores])
    coeff = list(matrix.inv() * rhs)
    return [sum(F(c) * score[k] for c, score in zip(coeff, scores))
            for k in range(len(values))]


@pytest.mark.parametrize("parents,known", [
    (((), (0,)), (0,)),
    (((), (0,), (0, 1)), (1,)),
    (((), (), (0, 1)), ()),
    (((), (0,), (0,), (1, 2)), (2,)),
    (((), (), (0,), (0, 1), (2, 3)), (1,)),
])
def test_chain_and_dag_projection_matches_independent_factor_tilts(parents, known):
    names = tuple(f"coordinate_{j}" for j in range(len(parents)))
    factors = tuple(Factor(c, tuple(names[k] for k in parents[j]),
                           "known" if j in known else "unrestricted")
                    for j, c in enumerate(names))
    tangent = compile_factorized(names, factors, declared_independence=True)
    law = _law(names, parents)
    values = [pt[0] * pt[-1] + sum(x * x for x in pt) for pt in law.support]
    expected = _oracle_projection(law, values, _oracle_scores(law, factors))
    projected = tangent.project(law, values)
    assert projected == expected
    assert tangent.project(law, projected) == projected
    basis = tangent.score_directions(law)
    assert len(basis) == len(orthogonal_basis(law, _oracle_scores(law, factors)))
    for _, score in basis:
        assert inner(law, [F(1)] * len(values), score) == 0
        assert tangent.project(law, score) == score
        assert inner(law, projected, score) == inner(law, values, score)
        # A one-block affine tilt must remain in the declared model.
        assert tangent.in_model(law.tilted(score, F(1, 100)))
    symbolic = project_symbolic(tangent, Mul((Obs(names[0]), Obs(names[-1]))))
    assert symbolic.ok
    h = [pt[0] * pt[-1] for pt in law.support]
    cache = {}
    evaluated = [eval_ir(symbolic.node, dict(zip(names, pt)), law, cache=cache)
                 for pt in law.support]
    assert evaluated == tangent.project(law, h)
    assert tangent.verify_orthogonality(law).ok


@pytest.mark.parametrize("size,names", [(6, ("context", "response")),
                                        (8, ("stratum", "measurement"))])
def test_falsifier_rejects_error_in_parent_cells_beyond_the_first_five(size, names):
    root, outcome = names
    law = DiscreteLaw(names, tuple(product((F(0), F(1)), map(F, range(size)))),
                      (F(1, 2 * size),) * (2 * size), "late-parent-cell")
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": outcome},
        "model": {"kind": "factorized", "observation": list(names), "factors": [
            {"of": root, "given": [], "status": "known"},
            {"of": outcome, "given": [root], "status": "unrestricted"}]}})
    spec.validate()
    tangent = spec.model.tangent
    phi = Add((Obs(outcome), Mul((Const(F(-1)), CondExp(Obs(outcome), (root,))))))
    mutant = Mul((Obs(root), phi))
    vec = [pt[0] * (pt[1] - F(size - 1, 2)) for pt in law.support]
    projector = tangent.block_projections[outcome]
    for k in range(5):
        indicator = [F(j == k) for j in range(len(law.support))]
        assert inner(law, vec, projector(law, indicator)) == 0
    assert len(tangent.score_directions(law)) == 2 * (size - 1)
    assert verify_candidate(spec, phi, laws=[law]).status == "PASS"
    bad = verify_candidate(spec, Add((phi, mutant)), laws=[law])
    assert bad.status == "FAIL", bad.to_dict()
    assert bad.n_directions == 2 * (size - 1)


@pytest.mark.parametrize("dimension", [4, 5])
def test_parametric_factor_scores_cover_more_than_three_dimensions(dimension):
    names = ("calibration", "reading")
    factors = (Factor(names[0], (), "known"), Factor(
        names[1], (names[0],), "parametric",
        tuple((f"power_{j}", ((names[1], j),)) for j in range(1, dimension + 1))))
    tangent = compile_factorized(names, factors)
    support = tuple(product((F(0), F(1)), map(F, range(dimension + 2))))
    law = DiscreteLaw(names, support, (F(1, len(support)),) * len(support), "power-span")
    directions = tangent.score_directions(law)
    assert len(directions) == dimension
    scores = [s for _, s in tangent.model_tangent_scores(law)]
    assert len(orthogonal_basis(law, [s for _, s in directions] + scores)) == dimension


@pytest.mark.parametrize("parents", [((), (), (0, 1)), ((), (0,), (0,), (1, 2))])
def test_off_model_laws_refused_and_nonparametric_if_not_efficient(parents):
    names = tuple(f"v{j}" for j in range(len(parents)))
    factors = tuple(Factor(c, tuple(names[k] for k in parents[j]))
                    for j, c in enumerate(names))
    tangent = compile_factorized(names, factors, declared_independence=True)
    law = _law(names, parents)
    of, omitted, _ = tangent.independences[0]
    i, j = names.index(of), names.index(omitted[0])
    values = [pt[i] * pt[j] for pt in law.support]
    centred = FullTangent().project(law, values)
    assert tangent.project(law, centred) != centred
    probs = list(law.probs)
    delta = min(probs) / 2
    probs[0] += delta
    probs[-1] -= delta
    bad = DiscreteLaw(names, law.support, tuple(probs), "off-model")
    assert tangent.law_violations(bad)
    for operation in (tangent.project, tangent.score_directions):
        with pytest.raises(LawOutsideModelError):
            operation(bad, values) if operation == tangent.project else operation(bad)


@pytest.mark.parametrize("size", [10, 12])
def test_geometry_detects_mutation_invisible_to_prefix_and_coordinate_probes(size):
    law = DiscreteLaw(("u",), tuple((F(j),) for j in range(size)),
                      (F(1, size),) * size, "tail-mutation")
    h = [F(0)] * (size - 4) + [F(-1), F(3), F(-3), F(1)]

    class WrongProjection:
        def project(self, law, values):
            centred = FullTangent().project(law, values)
            c = inner(law, h, values) / inner(law, h, h)
            return [a + c * b for a, b in zip(centred, h)]

    assert all(inner(law, h, [pt[0] ** k for pt in law.support]) == 0
               for k in range(3))
    diag = tangent_diagnostics(WrongProjection(), law)
    assert diag.checked and not diag.ok
    assert not diag.idempotent


@pytest.mark.parametrize("large_first", [False, True])
def test_large_support_geometry_is_not_reported_as_complete(large_first):
    law = DiscreteLaw(("value",), tuple((F(j),) for j in range(33)),
                      (F(1, 33),) * 33, "over-geometry-limit")
    diag = tangent_diagnostics(FullTangent(), law)
    assert not diag.checked and not diag.ok
    assert "only probes" in diag.reason
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "value"},
                                  "model": {"kind": "nonparametric",
                                            "observation": ["value"]}})
    small = DiscreteLaw(("value",), ((F(0),), (F(1),)), (F(1, 2), F(1, 2)), "small")
    result = verify_tangent(spec, laws=[law, small] if large_first else [small, law])
    assert result.projection_laws == "NOT_CHECKED"
    assert result.warnings
