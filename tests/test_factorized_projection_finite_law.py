"""Factorized projection; exact finite-law evidence, never a proof.

The independent control builds scores of one-factor probability tilts directly
from cell masses and solves their Gram system by exact Gram--Schmidt. It never
calls a compiler block projector, conditional-expectation helper, or basis.
"""
from __future__ import annotations

import importlib
from fractions import Fraction
from itertools import product

import pytest

from autoeif.ir import Add, CondExp, Const, Expectation, Mul, Obs
from autoeif.model_compiler import Factor, LawOutsideModelError, compile_factorized
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.project_symbolic import SymbolicProjection, project_symbolic
from autoeif.projection import project
from autoeif.tangent_space import SpannedTangent

F = Fraction
ORDER = ("X", "A", "Y")


def _project(tangent, candidate):
    module = importlib.import_module("autoeif.project_symbolic")
    fn = getattr(module, "project_factorized", None)
    assert callable(fn), "missing explicit project_factorized entry point"
    return fn(tangent, candidate)


def _law(ci=False):
    support = tuple(product((F(0), F(1)), (F(0), F(1)), (F(-1), F(2))))
    if ci:
        probs = []
        for x, a, y in support:
            px = F(1, 3) if x else F(2, 3)
            pa = F(2, 5) if a else F(3, 5)
            py = F(3, 4) if x else F(1, 4)
            probs.append(px * pa * (py if y == 2 else 1 - py))
    else:
        weights = [F(2 + i * i) for i in range(len(support))]
        probs = [w / sum(weights) for w in weights]
    return DiscreteLaw(ORDER, support, tuple(probs), "CI" if ci else "chain")


def _tangent(statuses, ci=False):
    parents = ((), (), ("X",)) if ci else ((), ("X",), ("X", "A"))
    factors = tuple(Factor(c, pa, status) for c, pa, status
                    in zip(ORDER, parents, statuses))
    return compile_factorized(ORDER, factors, declared_independence=ci)


def _values(node, law):
    cache = {}
    return [eval_ir(node, dict(zip(law.coords, pt)), law, cache=cache)
            for pt in law.support]


def _dot(law, a, b):
    return sum((p * x * y for p, x, y in zip(law.probs, a, b)), F(0))


def _tilt_scores(tangent, law, include_known=False):
    """Scores 1{pa=u} (1{v=x} - P(v=x | pa=u)), by direct mass sums."""
    out = {}
    for factor in tangent.factors:
        if factor.status == "known" and not include_known:
            continue
        vi = law.coords.index(factor.of)
        indices = tuple(law.coords.index(c) for c in factor.given)
        cells = sorted({tuple(pt[i] for i in indices) for pt in law.support})
        values = sorted({pt[vi] for pt in law.support})
        scores = []
        for cell in cells:
            inside = [tuple(pt[i] for i in indices) == cell for pt in law.support]
            mass = sum((p for p, hit in zip(law.probs, inside) if hit), F(0))
            if not mass:
                continue
            for val in values:
                numerator = sum((p for pt, p, hit in zip(law.support, law.probs, inside)
                                 if hit and pt[vi] == val), F(0))
                prob = numerator / mass
                scores.append([F(hit) * (F(pt[vi] == val) - prob)
                               for pt, hit in zip(law.support, inside)])
        out[factor.of] = scores
    return out


def _gram_projection(law, values, scores):
    """Exact independent solve, including redundant generators."""
    basis = []
    for score in scores:
        remainder = list(score)
        for b in basis:
            coeff = _dot(law, remainder, b) / _dot(law, b, b)
            remainder = [x - coeff * y for x, y in zip(remainder, b)]
        if _dot(law, remainder, remainder):
            basis.append(remainder)
    result = [F(0)] * len(values)
    for b in basis:
        coeff = _dot(law, values, b) / _dot(law, b, b)
        result = [x + coeff * y for x, y in zip(result, b)]
    return result


def _candidate():
    # An uncentred input with a genuinely nested law-dependent conditional term.
    return Add((Const(F(3)), Mul((Obs("A"), Obs("Y"))),
                CondExp(Obs("Y"), ("X",))))


@pytest.mark.parametrize("statuses", tuple(product(("unrestricted", "known"), repeat=3)))
@pytest.mark.parametrize("ci", (False, True))
def test_symbolic_matches_numeric_and_independent_gram(statuses, ci):
    tangent, law, candidate = _tangent(statuses, ci), _law(ci), _candidate()
    assert tangent.in_model(law)
    result = _project(tangent, candidate)
    assert isinstance(result, SymbolicProjection)
    assert result.ok, result.reason
    raw, symbolic = _values(candidate, law), _values(result.node, law)
    assert symbolic == project(tangent, law, raw)
    blocks = _tilt_scores(tangent, law)
    scores = [score for block in blocks.values() for score in block]
    assert symbolic == _gram_projection(law, raw, scores)
    assert _gram_projection(law, symbolic, scores) == symbolic  # membership
    residual = [x - y for x, y in zip(raw, symbolic)]
    assert all(_dot(law, residual, score) == 0 for score in scores)
    assert _dot(law, symbolic, [F(1)] * len(symbolic)) == 0


def test_independent_control_detects_wrong_candidates():
    tangent, law = _tangent(("unrestricted", "known", "unrestricted")), _law()
    raw = _values(_candidate(), law)
    scores = [s for block in _tilt_scores(tangent, law).values() for s in block]
    good = _gram_projection(law, raw, scores)
    assert good != raw, "the control must distinguish a proper restriction"
    assert any(_dot(law, good, s) != 0 for s in scores)
    for bad in (raw, [-x for x in good], [2 * x for x in good]):
        residual = [x - y for x, y in zip(raw, bad)]
        assert bad != good
        assert (any(_dot(law, residual, s) != 0 for s in scores)
                or _gram_projection(law, bad, scores) != bad)


def test_retained_block_metadata_uses_compiler_sets_and_keeps_same_input():
    tangent = _tangent(("unrestricted", "known", "unrestricted"), ci=True)
    candidate = _candidate()
    result = _project(tangent, candidate)
    assert result.factor_blocks == (("X", ("X",), ()), ("Y", ("X", "Y"), ("X",)))
    assert result.dropped_factors == ("A",)
    assert len(result.block_nodes) == 2
    upper = next(n for n in result.block_nodes[0].args if isinstance(n, CondExp))
    lower = next(n for n in result.block_nodes[0].args if isinstance(n, Mul))
    assert isinstance(upper, CondExp) and upper.body is candidate
    expectation = next(n for n in lower.args if isinstance(n, Expectation))
    assert expectation.body is candidate
    assert result.node == Add(result.block_nodes)
    assert result.dimension == 0 and not result.gram and not result.basis


def test_a_removed_block_contributes_exactly_zero():
    tangent, law = _tangent(("unrestricted", "known", "unrestricted")), _law()
    candidate = Add((Obs("A"), Mul((Const(F(-1)), CondExp(Obs("A"), ("X",))))))
    result = _project(tangent, candidate)
    assert _values(result.node, law) == [F(0)] * len(law.support)
    removed = _tilt_scores(tangent, law, include_known=True)["A"]
    assert any(_dot(law, _values(candidate, law), s) != 0 for s in removed)


def test_all_known_returns_literal_zero():
    result = _project(_tangent(("known",) * 3), _candidate())
    assert result.node == Const(F(0))
    assert result.factor_blocks == () and result.block_nodes == ()
    assert result.dropped_factors == ORDER


def test_a_single_retained_block_returns_that_block():
    result = _project(_tangent(("known", "known", "unrestricted")), _candidate())
    assert len(result.block_nodes) == 1
    assert result.node == result.block_nodes[0]


def test_parametric_block_is_refused_with_specific_gram_reason():
    tangent = compile_factorized(("X",), (
        Factor("X", (), "parametric", (("score_X", (("X", 1),)),)),))
    result = _project(tangent, Obs("X"))
    assert not result.ok
    assert "parametric" in result.reason.lower() and "X" in result.reason
    assert "Gram" in result.reason and "conditional" in result.reason.lower()


def test_other_tangent_kind_is_refused_without_changing_span_projection():
    tangent = SpannedTangent(generator_coords=("X",))
    before = project_symbolic(tangent, Obs("Y"))
    result = _project(tangent, Obs("Y"))
    assert not result.ok and "factorized" in result.reason.lower()
    assert project_symbolic(tangent, Obs("Y")).node == before.node


@pytest.mark.parametrize("statuses", tuple(product(("unrestricted", "known"), repeat=3)))
@pytest.mark.parametrize("ci", (False, True))
def test_default_dispatch_projects_declared_factorized_model(statuses, ci):
    tangent, law = _tangent(statuses, ci), _law(ci)
    raw = _candidate()
    candidate = Add((raw, Mul((Const(F(-1)), Expectation(raw)))))
    result = project_symbolic(tangent, candidate)
    assert result.ok, result.reason
    scores = [score for block in _tilt_scores(tangent, law).values() for score in block]
    assert _values(result.node, law) == _gram_projection(law, _values(candidate, law), scores)
    if tangent.is_full:
        assert result.node is candidate, "preserve the full-tangent identity shortcut"
    else:
        assert result.node == _project(tangent, candidate).node
        assert tangent.status != "TANGENT_PROVED"


def test_default_dispatch_keeps_parametric_block_refusal():
    tangent = compile_factorized(("X",), (
        Factor("X", (), "parametric", (("score_X", (("X", 1),)),)),))
    result = project_symbolic(tangent, Obs("X"))
    assert not result.ok
    assert "parametric" in result.reason.lower() and "Gram" in result.reason


def test_projection_report_preserves_factor_scope_and_obligations():
    result = project_symbolic(_tangent(("unrestricted", "known", "unrestricted"), ci=True),
                              _candidate())
    record = result.to_dict()
    assert record["available"] is True
    assert record["factor_blocks"] == [
        {"of": "X", "reads": ["X"], "given": []},
        {"of": "Y", "reads": ["X", "Y"], "given": ["X"]},
    ]
    assert record["dropped_factors"] == ["A"]
    assert record["obligations"] == list(result.obligations)
    assert "not a proof" in " ".join(record["obligations"])


@pytest.mark.parametrize("horizon", (2, 3))
def test_generic_projection_reproduces_markov_oracle_at_two_and_three_stages(horizon):
    """Generic IR, existing stage route and independent derivative/Gram oracle agree.

    These are the F02/F03 fixtures, not a formal certificate transfer to the
    generic expression.
    """
    from test_markov_projection_three_stage import PIE, OracleLaw, markov_law, typed_spec

    from autoeif.ir import from_sympy
    from autoeif.numeric_policy import _densities_as_atoms, _phi_on, _traj_roles
    from autoeif.pipeline import _build_and_derive
    from autoeif.policy_projection import project_markov
    from autoeif.symbols import reset_registry

    reset_registry()
    stages = [(f"S{j}", f"A{j}", "R" if j == horizon - 1 else None)
              for j in range(horizon)]
    spec = typed_spec(stages=stages)
    raw, nuisances, params, derivation = _build_and_derive(spec)
    candidate = from_sympy(
        raw, nuisance_names=nuisances, param_names=params,
        density_names={f"f_{name}": name for name in spec.model.observation},
        density_bindings=derivation.density_bindings,
    )
    generic = project_symbolic(spec.model.tangent, candidate)
    assert generic.ok, generic.reason
    stagewise = project_markov(spec, candidate)
    assert stagewise.ok, stagewise.reason
    oracle = OracleLaw(markov_law(3, H=horizon))
    coords = spec.model.observation
    law = DiscreteLaw(coords, tuple(oracle.pts), tuple(oracle.p), f"M2-{horizon}")
    assert spec.model.tangent.in_model(law)
    stages, reward = _traj_roles(spec)
    table = {(F(a), F(s)): PIE(a, s) for a, s in product((0, 1), repeat=2)}

    def values(node):
        by_point = _phi_on(law, _densities_as_atoms(node), coords, spec, stages, reward,
                           table, lambda _s: F(1), dict(zip(law.support, law.probs)))
        return tuple(by_point[point] for point in law.support)

    unprojected, projected = values(candidate), values(generic.node)
    assert unprojected == oracle.phi1()
    assert projected == values(stagewise.node) == oracle.phi3() == oracle.project(unprojected)
    assert projected != unprojected, "the fixture must expose the model restriction"
    assert oracle.represents(projected) and oracle.in_tangent(projected)
    for bad in (unprojected, tuple(-x for x in projected), tuple(2 * x for x in projected)):
        assert not (oracle.represents(bad) and oracle.in_tangent(bad))
    assert spec.model.tangent.status == "TANGENT_UNVERIFIED"


def test_misspecified_law_is_not_claimed_to_have_a_valid_projection():
    tangent = compile_factorized(("X", "A"), (Factor("X", ()), Factor("A", ())),
                                 declared_independence=True)
    law = DiscreteLaw(("X", "A"), tuple(product((F(0), F(1)), repeat=2)),
                      (F(3, 8), F(1, 8), F(1, 8), F(3, 8)), "dependent")
    assert not tangent.in_model(law)
    with pytest.raises(LawOutsideModelError):
        project(tangent, law, _values(Obs("X"), law))
    result = _project(tangent, Obs("X"))
    obligations = " ".join(result.obligations).lower()
    assert "square-integrable" in obligations
    assert "law" in obligations and "declared conditional independence" in obligations
    assert "not" in obligations and "proof" in obligations
    raw, symbolic = _values(Obs("X"), law), _values(result.node, law)
    scores = [s for block in _tilt_scores(tangent, law).values() for s in block]
    # The same IR evaluates outside the model, but is then just a blockwise sum.
    assert symbolic != _gram_projection(law, raw, scores)
    twice = _values(_project(tangent, result.node).node, law)
    assert twice != symbolic
    assert tangent.status == "TANGENT_UNVERIFIED"
