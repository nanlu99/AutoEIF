"""Source-bound dominated calculation, independent of point-mass transfer.

The primitive target is a moving conditional square under a fixed finite law.
No nuisance names or reference EIF enter construction. Finite-law checks are
falsifiers, not proofs of differentiation, transfer, or an unrestricted EIF.
"""
from dataclasses import replace
from fractions import Fraction as F
from importlib import import_module

import pytest
import sympy as sp

from autoeif._pipeline.engine import OPEN_CONDITION
from autoeif.density_binding import raw_binding_scope, raw_context
from autoeif.ir import Const, candidate_hash, raw_from_json, raw_to_json
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.symbols import JOINT_DENSITY, all_rvs, reset_registry
from autoeif.target import FixedLaw, Node, TargetProgram
from autoeif.target_eval import evaluate_target
from autoeif.target_lower import lower_target

STEP = F(1, 1_000_000)
TOLERANCE = F(1, 100_000_000)
INNER_SCORE = (F(-3), F(2), F(-1), F(4))
OUTER_SCORE = (F(-1), F(-1), F(1), F(1))


def _law():
    return DiscreteLaw(
        ("X", "Y"), ((F(0), F(0)), (F(0), F(3)), (F(1), F(0)), (F(1), F(3))),
        (F(1, 5), F(3, 10), F(2, 5), F(1, 10)),
    )


def _program(q_zero=F(2, 3), *, moving_outer=False):
    conditional = Node("conditional_expectation", args=(Node("coord", name="Y"),),
                       given=("X",), law="P")
    square = Node("pow", args=(conditional,), power=2)
    body = Node("expectation", args=(square,), over=("X",),
                law="P" if moving_outer else "Q")
    fixed = FixedLaw("Q", ("X",), ((F(0),), (F(1),)), (q_zero, 1 - q_zero))
    return TargetProgram(version=1, definitions=(), body=body,
                         laws=() if moving_outer else (fixed,))


def _tilt(law, score, t):
    assert sum((p * s for p, s in zip(law.probs, score)), F(0)) == 0
    # This is an actual positive, normalized affine probability path.
    assert abs(t) * max(abs(s) for s in score) < 1
    probabilities = tuple(p * (1 + t * s) for p, s in zip(law.probs, score))
    assert min(probabilities) > 0 and sum(probabilities, F(0)) == 1
    return DiscreteLaw(law.coords, law.support, probabilities)


def _target_slope(program, law, score):
    return (evaluate_target(program, _tilt(law, score, STEP))
            - evaluate_target(program, _tilt(law, score, -STEP))) / (2 * STEP)


def _values(node, law):
    return tuple(eval_ir(node, dict(zip(law.coords, row)), law) for row in law.support)


def _pairing(node, law, score):
    return sum((p * value * s for p, value, s in zip(law.probs, _values(node, law), score)),
               F(0))


def _lower(program):
    with raw_binding_scope():
        source = lower_target(program, ("X", "Y"), discrete_coordinates=("X", "Y"))
        context = raw_context()
    return source, context


def _forbid_candidate_or_sift_or_refold(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("dominated construction used a candidate, sifter, or nuisance oracle")

    monkeypatch.setattr(import_module("autoeif._pipeline.sifter"), "sift", forbidden)
    monkeypatch.setattr(import_module("autoeif._pipeline.refolder"), "refold", forbidden)
    monkeypatch.setattr(import_module("autoeif.score_calculus.score_action"), "_nuisance_fold", forbidden)
    monkeypatch.setattr(import_module("autoeif.formal.routes"),
                        "fixed_reference_representer_for", forbidden)


def test_fixed_conditional_square_independent_path_controls():
    """The independent interpreter controls must pass without the helper."""
    law = _law()
    moving = _program(moving_outer=True)
    for q_zero in (F(2, 3), F(1, 2)):
        fixed = _program(q_zero)
        inner_slope = _target_slope(fixed, law, INNER_SCORE)
        assert inner_slope != 0  # Freezing the inner conditional would give zero.
        assert _target_slope(fixed, law, OUTER_SCORE) == 0
        assert _target_slope(moving, law, OUTER_SCORE) != 0
        if q_zero == F(1, 2):
            # Numerical equality Q = P_X at t = 0 does not make Q move with P_t.
            assert evaluate_target(fixed, law) == evaluate_target(moving, law)
            assert evaluate_target(fixed, _tilt(law, OUTER_SCORE, STEP)) != (
                evaluate_target(moving, _tilt(law, OUTER_SCORE, STEP)))


@pytest.mark.parametrize("q_zero", [F(2, 3), F(1, 2)], ids=["fixed-distinct", "fixed-equal-at-zero"])
def test_compositional_fixed_conditional_square_is_source_bound_and_no_refold(monkeypatch, q_zero):
    from autoeif.compositional_path import derive_compositional_dominated

    target, law = _program(q_zero), _law()
    source, context = _lower(target)
    with monkeypatch.context() as construction_guard:
        _forbid_candidate_or_sift_or_refold(construction_guard)
        result = derive_compositional_dominated(source, context=context)
    assert result.source is source and result.context is context
    assert result.unsifted_derivative != 0 and result.unsifted_derivative.has(sp.DiracDelta)
    assert not result.dominated_jet.has(sp.DiracDelta)
    assert result.score_action.compiled_derivative == result.dominated_jet
    assert result.score_action.representer == result.representer
    assert result.score_action.trace
    assert result.conditions and all(c.kind == OPEN_CONDITION and not c.discharged
                                     for c in result.conditions)
    assert any(c.target_expression is not None for c in result.conditions)

    # All three output stages replay from raw IR without the symbol registry.
    source_node = raw_from_json(raw_to_json(result.source_node))
    representer = raw_from_json(raw_to_json(result.representer_node))
    candidate = raw_from_json(raw_to_json(result.candidate_node))
    assert candidate_hash(candidate) == candidate_hash(result.candidate_node)
    reset_registry()
    for t in (F(0), STEP, -STEP):
        tilted = _tilt(law, INNER_SCORE, t)
        assert eval_ir(source_node, {}, tilted) == evaluate_target(target, tilted)
        values, raw_values = _values(candidate, tilted), _values(representer, tilted)
        raw_mean = sum((p * value for p, value in zip(tilted.probs, raw_values)), F(0))
        assert values == tuple(value - raw_mean for value in raw_values)
        assert sum((p * value for p, value in zip(tilted.probs, values)), F(0)) == 0

    mixed_score = tuple(inner + outer for inner, outer in zip(INNER_SCORE, OUTER_SCORE))
    for score in (INNER_SCORE, OUTER_SCORE, mixed_score):
        slope = _target_slope(target, law, score)
        pairing = _pairing(candidate, law, score)
        assert abs(pairing - slope) < TOLERANCE
        assert _pairing(representer, law, score) == pairing
    # These are semantic mutations with independent targets, not an EIF template.
    assert _pairing(Const(F(0)), law, INNER_SCORE) != _target_slope(target, law, INNER_SCORE)
    assert _pairing(candidate, law, OUTER_SCORE) != _target_slope(
        _program(moving_outer=True), law, OUTER_SCORE)


def test_compositional_missing_or_malformed_bindings_refuse_before_engine(monkeypatch):
    from autoeif.compositional_path import (
        CompositionalPathUnsupported,
        derive_compositional_dominated,
    )

    source, context = _lower(_program())
    joint_head, joint = next((head, binding) for head, binding in context.densities
                            if binding.role == "joint_density")
    malformed = replace(context, densities=tuple(
        (head, replace(binding, coordinates=("Y", "X"))) if head == joint_head else (head, binding)
        for head, binding in context.densities))

    def forbidden(*args, **kwargs):
        raise AssertionError("an invalid source/context reached differentiation")

    with monkeypatch.context() as validation_guard:
        validation_guard.setattr(import_module("autoeif._pipeline.engine"), "gateaux_diff", forbidden)
        for invalid in (replace(context, densities=()), malformed):
            with pytest.raises(CompositionalPathUnsupported, match="context|binding|coordinate"):
                derive_compositional_dominated(source, context=invalid)
    assert joint.coordinates == ("X", "Y")
    reset_registry()
    monkeypatch.setattr(import_module("autoeif._pipeline.engine"), "gateaux_diff", forbidden)
    with pytest.raises(CompositionalPathUnsupported, match="context|registry|binding"):
        derive_compositional_dominated(source, context=context)


def test_compositional_free_conditioning_scope_refuses_before_engine(monkeypatch):
    from autoeif.compositional_path import (
        CompositionalPathUnsupported,
        derive_compositional_dominated,
    )

    _, context = _lower(_program())
    x, y = all_rvs()
    unbound = sp.Integral(y * JOINT_DENSITY(x, y), (y, -sp.oo, sp.oo))

    def forbidden(*args, **kwargs):
        raise AssertionError("a nonscalar source reached differentiation")

    monkeypatch.setattr(import_module("autoeif._pipeline.engine"), "gateaux_diff", forbidden)
    with pytest.raises(CompositionalPathUnsupported, match="scalar|free|scope|bind"):
        derive_compositional_dominated(unbound, context=context)


def test_valid_restored_density_rule_cannot_reuse_a_stale_zero_derivative():
    from autoeif._pipeline.engine import gateaux_diff
    from autoeif.compositional_path import derive_compositional_dominated
    from autoeif.symbols import perturbed_atoms, register_perturbed_atom

    _, context = _lower(_program())
    x, y = all_rvs()
    source = sp.Integral(y * JOINT_DENSITY(x, y), (x, -sp.oo, sp.oo), (y, -sp.oo, sp.oo))
    original = perturbed_atoms()[JOINT_DENSITY]
    try:
        register_perturbed_atom(JOINT_DENSITY, lambda *args: sp.S.Zero)
        assert gateaux_diff(source) == 0
        register_perturbed_atom(JOINT_DENSITY, original)
        # The captured context and current rule are valid. An expression-
        # only cache populated under the previous rule must not supply the jet.
        result = derive_compositional_dominated(source, context=context)
        target = TargetProgram(version=1, definitions=(), body=Node(
            "expectation", args=(Node("coord", name="Y"),), over=("X", "Y"), law="P"))
        slope = _target_slope(target, _law(), INNER_SCORE)
        assert slope == 3
        assert _pairing(result.candidate_node, _law(), INNER_SCORE) == slope
    finally:
        register_perturbed_atom(JOINT_DENSITY, original)
        gateaux_diff.cache_clear()
