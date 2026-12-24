"""Primitive contracts: signed reference integrals and lexical scopes.

These are primitive unit tests, independently specified finite sums, not held
catalog examples. The default conversion path keeps its ambiguity refusals.
"""
import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction as F

import pytest
import sympy as sp

from autoeif import RV, E, Estimand, derive
from autoeif._pipeline.compiler import _alpha_rename_bound
from autoeif.density_binding import RawContext, raw_binding_scope, raw_context
from autoeif.ir import (
    Add,
    CondExp,
    Const,
    Mul,
    Obs,
    Pow,
    RawBound,
    RawDensity,
    RawIntegral,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    raw_from_json,
    raw_to_json,
)
from autoeif.numeric import DiscreteLaw, DiscreteLayerInapplicable, eval_ir
from autoeif.symbols import JOINT_DENSITY, get_star, reset_registry


@pytest.fixture(autouse=True)
def clean_registry():
    reset_registry()
    yield
    reset_registry()


def finite_setup():
    x, y = (RV(name, continuous=False).symbol() for name in ("X", "Y"))
    law = DiscreteLaw(("X", "Y"), ((F(0), F(1)), (F(0), F(4)),
                                  (F(2), F(1)), (F(2), F(4))),
                      (F(1, 10), F(2, 10), F(3, 10), F(4, 10)))
    with raw_binding_scope():
        context = raw_context()
    return x, y, law, context


def integral(body, *coords):
    return sp.Integral(body, *((v, -sp.oo, sp.oo) for v in coords))


def test_held_coordinate_is_not_redrawn_and_risk_threshold_stays_free():
    x, y, law, context = finite_setup()
    held = integral(y * get_star(x) * JOINT_DENSITY(x, y), x, y)
    redrawn = integral(y * x * JOINT_DENSITY(x, y), x, y)
    held_ir = from_sympy(held, raw_context=context)
    redraw_ir = from_sympy(redrawn, raw_context=context)
    assert eval_ir(held_ir, {"X": F(2), "Y": F(1)}, law) == F(28, 5)
    assert eval_ir(redraw_ir, {"X": F(2), "Y": F(1)}, law) == F(19, 5)
    assert candidate_hash(held_ir) != candidate_hash(redraw_ir)
    risk = integral(y * sp.Heaviside(x - get_star(x), 1) * JOINT_DENSITY(x, y), x, y)
    risk_ir = from_sympy(risk, raw_context=context)
    assert eval_ir(risk_ir, {"X": F(2), "Y": F(1)}, law) == F(19, 10)


def test_counting_weights_are_explicit_and_signed_weights_are_not_normalized():
    x, y, law, context = finite_setup()
    signed = integral((y - 2) * JOINT_DENSITY(x, y), x, y)
    squared_density = integral(JOINT_DENSITY(x, y)**2, x, y)
    obs = {"X": F(0), "Y": F(1)}
    assert eval_ir(from_sympy(signed, raw_context=context), obs, law) == F(4, 5)
    assert eval_ir(from_sympy(squared_density, raw_context=context), obs, law) == F(3, 10)


def test_reference_counting_uses_cartesian_coordinate_universe():
    x, y, _, context = finite_setup()
    context = replace(context, finite_domains=(("X", (F(0), F(1))), ("Y", (F(0), F(1)))))
    diagonal = DiscreteLaw(("X", "Y"), ((F(0), F(0)), (F(1), F(1))), (F(1, 4), F(3, 4)))
    # Explicit bounded counting domain: all four pairs, even the two zero-mass
    # joint cells. This is integration against counting, not an expectation.
    expr = sp.Integral(x + y - 1, (x, 0, 1), (y, 0, 1))
    node = from_sympy(expr, raw_context=context)
    assert eval_ir(node, {"X": F(0), "Y": F(0)}, diagonal) == 0
    count = sp.Integral(sp.S.One, (x, 0, 1), (y, 0, 1))
    assert eval_ir(from_sympy(count, raw_context=context), {}, diagonal) == 4


def test_declared_reference_domain_dominates_law_but_bounds_are_subdomains():
    x, y, law, context = finite_setup()
    full = integral(JOINT_DENSITY(x, y), x, y)
    too_small = replace(context, finite_domains=(("X", (F(0),)),))
    with pytest.raises(DiscreteLayerInapplicable, match="positive source-law mass"):
        eval_ir(from_sympy(full, raw_context=too_small), {}, law)
    # Extra reference values need not be in P's support. Integration bounds,
    # unlike the reference universe, may exclude positive source mass.
    declared = replace(context, finite_domains=(("X", (F(0), F(2), F(7))),))
    partial = sp.Integral(JOINT_DENSITY(x, y), (x, 0, 0), (y, -sp.oo, sp.oo))
    assert eval_ir(from_sympy(full, raw_context=declared), {}, law) == 1
    assert eval_ir(from_sympy(partial, raw_context=declared), {}, law) == F(3, 10)
    inert_extra = DiscreteLaw(law.coords, law.support + ((F(9), F(1)),),
                             law.probs + (F(0),))
    assert eval_ir(from_sympy(full, raw_context=declared), {}, inert_extra) == 1


def test_raw_interval_propagation_keeps_lexical_and_held_values():
    from autoeif.numeric import _candidate_interval
    from autoeif.target_eval import TargetPrecisionInsufficient

    x, y, law, context = finite_setup()
    theta = sp.Symbol("theta")
    expression = integral((y - theta) * get_star(x) * JOINT_DENSITY(x, y), x, y)
    node = from_sympy(expression, raw_context=context, param_names=("theta",))
    obs = {"X": F(2), "Y": F(1)}
    parameters = {"theta": F(3, 2)}
    intervals = {"theta": (F(1), F(2))}
    assert _candidate_interval(node, obs, law, parameters, intervals) == (F(8, 5), F(18, 5))
    nested_mean = integral(y * JOINT_DENSITY(x, y), x, y)
    nested = integral((y - theta * nested_mean) * JOINT_DENSITY(x, y), x, y)
    nested_node = from_sympy(nested, raw_context=context, param_names=("theta",))
    assert _candidate_interval(nested_node, obs, law, parameters, intervals) == (F(-14, 5), F(0))
    uncertain_density = from_sympy(JOINT_DENSITY(theta, get_star(y)),
                                   raw_context=context, param_names=("theta",))
    with pytest.raises(TargetPrecisionInsufficient, match="density argument"):
        _candidate_interval(uncertain_density, obs, law, parameters, intervals)


def test_nested_same_coordinate_has_distinct_lexical_binders():
    x, y, law, context = finite_setup()
    mean_y = integral(y * JOINT_DENSITY(x, y), x, y)
    expr = integral((y - mean_y)**2 * JOINT_DENSITY(x, y), x, y)
    node = from_sympy(expr, raw_context=context)
    assert eval_ir(node, {}, law) == F(54, 25)
    assert len({n.binder for n in _walk(node) if type(n).__name__ == "RawIntegral"}) >= 4


def _walk(node):
    yield node
    for child in node.children():
        yield from _walk(child)


def test_alpha_renaming_uses_recorded_identity_not_printed_names():
    x, y, law, _ = finite_setup()
    expr = integral(y * JOINT_DENSITY(x, y), x, y)
    with raw_binding_scope():
        renamed = _alpha_rename_bound(expr, {x, y})
        context = raw_context()
    first = from_sympy(expr, raw_context=context)
    second = from_sympy(renamed, raw_context=context)
    assert eval_ir(first, {}, law) == eval_ir(second, {}, law) == F(14, 5)
    assert candidate_hash(first) == candidate_hash(second)
    unknown = sp.Dummy("X", real=True)
    with pytest.raises(UnsupportedConstruct, match="coordinate|binding"):
        from_sympy(integral(unknown, unknown), raw_context=context)


def test_raw_context_is_required_and_bad_binding_refuses():
    x, y, _, context = finite_setup()
    expr = integral(y * JOINT_DENSITY(x, y), x, y)
    with pytest.raises(UnsupportedConstruct):
        from_sympy(expr)
    with pytest.raises(UnsupportedConstruct, match="binding"):
        from_sympy(expr, raw_context=replace(context, densities=()))
    head, binding = context.densities[0]
    bad = replace(binding, coordinates=("Y", "X"))
    with pytest.raises((UnsupportedConstruct, ValueError), match="binding|coordinate"):
        from_sympy(expr, raw_context=replace(context, densities=((head, bad),)))
    with pytest.raises((UnsupportedConstruct, TypeError, ValueError)):
        from_sympy(expr, raw_context={"f": "authorized"})


def test_continuous_reference_measure_is_not_discrete_probability():
    x = RV("X", continuous=True)
    result = derive(Estimand(E(x)), refold=False)
    node = from_sympy(result.raw, raw_context=result.raw_context)
    law = DiscreteLaw(("X",), ((F(0),), (F(1),)), (F(1, 3), F(2, 3)))
    with pytest.raises(DiscreteLayerInapplicable, match="Lebesgue|continuous"):
        eval_ir(node, {"X": F(0)}, law)


def test_missing_denominator_is_not_ignored_at_zero_density():
    x, y, _, context = finite_setup()
    expr = integral(JOINT_DENSITY(x, y) / x, x, y)
    node = from_sympy(expr, raw_context=context)
    diagonal = DiscreteLaw(("X", "Y"), ((F(0), F(0)), (F(1), F(1))), (F(0), F(1)))
    with pytest.raises(ZeroDivisionError):
        eval_ir(node, {}, diagonal)


def test_density_memo_retains_full_source_declaration():
    from autoeif.density_binding import RV_MARGINAL

    x, y, law, context = finite_setup()
    source = context.densities[0][1]
    definition = integral(JOINT_DENSITY(x, y), y)
    marginal = replace(source, name="f_X", coordinates=("X",), modality=("discrete",),
                       integrated_out=("Y",), role=RV_MARGINAL,
                       definition_srepr=sp.srepr(definition), definition_str=str(definition))
    first = RawDensity(marginal, source, (Const(0),))
    changed = replace(first, source_binding=replace(source, modality=("discrete", "continuous")))
    memo = {}
    assert eval_ir(first, {}, law, cache=memo) == F(3, 10)
    # Local constructor checks permit this discrete marginal of a mixed source,
    # but the finite backend cannot evaluate that source. A prior memo entry
    # must not bypass its full declaration check.
    with pytest.raises(DiscreteLayerInapplicable, match="continuous/Lebesgue"):
        eval_ir(changed, {}, law, cache=memo)


def test_safe_roundtrip_replays_after_registry_reset_and_in_fresh_process():
    x, y, law, context = finite_setup()
    node = from_sympy(integral((y - 2) * JOINT_DENSITY(x, y), x, y), raw_context=context)
    payload = raw_to_json(node)
    reset_registry()
    rebuilt = raw_from_json(payload)
    assert candidate_hash(rebuilt) == candidate_hash(node)
    assert eval_ir(rebuilt, {}, law) == F(4, 5)
    script = """import sys
from fractions import Fraction as F
from autoeif.ir import raw_from_json
from autoeif.numeric import DiscreteLaw, eval_ir
law = DiscreteLaw(('X','Y'), ((F(0),F(1)),(F(0),F(4)),(F(2),F(1)),(F(2),F(4))),
                  (F(1,10),F(2,10),F(3,10),F(4,10)))
assert eval_ir(raw_from_json(sys.stdin.read()), {}, law) == F(4,5)
"""
    completed = subprocess.run([sys.executable, "-c", script], input=payload,
                               text=True, capture_output=True, check=False)
    assert completed.returncode == 0, completed.stderr
    damaged = json.loads(payload)
    del damaged["sha256"]
    with pytest.raises(ValueError):
        raw_from_json(json.dumps(damaged))
    with pytest.raises(ValueError):
        raw_from_json('__import__("os").system("false")')


def test_production_derive_does_not_call_cosmetic_entrypoints(monkeypatch):
    import autoeif
    x = RV("X", continuous=False)
    def forbidden(*args, **kwargs):
        raise AssertionError("cosmetic entrypoint used in raw derivation")
    for name in ("_refold", "_recognise_expectations", "_recognise_expectations_peeling",
                 "_name_expectation_atoms"):
        monkeypatch.setattr(autoeif, name, forbidden)
    result = autoeif.derive(Estimand(E(x)), refold=False)
    assert isinstance(result.raw_context, RawContext)
    node = from_sympy(result.raw, raw_context=result.raw_context)
    law = DiscreteLaw(("X",), ((F(0),), (F(3),)), (F(1, 4), F(3, 4)))
    assert eval_ir(node, {"X": F(3)}, law) == F(3, 4)


def test_unbounded_counting_and_shifted_density_need_domain_evidence():
    x, y, law, context = finite_setup()
    for expr in (integral(x - 1, x), integral(JOINT_DENSITY(x - 1, y), x, y)):
        node = from_sympy(expr, raw_context=context)
        with pytest.raises(DiscreteLayerInapplicable, match="finite domain|support bound"):
            eval_ir(node, {}, law)
    explicit = replace(context, finite_domains=(("X", (F(0), F(1), F(2))),))
    assert eval_ir(from_sympy(integral(x - 1, x), raw_context=explicit), {}, law) == 0


def test_replay_refuses_conflicting_declarations_even_with_recomputed_hash():
    x, y, _, context = finite_setup()
    node = from_sympy(JOINT_DENSITY(get_star(x), get_star(y)), raw_context=context)
    assert isinstance(node, RawDensity)
    changed = replace(node.binding, modality=("continuous", "discrete"))
    other = replace(node, binding=changed, source_binding=changed)
    inconsistent = Add((node, other))
    from autoeif.ir import _raw_data
    payload = json.dumps({"version": 1, "node": _raw_data(inconsistent),
                          "sha256": candidate_hash(inconsistent)})
    with pytest.raises(ValueError, match="conflicting"):
        raw_from_json(payload)
    with pytest.raises(ValueError, match="conflicting"):
        raw_to_json(inconsistent)
    bad_scope = RawIntegral("outer", "X", "counting", RawBound("missing", "X"),
                            finite_domain=(F(0), F(1)))
    with pytest.raises(ValueError, match="lexical binder"):
        raw_to_json(bad_scope)


def _conditional_spec(fixed=False):
    from autoeif.spec import ProblemSpec
    definitions = {
        "m": {"op": "conditional_expectation", "body": {"op": "coord", "name": "Y"},
              "given": ["X"], "law": "P"},
        "mu": {"op": "expectation", "body": {"op": "coord", "name": "Y"},
               "over": ["Y"], "law": "P"},
    }
    integrand = {"op": "ref", "name": "m"}
    if fixed:
        integrand = {"op": "sub", "args": [integrand, {"op": "ref", "name": "mu"}]}
    program = {"version": 1, "definitions": definitions,
               "body": {"op": "expectation", "over": ["X"], "law": "Q" if fixed else "P",
                        "body": {"op": "pow", "base": integrand, "power": 2}}}
    if fixed:
        program["laws"] = {"Q": {"kind": "fixed_finite", "coordinates": ["X"],
                                    "support": [[0], [2]], "weights": ["1/4", "3/4"]}}
    return ProblemSpec.from_dict({"estimand": {"kind": "expression", "program": program},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                  "structured_assumptions": [{"kind": "iid"}, {"kind": "discrete", "of": "X"},
                                             {"kind": "discrete", "of": "Y"}]}})


@pytest.mark.parametrize("fixed", [False, True], ids=["moving-outer-P", "fixed-Q-moving-integrand"])
def test_independent_target_and_raw_lowering_agree_on_nonuniform_laws(fixed):
    from autoeif.target_eval import evaluate_target
    from autoeif.target_lower import lower_target
    spec = _conditional_spec(fixed)
    program = spec.estimand.params["program"]
    with raw_binding_scope():
        lowered = lower_target(program, spec.model.observation,
                               discrete_coordinates=spec.model.discrete_coordinates)
        context = raw_context()
        result = derive(Estimand(lowered), refold=False)
    target_node = from_sympy(lowered, raw_context=context)
    candidate = from_sympy(result.raw, raw_context=result.raw_context)
    support = ((F(0), F(1)), (F(0), F(4)), (F(2), F(1)), (F(2), F(4)))
    laws = [DiscreteLaw(("X", "Y"), support, weights) for weights in
            ((F(1, 10), F(2, 10), F(3, 10), F(4, 10)),
             (F(2, 10), F(4, 10), F(1, 10), F(3, 10)),
             (F(3, 10), F(1, 10), F(4, 10), F(2, 10)))]
    for law in laws:
        masses = {x: sum((p for (a, _), p in zip(law.support, law.probs) if a == x), F(0))
                  for x in (F(0), F(2))}
        means = {x: sum((p * y for (a, y), p in zip(law.support, law.probs) if a == x), F(0))
                 / masses[x] for x in masses}
        mean = sum((p * y for (_, y), p in zip(law.support, law.probs)), F(0))
        weights = {F(0): F(1, 4), F(2): F(3, 4)} if fixed else masses
        centered = {x: means[x] - mean if fixed else means[x] for x in masses}
        oracle = sum((weights[x] * centered[x]**2 for x in masses), F(0))
        wrong_outer = sum((F(1, 2) * centered[x]**2 for x in masses), F(0))
        assert oracle != wrong_outer
        assert evaluate_target(program, law) == eval_ir(target_node, {}, law) == oracle
        for (x, y), _ in zip(law.support, law.probs):
            if fixed:
                offset = sum((weights[a] * centered[a] for a in masses), F(0))
                expected = 2 * weights[x] / masses[x] * centered[x] * (y - means[x]) - 2 * offset * (y - mean)
            else:
                expected = 2 * means[x] * (y - means[x]) + means[x]**2 - oracle
            assert eval_ir(candidate, {"X": x, "Y": y}, law) == expected
        plus = law.contaminated(0, F(1, 100))
        assert plus is not None
        assert evaluate_target(program, plus) == eval_ir(target_node, {}, plus)
        assert evaluate_target(program, plus) != oracle


def test_frozen_nuisance_is_rejected_by_independent_path_check():
    from autoeif.numeric import verify_candidate
    from autoeif.target_lower import lower_target
    spec = _conditional_spec()
    with raw_binding_scope():
        lowered = lower_target(spec.estimand.params["program"], spec.model.observation,
                               discrete_coordinates=spec.model.discrete_coordinates)
        context = raw_context()
        result = derive(Estimand(lowered), refold=False)
    candidate = from_sympy(result.raw, raw_context=result.raw_context)
    target = from_sympy(lowered, raw_context=context)
    _, _, law, _ = finite_setup()
    positive = verify_candidate(spec, candidate, laws=(law,))
    assert positive.status == "PASS", positive.to_dict()
    frozen = Add((Pow(CondExp(Obs("Y"), ("X",)), 2), Mul((Const(-1), target))))
    assert sum((p * eval_ir(frozen, dict(zip(law.coords, pt)), law)
                for pt, p in zip(law.support, law.probs)), F(0)) == 0
    assert verify_candidate(spec, frozen, laws=(law,)).status == "FAIL"
    assert verify_candidate(spec, Mul((Const(-1), candidate)), laws=(law,)).status == "FAIL"


def test_raw_term_weight_and_held_scope_mutations_fail_independent_derivatives():
    from autoeif.numeric import verify_candidate
    from autoeif.spec import ProblemSpec
    from autoeif.target_lower import lower_target

    x, y, law, _ = finite_setup()
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {"version": 1, "definitions": {},
            "body": {"op": "expectation", "law": "P", "over": ["Y"],
                     "body": {"op": "pow", "base": {"op": "coord", "name": "Y"}, "power": 2}}}},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                  "structured_assumptions": [{"kind": "iid"}, {"kind": "discrete", "of": "X"},
                                             {"kind": "discrete", "of": "Y"}]}})
    with raw_binding_scope():
        lowered = lower_target(spec.estimand.params["program"], spec.model.observation,
                               discrete_coordinates=spec.model.discrete_coordinates)
        derived = derive(Estimand(lowered), refold=False)
    context = derived.raw_context
    candidate = from_sympy(derived.raw, raw_context=context)
    positive = verify_candidate(spec, candidate, laws=(law,))
    assert positive.status == "PASS", positive.to_dict()
    held_square = get_star(y)**2
    density = JOINT_DENSITY(x, y)
    mutants = {
        "omitted-centering-term": held_square,
        "density-weighted-twice": held_square - integral(y**2 * density**2, x, y),
        "redrawn-value-held": held_square - integral(held_square * density, x, y),
    }
    for name, expression in mutants.items():
        mutant = from_sympy(expression, raw_context=context)
        failed = verify_candidate(spec, mutant, laws=(law,))
        assert failed.status == "FAIL", (name, failed.to_dict())
        if name == "redrawn-value-held":
            # This mutation is identically centered, so the independent path
            # derivative comparison, not just centering, has to detect it.
            assert failed.max_mean_zero_error == 0
            assert failed.max_derivative_error > 0
