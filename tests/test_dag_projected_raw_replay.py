"""Closed raw-replay encoding for DAG-projected candidates.

A factorized/DAG projection wraps the whole derived candidate in compact
averages, ``Σ_j E[φ | reads_j] − E[φ | given_j]``. When ``φ`` is raw counting IR
(an all-discrete program whose compact refold is limited) the averages enclose
``RawIntegral``/``RawDensity``/``RawBound`` nodes. The replay vocabulary admits
exactly that shape when the body is LEXICALLY CLOSED (every raw binder it reads
is introduced inside it, checked again at every average boundary); a body that
captures an enclosing raw binder is still refused.

Checked here, with expected values computed independently of the IR evaluator:

* P1 (product model) and P2 (Markov chain) from ``test_dag_models_expression_route``:
  compact AND raw-counting candidates, projected, then ``raw_to_json`` →
  ``raw_from_json``: identical node, identical ``candidate_hash``, identical
  ``eval_ir`` on every law, equal to the oracle EIF (v1 and v2 wires);
* the H15 shape end to end: the raw AIPW influence function of
  ``E_Z[E[Y | A=1, Z]]``, projected onto the DAG ``Z → A → Y`` tangent, replays,
  evaluates (``eval_ir``) to the reference EIF on the item's laws, and its rendering
  passes the harness's layer 4 against the item's reference;
* captures, coordinate mismatches and hand-edited payloads stay refused.
"""
from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction as F

import pytest
from test_dag_models_expression_route import (
    P1_LAWS,
    P2_LAWS,
    _p1_oracle,
    _p2_candidate_ir,
    _p2_oracle,
    _p2_tangent,
)

from autoeif.density_binding import JOINT, DensityBinding
from autoeif.ir import (
    Add,
    CondExp,
    Const,
    Expectation,
    Indicator,
    Mul,
    Obs,
    Pow,
    RawBound,
    RawDensity,
    RawIntegral,
    candidate_hash,
    raw_from_json,
    raw_to_json,
    serialize,
    to_sympy,
)
from autoeif.model_compiler import Factor, compile_factorized
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.project_symbolic import project_symbolic


# ---------------------------------------------------------------------------
# Raw-counting IR builders (explicit declarations, no symbol registry)
# ---------------------------------------------------------------------------
def _joint(coords):
    text = f"f({', '.join(coords)})"
    return DensityBinding("f", tuple(coords), ("discrete",) * len(coords), (), JOINT,
                          "f", True, text, text)


def _density(binding, *args):
    return RawDensity(binding, binding, tuple(args))


def _sum(binder, coord, body):
    return RawIntegral(binder, coord, "counting", body)


def _b(binder, coord):
    return RawBound(binder, coord)


def _neg(node):
    return Mul((Const(F(-1)), node))


def _has_raw_inside_average(node, inside=False):
    if isinstance(node, (RawIntegral, RawDensity, RawBound)) and inside:
        return True
    inner = inside or isinstance(node, (Expectation, CondExp))
    return any(_has_raw_inside_average(child, inner) for child in node.children())


def _values(node, law, params=None):
    memo: dict = {}
    return [eval_ir(node, dict(zip(law.coords, pt)), law, params=params, cache=memo)
            for pt in law.support]


def _assert_replays(node, laws, params=None):
    """Every wire version: same node, same hash, same values on every law."""
    for version in (1, 2):
        payload = raw_to_json(node, version=version)
        decoded = raw_from_json(payload)
        assert decoded == node
        assert serialize(decoded) == serialize(node)
        assert candidate_hash(decoded) == candidate_hash(node)
        assert json.loads(payload)["sha256"] == candidate_hash(node)
        assert raw_to_json(decoded, version=version) == payload
        for law in laws:
            assert _values(decoded, law, params) == _values(node, law, params)
    return raw_from_json(raw_to_json(node))


# ---------------------------------------------------------------------------
# P1: product model W ⟂ A, Ψ = E[AW]
# ---------------------------------------------------------------------------
def _p1_tangent():
    return compile_factorized(("W", "A"), (Factor("W", ()), Factor("A", ())),
                              declared_independence=True)


def _p1_compact_candidate():
    wa = Mul((Obs("W"), Obs("A")))
    return Add((wa, _neg(Expectation(wa))))


def _p1_raw_candidate():
    """``W*A* − Σ_w Σ_a w a f(w, a)``: the same function in raw counting IR."""
    joint = _joint(("W", "A"))
    psi = _sum("bw", "W", _sum("ba", "A", Mul((
        _b("bw", "W"), _b("ba", "A"), _density(joint, _b("bw", "W"), _b("ba", "A"))))))
    return Add((Mul((Obs("W"), Obs("A"))), _neg(psi)))


@pytest.mark.parametrize("build", [_p1_compact_candidate, _p1_raw_candidate],
                         ids=["compact", "raw"])
def test_p1_projection_round_trips_and_is_the_oracle_eif(build):
    candidate = build()
    projection = project_symbolic(_p1_tangent(), candidate)
    assert projection.ok and len(projection.block_nodes) == 2
    node = projection.node
    assert _has_raw_inside_average(node) is (build is _p1_raw_candidate)
    decoded = _assert_replays(node, P1_LAWS)
    for law in P1_LAWS:
        psi, eif = _p1_oracle(law)
        assert _values(decoded, law) == eif
        assert _values(candidate, law) == [w * a - psi for w, a in law.support]
        assert eif != _values(candidate, law), "the projection must change φ"


# ---------------------------------------------------------------------------
# P2: Markov chain X1 → X2 → X3, Ψ = P(X1 = 0, X3 = 2)
# ---------------------------------------------------------------------------
def _p2_raw_candidate():
    joint = _joint(("X1", "X2", "X3"))
    b1, b2, b3 = _b("b1", "X1"), _b("b2", "X2"), _b("b3", "X3")
    psi = _sum("b1", "X1", _sum("b2", "X2", _sum("b3", "X3", Mul((
        Indicator(b1, F(0)), Indicator(b3, F(2)), _density(joint, b1, b2, b3))))))
    return Add((Mul((Indicator(Obs("X1"), F(0)), Indicator(Obs("X3"), F(2)))), _neg(psi)))


@pytest.mark.parametrize("build", [_p2_candidate_ir, _p2_raw_candidate],
                         ids=["compact", "raw"])
def test_p2_projection_round_trips_and_is_the_three_block_oracle(build):
    candidate = build()
    projection = project_symbolic(_p2_tangent(), candidate)
    assert projection.ok and len(projection.block_nodes) == 3
    node = projection.node
    assert _has_raw_inside_average(node) is (build is _p2_raw_candidate)
    decoded = _assert_replays(node, P2_LAWS)
    for law in P2_LAWS:
        assert _values(decoded, law) == _p2_oracle(law)[2]


def test_p2_raw_projection_replays_in_a_fresh_interpreter():
    node = project_symbolic(_p2_tangent(), _p2_raw_candidate()).node
    code = """import sys
from autoeif.ir import candidate_hash, raw_from_json, raw_to_json
payload = sys.stdin.read()
node = raw_from_json(payload)
print(candidate_hash(node))
print(raw_to_json(node) == payload)
"""
    completed = subprocess.run([sys.executable, "-c", code], input=raw_to_json(node),
                               capture_output=True, text=True, check=True, timeout=120)
    digest, same = completed.stdout.splitlines()
    assert digest == candidate_hash(node) and same == "True"


# ---------------------------------------------------------------------------
# The H15 shape, end to end (no derivation runs)
# ---------------------------------------------------------------------------
def _h15_raw_influence_function():
    """The nonparametric (AIPW) influence function of ``Σ_z p(z) μ(z)``,
    ``μ(z) = E[Y | A=1, Z=z]``, in raw counting IR over the joint pmf of (Z, A, Y):

        1{A*=1}/π(Z*) · (Y* − μ(Z*)) + μ(Z*) − Ψ,   π(z) = P(A=1 | Z=z).
    """
    joint = _joint(("Z", "A", "Y"))
    one = Const(F(1))

    def n1(z):  # Σ_y y f(z, 1, y)
        return _sum("y1", "Y", Mul((_b("y1", "Y"), _density(joint, z, one, _b("y1", "Y")))))

    def d1(z):  # Σ_y f(z, 1, y) = P(Z=z, A=1)
        return _sum("y2", "Y", _density(joint, z, one, _b("y2", "Y")))

    def pz(z):  # Σ_a Σ_y f(z, a, y) = P(Z=z)
        return _sum("a3", "A", _sum("y3", "Y", _density(joint, z, _b("a3", "A"), _b("y3", "Y"))))

    def mu(z):
        return Mul((n1(z), Pow(d1(z), -1)))

    z_obs = Obs("Z")
    psi = _sum("z4", "Z", Mul((pz(_b("z4", "Z")), mu(_b("z4", "Z")))))
    weighted = Mul((Indicator(Obs("A"), F(1)), pz(z_obs), Pow(d1(z_obs), -1),
                    Add((Obs("Y"), _neg(mu(z_obs))))))
    return Add((weighted, mu(z_obs), _neg(psi)))


def _h15():
    from benchmarks.generalisation.dev import H15_dag_ate_efficient_adjustment as module
    return module


def _discrete(law):
    return DiscreteLaw(tuple(law.coords), tuple(law.atoms), tuple(law.masses), law.name)


def test_h15_shape_projection_replays_and_equals_the_paper_eif():
    module = _h15()
    assert tuple(module.laws()[0].coords) == ("Z", "A", "Y")
    tangent = compile_factorized(("Z", "A", "Y"), tuple(Factor(v, pa) for v, pa in module.PARENTS),
                                 declared_independence=True)
    phi = _h15_raw_influence_function()
    projection = project_symbolic(tangent, phi)
    assert projection.ok and len(projection.block_nodes) == 3
    node = projection.node
    assert _has_raw_inside_average(node)
    laws = [_discrete(law) for law in module.laws()]
    decoded = _assert_replays(node, laws)
    for harness_law, law in zip(module.laws(), laws):
        observations = [dict(zip(law.coords, pt)) for pt in law.support]
        reference = [F(module.phi_ref(harness_law, o)) for o in observations]
        assert _values(decoded, law) == reference
        assert _values(phi, law) != reference, "the DAG projection must change φ"


def test_h15_shape_rendering_passes_harness_layer_four_against_the_reference():
    from benchmarks.literature_eif.harness.runner import _numeric_layer
    from benchmarks.literature_eif.harness.status import NumericalStatus

    module = _h15()
    tangent = compile_factorized(("Z", "A", "Y"), tuple(Factor(v, pa) for v, pa in module.PARENTS),
                                 declared_independence=True)
    node = project_symbolic(tangent, _h15_raw_influence_function()).node
    plan = module.CASE.resolved_numeric()
    report = _numeric_layer(plan, to_sympy(raw_from_json(raw_to_json(node))))
    assert report["reference_selfcheck"] == "PASS", report
    assert report["status"] == NumericalStatus.PASS.value, report
    assert report["max_abs_difference"] == 0.0


# ---------------------------------------------------------------------------
# What stays refused
# ---------------------------------------------------------------------------
_XY = _joint(("X", "Y"))
_LAW = DiscreteLaw(("X", "Y"), ((F(0), F(1)), (F(0), F(4)), (F(2), F(1)), (F(2), F(4))),
                   (F(1, 10), F(2, 10), F(3, 10), F(4, 10)))


def _closed_body():
    """``Σ_y y f(X, y)`` with ``X`` the averaged observation's coordinate."""
    return _sum("c", "Y", Mul((_b("c", "Y"), _density(_XY, Obs("X"), _b("c", "Y")))))


def test_closed_raw_body_average_has_its_independent_finite_sum_value():
    conditional = CondExp(_closed_body(), ("X",))
    marginal = Expectation(_closed_body())
    for node in (conditional, marginal):
        _assert_replays(node, [_LAW])
    # Σ_y y P(X=x, Y=y): x=0 -> 1/10 + 8/10, x=2 -> 3/10 + 16/10.
    g = {F(0): F(9, 10), F(2): F(19, 10)}
    assert _values(conditional, _LAW) == [g[x] for x, _ in _LAW.support]
    assert _values(marginal, _LAW) == [F(3, 10) * g[F(0)] + F(7, 10) * g[F(2)]] * 4


@pytest.mark.parametrize("label", ["outer_capture", "inner_average_capture",
                                   "coordinate_mismatch"])
def test_captures_and_mismatched_binders_stay_refused(label):
    if label == "outer_capture":
        # The average reads the enclosing integral's binder.
        node = _sum("b", "X", Expectation(Mul((_b("b", "X"), _closed_body()))))
    elif label == "inner_average_capture":
        # The outer body is closed, but the inner average captures its binder.
        node = Expectation(_sum("c", "Y", Mul((_b("c", "Y"),
                                               CondExp(_b("c", "Y"), ("X",)),
                                               _density(_XY, Obs("X"), _b("c", "Y"))))))
    else:
        node = Expectation(_sum("c", "Y", Mul((_b("c", "X"),
                                               _density(_XY, Obs("X"), _b("c", "Y"))))))
    with pytest.raises(ValueError, match="closed compact body|lexical binder"):
        raw_to_json(node)


def test_hand_edited_payload_capturing_an_outer_binder_is_refused():
    record = json.loads(raw_to_json(Add((CondExp(_closed_body(), ("X",)),
                                         _sum("b", "X", _b("b", "X"))))))
    # Move the closed average under the outer integral and point its inner bound
    # at the OUTER binder: well-scoped JSON, but a capture.
    average, outer = record["node"]["args"]
    if average["op"] != "condexp":
        average, outer = outer, average
    inner_integral = average["body"]
    inner_integral["body"]["args"] = [
        {"op": "bound", "binder": "b", "coordinate": "X"} if arg.get("op") == "bound" else arg
        for arg in inner_integral["body"]["args"]]
    outer["body"] = {"op": "add", "args": [outer["body"], average]}
    record["node"] = outer
    with pytest.raises(ValueError, match="closed compact body|malformed|lexical binder"):
        raw_from_json(json.dumps(record))
