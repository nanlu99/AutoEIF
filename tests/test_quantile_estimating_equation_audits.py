"""Audits of the estimating-equation routes on the quantile (corpus case A09).

Multiple continuous densities/quantiles, correct root and density
binding, zero density, atom at the quantile, non-unique root, τ at the
endpoints, wrong sign/threshold/denominator; unsupported or non-regular
controls must not inherit the regular certificate. Each check runs on a law
built for it, with a test that the law has the feature.
"""
from __future__ import annotations

import dataclasses
import tempfile
from fractions import Fraction

import numpy as np
import pytest
from _gate_access import checked_candidate

from autoeif.formal import routes as R
from autoeif.ir import Add, Const, Density, IRNode, Mul, Obs, ScalarParam, Step
from autoeif.numeric_continuous import build_law, verify_candidate_continuous
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec


def _quantile(tau: str):
    return {"estimand": {"kind": "estimating_equation", "parameter": "q",
                         "bracket": [-1, 1],
                         "score": [{"indicators": [{"of": "Y", "op": "<=",
                                                    "at": "parameter"}]},
                                   {"coeff": f"-{tau}"}]},
            "model": {"kind": "nonparametric", "observation": ["Y"]}}


def _spec(d):
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def _node(d):
    # Continuous layer skipped for speed => the output gate withholds the
    # candidate; these audits examine the CHECKED candidate (tests/_gate_access.py).
    with tempfile.TemporaryDirectory() as tmp:
        return checked_candidate(run(_spec(d), artifact_dir=tmp, skip_formal=True,
                                     skip_continuous=True))


def _law(density, label, breaks=()):
    return build_law(("Y",), [(-1.0, 1.0)], density, nodes=40, label=label,
                     breaks=[list(breaks)] if breaks else ())


def _uniform(pts):
    return np.full(pts.shape[0], 0.5)


def _tilted(pts):
    return 0.5 * (1.0 + 0.6 * pts[:, 0])


def _bump(pts):
    y = pts[:, 0]
    return (3.0 / 4.0) * (1.0 - y ** 2)        # Epanechnikov on [-1, 1]


# ---------------------------------------------------------------------------
# Multiple quantiles and densities; correct root and density binding
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tau", ["1/4", "1/2", "3/4"])
@pytest.mark.parametrize("density,label", [(_uniform, "uniform"), (_tilted, "tilted"),
                                           (_bump, "epanechnikov")])
def test_the_derived_quantile_passes_on_several_laws_and_levels(tau, density, label):
    spec = _spec(_quantile(tau))
    res = verify_candidate_continuous(spec, _node(_quantile(tau)), laws=[_law(density, label)])
    assert res.status == "PASS", (tau, label, res.to_dict())


def _shift_density_point(node: IRNode, delta: Fraction) -> IRNode:
    """The density evaluated at q + δ instead of at the root q."""
    if isinstance(node, Density):
        return Density(node.coord, Add((node.at, Const(delta))))
    if not dataclasses.is_dataclass(node):
        return node
    ch = {}
    for f in dataclasses.fields(node):
        v = getattr(node, f.name)
        if isinstance(v, IRNode):
            ch[f.name] = _shift_density_point(v, delta)
        elif isinstance(v, tuple) and v and all(isinstance(x, IRNode) for x in v):
            ch[f.name] = tuple(_shift_density_point(x, delta) for x in v)
    return dataclasses.replace(node, **ch) if ch else node


def _shift_threshold(node: IRNode, delta: Fraction) -> IRNode:
    """1{Y ≤ q + δ} instead of 1{Y ≤ q}."""
    if isinstance(node, Step):
        return Step(Add((node.arg, Const(delta))))
    if not dataclasses.is_dataclass(node):
        return node
    ch = {}
    for f in dataclasses.fields(node):
        v = getattr(node, f.name)
        if isinstance(v, IRNode):
            ch[f.name] = _shift_threshold(v, delta)
        elif isinstance(v, tuple) and v and all(isinstance(x, IRNode) for x in v):
            ch[f.name] = tuple(_shift_threshold(x, delta) for x in v)
    return dataclasses.replace(node, **ch) if ch else node


@pytest.mark.parametrize("name", ["density_off_the_root", "threshold_off_the_root",
                                  "double_density", "sign"])
def test_a_misbound_candidate_is_refuted_on_a_tilted_law(name):
    """The density must be at the root, the threshold at the root, the
    denominator f and the sign negative; each wrong version is refuted."""
    d = _quantile("1/3")
    node = _node(d)
    mutant = {"density_off_the_root": _shift_density_point(node, Fraction(1, 10)),
              "threshold_off_the_root": _shift_threshold(node, Fraction(1, 10)),
              "double_density": Mul((Const(Fraction(1, 2)), node)),
              "sign": Mul((Const(Fraction(-1)), node))}[name]
    law = _law(_tilted, "tilted")
    ok = verify_candidate_continuous(_spec(d), node, laws=[law])
    assert ok.status == "PASS", ok.to_dict()
    bad = verify_candidate_continuous(_spec(d), mutant, laws=[law])
    assert bad.status == "FAIL", (name, bad.to_dict())


# ---------------------------------------------------------------------------
# Non-regular laws and levels: refused, never passed
# ---------------------------------------------------------------------------
def test_zero_density_on_an_interval_makes_the_root_non_unique():
    """The median of a law with a gap is any point of the gap: not identified."""
    def gap(pts):
        y = pts[:, 0]
        return np.where(np.abs(y) >= 0.5, 1.0, 0.0)
    law = _law(gap, "gap", breaks=(-0.5, 0.5))
    res = verify_candidate_continuous(_spec(_quantile("1/2")), _node(_quantile("1/2")),
                                      laws=[law])
    assert res.status != "PASS", res.to_dict()


def test_zero_density_at_the_quantile_is_not_a_pass():
    """f(q) = 0 at an otherwise unique median: the influence function does not
    exist (it divides by zero). The layer must not report a number as a pass."""
    def vanishing(pts):
        y = pts[:, 0]
        return 1.5 * y ** 2                     # density 0 exactly at the median 0
    law = _law(vanishing, "vanishing-at-median", breaks=(0.0,))
    assert abs(law.expect(law.col("Y") <= 0.0) - 0.5) < 1e-12
    res = verify_candidate_continuous(_spec(_quantile("1/2")), _node(_quantile("1/2")),
                                      laws=[law])
    assert res.status != "PASS", res.to_dict()


@pytest.mark.parametrize("tau", ["0", "1"])
def test_tau_at_an_endpoint_gets_no_route_and_no_pass(tau):
    d = _quantile(tau)
    spec = _spec(d)
    node = _node(d)
    assert R.ee_threshold_form(spec) is None
    assert R.select_route(spec, node) is None
    res = verify_candidate_continuous(spec, node, laws=[_law(_uniform, "uniform")])
    assert res.status != "PASS", res.to_dict()


def test_an_atom_at_the_quantile_is_outside_both_numerical_layers(tmp_path):
    """A law with an atom has no density at it: the discrete layer declares
    itself inapplicable and the run carries no numerical pass from it."""
    from autoeif.numeric import DiscreteLaw

    atom = DiscreteLaw(("Y",), ((Fraction(0),), (Fraction(1),)), (Fraction(1, 2), Fraction(1, 2)),
                       "atom-at-median")
    r = run(_spec(_quantile("1/2")), artifact_dir=tmp_path, skip_formal=True,
            skip_continuous=True, laws=[atom])
    assert r.numerical.status == "UNSUPPORTED", r.numerical.to_dict()


def test_strict_and_closed_thresholds_are_numerically_indistinguishable():
    """Why the threshold convention is decided by the kernel: under a law with
    a density, 1{Y < q} and 1{Y ≤ q} differ on a null set, so the continuous
    layer passes both; the Lean route refuses the strict one (see
    test_estimating_equation_threshold_route)."""
    from autoeif.ir import StrictStep

    d = _quantile("1/3")
    node = _node(d)

    def strict(n):
        if isinstance(n, Step):
            return StrictStep(n.arg)
        if not dataclasses.is_dataclass(n):
            return n
        ch = {}
        for f in dataclasses.fields(n):
            v = getattr(n, f.name)
            if isinstance(v, IRNode):
                ch[f.name] = strict(v)
            elif isinstance(v, tuple) and v and all(isinstance(x, IRNode) for x in v):
                ch[f.name] = tuple(strict(x) for x in v)
        return dataclasses.replace(n, **ch) if ch else n

    res = verify_candidate_continuous(_spec(d), strict(node), laws=[_law(_tilted, "tilted")])
    assert res.status == "PASS", res.to_dict()


def test_the_unregular_score_shapes_do_not_reach_the_threshold_route():
    for d in (_quantile("0"), _quantile("1")):
        assert R.ScalarEstimatingEquationThreshold().why_not(_spec(d), _node(d))
    # A density in a candidate that is not the thresholded coordinate's.
    spec = _spec(_quantile("1/3"))
    alien = Mul((Obs("Y"), Density("Z", ScalarParam("q"))))
    assert not R.ScalarEstimatingEquationThreshold().applies(spec, alien)


def test_refinement_uses_the_laws_own_density():
    """A caller's law named like a reference law is refined as ITSELF.

    The convergence check refines a caller's law with that law's own density,
    never by looking its label up in the reference library: this law --
    labelled "uniform" but with a triangular density -- is not compared against
    the uniform law."""
    from autoeif.numeric_continuous import _refine

    def triangular(pts):
        return 1.0 - np.abs(pts[:, 0])
    law = _law(triangular, "uniform", breaks=(0.0,))
    fine = _refine(_spec(_quantile("1/3")), law, 60)
    y = fine.col("Y")
    assert abs(fine.expect(np.abs(y)) - 1.0 / 3.0) < 1e-12      # E|Y| under the triangle
    assert abs(law.expect(np.abs(law.col("Y"))) - 1.0 / 3.0) < 1e-12
