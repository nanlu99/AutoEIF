"""Generalisation-benchmark items H15/H16 are expressed on the typed DAG route.

Checks the ENCODING only, quickly and without running the pipeline:

* each typed spec parses and validates, compiles the DAG tangent its reference states
  (parent sets and the declared independence), and keeps the original label;
* the typed estimand is the item's estimand: AutoEIF's independent finite-law
  target evaluator, applied to the typed program, equals the module's own
  paper-definition ``psi`` on every reference law (no AutoEIF derivation involved);
* the module's reference EIF is mean zero, satisfies the derivative identity along
  every tilt score of the model (exact central differences with Richardson
  extrapolation on the harness's own tilted laws) and lies in the model's tangent
  space (exact Gram--Schmidt membership in the span of those scores).

H22 stays UNEXPRESSIBLE: its target needs event conditioning on {T >= m} and a
product-limit composition that the typed program cannot state without guessing.
"""
from __future__ import annotations

import importlib
import json
from fractions import Fraction
from pathlib import Path

import pytest

from autoeif.numeric import DiscreteLaw, psi_evaluator
from autoeif.spec import ProblemSpec
from benchmarks.literature_eif.harness.dgp import mean_zero_residual
from benchmarks.literature_eif.harness.status import EntrySurface
from benchmarks.literature_eif.harness.typed_atoms import typed_atom_values

REPO = Path(__file__).resolve().parents[1]
ITEMS = {
    "H15_dag_ate_efficient_adjustment": ("PASS-A", (("Y", ("Z",), ("A",)),)),
    "H16_markov_chain_mean": ("PASS-EQUIVALENT", (("Y", ("A",), ("M",)),)),
}


def _module(name):
    return importlib.import_module(f"benchmarks.generalisation.dev.{name}")


def _spec(module):
    spec = ProblemSpec.from_dict(json.loads((REPO / module.SPEC_PATH).read_text(encoding="utf-8")))
    spec.validate()
    return spec


def _discrete(law, coords):
    """The harness FiniteLaw as an AutoEIF DiscreteLaw in the spec's coordinate order."""
    idx = [law.coords.index(c) for c in coords]
    support = tuple(tuple(atom[i] for i in idx) for atom in law.atoms)
    return DiscreteLaw(tuple(coords), support, tuple(law.masses), law.name)


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_typed_encoding_compiles_the_declared_dag(name):
    module = _module(name)
    label, independences = ITEMS[name]
    assert module.ITEM.expected_label == label
    assert module.ITEM.input_status == "EXPRESSED"
    assert module.PRE_A1_SURFACE["input_status"] == "UNEXPRESSIBLE"
    assert module.CASE.surface == EntrySurface.TYPED_SPEC
    assert module.CASE.spec_path == module.SPEC_PATH
    spec = _spec(module)
    tangent = spec.model.tangent
    assert tangent.independences == independences
    assert not tangent.is_full and tangent.status == "TANGENT_UNVERIFIED"
    assert [(f.of, tuple(f.given)) for f in tangent.factors] == [
        (v, tuple(pa)) for v, pa in module.PARENTS]


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_typed_estimand_equals_the_paper_definition_on_reference_laws(name):
    module = _module(name)
    spec = _spec(module)
    evaluate = psi_evaluator(spec)
    for law in module.laws():
        assert evaluate(_discrete(law, spec.model.observation)) == module.psi(law)


def _gram_in_span(law, phi, scores):
    """Is ``phi`` in the span of ``scores`` in L2(law)? Exact Gram-Schmidt on the
    positive-mass support."""
    support = list(law.positive_support())
    masses = [m for _o, m in support]

    def dot(a, b):
        return sum((m * x * y for m, x, y in zip(masses, a, b)), Fraction(0))

    basis = []
    for s in scores:
        r = [Fraction(s(o)) for o, _m in support]
        for b, nb in basis:
            c = dot(r, b) / nb
            r = [x - c * y for x, y in zip(r, b)]
        n = dot(r, r)
        if n:
            basis.append((r, n))
    residual = [phi(o) for o, _m in support]
    for b, nb in basis:
        c = dot(residual, b) / nb
        residual = [x - c * y for x, y in zip(residual, b)]
    return dot(residual, residual) == 0


def _richardson_derivative(psi, law, score, h=Fraction(1, 10_000)):
    """d/dt psi(P(1 + t s)) at 0: Richardson-extrapolated exact central differences."""
    def central(step):
        return (psi(law.tilt(score, step)) - psi(law.tilt(score, -step))) / (2 * step)
    return (4 * central(h / 2) - central(h)) / 3


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_reference_eif_is_the_derivative_inside_the_dag_tangent(name):
    module = _module(name)
    plan = module.CASE.resolved_numeric()
    assert plan is not None and not plan.point_mass_path_legal
    # Layer 4: the generic typed-atom interpreter, no item-specific reading.
    assert plan.atom_values is typed_atom_values
    for law in plan.laws:
        def phi(o, law=law):
            return Fraction(module.phi_ref(law, o))
        scores = plan.tangent_scores(law)
        assert scores and mean_zero_residual(law, phi) == 0
        for score in scores:
            target = law.expect(lambda o, score=score: phi(o) * score(o))
            derivative = _richardson_derivative(plan.psi, law, score)
            assert abs(derivative - target) <= Fraction(1, 10**8), (name, law.name)
        assert _gram_in_span(law, phi, scores)


def test_h22_remains_unexpressible_with_its_reason():
    module = _module("H22_rmst_discrete_trial")
    assert module.ITEM.input_status == "UNEXPRESSIBLE"
    assert module.CASE.surface == EntrySurface.NONE
