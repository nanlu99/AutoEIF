"""A16 -- Psi = E[Y] in a model whose ``p(A|X)`` block is KNOWN.

A positive, restricted-tangent case. Knowing one factor of the chain
factorisation removes its score block, so the tangent space shrinks to
``T = T_X (+) T_{Y|X,A}``, a proper subspace of ``L^2_0(P)``. The gradient
``Y - E[Y]`` does not lie in that subspace: it is a gradient but not the
efficient influence function for this model. The efficient influence function
is the projection of any gradient onto ``T``,

    phi*(O) = (Y - E[Y | X, A]) + (E[Y | X] - E[Y]),

(Bickel, Klaassen, Ritov and Wellner 1993, Ch. 3), transcribed in
``references/A_classical.py``.

The case runs the public pipeline with its DEFAULT settings: the derived
gradient is projected onto the declared tangent space (``project_onto_tangent``
is not switched off) and the candidate is the projection. The kernel writes it
as ``-E[Y-EY] + E[Y-EY|X] - E[Y-EY|A,X] + (Y-EY)``, which equals ``phi*`` because
``E[Y - EY] = 0``. The ordinary comparison layers accept that equivalent form:
the printed atoms are identified with the reference's quantities in the
``notation_map`` below and equality follows by algebra; layers 4-5 then check the
two formulas on exact finite laws and the derivative identity along the scores of
the model's own tangent space (the A block is removed).

With the projection switched OFF the unprojected gradient ``Y - E[Y]`` is refuted
with ``CANDIDATE_NOT_EFFICIENT_FOR_MODEL``; that is the negative control
``A16_projection_off_control.py`` (tested in ``tests/test_a16_projection_diagnostic.py``,
executed record ``experiments/projection_ablation``), not a corpus row.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product

import sympy as sp

from ..harness.case import NumericPlan, SymbolicPlan, case
from ..harness.dgp import FiniteLaw, random_laws
from ..harness.typed_atoms import typed_atom_values
from ..references import A_classical as ref

SPEC_PATH = "examples/specs/factorized_known_propensity.json"

#: The chain X -> A -> Y with the A block known: the tangent space is the sum of
#: the X block and the Y | (X, A) block only.
_KEPT_BLOCKS = (("X", ()), ("Y", ("X", "A")))


def _laws():
    return random_laws(["X", "A", "Y"], {"X": [0, 1], "A": [0, 1], "Y": [0, 1, 2]},
                       n_laws=3, seed=20261218)


def psi(law: FiniteLaw) -> Fraction:
    """E[Y], by direct summation."""
    return law.expect(lambda o: o["Y"])


def phi_ref(law: FiniteLaw, o) -> Fraction:
    """phi* = (Y - E[Y|X,A]) + (E[Y|X] - E[Y]) at observation ``o``."""
    e_xa = law.cond_expect(lambda p: p["Y"], lambda p: p["X"] == o["X"] and p["A"] == o["A"])
    e_x = law.cond_expect(lambda p: p["Y"], lambda p: p["X"] == o["X"])
    return (o["Y"] - e_xa) + (e_x - psi(law))


def tangent_scores(law: FiniteLaw):
    """Scores of the one-factor tilts of the KNOWN-A model: the X block and the
    Y | (X, A) block (the A block is removed), so the reference is checked only
    along paths that stay in the model."""
    out = []
    for v, pa in _KEPT_BLOCKS:
        for u in product(*(law.values(c) for c in pa)):
            cell = dict(zip(pa, u))
            mass = law.marginal_prob(cell)
            if mass == 0:
                continue
            for x in law.values(v):
                prob = law.marginal_prob({**cell, v: x}) / mass
                out.append(lambda o, cell=cell, v=v, x=x, prob=prob: (
                    Fraction(all(o[c] == w for c, w in cell.items()))
                    * (Fraction(o[v] == x) - prob)))
    return out


def _numeric():
    return NumericPlan(laws=_laws(), psi=psi, phi_ref=phi_ref,
                       atom_values=typed_atom_values,
                       tangent_scores=tangent_scores, point_mass_path_legal=False,
                       rational_model_evaluation=True)


def _symbolic() -> SymbolicPlan:
    """The candidate's printed atoms, identified with the reference's quantities.

    AutoEIF prints the projection as
    ``-E[Y-EY] + E[Y-EY | X] - E[Y-EY | A,X] + E[Y-EY | A,X,Y]``. Each printed atom
    is identified here, visibly, with its meaning in the reference alphabet: the
    unconditional atom is the mean of a centred variable (zero), the two
    conditional atoms are the conditional means minus ``E[Y]``, and the atom
    conditioned on the whole observation is ``Y - E[Y]``. The comparison then
    establishes, by algebra, that the sum is the published ``phi*``.
    """
    return SymbolicPlan(
        reference=ref.FACTORIZED_KNOWN_PROPENSITY,
        notation_map={
            "Expectation(Y - Expectation(Y))": sp.Integer(0),
            "Expectation(Y - Expectation(Y), X_star)": ref.mu_X - ref.E_Y,
            "Expectation(Y - Expectation(Y), A_star, X_star)": ref.mu_XA - ref.E_Y,
            "Expectation(Y - Expectation(Y), A_star, X_star, Y_star)": ref.Y - ref.E_Y,
        },
        alphabet=[ref.Y, ref.E_Y, ref.mu_XA, ref.mu_X],
        reference_centered=True,
    )


#: The point-mass path leaves the KNOWN-A model (``point_mass_path_legal=False``):
#: the numerical layer perturbs only along the model's own tangent scores. The
#: formal lane (Lean) certifies the candidate against the declared tangent, see
#: ``proof_scope`` in the manifest.
CASE = case(
    benchmark_id="A16_factorized_known_propensity",
    surface="typed_spec",
    spec_path=SPEC_PATH,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
