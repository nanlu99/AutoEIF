"""D03 — the same IPSI estimand at delta = 1, where the answer is known exactly.

Kennedy, p. 3: "(if delta = 1 then q_t = pi_t so the treatment process is left
unchanged)". The paper builds its null hypothesis on that fact
(``H_0: psi(delta) = E(Y)`` for all delta, p. 15). So at delta = 1:

    psi(1) = E(Y)      and      the EIF of psi(1) is    Y - E(Y).

That makes this the cheapest possible falsifier for the whole family, and a
sharp one. The intervention still *depends on* pi at delta = 1 — the shifted
propensity is q(x) = pi(x), a non-constant functional of P — so the chain-rule
term Kennedy identifies is still generated. It has to cancel against the rest,
exactly, leaving nothing but Y - E(Y). A deriver that drops the term, or that
keeps a wrong version of it, cannot land on Y - E(Y) here.

Note which singularity this is and is not. The *Theorem 2* display has a **removable
singularity at delta = 1**: its first bracket is
divided by ``delta/(1-delta)`` — coded literally that raises ZeroDivisionError,
and the algebraically identical multiplicative form ``[...] * (1-delta)/delta``
must be used instead. Corollary 2 has no such factor and is perfectly regular at
delta = 1, so nothing here needs that workaround; D01 evaluates one of its four
laws at delta = 1 for the same reason.

delta is handed to AutoEIF as the literal ``sp.Integer(1)``, not as a symbol
later substituted, so the collapse has to happen inside AutoEIF's own pipeline.
"""
from __future__ import annotations

from fractions import Fraction as F

import sympy as sp

from ..harness.case import DslBundle, NumericPlan, SymbolicPlan, case
from ..references import D_kennedy as ref
from . import D01_ipsi_single as d01

#: Registry names here are ``pid1`` / ``mu1d1`` / ``mu0d1``. AutoEIF's Nuisance
#: registry is process-global and rejects two distinct Nuisances sharing a name,
#: so D01 and D03 must not collide even if some caller runs both in one process.
SUFFIX = "d1"


def build() -> DslBundle:
    """The D01 estimand with delta pinned to the literal 1."""
    return d01.build(suffix=SUFFIX, delta_expr=sp.Integer(1))


# ------------------------------------------------------------------- layer 1

#: At delta = 1 the three scalar functionals lose their denominator
#: (D = 1*pi + 1 - pi = 1), so AutoEIF prints E[mu1*pi], E[mu0] and E[mu0*pi].
#: Their combination E[mu1*pi] + E[mu0] - E[mu0*pi] is E[pi*mu1 + (1-pi)*mu0],
#: which is E(Y) by iterated expectation — the identity this case is about. It
#: is written out in the reference rather than asserted, and the numerical layer
#: checks it independently by computing psi as E_P[Y] straight off the law.
_PSI_ATOMS = {
    "Expectation(mu1d1(X)*pid1(X))": ref.E1_D1,
    "Expectation(mu0d1(X))": ref.E0_D1,
    "Expectation(mu0d1(X)*pid1(X))": ref.E0b_D1,
}


def _symbolic() -> SymbolicPlan:
    return SymbolicPlan(
        reference=ref.COROLLARY_2_AT_DELTA_1,
        notation_map=d01._notation_map(SUFFIX, _PSI_ATOMS),
        alphabet=[ref.Y, ref.A, ref.pi_x, ref.mu1_x, ref.mu0_x, ref.f_x,
                  ref.E1_D1, ref.E0_D1, ref.E0b_D1],
        reference_centered=ref.CENTERED,
    )


# ------------------------------------------------------------- layers 4 and 5

def _psi(law) -> F:
    """psi(1) = E_P[Y], by direct summation.

    This is the degenerate-case claim itself, so it is computed the way the
    claim states it — as the mean of Y — and NOT through Corollary 1. Corollary
    1 at delta = 1 gives E[pi*mu1 + (1-pi)*mu0]; that the two agree is exactly
    what the reference self-check then verifies on every law.
    """
    return law.expect(lambda o: o["Y"])


def _phi_ref(law, o) -> F:
    """Y - E(Y): Corollary 2 evaluated at delta = 1."""
    return F(o["Y"]) - _psi(law)


def _numeric() -> NumericPlan:
    plan = d01.make_numeric(SUFFIX, _psi, _phi_ref)
    # Same laws, same atom bridge, but delta is the constant 1 on all of them.
    return NumericPlan(
        laws=plan.laws, psi=_psi, phi_ref=_phi_ref,
        atom_values=d01.make_atom_values(SUFFIX, lambda law: F(1)),
        tangent_scores=plan.tangent_scores,
        point_mass_path_legal=True,
        approximation_note=plan.approximation_note,
    )


CASE = case(
    benchmark_id="D03_ipsi_delta_one",
    surface="dsl",
    build=build,
    symbolic_factory=_symbolic,
    numeric_factory=_numeric,
)
