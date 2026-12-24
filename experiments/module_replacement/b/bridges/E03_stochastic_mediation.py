"""Bridge E03_stochastic_mediation -> kernel SymPy (lifted spec, kind stochastic_mediation_tilt;
observation (Y, A, Z, W); epsilon symbolic)."""

DOC = r"""
Sources: grading/refs/E03_stochastic_mediation.py (atoms, oracle `_atoms`); src/autoeif/numeric.py `_SMTParts`
(m, g, e, phi by direct summation); src/autoeif/pipeline.py `_smt_nuisance_impls` (level first, then history);
the system's run on the reference problem.

atom     kernel text              why
Y        Y_star                   observed outcome
A        A_star                   binary exposure; the kernel's candidate writes 1{A=1} as A_star
Q1       m(1, Z_star, W_star)     _SMTParts.m(a,z,w) = E[Y|A=a,Z=z,W=w]
Q0       m(0, Z_star, W_star)
g1_W     g(1, W_star)             _SMTParts.g(a,w) = P(A=a|W=w)
e1_ZW    e(1, Z_star, W_star)     _SMTParts.e(a,z,w) = P(A=a|Z=z,W=w)
phi1_W   phi(1, W_star)           _SMTParts.phi(a,w) = sum_z m(a,z,w) P(z|w) = E[Q(a,Z,W)|W]
phi0_W   phi(0, W_star)
eps      epsilon                  the kernel's symbol for exp(delta) (reference: CONSTANT eps = e^delta = 2)
theta    psi_plug                 kernel's plug-in scalar for the target
phit1_W  Expectation(m(1, Z, W_star), Eq(A, 1), Eq(W, W_star))   literal definition E[Q(1,Z,W) | A=1, W]
phit0_W  Expectation(m(0, Z, W_star), Eq(A, 0), Eq(W, W_star))

phit_a (wrong answers only) is not a registered nuisance; it is written with the kernel's generic conditional
expectation, literally as defined (IR: (E|event ((A a)) (W) (nuisance m a (obs Z) (obs W)))).  The form converts, evaluates, and is numerically equal
to E[Y | A=a, W] (tower property) and different from phi(a, W), as it should be.  VARIANT "tower" uses
Expectation(Y, Eq(A, a), Eq(W, W_star)) instead.

CAVEAT (faithfulness of the reference problem, not of the map): the kernel's reference problem keeps epsilon
SYMBOLIC and its numerical test evaluates the identity at epsilon in {1/2, 1, 2, 5} (pipeline.DELTA_FAMILY); the
packet fixes e^delta = 2.  A candidate that writes the number 2 instead of e^delta (rather than `eps`) is correct
for the packet but will FAIL the kernel's numerics at epsilon != 2.
"""

SPEC_NOTE = ("The packet fixes e^delta = 2. The lifted benchmark spec keeps epsilon SYMBOLIC and the kernel tests it at "
             "{1/2, 1, 2, 5}, so a candidate that writes the number 2 is refuted for a reason that is not its own. Faithful reference "
             "problem for the packet: the same lifted spec with estimand.epsilon = 2, bridge variant 'eps2' "
             "(eps -> 2). Tested on the reference problem only.")

BRIDGE = {
    "Y": "Y_star",
    "A": "A_star",
    "Q1": "m(1, Z_star, W_star)",
    "Q0": "m(0, Z_star, W_star)",
    "g1_W": "g(1, W_star)",
    "e1_ZW": "e(1, Z_star, W_star)",
    "phi1_W": "phi(1, W_star)",
    "phi0_W": "phi(0, W_star)",
    "phit1_W": "Expectation(m(1, Z, W_star), Eq(A, 1), Eq(W, W_star))",
    "phit0_W": "Expectation(m(0, Z, W_star), Eq(A, 0), Eq(W, W_star))",
    "eps": "epsilon",
    "theta": "psi_plug",
}
NOT_EXPRESSIBLE = {}
VARIANTS = {"kd": {"A": "KroneckerDelta(1, A_star)"},
            # for a reference spec with "epsilon": 2 (see SPEC_NOTE): the constant atom is the packet's number
            "eps2": {"eps": "2"},
            "tower": {"phit1_W": "Expectation(Y, Eq(A, 1), Eq(W, W_star))",
                      "phit0_W": "Expectation(Y, Eq(A, 0), Eq(W, W_star))"}}

# Level indicators of the binary exposure, as the kernel's candidate and Lean route write them (A, 1 - A).
# CELLS is bridge_lib's hook (variant "cells", the default); CELL_LIST is the same thing in list form.
CELLS = {"A": {1: "A_star", 0: "(1 - A_star)"}}
CELL_LIST = [({"A": a}, "A_star" if a else "(1 - A_star)", {}) for a in (1, 0)]
