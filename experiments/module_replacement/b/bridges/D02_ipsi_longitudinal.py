"""Bridge D02_ipsi_longitudinal -> kernel SymPy (lifted spec, kind incremental_propensity_longitudinal;
observation (X1, A1, X2, A2, Y); delta symbolic)."""

DOC = r"""
Sources: grading/refs/D02_ipsi_longitudinal.py (atoms, oracle `_atoms`); src/autoeif/numeric.py `_IPSI2Parts`
(pi1(x1)=P(A1=1|X1), pi2(x1,a1,x2)=P(A2=1|X1,A1,X2), mu(x1,a1,x2,a2)=E[Y|X1,A1,X2,A2],
m1(x1,a1)=E[R2|X1,A1=a1], R2 the q_2-weighted regression); pipeline `_ipsi2_nuisance_impls` (call order =
conditioning coordinates SORTED BY NAME: pi2(A1, X1, X2), mu(A1, A2, X1, X2); m11/m10 = m1(x1, 1/0)).

atom    kernel text
Y,A1,A2 Y_star, A1_star, A2_star            (binary; kernel candidate writes 1{A_t=1} as A_t_star)
pi1     pi1(X1_star)
pi2     A1*pi2(1,X1*,X2*) + (1-A1)*pi2(0,X1*,X2*)          [pi_2 at the observed H_2 = (X1, A1, X2)]
mu2_a   A1*mu(1,a,X1*,X2*) + (1-A1)*mu(0,a,X1*,X2*)        [E[Y|H_2, A_2=a]]
m1_1    m11(X1_star);  m1_0 -> m10(X1_star)
delta   delta
psi     psi_plug
m1u_a   Expectation(Y, Eq(A1, a), Eq(X1, X1_star))   (wrong answers only; the alphabet's def_latex is literally
        E[Y | H_1, A_1 = a]; kernel generic conditional expectation)  -- the form converts and evaluates.

The observed-A1 resolution follows the reference's own cell semantics (see E02 bridge).  VARIANT "obsarg":
pi2(A1_star, X1_star, X2_star), mu(A1_star, a, X1_star, X2_star).
The kernel's numerical test evaluates symbolic delta at {1/2, 1, 2, 5}; the reference's oracle uses delta = 2 and
the atom `delta` is symbolic (KNOWN), so there is no literal-constant issue here.
"""


def _make(pi2, mu1, mu0):
    return {
        "Y": "Y_star", "A1": "A1_star", "A2": "A2_star",
        "pi1": "pi1(X1_star)", "pi2": pi2, "mu2_1": mu1, "mu2_0": mu0,
        "m1_1": "m11(X1_star)", "m1_0": "m10(X1_star)",
        "m1u_1": "Expectation(Y, Eq(A1, 1), Eq(X1, X1_star))",
        "m1u_0": "Expectation(Y, Eq(A1, 0), Eq(X1, X1_star))",
        "delta": "delta", "psi": "psi_plug",
    }


BRIDGE = _make("(A1_star*pi2(1, X1_star, X2_star) + (1 - A1_star)*pi2(0, X1_star, X2_star))",
               "(A1_star*mu(1, 1, X1_star, X2_star) + (1 - A1_star)*mu(0, 1, X1_star, X2_star))",
               "(A1_star*mu(1, 0, X1_star, X2_star) + (1 - A1_star)*mu(0, 0, X1_star, X2_star))")
NOT_EXPRESSIBLE = {}
VARIANTS = {"obsarg": _make("pi2(A1_star, X1_star, X2_star)", "mu(A1_star, 1, X1_star, X2_star)",
                            "mu(A1_star, 0, X1_star, X2_star)")}


def _ind(name, v):
    return f"{name}_star" if v else f"(1 - {name}_star)"


# Cell list (read by bridge_lib for the `cells` variant): the four (A1, A2) cells of the kernel's candidate;
# inside a cell the H_2 atoms are the kernel's level applications at that a1.
CELL_LIST = [({"A1": a1, "A2": a2}, _ind("A1", a1) + "*" + _ind("A2", a2),
              {"pi2": f"pi2({a1}, X1_star, X2_star)", "mu2_1": f"mu({a1}, 1, X1_star, X2_star)",
               "mu2_0": f"mu({a1}, 0, X1_star, X2_star)"})
             for a1 in (1, 0) for a2 in (1, 0)]
