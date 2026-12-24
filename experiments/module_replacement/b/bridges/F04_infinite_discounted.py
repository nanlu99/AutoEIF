"""Bridge F04_infinite_discounted: reference alphabet -> kernel SymPy (lifted spec, kind discounted_policy_value,
model factorized M_3 on (S, A, R, S_next), gamma = 1/2, policy pi_e and initial law nu0 known)."""

DOC = r"""
Sources read: grading/refs/F04_infinite_discounted.py (atom definitions and oracle `_solve`/`_atoms`);
src/autoeif/numeric_discounted.py `values`, `occupancy`, `nuisances_of` (the kernel's DEFINITIONS of every head);
the system's run on the reference problem.

atom     kernel text                               why (same definition)
R        R_star                                    observed reward
w_S      w(S_star)                                 reference d^e(S)/P_S(S), d^e the NORMALISED discounted occupancy; kernel
                                                   `w` = d[s]/pS[s], d = (1-gamma)(I - gamma M^T)^{-1} nu0   (identical)
eta      eta(S_star, A_star)                       pi_e(a|s)/pi_b(a|s); kernel `eta` = pe/(pSA/pS)
q_SA     q(S_star, A_star)                         UN-normalised Q: rbar + gamma P v; kernel `q` = rbar + gamma*sum P v
v_next   v(S_next_star)                            v(s') = sum_a pi_e(a|s') q(s',a) = (I - gamma M)^{-1} r_pi; kernel `v`
v_S      v(S_star)                                 the same registered head at the current state (wrong answers only)
qb_SA    Expectation(R, A_star, S_star)            E[R | S, A]; generic conditional mean (the kernel's own compiled
                                                   derivative contains exactly this node: (E| (A S) (obs R)))
gam      Rational(1, 2)                            the spec's gamma is the literal 1/2 (no symbol in the kernel problem)
psi      Expectation(nu0(S)*v(S)/f_S(S))/2         psi = (1-gamma) int nu0(s) v(s) ds (kernel: psi_discounted =
                                                   (1-gamma) sum nu0 v).  The kernel candidate has NO centring scalar, and
                                                   a raw Integral(nu0*v) is refused by the IR ("drawn from no bound
                                                   law"), so the integral is written against P_S by the exact change of
                                                   measure nu0/f_S (f_S = registered density of S; needs p_S > 0 where
                                                   nu0 > 0, which the kernel's overlap condition w < inf implies).
                                                   Composite map; only the two controls that add/subtract psi use it.
No CELLS (R is the only observed atom and the kernel writes it as the raw coordinate).
"""

BRIDGE = {
    "R": "R_star",
    "w_S": "w(S_star)",
    "eta": "eta(S_star, A_star)",
    "q_SA": "q(S_star, A_star)",
    "v_next": "v(S_next_star)",
    "v_S": "v(S_star)",
    "qb_SA": "Expectation(R, A_star, S_star)",
    "gam": "Rational(1, 2)",
    "psi": "Expectation(nu0(S)*v(S)/f_S(S))/2",
}

NOT_EXPRESSIBLE = {}

VARIANTS = {
    # logged alternative for the target scalar: the IPW identity psi = E_P[w eta R] (true at every law of M_3
    # with overlap; an identity, not the definition)
    "psi_ipw": {"psi": "Expectation(w(S)*eta(S, A)*R)"},
}
