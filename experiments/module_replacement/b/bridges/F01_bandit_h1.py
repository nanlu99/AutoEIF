"""Bridge F01_bandit_h1: reference alphabet -> kernel SymPy (lifted spec, kind trajectory_policy_value, one stage
(S0, A0, R), nonparametric model, policy pi_e known)."""

DOC = r"""
Sources read: grading/refs/F01_bandit_h1.py (atoms, oracle `_atoms`); the system's run on the reference problem
(kernel candidate, registered heads: nuisance pi_e(a, s); density heads f_S0(s) [marginal density of S0] and
f_S0_A0(s, a) [joint density of (S0, A0)], both from the DensityBinding table); src/autoeif/numeric_policy.py.
Kernel conventions: pi_e takes (action, state); pi_b(a|s) = f_S0_A0(s, a)/f_S0(s).

atom   kernel text                                                        why
R      R_star                                                             observed reward
eta    f_S0(S0_star)*pi_e(A0_star, S0_star)/f_S0_A0(S0_star, A0_star)     pi_e(A|S)/pi_b(A|S), pi_b = f_S0_A0/f_S0
q_SA   Expectation(R, A0_star, S0_star)                                   E[R | S, A]   (IR: (E| (A0 S0) (obs R)))
v_S    Expectation(Expectation(R, A0, S0)*f_S0(S0)*pi_e(A0, S0)/f_S0_A0(S0, A0), S0_star)
       v(S) = int pi_e(a|S) q(S,a) sigma(da).  The IR has no integral against the counting/reference measure on
       actions, so the integral is written against P(A0 | S0) by the exact change of measure pi_e/pi_b
       (uniform rule used in every F bridge:  int pi_e(a|s) g(s,a) da := E[g(S,A) pi_e(A|S)/pi_b(A|S) | S = s];
       needs pi_b > 0 where pi_e > 0, the problem's overlap assumption).
psi    Expectation(Expectation(R*pi_e(A0, S0)/f_S0_A0(S0, A0), S0)*f_S0(S0))
       TARGET atom -> the kernel's own centring term for Psi(P) in its candidate (= E[v(S0)]).

VARIANT "idiom": v_S written exactly as the kernel's own candidate writes it,
f_S0(S0_star)*Expectation(R*pi_e(A0, S0)/f_S0_A0(S0, A0), S0_star)  (tower property applied; same function).
No CELLS (R is the only observed atom).
"""

_ETA0_D = "f_S0(S0)*pi_e(A0, S0)/f_S0_A0(S0, A0)"

BRIDGE = {
    "R": "R_star",
    "eta": "f_S0(S0_star)*pi_e(A0_star, S0_star)/f_S0_A0(S0_star, A0_star)",
    "q_SA": "Expectation(R, A0_star, S0_star)",
    "v_S": f"Expectation(Expectation(R, A0, S0)*{_ETA0_D}, S0_star)",
    "psi": "Expectation(Expectation(R*pi_e(A0, S0)/f_S0_A0(S0, A0), S0)*f_S0(S0))",
}

NOT_EXPRESSIBLE = {}

VARIANTS = {
    "idiom": {"v_S": "f_S0(S0_star)*Expectation(R*pi_e(A0, S0)/f_S0_A0(S0, A0), S0_star)"},
}
