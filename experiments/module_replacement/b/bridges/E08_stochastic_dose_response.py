"""Bridge E08_stochastic_dose_response -> kernel SymPy (lifted spec, kind stochastic_dose_response; observation
(Y, A, L); A continuous, L discrete)."""

DOC = r"""
Sources: grading/refs/E08_stochastic_dose_response.py; the system's run on the reference problem.
No registered nuisance: the kernel's vocabulary is f_A (marginal density of A), f_L (marginal pmf of L), f_A_L
(joint), the regression Expectation(Y, ...), and its three integrals.

atom     kernel text
Y        Y_star
varpi_A  f_A(A_star)
pi_AL    f_A_L(A_star, L_star)/f_L(L_star)                 [conditional density of A given L]
mu_LA    Expectation(Y, Eq(A, A_star), Eq(L, L_star))
T_A      Integral(f_L(L)*Expectation(Y, L, Eq(A, A_star)), (L, -oo, oo))     [int mu(l,A) P_L(dl)]
T_L      Integral(f_A(A)*Expectation(Y, A, Eq(L, L_star)), (A, -oo, oo))     [int mu(L,a) varpi(a) da]
psi      Integral(Expectation(Y, A, L)*f_A(A)*f_L(L), (A, -oo, oo), (L, -oo, oo))   [kernel's centring constant]
intpi_A  f_A(A_star)        -- int pi(A|l) P_L(dl) IS the marginal density of A (the reference's own identity
         `marginal_density`, and the alphabet lists the integral as a def_form of varpi_A); a literal
         Integral(f_A_L(A_star, L), (L, ...)) is not used.
The three integrals are copied verbatim from the kernel's own candidate (same binder names).
"""

BRIDGE = {
    "Y": "Y_star",
    "varpi_A": "f_A(A_star)",
    "pi_AL": "(f_A_L(A_star, L_star)/f_L(L_star))",
    "mu_LA": "Expectation(Y, Eq(A, A_star), Eq(L, L_star))",
    "T_A": "Integral(f_L(L)*Expectation(Y, L, Eq(A, A_star)), (L, -oo, oo))",
    "T_L": "Integral(f_A(A)*Expectation(Y, A, Eq(L, L_star)), (A, -oo, oo))",
    "intpi_A": "f_A(A_star)",
    "psi": "Integral(Expectation(Y, A, L)*f_A(A)*f_L(L), (A, -oo, oo), (L, -oo, oo))",
}
NOT_EXPRESSIBLE = {}
