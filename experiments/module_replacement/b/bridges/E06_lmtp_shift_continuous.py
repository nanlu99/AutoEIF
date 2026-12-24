"""Bridge E06_lmtp_shift_continuous -> kernel SymPy (lifted spec, kind shifted_policy_mean; observation
(Y, A, L); A continuous, L discrete; delta symbolic)."""

DOC = r"""
Sources: grading/refs/E06_lmtp_shift_continuous.py; the system's run on the reference problem.
No registered nuisance: the kernel's vocabulary is the joint density f_A_L(a, l) of (A, L) (density binding:
Y integrated out; A Lebesgue, L counting), the regression Expectation(Y, Eq(A, a), Eq(L, l)), the parameter
delta, and its centring integral.

atom    kernel text
Y       Y_star
g_A     f_A_L(A_star, L_star)/f_L(L_star)            [conditional density g(A|L) = f_{A,L}(A,L)/f_L(L)]
g_Amd   f_A_L(A_star - delta, L_star)/f_L(L_star)
g_Apd   f_A_L(A_star + delta, L_star)/f_L(L_star)    (wrong answers only)
m_A     Expectation(Y, Eq(A, A_star), Eq(L, L_star))
m_Apd   Expectation(Y, Eq(A, A_star + delta), Eq(L, L_star))
r_AL    f_A_L(A_star - delta, L_star)/f_A_L(A_star, L_star)   [definition g(A-delta|L)/g(A|L); f_L cancels]
theta   Integral(Expectation(Y, A, L)*f_A_L(A - delta, L), (A, -oo, oo), (L, -oo, oo))
        -- the kernel's own centring constant: E[m(A+delta,L)] after the change of variable a -> a - delta
        (the kernel has no plug-in scalar for this kind).
mbar_L  see NOT_EXPRESSIBLE.

f_L is the registered marginal of L (pipeline density_names: f_L -> L).  In every ratio g(.|L)/g(.|L) SymPy
cancels f_L(L_star) on construction, so the bridged reference is literally the kernel's candidate up to
arrangement.  A formula that uses a conditional density on its own (controls inverse_density_weight) keeps
f_L(L_star).
"""

BRIDGE = {
    "Y": "Y_star",
    "g_A": "(f_A_L(A_star, L_star)/f_L(L_star))",
    "g_Amd": "(f_A_L(A_star - delta, L_star)/f_L(L_star))",
    "g_Apd": "(f_A_L(A_star + delta, L_star)/f_L(L_star))",
    "m_A": "Expectation(Y, Eq(A, A_star), Eq(L, L_star))",
    "m_Apd": "Expectation(Y, Eq(A, A_star + delta), Eq(L, L_star))",
    "r_AL": "(f_A_L(A_star - delta, L_star)/f_A_L(A_star, L_star))",
    "theta": "Integral(Expectation(Y, A, L)*f_A_L(A - delta, L), (A, -oo, oo), (L, -oo, oo))",
}
NOT_EXPRESSIBLE = {
    "mbar_L": "E[m(A+delta,L)|L] = int m(a,L) g(a-delta|L) da: a one-variable integral over A with L held at the "
              "observation; untested form Integral(Expectation(Y, A, Eq(L, L_star))*f_A_L(A - delta, L_star), "
              "(A, -oo, oo))/f_L(L_star)",
}
