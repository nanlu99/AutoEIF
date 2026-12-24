"""A12_ate: O = (Z, X, Y), Psi = E_Z[m1(Z)] - E_Z[m0(Z)].

EIF = X/pi1 (Y - m1) - (1-X)/pi0 (Y - m0) + m1 - m0 - Psi.
Audit: literature_eif A_classical.ATE (agrees; there written with two centring
scalars psi_1, psi_0 whose difference is Psi: identity ate_definition).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, SIGN_ERROR, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, no_eif, nui, obs, tgt
from ._treat import arm_mean, m_a, pi_a, treat_laws

Y, X, pi1, pi0, m1, m0, psi, psi1, psi0 = S("Y", "X", "pi1_Z", "pi0_Z", "m1_Z", "m0_Z", "psi",
                                             "psi1", "psi0")

REF = X / pi1 * (Y - m1) - (1 - X) / pi0 * (Y - m0) + m1 - m0 - psi

CASE = CaseRef(
    original_id="A12_ate", family="A_classical", category="EIF_POSITIVE", title="Average treatment effect",
    atoms=[obs("Y", "the outcome"),
           obs("X", "the binary treatment X in {0,1}", support=[0, 1], alt=r"\mathbb{1}\{X=1\}"),
           nui("pi1_Z", "P(X = 1 | Z) at the observed Z", r"\pi_1(Z)", r"P(X=1 \mid Z)", alt=r"e(Z)"),
           nui("pi0_Z", "P(X = 0 | Z) at the observed Z", r"\pi_0(Z)", r"P(X=0 \mid Z)"),
           nui("m1_Z", "E[Y | X = 1, Z] at the observed Z", r"m_1(Z)", r"E[Y \mid X=1, Z]", alt=r"\mu_1(Z)"),
           nui("m0_Z", "E[Y | X = 0, Z] at the observed Z", r"m_0(Z)", r"E[Y \mid X=0, Z]", alt=r"\mu_0(Z)"),
           tgt("psi", "Psi(P) = E_Z[m1(Z)] - E_Z[m0(Z)]", r"\psi", def_latex=r"E[m_1(Z) - m_0(Z)]",
               alt=r"\tau"),
           nui("psi1", "E_Z[m1(Z)]", r"\psi_1", r"E[m_1(Z)]"),
           nui("psi0", "E_Z[m0(Z)]", r"\psi_0", r"E[m_0(Z)]")],
    reference=REF,
    reference_latex=(r"\frac{\mathbb{1}\{X=1\}}{\pi_1(Z)}\{Y-m_1(Z)\} - \frac{\mathbb{1}\{X=0\}}{\pi_0(Z)}"
                     r"\{Y-m_0(Z)\} + m_1(Z) - m_0(Z) - \Psi(P)"),
    centered=True, target=["psi"],
    identities=[
        ident_expr("propensity_complement", "P(X=0|Z) = 1 - P(X=1|Z) (X binary)", {pi0: 1 - pi1}),
        ident_expr("ate_definition", "Psi = E[m1(Z)] - E[m0(Z)] (definition of the target)",
                   {psi: psi1 - psi0}),
    ],
    controls=[
        ctrl("ipw_only", MISSING_TERM, "XY/pi1 - (1-X)Y/pi0 - Psi", X * Y / pi1 - (1 - X) * Y / pi0 - psi),
        ctrl("outcome_regression_only", MISSING_TERM, "m1 - m0 - Psi", m1 - m0 - psi),
        ctrl("uncentered_aipw", CENTERING_ERROR, "AIPW contrast without -Psi", REF + psi),
        ctrl("arm_sign_error", SIGN_ERROR, "+(1-X)/pi0 (Y - m0) instead of minus",
             X / pi1 * (Y - m1) + (1 - X) / pi0 * (Y - m0) + m1 - m0 - psi),
        ctrl("single_propensity_both_arms", OTHER_ERROR, "pi1 used in both arms",
             X / pi1 * (Y - m1) - (1 - X) / pi1 * (Y - m0) + m1 - m0 - psi),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric with finite-support Z", treat_laws,
                         lambda L: arm_mean(L, 1) - arm_mean(L, 0),
                         lambda L, o: {"Y": o["Y"], "X": o["X"], "pi1_Z": pi_a(L, o["Z"], 1),
                                       "pi0_Z": pi_a(L, o["Z"], 0), "m1_Z": m_a(L, o["Z"], 1),
                                       "m0_Z": m_a(L, o["Z"], 0), "psi1": arm_mean(L, 1),
                                       "psi0": arm_mean(L, 0),
                                       "psi": arm_mean(L, 1) - arm_mean(L, 0)}),
    audit="Agrees with literature_eif A_classical.ATE.",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:ATE",
)
