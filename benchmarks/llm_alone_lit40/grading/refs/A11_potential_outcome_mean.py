"""A11_potential_outcome_mean: O = (Z, X, Y), X in {0,1}, Psi_1 = E_Z[E(Y|X=1,Z)].

EIF = X/pi1(Z) (Y - m1(Z)) + m1(Z) - Psi_1.
Audit: literature_eif A_classical.POTENTIAL_OUTCOME_MEAN (agrees; IND_X1 = X).
"""
from ._base import Atom, CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, no_eif, nui, obs, tgt
from ._treat import arm_mean, m_a, pi_a, treat_laws

Y, X, pi1, m1, psi, m0, Y1 = S("Y", "X", "pi1_Z", "m1_Z", "psi", "m0_Z", "Y1")

CASE = CaseRef(
    original_id="A11_potential_outcome_mean", family="A_classical", category="EIF_POSITIVE",
    title="Treatment-specific mean",
    atoms=[obs("Y", "the outcome"),
           obs("X", "the binary treatment X in {0,1}", support=[0, 1], alt=r"\mathbb{1}\{X=1\}"),
           nui("pi1_Z", "pi_1(Z) = P(X = 1 | Z) at the observed Z", r"\pi(Z)", r"P(X=1 \mid Z)",
               alt=r"e(Z)"),
           nui("m1_Z", "m_1(Z) = E[Y | X = 1, Z] at the observed Z", r"m_1(Z)", r"E[Y \mid X=1, Z]",
               alt=r"\mu(1,Z)"),
           nui("m0_Z", "m_0(Z) = E[Y | X = 0, Z] (appears only in wrong answers)", r"m_0(Z)",
               r"E[Y \mid X=0, Z]"),
           Atom("Y1", "the potential outcome Y(1) (unobservable; appears only in wrong answers)",
                "NUISANCE", r"Y(1)", def_latex=r"Y(1)", notation_is_definition=True),
           tgt("psi", "Psi_1(P) = E_Z[E(Y | X=1, Z)]", r"\psi", def_latex=r"E[m_1(Z)]",
               forms=[r"\Psi_1(P)", r"\psi_1"])],
    reference=X / pi1 * (Y - m1) + m1 - psi,
    reference_latex=r"\frac{\mathbb{1}\{X=1\}}{P(X=1 \mid Z)}\{Y - m_1(Z)\} + m_1(Z) - \Psi_1(P)",
    centered=True, target=["psi"],
    controls=[
        ctrl("ipw_only", MISSING_TERM, "XY/pi1 - Psi", X * Y / pi1 - psi),
        ctrl("outcome_regression_only", MISSING_TERM, "m1(Z) - Psi", m1 - psi),
        ctrl("uncentered_aipw", CENTERING_ERROR, "AIPW without -Psi", X / pi1 * (Y - m1) + m1),
        ctrl("wrong_arm", OTHER_ERROR, "1/(1 - pi1) weight on the treated residual",
             X / (1 - pi1) * (Y - m1) + m1 - psi),
        ctrl("potential_outcome_form", WRONG_MODEL, "Y(1) - E Y(1) (unobservable)", Y1 - psi),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric with finite-support Z", treat_laws,
                         lambda L: arm_mean(L, 1),
                         lambda L, o: {"Y": o["Y"], "X": o["X"], "pi1_Z": pi_a(L, o["Z"], 1),
                                       "m1_Z": m_a(L, o["Z"], 1), "m0_Z": m_a(L, o["Z"], 0),
                                       "Y1": o["Y"] + 0.5, "psi": arm_mean(L, 1)}),
    audit="Agrees with literature_eif A_classical.POTENTIAL_OUTCOME_MEAN.",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:POTENTIAL_OUTCOME_MEAN",
)
