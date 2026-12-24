"""C02_cox_beta_score_operator: O = (Y, Delta, Z), Cox model e^{theta z} lambda(t); Psi = theta.

EIF = Itilde^{-1} [ Delta (Z - L1(Y)/L0(Y)) - e^{theta Z} int_[0,Y] (Z - L1/L0) dLambda ],
L_k(t) = E[1{Y >= t} Z^k e^{theta Z}],  Itilde = int (L2 - L1^2/L0) dLambda.
Same canonical treatment as C01 (time integrals are atoms at the observed Y).
Numeric oracle: none in-model. Symbolic only.
Audit: literature_eif C02 reference (agrees; van der Vaart Ch. 25 efficient score / information).
"""
import sympy as sp

from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef
from ._common import S, ctrl, ident_expr, no_eif, nui, obs, tgt

Z, Dl, th, I, EY, Lam, K, IL2, IL1, Ipar, EU, KU = S(
    "Z", "Delta", "theta", "I_eff", "E_Y", "Lam_Y", "K_Y", "I_L2", "I_L1sq", "I_par", "EU_Y", "KU_Y")
REF = (Dl * (Z - EY) - sp.exp(th * Z) * (Z * Lam - K)) / I

CASE = CaseRef(
    original_id="C02_cox_beta_score_operator", family="C_survival", category="EIF_POSITIVE",
    title="Cox log hazard ratio (score-operator form)",
    atoms=[obs("Z", "bounded covariate"), obs("Delta", "event indicator", r"\Delta", support=[0, 1]),
           tgt("theta", "theta, the log hazard ratio (target)", r"\theta"),
           nui("I_eff", "efficient information int (L2 - L1^2/L0) dLambda", r"\tilde I",
               r"\int_{[0,\tau]}\Big(L_2(t) - \frac{L_1(t)^2}{L_0(t)}\Big)d\Lambda(t)"),
           nui("E_Y", "L1(Y)/L0(Y) at the observed Y", r"\frac{L_1(Y)}{L_0(Y)}", r"\frac{L_1(Y)}{L_0(Y)}"),
           nui("Lam_Y", "Lambda(Y)", r"\Lambda(Y)", r"\int_{[0,Y]} d\Lambda(t)"),
           nui("K_Y", "int_[0,Y] L1/L0 dLambda", r"K(Y)", r"\int_{[0,Y]}\frac{L_1(t)}{L_0(t)}d\Lambda(t)"),
           nui("I_L2", "int L2 dLambda (wrong answers only)", r"\tilde I_2", r"\int_{[0,\tau]} L_2(t)\,d\Lambda(t)"),
           nui("I_L1sq", "int L1^2/L0 dLambda", r"\tilde I_1", r"\int_{[0,\tau]}\frac{L_1(t)^2}{L_0(t)}d\Lambda(t)"),
           nui("I_par", "parametric information (wrong answers only)", r"I_{\theta\theta}", r"E[\dot\ell_\theta(O)^2]"),
           nui("EU_Y", "E[Z | Y >= y] at y = Y (unweighted; wrong answers only)", r"\bar Z(Y)", r"E[Z \mid Y \ge y]"),
           nui("KU_Y", "int_[0,Y] E[Z|Y>=t] dLambda (wrong answers only)", r"\bar K(Y)", r"\int_{[0,Y]} E[Z \mid Y \ge t]\,d\Lambda(t)")],
    reference=REF,
    reference_latex=(r"\tilde I^{-1}\Big[\Delta\Big(Z - \frac{L_1(Y)}{L_0(Y)}\Big) - e^{\theta Z}\int_{[0,Y]}"
                     r"\Big(Z - \frac{L_1(t)}{L_0(t)}\Big)d\Lambda(t)\Big]"),
    centered=True, target=["theta"],
    identities=[ident_expr("efficient_information", "Itilde = int L2 dLambda - int L1^2/L0 dLambda",
                           {I: IL2 - IL1})],
    controls=[
        ctrl("C02_parametric_score", WRONG_MODEL, "parametric score / I_tt", (Dl * Z - Z * sp.exp(th * Z) * Lam) / Ipar),
        ctrl("C02_no_information", OTHER_ERROR, "efficient score not normalised",
             Dl * (Z - EY) - sp.exp(th * Z) * (Z * Lam - K)),
        ctrl("C02_no_compensator", MISSING_TERM, "Itilde^{-1} Delta (Z - L1/L0(Y))", Dl * (Z - EY) / I),
        ctrl("C02_unweighted_riskset_mean", OTHER_ERROR, "E[Z|Y>=t] in place of L1/L0",
             (Dl * (Z - EU) - sp.exp(th * Z) * (Z * Lam - KU)) / I),
        ctrl("C02_info_missing_square", OTHER_ERROR, "information int L2 dLambda",
             (Dl * (Z - EY) - sp.exp(th * Z) * (Z * Lam - K)) / IL2),
        ctrl("C02_uncentered_plus_theta", CENTERING_ERROR, "adds theta", REF + th),
        no_eif(),
    ],
    oracle=None,
    audit="Agrees with literature_eif C02_cox_beta_score_operator reference and the case record.",
    literature_reference="benchmarks/literature_eif/references/C02_cox_beta_score_operator.py",
)
