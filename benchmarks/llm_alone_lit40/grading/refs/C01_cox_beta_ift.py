"""C01_cox_beta_ift: O = (T, Delta, X), Cox model lambda_0(t) e^{beta X}; Psi = beta.

EIF = I^{-1} [ Delta (X - S1(T)/S0(T)) - e^{beta X} int_[0,T] (X - S1(s)/S0(s)) dLambda_0(s) ],
I = int (S2 - S1^2/S0) dLambda_0,  S_k(s) = E[X^k e^{beta X} 1{T >= s}].

Canonical alphabet: the observation enters through X, Delta and the observed
time T; every time integral is an atom evaluated at the observed T:
  E_T  = S1(T)/S0(T),  Lam_T = Lambda_0(T),  K_T = int_[0,T] S1/S0 dLambda_0,
  I_eff = efficient information (identity I_eff = I_S2 - I_S1sq),
so the compensator e^{beta X} int_[0,T](X - S1/S0) dLambda_0 = e^{beta X}(X Lam_T - K_T).
A candidate written with the martingale dM(s) has to be mapped to the atoms above
(int (X - E(s)) dM(s) -> Delta (X - E_T) - e^{beta X}(X Lam_T - K_T)); such a
composite mapping cannot be done atom by atom.
Numeric oracle: none in-model (continuous time; the corpus's discrete-time
finite laws are outside the continuous Cox model). Symbolic only.
Audit: literature_eif C01 REFERENCE_BETA / C02 (agrees on the beta scale; the
w = e^beta form REFERENCE_W is the named WRONG control C01_w_scale).
"""
import sympy as sp

from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef
from ._common import S, ctrl, ident_expr, no_eif, nui, obs, tgt

X, Dl, b, I, ET, Lam, K, IS2, IS1, Ipar = S("X", "Delta", "beta_cox", "I_eff", "E_T", "Lam_T", "K_T",
                                            "I_S2", "I_S1sq", "I_par")
REF = (Dl * (X - ET) - sp.exp(b * X) * (X * Lam - K)) / I

CASE = CaseRef(
    original_id="C01_cox_beta_ift", family="C_survival", category="EIF_POSITIVE",
    title="Cox regression coefficient",
    atoms=[obs("X", "the covariate"), obs("Delta", "event indicator", r"\Delta", support=[0, 1]),
           tgt("beta_cox", "beta, the Cox regression coefficient (target)", r"\beta"),
           nui("I_eff", "efficient information int (S2 - S1^2/S0) dLambda_0", r"\mathcal{I}",
               r"\int_{[0,\tau]}\Big(S_2(s) - \frac{S_1(s)^2}{S_0(s)}\Big)d\Lambda_0(s)"),
           nui("E_T", "S1(T)/S0(T) at the observed T", r"\mathcal{E}(T)", r"\frac{S_1(T)}{S_0(T)}"),
           nui("Lam_T", "Lambda_0(T) at the observed T", r"\Lambda_0(T)", r"\int_{[0,T]} d\Lambda_0(s)"),
           nui("K_T", "int_[0,T] S1(s)/S0(s) dLambda_0(s)", r"K(T)",
               r"\int_{[0,T]}\frac{S_1(s)}{S_0(s)}d\Lambda_0(s)"),
           nui("I_S2", "int S2 dLambda_0 (wrong answers only)", r"\mathcal{I}_2", r"\int_{[0,\tau]} S_2(s)\,d\Lambda_0(s)"),
           nui("I_S1sq", "int S1^2/S0 dLambda_0", r"\mathcal{I}_1", r"\int_{[0,\tau]}\frac{S_1(s)^2}{S_0(s)}d\Lambda_0(s)"),
           nui("I_par", "parametric information I_{beta beta} (wrong answers only)", r"I_{\beta\beta}", r"E[\dot\ell_\beta(O)^2]")],
    reference=REF,
    reference_latex=(r"\mathcal I^{-1}\Big[\Delta\Big(X - \frac{S_1(T)}{S_0(T)}\Big) - e^{\beta X}\int_{[0,T]}"
                     r"\Big(X - \frac{S_1(s)}{S_0(s)}\Big)d\Lambda_0(s)\Big]"),
    centered=True, target=["beta_cox"],
    identities=[ident_expr("efficient_information", "I = int S2 dLambda_0 - int S1^2/S0 dLambda_0",
                           {I: IS2 - IS1})],
    controls=[
        ctrl("C01_w_scale", WRONG_MODEL, "EIF of w = e^beta (reference times e^beta)", sp.exp(b) * REF),
        ctrl("C01_parametric_score", WRONG_MODEL, "parametric score / I_bb",
             (Dl * X - X * sp.exp(b * X) * Lam) / Ipar),
        ctrl("C01_frozen_risk_sets", MISSING_TERM, "I^{-1} Delta (X - S1/S0(T)) (no compensator)",
             Dl * (X - ET) / I),
        ctrl("C01_no_exp_factor", OTHER_ERROR, "compensator without e^{beta X}",
             (Dl * (X - ET) - (X * Lam - K)) / I),
        ctrl("C01_info_missing_square", OTHER_ERROR, "information int S2 dLambda_0",
             (Dl * (X - ET) - sp.exp(b * X) * (X * Lam - K)) / IS2),
        ctrl("C01_uncentered_plus_beta", CENTERING_ERROR, "adds beta", REF + b),
        no_eif(),
    ],
    oracle=None,
    audit=("Agrees with literature_eif C01 REFERENCE_BETA and the case record (beta scale); the w-scale form "
           "REFERENCE_W is the control C01_w_scale."),
    literature_reference="benchmarks/literature_eif/references/C01_cox_beta_ift.py:REFERENCE_BETA",
)
