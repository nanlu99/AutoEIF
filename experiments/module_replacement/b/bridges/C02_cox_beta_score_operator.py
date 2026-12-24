"""Bridge C02_cox_beta_score_operator: reference alphabet -> kernel SymPy (lifted spec, kind cox_ph_score_operator:
van der Vaart's Cox model, observation (Y, Delta, Z), parameter theta, registered measure Lambda)."""

DOC = r"""
Sources read: grading/refs/C02_cox_beta_score_operator.py (atoms); the system's run on the reference problem
(the kernel's candidate: nuisances L0, L1, L2 applied to (time, theta); the baseline cumulative
hazard as the registered measure Lambda, increments written dLambda(_t) inside a one-variable Integral, which
from_sympy turns into a StieltjesIntegral over the closed interval); src/autoeif/numeric_cox.py (the kernel's
definitions: L_k(s, theta) risk-set moments, Lambda atomless on [0, tau] and zero after).
The kernel problem's target is theta itself (the log hazard ratio), as in the packet.

atom    kernel text                                                                  definition
Z       Z_star                                                                       covariate
Delta   Delta_star                                                                   event indicator (the kernel writes the raw coordinate)
theta   theta                                                                        the model parameter (registered scalar)
E_Y     L1(Y_star, theta)/L0(Y_star, theta)                                          L1(Y)/L0(Y)
Lam_Y   Integral(dLambda(_t), (_t, 0, Y_star))                                       Lambda(Y) = int_[0,Y] dLambda
K_Y     Integral(L1(_t, theta)/L0(_t, theta)*dLambda(_t), (_t, 0, Y_star))           int_[0,Y] L1/L0 dLambda
I_eff   Integral((L2(_t,theta) - L1(_t,theta)**2/L0(_t,theta))*dLambda(_t), (_t, 0, oo))   int (L2 - L1^2/L0) dLambda
I_L2    Integral(L2(_t, theta)*dLambda(_t), (_t, 0, oo))                             int L2 dLambda
I_L1sq  Integral(L1(_t, theta)**2/L0(_t, theta)*dLambda(_t), (_t, 0, oo))            int L1^2/L0 dLambda
(upper limit oo = the kernel's own: Lambda puts no mass after tau.)

VARIANT "idiom": I_eff with the integrand as the kernel's own candidate writes it, (L0*L2 - L1^2)/L0.
No CELLS: Delta is binary, but the kernel writes it as the raw coordinate Delta_star, not as level indicators.

NOTE for validation without Lean: this route's tangent membership is established only by the Lean certificate
(baseline without Lean: REQUIRED_CHECKS_INCOMPLETE, reason TANGENT_NOT_CHECKED; with Lean: FORMALLY_VERIFIED), and
the exact discrete layer is structurally inapplicable (numerical UNSUPPORTED; the continuous layer is the falsifier).
"""

BRIDGE = {
    "Z": "Z_star",
    "Delta": "Delta_star",
    "theta": "theta",
    "E_Y": "L1(Y_star, theta)/L0(Y_star, theta)",
    "Lam_Y": "Integral(dLambda(_t), (_t, 0, Y_star))",
    "K_Y": "Integral(L1(_t, theta)/L0(_t, theta)*dLambda(_t), (_t, 0, Y_star))",
    "I_eff": "Integral((L2(_t, theta) - L1(_t, theta)**2/L0(_t, theta))*dLambda(_t), (_t, 0, oo))",
    "I_L2": "Integral(L2(_t, theta)*dLambda(_t), (_t, 0, oo))",
    "I_L1sq": "Integral(L1(_t, theta)**2/L0(_t, theta)*dLambda(_t), (_t, 0, oo))",
}

NOT_EXPRESSIBLE = {
    "I_par": "parametric information E[(Delta Z - Z e^{theta Z} Lambda(Y))^2]: a Stieltjes integral inside an "
             "expectation body is refused by the IR ('its limits and integrand would change scope'); no registered "
             "nuisance denotes it",
    "EU_Y": "E[Z | Y >= y] at y = Y: conditioning on an inequality event is refused ('conditioning argument "
            "Y >= Y_star is not a declared observation coordinate'), and the ratio form reads Y_star inside an "
            "expectation that integrates Y (refused); the registered L_k are the e^{theta Z}-weighted moments only",
    "KU_Y": "int_[0,Y] E[Z | Y >= t] dLambda(t): built on EU_Y at the bound variable (see EU_Y)",
}

VARIANTS = {
    "idiom": {"I_eff": "Integral((L0(_t, theta)*L2(_t, theta) - L1(_t, theta)**2)*dLambda(_t)/L0(_t, theta), (_t, 0, oo))"},
}
