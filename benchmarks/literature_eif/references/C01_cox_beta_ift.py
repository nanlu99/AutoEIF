"""Reference EIF for the Cox log-hazard-ratio beta — martingale (Andersen-Gill) form.

This module holds the *target* of family C. It is used twice:

* by ``specs/C01_cox_beta_ift`` as its symbolic reference ``REFERENCE_BETA``
  (the beta-scale form; ``REFERENCE_W``, the hazard-ratio ``w = e^beta`` form
  at the end of this module, is the form it is derived from);
* by ``specs/C02_cox_beta_score_operator`` as the numerical reference: the
  discrete-time transcription below is what ``phi_ref`` evaluates.

Source
------
Two forms of the same object are recorded, because family C's whole point is
that a martingale-integral form and a hazard/survival form can be identical
while looking nothing alike.

**(i) Martingale / counting-process form.** P. K. Andersen and R. D. Gill,
"Cox's regression model for counting processes: a large sample study",
*Annals of Statistics* 10(4):1100-1120, 1982. With
``N_i(t) = 1{T_i <= t, Delta_i = 1}``, ``Y_i(t) = 1{T_i >= t}``,
``dM_i(t) = dN_i(t) - Y_i(t) e^{beta X_i} dLambda_0(t)`` and
``scriptE(t;beta) = S1(t;beta)/S0(t;beta)``,
``S_k(t;beta) = E[X^k e^{beta X} Y(t)]``:

    phi(O) = I_beta^{-1} * int_0^inf ( X - scriptE(s;beta) ) dM(s),
    I_beta = int_0^inf ( S2/S0 - (S1/S0)^2 )(s;beta) * S0(s;beta) dLambda_0(s).

*Verification*: ATTRIBUTED_UNVERIFIED. The Andersen-Gill paper itself was not
read for this reference; the location is the standard one, quoted this way by
survival texts.

**(ii) Efficient-score / hazard form.** A. W. van der Vaart,
*Asymptotic Statistics*, Cambridge University Press, 1998, Chapter 25 --
the worked "Cox model" example. See ``references/C02_cox_beta_score_operator``
for the transcription and its verification status.

The two are equal: writing out ``dM`` and using ``scriptE = S1/S0`` turns (i)
into (ii) divided by the efficient information. ``specs/C02`` establishes that
equality *symbolically* against AutoEIF's output, and the numerical layer below
establishes it again, independently, by direct summation on a finite law.

Discrete-time transcription
---------------------------
The numerical layer uses a finite law on ``T in {1,2,3}``, ``Delta in {0,1}``,
``X in {0,1}``. Every ingredient above then becomes a finite sum:

    S_k(t)        = sum_O P(O) X^k w^X 1{T >= t},         w = e^beta
    scriptE(t)    = S1(t)/S0(t)
    dLambda_0(t)  = P(Delta = 1, T = t) / S0(t)            (Breslow/Nelson-Aalen)
    dN(t)         = Delta * 1{T = t},   Y(t) = 1{T >= t}
    dM(t)         = dN(t) - Y(t) w^X dLambda_0(t)
    I_beta        = sum_t P(Delta = 1, T = t) * ( S2(t)/S0(t) - scriptE(t)^2 )
    phi(O)        = I_beta^{-1} * sum_{t in {1,2,3}} ( X - scriptE(t) ) dM(t)

That ``I_beta`` is the same integral as above: substituting
``dLambda_0(t) = P(Delta=1,T=t)/S0(t)`` into
``(S2/S0 - scriptE^2) * S0 * dLambda_0`` gives exactly the summand shown.

This transcription is a *change of representation* (Lebesgue-Stieltjes integral
against dLambda_0 -> finite sum over the hazard's support). It is checked, not
assumed: ``specs/C02`` runs the harness's von Mises identity against this
formula, and the errors fall by a factor of ten per decade of step size on all
four laws, which is what a correct first derivative does and a wrong one does
not.
"""
from __future__ import annotations

import sympy as sp

__all__ = [
    "T", "Delta", "X", "beta", "s", "S0", "S1", "S2", "dLambda0", "dM",
    "scriptE", "I_beta", "REFERENCE", "LATEX", "CENTERED",
    "w", "Cw", "Jw", "C_comp", "I_beta_w", "REFERENCE_W", "LATEX_W",
    "Kap", "Jb", "I_beta_b", "REFERENCE_BETA", "LATEX_BETA",
]

# --------------------------------------------------------- canonical alphabet
T = sp.Symbol("T")            # observed time  min(T*, C)
Delta = sp.Symbol("Delta")    # event indicator 1{T* <= C}
X = sp.Symbol("X")            # covariate
beta = sp.Symbol("beta")      # log hazard ratio -- the estimand
s = sp.Symbol("s")            # integration time

S0, S1, S2 = (sp.Function(n) for n in ("S0", "S1", "S2"))
dLambda0 = sp.Function("dLambda0")
dM = sp.Function("dM")
I_beta = sp.Symbol("I_beta")

#: scriptE(s; beta) = S1/S0, the risk-set average covariate.
scriptE = S1(s, beta) / S0(s, beta)

#: phi(O) = I_beta^{-1} int_0^inf ( X - scriptE(s) ) dM(s)
#:
#: Written with an explicit ``dM`` factor rather than a Stieltjes measure,
#: because SymPy has no measure object; the integral is formal and is never
#: evaluated symbolically. The *machine-comparable* reference used by the
#: symbolic layer lives in ``C02_cox_beta_score_operator`` -- this one is for
#: the report's side-by-side and for the manifest's LaTeX.
REFERENCE = sp.Integral((X - scriptE) * dM(s), (s, 0, sp.oo)) / I_beta

LATEX = (
    r"\phi_\beta(O) \;=\; \mathcal{I}_\beta^{-1}\int_0^{\infty}"
    r"\bigl(X - \mathcal{E}(s;\beta)\bigr)\,dM(s),\qquad "
    r"dM(s) = dN(s) - Y(s)e^{\beta X}\,d\Lambda_0(s),\qquad "
    r"\mathcal{E}(s;\beta) = \frac{S^{(1)}(s;\beta)}{S^{(0)}(s;\beta)}"
)

#: E_P[phi] = 0 exactly at beta = beta_true -- and *only* there. The
#: partial-likelihood score is zero only at the truth, so this flag is not a
#: free choice: see ``specs/C02`` for how beta_true is pinned exactly.
CENTERED = True


# ------------------------------------------------- machine-comparable form (w)
# The implicit-function route states the estimand in the hazard ratio
# ``w = e^beta`` so that the finite laws' root is exactly rational; by the
# chain rule ``phi_w = w * phi_beta``. The symbolic layer compares against the
# hazard form of (i) written in the two population objects that the discrete
# transcription above makes explicit:
#
#   C_comp = sum_t (X - scriptE(t)) w^X 1{T >= t} dLambda_0(t)
#          = E_P[ Delta' w^X 1{T >= T'} (X - scriptE(T')) / S0(T') ]      (over O')
#   I_beta = sum_t P(Delta=1, T=t) (S2(t)/S0(t) - scriptE(t)^2)
#          = E_P[ Delta' (S2(T')/S0(T') - scriptE(T')^2) ]                (over O')
#
# so that ``phi_beta = I_beta^{-1} [ Delta (X - scriptE(T)) - C_comp ]`` is (i)
# with ``dM = dN - Y w^X dLambda_0`` written out. The two expectations are the
# canonical symbols ``Cw`` and ``Jw`` in the sign convention AutoEIF prints
# them, ``Cw = -C_comp`` and ``Jw = -I_beta / w``; the identification is stated
# in ``specs/C01_cox_beta_ift`` next to the printed atoms it renames, so a
# reader can check both directions.
w = sp.Symbol("w", positive=True)
Cw = sp.Symbol("Cw")
Jw = sp.Symbol("Jw")
C_comp = -Cw
I_beta_w = -w * Jw
REFERENCE_W = w * (Delta * (X - S1(T) / S0(T)) - C_comp) / I_beta_w

LATEX_W = (
    r"\phi_w(O) \;=\; w\,\mathcal{I}_\beta^{-1}\Bigl[\Delta\bigl(X - "
    r"\mathcal{E}(T)\bigr) - \int_0^{T} \bigl(X - \mathcal{E}(s)\bigr)\, "
    r"w^{X}\, d\Lambda_0(s)\Bigr],\qquad \mathcal{E}(s) = "
    r"\frac{S^{(1)}(s)}{S^{(0)}(s)}"
)


# ----------------------------------------------- machine-comparable form (beta)
# The benchmark row is on the Cox coefficient beta itself (typed kind
# ``cox_score_root`` with ``scale = "log"``): the candidate is phi_w / w, in which w no
# longer appears (the Jacobian w * J becomes minus the information). The same
# two population objects, in the sign convention AutoEIF prints them on this scale:
#
#   Kap(T, X) = kappa(T, X) = E[ Delta' w^X 1{T' <= T} ( S1(T')/S0(T')^2 - X/S0(T') ) ] = -C_comp
#   Jb        = E[ -Delta' S2(T')/S0(T') + Delta' S1(T')^2/S0(T')^2 ] = -I_beta
#
# so ``phi_beta = I_beta^{-1} [ Delta (X - scriptE(T)) - C_comp ]`` is
# ``(Delta (X - S1/S0) + Kap) / (-Jb)``.
Kap = sp.Symbol("Kap")
Jb = sp.Symbol("Jb")
I_beta_b = -Jb
REFERENCE_BETA = (Delta * (X - S1(T) / S0(T)) + Kap) / I_beta_b

LATEX_BETA = (
    r"\phi_\beta(O) \;=\; \mathcal{I}_\beta^{-1}\Bigl[\Delta\bigl(X - "
    r"\mathcal{E}(T)\bigr) - \int_0^{T} \bigl(X - \mathcal{E}(s)\bigr)\, "
    r"w^{X}\, d\Lambda_0(s)\Bigr],\qquad \mathcal{E}(s) = "
    r"\frac{S^{(1)}(s)}{S^{(0)}(s)}"
)
