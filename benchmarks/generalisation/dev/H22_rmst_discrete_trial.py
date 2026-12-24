"""H22 Restricted mean survival time, discrete time, randomized trial.

Citation: Diaz, Colantuoni, Hanley, Rosenblum, "Improved precision in the
analysis of randomized trials with survival outcomes, without assuming
proportional hazards", Lifetime Data Anal. 25(3):439-468, 2019, DOI
10.1007/s10985-018-9428-5; text read arXiv:1511.08404v2 (page numbers v2).
Source: eq. (7) (parameter), Lemma 1 eqs. (11)-(12), p. 11 (EIF); eqs. (3)-(5).
Printed EIF:
 D(O) = sum_{m=1}^{tau-1} [ I_m Z(m,A,W){L_m-h(m,A,W)} + S(m,1,W)-S(m,0,W) ] - theta,
 Z = Z_1 - Z_0, Z_a = -sum_{t=m}^{tau-1} 1{A=a}/(g_A(a,W)G(m,a,W)) S(t,a,W)/S(m,a,W).
Model: nonparametric EXCEPT A independent of W (randomization), sec. 4.1 p. 6.
Input: UNEXPRESSIBLE. The restriction A indep W is a model restriction with no
structured DSL declaration (only nonparametric_joint or opaque RESTRICTED); an
unrestricted-model EIF would carry a propensity-score term and is a false accept.
Finite-law reference (K=tau=3, coords W,A,T,D; T=0..3 observed time) kept as
plain functions, not wired to CASE.
"""
from __future__ import annotations

from fractions import Fraction

from benchmarks.literature_eif.harness.case import case
from benchmarks.literature_eif.harness.dgp import FiniteLaw

from ._common import DevItem

K = TAU = 3

ITEM = DevItem(
    item_id="H22", slug="rmst_discrete_trial", category="model_restriction",
    citation=("Diaz, Colantuoni, Hanley, Rosenblum (2019), Lifetime Data Anal. "
              "25(3):439-468; arXiv:1511.08404v2"),
    source_location="eq. (7); Lemma 1 eqs. (11)-(12) p. 11 (arXiv v2)",
    estimand_text="theta = sum_{t=1}^{tau-1} {S(t,1) - S(t,0)} (RMST difference), S(t,a)=E_W[S(t,a,W)]",
    model_text=("Nonparametric on O=(W,A,R_0,L_1,...,L_K) except A independent of W "
                "(randomization), K fixed, discrete time"),
    reference_eif_text="Lemma 1 eqs. (11)-(12) (see module docstring)",
    expected_label="PASS-A",
    assumptions=["(a) T = (1-A)T_0 + A T_1 (consistency)", "(b) A indep (T_a, W)",
                 "(c) C indep T_a | A,W", "(d) g_A>0 and g_R(t,a,w)<1",
                 "implicit: type of W; moment conditions (none needed)"],
    input_status="UNEXPRESSIBLE",
    unexpressible_reason=("model restriction A independent of W cannot be "
                          "declared structurally in the DSL (only "
                          "nonparametric_joint or an opaque RESTRICTED flag)"))


def _norm(ws):
    s = sum(ws)
    return [Fraction(x, s) for x in ws]


def reference_law(k):
    """Law with A indep W; coords (W,A,T,D); T=0..K observed time, D event flag."""
    m = {}
    pw = _norm([2 + k, 3])
    pa = _norm([2, 3 + k])
    for w in (0, 1):
        for a in (0, 1):
            def h(t): return Fraction(1 + (t + a + 2 * w + k) % 3, 7 + a)
            def g(t): return Fraction(1 + (t + 2 * a + w + k) % 2, 9 + w)
            surv = pw[w] * pa[a]
            g0 = g(0)
            m[(w, a, 0, 0)] = surv * g0
            surv *= 1 - g0
            for t in range(1, K + 1):
                m[(w, a, t, 1)] = surv * h(t)
                surv *= 1 - h(t)
                if t < K:
                    m[(w, a, t, 0)] = surv * g(t)
                    surv *= 1 - g(t)
                else:
                    m[(w, a, t, 0)] = surv
    for w in (0, 1):
        for a in (0, 1):
            for t in range(0, K + 1):
                m.setdefault((w, a, t, 1), Fraction(0))
                m.setdefault((w, a, t, 0), Fraction(0))
    return FiniteLaw.from_mapping(("W", "A", "T", "D"), m, f"trial{k}")


def laws():
    return [reference_law(k) for k in range(3)]


def _P(L, **kw):
    return L.marginal_prob(kw)


def _h(L, m, a, w):       # P(L_m=1 | I_m=1, a, w)
    pa = _P(L, A=a, W=w)
    ge = sum((_P(L, A=a, W=w, T=t) for t in range(m, K + 1)), Fraction(0))
    return _P(L, A=a, W=w, T=m, D=1) / ge


def _gR(L, m, a, w):      # P(R_m=1 | J_m=1, a, w)
    ge = sum((_P(L, A=a, W=w, T=t) for t in range(m, K + 1)), Fraction(0))
    return _P(L, A=a, W=w, T=m, D=0) / (ge - _P(L, A=a, W=w, T=m, D=1))


def _S(L, t, a, w):
    out = Fraction(1)
    for m in range(1, t + 1):
        out *= 1 - _h(L, m, a, w)
    return out


def _G(L, t, a, w):
    out = Fraction(1)
    for m in range(0, t):
        out *= 1 - _gR(L, m, a, w)
    return out


def psi(L):
    return sum((_P(L, W=w) * (_S(L, t, 1, w) - _S(L, t, 0, w))
                for w in (0, 1) for t in range(1, TAU)), Fraction(0))


def phi_ref(L, o):
    """Printed D(O) (eqs. 11-12); g_A(a,w) = P(A=a) since A indep W."""
    w, a, T, D = o["W"], o["A"], o["T"], o["D"]
    out = -psi(L)
    for m in range(1, TAU):
        out += _S(L, m, 1, w) - _S(L, m, 0, w)
        if T >= m:                                    # I_m = 1
            Lm = Fraction(1) if (T == m and D == 1) else Fraction(0)
            Z = Fraction(0)
            for aa, sign in ((1, 1), (0, -1)):
                if a != aa:
                    continue
                za = -sum((_S(L, t, aa, w) / _S(L, m, aa, w) for t in range(m, TAU)),
                          Fraction(0)) / (_P(L, A=aa) * _G(L, m, aa, w))
                Z += sign * za
            out += Z * (Lm - _h(L, m, a, w))
    return out


CASE = case(benchmark_id=ITEM.benchmark_id, surface="none",
            unsupported_reason=ITEM.unexpressible_reason)
