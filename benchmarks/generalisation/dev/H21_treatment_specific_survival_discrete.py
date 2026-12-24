"""H21 Treatment-specific survival S_a(t), discrete time, censoring.

Citation: Westling, Luedtke, Gilbert, Carone, "Inference for treatment-specific
survival curves using machine learning", JASA 119(546):1541-1553, 2024, DOI
10.1080/01621459.2023.2205060; text read arXiv:2106.06602v1.
Source: Theorem 1 p. 7 (identification), Theorem 2 p. 9 (EIF), nuisances p. 8-9.
Discrete-time case is the item author's reading of the printed remark on p. 6
(product integral reduces to a product of hazards).
Printed EIF (Theorem 2): phi* = phi - theta, with
 phi = S(t|a0,w){ 1 - [I(a=a0)/pi(a|w)] [ I(y<=t,d=1)/(S(y|a,w)G(y|a,w))
                      - int_0^{t^y} Lambda(du|a,w)/(S(u|a,w)G(u|a,w)) ] }.
Encoding: W, A binary; observed time Y in {1,2,3}; D in {0,1}; t=2, a0=1.
G(u|a,w)=prod_{s<u}(1-H(s)), H(s)=[S(s-)/S(s)] F00(s)/R(s) (p. 8-9).
Symbolic reference (SymbolicPlan) not encoded; numeric finite-law reference only.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

import sympy as sp

from benchmarks.literature_eif.harness.case import DslBundle, NumericPlan, case
from benchmarks.literature_eif.harness.dgp import FiniteLaw, centred
from benchmarks.literature_eif.specs.E00_common import FiniteEvaluator

from ._common import DevItem

TS = (1, 2, 3)
TT, A0 = 2, 1
#: RV registration order in ``_build`` = slot order of the positional joint
#: density ``f(Y, D, W, A)`` AutoEIF prints (one declaration for both uses).
OBS = ("Y", "D", "W", "A")

ITEM = DevItem(
    item_id="H21", slug="treatment_specific_survival_discrete", category="sequential",
    citation=("Westling, Luedtke, Gilbert, Carone (2024), Inference for "
              "treatment-specific survival curves using machine learning, "
              "JASA 119(546):1541-1553; arXiv:2106.06602v1"),
    source_location="Theorem 1 p. 7; Theorem 2 p. 9 (EIF); nuisances p. 8-9",
    estimand_text=("theta(t,a) = P(T(a)>t) = E[S(t|a,W)], S = product-integral of "
                   "(1-Lambda); discrete-time reading: product of hazards, t=2, a=1"),
    model_text="Nonparametric model for O=(W,A,Y,Delta); (A1)-(A5) constrain the ideal data only",
    reference_eif_text="Theorem 2 display (see module docstring), centred by theta",
    expected_label="PASS-A",
    assumptions=["(A1) T(a)I(T(a)<=tau) indep A | W", "(A2) C(a)I(C(a)<=tau) indep A | W",
                 "(A3) T, C conditionally independent given A,W (CAR)",
                 "(A4) P(A=a|W)>0", "(A5) P(C(a)>=tau|W)>0",
                 "Theorem 2: min{pi, G} >= eta"])


def _build() -> DslBundle:
    from autoeif import RV, Estimand
    from autoeif.dsl_report import (
        DSLModelDeclaration, DSLVariable, NONPARAMETRIC_JOINT)
    from autoeif.symbols import JOINT_DENSITY as f
    for n in OBS:
        RV(n, continuous=False)

    def fa(y=None, d=None, w=None, a=None):
        rng = [(x,) if x is not None else r for x, r in
               ((y, TS), (d, (0, 1)), (w, (0, 1)), (a, (0, 1)))]
        return sum(f(*v) for v in itertools.product(*rng))

    def lam(u, a, w):                 # hazard F11(u)/R(u)
        return fa(u, 1, w, a) / sum(fa(s, None, w, a) for s in TS if s >= u)

    def S(t, a, w):
        out = sp.Integer(1)
        for u in TS:
            if u <= t:
                out = out * (1 - lam(u, a, w))
        return out

    psi = sum(fa(w=w) * S(TT, A0, w) for w in (0, 1))
    model = DSLModelDeclaration(
        observation=tuple(DSLVariable(n, False) for n in OBS),
        description=ITEM.model_text, assumptions=tuple(ITEM.assumptions),
        tangent=NONPARAMETRIC_JOINT)
    return DslBundle(estimand=Estimand(psi), model=model)


def _norm(ws):
    s = sum(ws)
    return [Fraction(x, s) for x in ws]


def _law(k):
    m = {}
    for w in (0, 1):
        pw = _norm([2 + k, 3])[w]
        pa = _norm([1 + (2 * w + k) % 3 + 1, 1 + (w + k + 1) % 3 + 1])
        for a in (0, 1):
            pT = _norm([1 + (t * (1 + a) + 2 * w + a * t * w + k) % 4 for t in (1, 2, 3, 4)])
            pC = _norm([1 + (c * (2 + w) + a + c * c * a + k) % 3 for c in (1, 2, 3)])
            for t, c in itertools.product((1, 2, 3, 4), (1, 2, 3)):
                key = (min(t, c), int(t <= c), w, a)
                m[key] = m.get(key, Fraction(0)) + pw * pa[a] * pT[t - 1] * pC[c - 1]
    return FiniteLaw.from_mapping(OBS, m, f"surv{k}")


def _numeric() -> NumericPlan:
    def P(L, **kw):
        return L.marginal_prob(kw)

    def cond(L, a, w, **kw):
        return P(L, A=a, W=w, **kw) / P(L, A=a, W=w)

    def R(L, u, a, w):
        return sum((cond(L, a, w, Y=s) for s in TS if s >= u), Fraction(0))

    def lam(L, u, a, w):
        return cond(L, a, w, Y=u, D=1) / R(L, u, a, w)

    def S(L, t, a, w):
        out = Fraction(1)
        for u in TS:
            if u <= t:
                out *= 1 - lam(L, u, a, w)
        return out

    def Hc(L, s, a, w):             # censoring hazard, p. 8-9
        Sm = S(L, s - 1, a, w)
        return Sm / S(L, s, a, w) * cond(L, a, w, Y=s, D=0) / R(L, s, a, w)

    def G(L, u, a, w):              # P(C >= u | a, w)
        out = Fraction(1)
        for s in TS:
            if s < u:
                out *= 1 - Hc(L, s, a, w)
        return out

    def psi(L):
        return sum((P(L, W=w) * S(L, TT, A0, w) for w in (0, 1)), Fraction(0))

    def phi_ref(L, o):
        y, d, w, a = o["Y"], o["D"], o["W"], o["A"]
        pi = P(L, A=a, W=w) / P(L, W=w)
        ev = Fraction(1) if (y <= TT and d == 1) else Fraction(0)
        t1 = ev / (S(L, y, a, w) * G(L, y, a, w))
        t2 = sum((lam(L, u, a, w) / (S(L, u, a, w) * G(L, u, a, w))
                  for u in TS if u <= min(TT, y)), Fraction(0))
        ind = Fraction(1) if a == A0 else Fraction(0)
        return S(L, TT, A0, w) * (1 - ind / pi * (t1 - t2)) - psi(L)

    def atom_values(L, o, atoms):
        return FiniteEvaluator(L, o, joint_order=OBS).mapping(atoms)

    def tangent_scores(L):
        return [centred(L, lambda o: Fraction(o["Y"]) * Fraction(o["D"])),
                centred(L, lambda o: Fraction(o["W"]) * Fraction(o["A"]))]

    return NumericPlan(laws=[_law(0), _law(1), _law(2)], psi=psi, phi_ref=phi_ref,
                       atom_values=atom_values, tangent_scores=tangent_scores,
                       point_mass_path_legal=True)


CASE = case(benchmark_id=ITEM.benchmark_id, surface="dsl", build=_build,
            numeric_factory=_numeric)
