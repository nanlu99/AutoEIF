"""F05_finite_h2_nmdp: O = (S0, A0, S1, A1, R), non-Markov model M_1 (every factor free);
psi = E_{P^e}[R], pi^e Markov.

EIF = v0(S0) - psi + eta0 (v1(H1) - q0(S0,A0)) + eta0 eta1(H1,A1) (R - q1(H1,A1)),
H1 = (S0,A0,S1); q1 = E[R|H1,A1]; v1 = int pi^e_1(a|S1) q1(H1,a); q0 = E[v1(H1)|S0,A0].
Audit: literature_eif F_rl.H2_NMDP (agrees). Oracle: generic (non-Markov) finite
laws; M_1 is nonparametric so the Gateaux derivative is the EIF.
"""
from ._base import Atom, CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, law_family, nui, obs, tgt
from ._rl import cond_prob, pie

R, e0, e1, q0, q1, v0, v1, w1, qm1, vm1, qb0, vb0, psi = S(
    "R", "eta0", "eta1", "q0", "q1", "v0", "v1", "w1", "qm1", "vm1", "qb0", "vb0", "psi")


def _ref(Q0=q0, V0=v0, Q1=q1, V1=v1, W=None, with_v0=True):
    wt = e0 * e1 if W is None else W
    return (V0 if with_v0 else 0) - psi + e0 * (V1 - Q0) + wt * (R - Q1)


REF = _ref()


def _laws():
    return law_family(["S0", "A0", "S1", "A1", "R"],
                      {"S0": [0, 1], "A0": [0, 1], "S1": [0, 1], "A1": [0, 1], "R": [0, 1, 2]}, [941, 942, 943])


def _q1(L, s0, a0, s1, a1):
    return L.cond_E(lambda o: o["R"], S0=s0, A0=a0, S1=s1, A1=a1)


def _v1(L, s0, a0, s1):
    return sum(pie(a, s1, 1) * _q1(L, s0, a0, s1, a) for a in (0, 1))


def _q0(L, s0, a0):
    return sum(cond_prob(L, "S1", s1, S0=s0, A0=a0) * _v1(L, s0, a0, s1) for s1 in (0, 1))


def _v0(L, s0):
    return sum(pie(a, s0, 0) * _q0(L, s0, a) for a in (0, 1))


def _psi(L):
    return sum(L.prob(S0=s) * _v0(L, s) for s in (0, 1))


def _atoms(L, o):
    s0, a0, s1, a1 = o["S0"], o["A0"], o["S1"], o["A1"]
    E0 = pie(a0, s0, 0) / cond_prob(L, "A0", a0, S0=s0)
    E1 = pie(a1, s1, 1) / cond_prob(L, "A1", a1, S0=s0, A0=a0, S1=s1)
    W1 = L.cond_E(lambda q: pie(q["A0"], q["S0"], 0) / cond_prob(L, "A0", q["A0"], S0=q["S0"]), S1=s1)
    qm = {a: L.cond_E(lambda q: q["R"], S1=s1, A1=a) for a in (0, 1)}
    qb = {a: L.cond_E(lambda q: q["R"], S0=s0, A0=a) for a in (0, 1)}
    em1 = pie(a1, s1, 1) / cond_prob(L, "A1", a1, S1=s1)
    return {"R": o["R"], "eta0": E0, "eta1": E1, "q0": _q0(L, s0, a0), "q1": _q1(L, s0, a0, s1, a1),
            "v0": _v0(L, s0), "v1": _v1(L, s0, a0, s1), "w1": W1 * em1 / E1, "qm1": qm[a1],
            "vm1": sum(pie(a, s1, 1) * qm[a] for a in (0, 1)), "qb0": qb[a0],
            "vb0": sum(pie(a, s0, 0) * qb[a] for a in (0, 1)), "psi": _psi(L)}


CASE = CaseRef(
    original_id="F05_finite_h2_nmdp", family="F_rl", category="EIF_POSITIVE", title="Two-step NMDP value (M_1)",
    atoms=[obs("R", "terminal reward"),
           nui("eta0", "pi^e_0(A0|S0)/pi^b_0(A0|S0)", r"\eta_0(S_0,A_0)", r"\frac{\pi^e_0(A_0 \mid S_0)}{\pi^b_0(A_0 \mid S_0)}"),
           nui("eta1", "pi^e_1(A1|S1)/pi^b_1(A1|H1)", r"\eta_1(H_1,A_1)", r"\frac{\pi^e_1(A_1 \mid S_1)}{\pi^b_1(A_1 \mid H_1)}"),
           nui("q0", "q_0 = E[v_1(H1)|S0,A0]", r"q_0(S_0,A_0)", r"E[v_1(H_1) \mid S_0, A_0]"),
           nui("q1", "q_1 = E[R|H1,A1]", r"q_1(H_1,A_1)", r"E[R \mid H_1, A_1]"),
           nui("v0", "v_0(S0)", r"v_0(S_0)", r"\int \pi^e_0(a \mid S_0) q_0(S_0,a)\,\sigma_{\mathcal A}(da)"),
           nui("v1", "v_1(H1)", r"v_1(H_1)", r"\int \pi^e_1(a \mid S_1) q_1(H_1,a)\,\sigma_{\mathcal A}(da)"),
           Atom("w1", "E[eta0|S1] x (Markov ratio / history ratio) -- so eta1*w1 is the Markov mu_1 "
                "(wrong answers only)", "NUISANCE", r"\omega_1", def_latex=r"\omega_1", notation_is_definition=True),
           nui("qm1", "E[R|S1,A1] (Markov regression; wrong answers only)", r"\tilde q_1", r"E[R \mid S_1, A_1]"),
           nui("vm1", "int pi^e_1 E[R|S1,a] (wrong answers only)", r"\tilde v_1", r"\int \pi^e_1(a \mid S_1) E[R \mid S_1, A_1=a]\,\sigma_{\mathcal A}(da)"),
           nui("qb0", "E[R|S0,A0] (wrong answers only)", r"\tilde q_0", r"E[R \mid S_0, A_0]"),
           nui("vb0", "int pi^e_0 E[R|S0,a] (wrong answers only)", r"\tilde v_0", r"\int \pi^e_0(a \mid S_0) E[R \mid S_0, A_0=a]\,\sigma_{\mathcal A}(da)"),
           tgt("psi", "psi(P) = E_{P^e}[R]", r"\psi", def_latex=r"E_{P^e}[R]")],
    reference=REF,
    reference_latex=(r"v_0(S_0) - \psi(P) + \eta_0(v_1(H_1) - q_0(S_0,A_0)) + \eta_0\eta_1(R - q_1(H_1,A_1))"),
    centered=True, target=["psi"],
    controls=[
        ctrl("F05_mu_weight_M2_formula", WRONG_MODEL, "Markov weight eta_1^M E[eta0|S1] on (R - q1)",
             _ref(W=e1 * w1)),
        ctrl("F05_markov_regressions", WRONG_MODEL, "q1 = E[R|S1,A1], v1(S1)", _ref(Q1=qm1, V1=vm1)),
        ctrl("F05_behaviour_regression_q0", OTHER_ERROR, "q0 = E[R|S0,A0]", _ref(Q0=qb0, V0=vb0)),
        ctrl("F05_missing_v0", MISSING_TERM, "v0 omitted", _ref(with_v0=False)),
        ctrl("F05_uncentered", CENTERING_ERROR, "omits -psi", REF + psi),
    ],
    oracle=NumericOracle(True, "generic finite laws: M_1 is nonparametric on O", _laws, _psi, _atoms),
    audit="Agrees with literature_eif F_rl.H2_NMDP and the case record.",
    literature_reference="benchmarks/literature_eif/references/F_rl.py:H2_NMDP",
)
