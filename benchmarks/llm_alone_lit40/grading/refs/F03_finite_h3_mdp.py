"""F03_finite_h3_mdp: O = (S0,A0,S1,A1,S2,A2,R), Markov model M_2, terminal reward.

EIF = v0 - psi + eta0 (v1 - q0) + mu1 (v2 - q1) + mu2 (R - q2),
mu1 = eta1 E[eta0|S1], mu2 = eta2 E[eta0 eta1|S2]; q_t = E[v_{t+1}|S_t,A_t] (t<2), q2 = E[R|S2,A2].
Audit: literature_eif F_rl.H3_MDP (agrees). Oracle: Markov finite laws (in M_2),
projection onto the M_2 tangent space.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, nui, obs, tgt
from ._rl import cond_prob, factorized_law, pie
from ..finite_law import project_factors

(R, e0, e1, e2, q0, q1, q2, v0, v1, v2, w1, w2, mu1, mu2, qb0, qb1, vb0, vb1, w2b, psi) = S(
    "R", "eta0", "eta1", "eta2", "q0", "q1", "q2", "v0", "v1", "v2", "w1", "w2", "mu1", "mu2",
    "qb0", "qb1", "vb0", "vb1", "w2b", "psi")


def _ref(Q0=q0, Q1=q1, V0=v0, V1=v1, M1=mu1, M2=mu2, with_v0=True):
    return (V0 if with_v0 else 0) - psi + e0 * (V1 - Q0) + M1 * (v2 - Q1) + M2 * (R - q2)


REF = _ref()
SPEC = [("S0", [], [0, 1]), ("A0", ["S0"], [0, 1]), ("S1", ["S0", "A0"], [0, 1]), ("A1", ["S1"], [0, 1]),
        ("S2", ["S1", "A1"], [0, 1]), ("A2", ["S2"], [0, 1]), ("R", ["S2", "A2"], [0, 1])]
FACTORS = [([v], ps) for v, ps, _ in SPEC]


def _laws():
    return [factorized_law(SPEC, s) for s in (921, 922)]


def _eta(L, t, s, a):
    return pie(a, s, t) / cond_prob(L, f"A{t}", a, **{f"S{t}": s})


def _q2(L, s, a):
    return L.cond_E(lambda o: o["R"], S2=s, A2=a)


def _v2(L, s):
    return sum(pie(a, s, 2) * _q2(L, s, a) for a in (0, 1))


def _q1(L, s, a):
    return sum(cond_prob(L, "S2", x, S1=s, A1=a) * _v2(L, x) for x in (0, 1))


def _v1(L, s):
    return sum(pie(a, s, 1) * _q1(L, s, a) for a in (0, 1))


def _q0(L, s, a):
    return sum(cond_prob(L, "S1", x, S0=s, A0=a) * _v1(L, x) for x in (0, 1))


def _v0(L, s):
    return sum(pie(a, s, 0) * _q0(L, s, a) for a in (0, 1))


def _psi(L):
    return sum(L.prob(S0=s) * _v0(L, s) for s in (0, 1))


def _atoms(L, o):
    s0, a0, s1, a1, s2, a2 = (o[k] for k in ("S0", "A0", "S1", "A1", "S2", "A2"))
    E = {t: _eta(L, t, o[f"S{t}"], o[f"A{t}"]) for t in (0, 1, 2)}
    W1 = L.cond_E(lambda q: _eta(L, 0, q["S0"], q["A0"]), S1=s1)
    W2 = L.cond_E(lambda q: _eta(L, 0, q["S0"], q["A0"]) * _eta(L, 1, q["S1"], q["A1"]), S2=s2)
    W2b = L.cond_E(lambda q: _eta(L, 1, q["S1"], q["A1"]), S2=s2)
    qb0 = {a: L.cond_E(lambda q: q["R"], S0=s0, A0=a) for a in (0, 1)}
    qb1 = {a: L.cond_E(lambda q: q["R"], S1=s1, A1=a) for a in (0, 1)}
    return {"R": o["R"], "eta0": E[0], "eta1": E[1], "eta2": E[2], "q0": _q0(L, s0, a0),
            "q1": _q1(L, s1, a1), "q2": _q2(L, s2, a2), "v0": _v0(L, s0), "v1": _v1(L, s1), "v2": _v2(L, s2),
            "w1": W1, "w2": W2, "mu1": E[1] * W1, "mu2": E[2] * W2, "qb0": qb0[a0], "qb1": qb1[a1],
            "vb0": sum(pie(a, s0, 0) * qb0[a] for a in (0, 1)),
            "vb1": sum(pie(a, s1, 1) * qb1[a] for a in (0, 1)), "w2b": W2b, "psi": _psi(L)}


def _n(name, d, lat, dl):
    return nui(name, d, lat, dl)


CASE = CaseRef(
    original_id="F03_finite_h3_mdp", family="F_rl", category="EIF_POSITIVE", title="Three-step MDP value (M_2)",
    atoms=[obs("R", "terminal reward"),
           _n("eta0", "pi^e_0/pi^b_0 at (S0,A0)", r"\eta_0", r"\frac{\pi^e_0(A_0 \mid S_0)}{\pi^b_0(A_0 \mid S_0)}"),
           _n("eta1", "pi^e_1/pi^b_1 at (S1,A1)", r"\eta_1", r"\frac{\pi^e_1(A_1 \mid S_1)}{\pi^b_1(A_1 \mid S_1)}"),
           _n("eta2", "pi^e_2/pi^b_2 at (S2,A2)", r"\eta_2", r"\frac{\pi^e_2(A_2 \mid S_2)}{\pi^b_2(A_2 \mid S_2)}"),
           _n("q0", "q_0 = E[v_1(S1)|S0,A0]", r"q_0(S_0,A_0)", r"E[v_1(S_1) \mid S_0, A_0]"),
           _n("q1", "q_1 = E[v_2(S2)|S1,A1]", r"q_1(S_1,A_1)", r"E[v_2(S_2) \mid S_1, A_1]"),
           _n("q2", "q_2 = E[R|S2,A2]", r"q_2(S_2,A_2)", r"E[R \mid S_2, A_2]"),
           _n("v0", "v_0(S0)", r"v_0(S_0)", r"\int \pi^e_0(a \mid S_0) q_0(S_0,a)\,\sigma_{\mathcal A}(da)"),
           _n("v1", "v_1(S1)", r"v_1(S_1)", r"\int \pi^e_1(a \mid S_1) q_1(S_1,a)\,\sigma_{\mathcal A}(da)"),
           _n("v2", "v_2(S2)", r"v_2(S_2)", r"\int \pi^e_2(a \mid S_2) q_2(S_2,a)\,\sigma_{\mathcal A}(da)"),
           _n("w1", "E[eta0|S1]", r"\omega_1(S_1)", r"E[\eta_0 \mid S_1]"),
           _n("w2", "E[eta0 eta1|S2]", r"\omega_2(S_2)", r"E[\eta_0\eta_1 \mid S_2]"),
           _n("mu1", "mu_1 = eta1 E[eta0|S1]", r"\mu_1(S_1,A_1)", r"\eta_1 E[\eta_0 \mid S_1]"),
           _n("mu2", "mu_2 = eta2 E[eta0 eta1|S2]", r"\mu_2(S_2,A_2)", r"\eta_2 E[\eta_0\eta_1 \mid S_2]"),
           _n("qb0", "E[R|S0,A0] (wrong answers only)", r"\tilde q_0", r"E[R \mid S_0, A_0]"),
           _n("qb1", "E[R|S1,A1] (wrong answers only)", r"\tilde q_1", r"E[R \mid S_1, A_1]"),
           _n("vb0", "int pi^e_0 E[R|S0,a] (wrong answers only)", r"\tilde v_0", r"\int \pi^e_0(a \mid S_0) E[R \mid S_0, A_0=a]\,\sigma_{\mathcal A}(da)"),
           _n("vb1", "int pi^e_1 E[R|S1,a] (wrong answers only)", r"\tilde v_1", r"\int \pi^e_1(a \mid S_1) E[R \mid S_1, A_1=a]\,\sigma_{\mathcal A}(da)"),
           _n("w2b", "E[eta1|S2] (wrong answers only)", r"\tilde\omega_2", r"E[\eta_1 \mid S_2]"),
           tgt("psi", "psi(P) = E_{P^e}[R]", r"\psi", def_latex=r"E_{P^e}[R]")],
    reference=REF,
    reference_latex=(r"v_0(S_0) - \psi(P) + \eta_0(v_1 - q_0) + \mu_1(v_2 - q_1) + \mu_2(R - q_2)"),
    centered=True, target=["psi"],
    identities=[ident_expr("marginal_ratios", "mu_1 = eta_1 E[eta_0|S1], mu_2 = eta_2 E[eta_0 eta_1|S2]",
                           {mu1: e1 * w1, mu2: e2 * w2})],
    controls=[
        ctrl("F03_lambda_weights_M1_formula", WRONG_MODEL, "cumulative ratios as weights",
             _ref(M1=e0 * e1, M2=e0 * e1 * e2)),
        ctrl("F03_behaviour_regressions", OTHER_ERROR, "q_t = E[R|S_t,A_t]", _ref(Q0=qb0, Q1=qb1, V0=vb0, V1=vb1)),
        ctrl("F03_missing_v0", MISSING_TERM, "v0 omitted", _ref(with_v0=False)),
        ctrl("F03_uncentered", CENTERING_ERROR, "omits -psi", REF + psi),
        ctrl("F03_mu2_drops_eta0", OTHER_ERROR, "mu_2 = eta_2 E[eta_1|S2]", _ref(M2=e2 * w2b)),
    ],
    oracle=NumericOracle(True, "Markov finite laws are in M_2; projection onto the M_2 tangent space",
                         _laws, _psi, _atoms, project=lambda L, g: project_factors(L, g, FACTORS)),
    audit="Agrees with literature_eif F_rl.H3_MDP and the case record.",
    literature_reference="benchmarks/literature_eif/references/F_rl.py:H3_MDP",
)
