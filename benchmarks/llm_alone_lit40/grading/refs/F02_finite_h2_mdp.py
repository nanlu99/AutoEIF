"""F02_finite_h2_mdp: O = (S0, A0, S1, A1, R), Markov model M_2 (A1 _||_ (S0,A0) | S1,
R _||_ (S0,A0) | (S1,A1)); psi = E_{P^e}[R].

EIF = v0(S0) - psi + eta0 (v1(S1) - q0(S0,A0)) + mu1(S1,A1)(R - q1(S1,A1)),
mu1 = eta1 E[eta0 | S1], q0 = E[v1(S1)|S0,A0] (NOT E[R|S0,A0]).
Audit: literature_eif F_rl.H2_MDP (agrees). Oracle: Markov finite laws (in M_2);
EIF = projection of the Gateaux gradient of the Markov plug-in extension onto
T_{S0} + T_{A0|S0} + T_{S1|S0,A0} + T_{A1|S1} + T_{R|S1,A1}.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, nui, obs, tgt
from ._rl import cond_prob, factorized_law, pie
from ..finite_law import project_factors

R, e0, e1, q0, q1, v0, v1, w1, mu1, qb0, vb0, psi = S(
    "R", "eta0", "eta1", "q0", "q1", "v0", "v1", "w1", "mu1", "qb0", "vb0", "psi")


def _ref(qq0=q0, vv0=v0, weight=mu1, with_v0=True):
    return (vv0 if with_v0 else 0) - psi + e0 * (v1 - qq0) + weight * (R - q1)


REF = _ref()
SPEC = [("S0", [], [0, 1]), ("A0", ["S0"], [0, 1]), ("S1", ["S0", "A0"], [0, 1]), ("A1", ["S1"], [0, 1]),
        ("R", ["S1", "A1"], [0, 1, 2])]
FACTORS = [(["S0"], []), (["A0"], ["S0"]), (["S1"], ["S0", "A0"]), (["A1"], ["S1"]), (["R"], ["S1", "A1"])]


def _laws():
    return [factorized_law(SPEC, s) for s in (911, 912, 913)]


def _q1(L, s, a):
    return L.cond_E(lambda o: o["R"], S1=s, A1=a)


def _v1(L, s):
    return sum(pie(a, s, 1) * _q1(L, s, a) for a in (0, 1))


def _q0(L, s, a):
    return sum(cond_prob(L, "S1", s1, S0=s, A0=a) * _v1(L, s1) for s1 in (0, 1))


def _v0(L, s):
    return sum(pie(a, s, 0) * _q0(L, s, a) for a in (0, 1))


def _psi(L):
    return sum(L.prob(S0=s) * _v0(L, s) for s in (0, 1))


def _atoms(L, o):
    s0, a0, s1, a1 = o["S0"], o["A0"], o["S1"], o["A1"]
    E0 = pie(a0, s0, 0) / cond_prob(L, "A0", a0, S0=s0)
    E1 = pie(a1, s1, 1) / cond_prob(L, "A1", a1, S1=s1)
    W1 = L.cond_E(lambda q: pie(q["A0"], q["S0"], 0) / cond_prob(L, "A0", q["A0"], S0=q["S0"]), S1=s1)
    qb = {a: L.cond_E(lambda q: q["R"], S0=s0, A0=a) for a in (0, 1)}
    return {"R": o["R"], "eta0": E0, "eta1": E1, "q0": _q0(L, s0, a0), "q1": _q1(L, s1, a1),
            "v0": _v0(L, s0), "v1": _v1(L, s1), "w1": W1, "mu1": E1 * W1, "qb0": qb[a0],
            "vb0": sum(pie(a, s0, 0) * qb[a] for a in (0, 1)), "psi": _psi(L)}


CASE = CaseRef(
    original_id="F02_finite_h2_mdp", family="F_rl", category="EIF_POSITIVE", title="Two-step MDP value (M_2)",
    atoms=[obs("R", "terminal reward"),
           nui("eta0", "eta_0(S0,A0) = pi^e_0/pi^b_0", r"\eta_0(S_0,A_0)", r"\frac{\pi^e_0(A_0 \mid S_0)}{\pi^b_0(A_0 \mid S_0)}"),
           nui("eta1", "eta_1(S1,A1) = pi^e_1/pi^b_1", r"\eta_1(S_1,A_1)", r"\frac{\pi^e_1(A_1 \mid S_1)}{\pi^b_1(A_1 \mid S_1)}"),
           nui("q0", "q_0(S0,A0) = E[v_1(S1)|S0,A0]", r"q_0(S_0,A_0)", r"E[v_1(S_1) \mid S_0, A_0]"),
           nui("q1", "q_1(S1,A1) = E[R|S1,A1]", r"q_1(S_1,A_1)", r"E[R \mid S_1, A_1]"),
           nui("v0", "v_0(S0) = int pi^e_0 q_0", r"v_0(S_0)", r"\int \pi^e_0(a \mid S_0) q_0(S_0,a)\,\sigma_{\mathcal A}(da)"),
           nui("v1", "v_1(S1) = int pi^e_1 q_1", r"v_1(S_1)", r"\int \pi^e_1(a \mid S_1) q_1(S_1,a)\,\sigma_{\mathcal A}(da)"),
           nui("w1", "E[eta_0 | S1]", r"\omega_1(S_1)", r"E[\eta_0(S_0,A_0) \mid S_1]"),
           nui("mu1", "mu_1(S1,A1) = eta_1 E[eta_0|S1]", r"\mu_1(S_1,A_1)", r"\eta_1(S_1,A_1) E[\eta_0(S_0,A_0) \mid S_1]"),
           nui("qb0", "E[R|S0,A0] (behaviour regression; wrong answers only)", r"\tilde q_0(S_0,A_0)", r"E[R \mid S_0, A_0]"),
           nui("vb0", "int pi^e_0 E[R|S0,a] (wrong answers only)", r"\tilde v_0(S_0)", r"\int \pi^e_0(a \mid S_0) E[R \mid S_0, A_0=a]\,\sigma_{\mathcal A}(da)"),
           tgt("psi", "psi(P) = E_{P^e}[R]", r"\psi", def_latex=r"E_{P^e}[R]")],
    reference=REF,
    reference_latex=(r"v_0(S_0) - \psi(P) + \eta_0(S_0,A_0)(v_1(S_1) - q_0(S_0,A_0)) + "
                     r"\mu_1(S_1,A_1)(R - q_1(S_1,A_1))"),
    centered=True, target=["psi"],
    identities=[ident_expr("marginal_ratio", "mu_1 = eta_1 E[eta_0|S_1] (definition)", {mu1: e1 * w1})],
    controls=[
        ctrl("F02_lambda_weight_M1_formula", WRONG_MODEL, "eta0 eta1 weight on (R - q1)", _ref(weight=e0 * e1)),
        ctrl("F02_behaviour_regression_q0", OTHER_ERROR, "q0 = E[R|S0,A0]", _ref(qq0=qb0, vv0=vb0)),
        ctrl("F02_missing_v0", MISSING_TERM, "v0(S0) omitted", _ref(with_v0=False)),
        ctrl("F02_uncentered", CENTERING_ERROR, "omits -psi", REF + psi),
        ctrl("F02_mu_conditioned_on_s0", OTHER_ERROR, "mu1 = eta1 E[eta0|S0] = eta1", _ref(weight=e1)),
    ],
    oracle=NumericOracle(True, "Markov finite laws are in M_2; projection onto the M_2 tangent space",
                         _laws, _psi, _atoms, project=lambda L, g: project_factors(L, g, FACTORS)),
    audit="Agrees with literature_eif F_rl.H2_MDP (terminal-reward specialisation) and the case record.",
    literature_reference="benchmarks/literature_eif/references/F_rl.py:H2_MDP",
)
