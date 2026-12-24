"""F04_infinite_discounted: transitions O = (S, A, R, S'), model M_3 (S' _||_ R | S,A),
pi^e and nu_0 known, gamma = 1/2; psi = (1-gamma) E[sum_t gamma^t R^e_t].

EIF = w(S) eta(S,A) (R + gamma v(S') - q(S,A)), w = d d^e / d P_S with d^e the
NORMALISED discounted visitation of pi^e from nu_0; q the un-normalised value.
Audit: literature_eif F_rl.INF_MDP (agrees). Oracle: finite S, A, R with
R _||_ S' | (S,A) (in M_3); EIF = projection of the Gateaux gradient of the
plug-in extension onto T_S + T_{A|S} + T_{R|S,A} + T_{S'|S,A}.
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, CaseRef, NumericOracle
from ._common import S, const, ctrl, nui, obs, tgt
from ._rl import cond_prob, factorized_law, pie
from ..finite_law import project_factors

R, w, eta, q, vn, vS, qb, gam, psi = S("R", "w_S", "eta", "q_SA", "v_next", "v_S", "qb_SA", "gam", "psi")
REF = w * eta * (R + gam * vn - q)
GAMMA = 0.5
NU0 = {0: 0.3, 1: 0.7}
SPEC = [("S", [], [0, 1]), ("A", ["S"], [0, 1]), ("R", ["S", "A"], [0, 1, 2]), ("S2", ["S", "A"], [0, 1])]
FACTORS = [(["S"], []), (["A"], ["S"]), (["R"], ["S", "A"]), (["S2"], ["S", "A"])]


def _laws():
    return [factorized_law(SPEC, s) for s in (931, 932, 933)]


def _solve(L):
    rbar = {(s, a): L.cond_E(lambda o: o["R"], S=s, A=a) for s in (0, 1) for a in (0, 1)}
    k = {(s, a, t): cond_prob(L, "S2", t, S=s, A=a) for s in (0, 1) for a in (0, 1) for t in (0, 1)}
    Ppi = [[sum(pie(a, s, 0) * k[(s, a, t)] for a in (0, 1)) for t in (0, 1)] for s in (0, 1)]
    rpi = [sum(pie(a, s, 0) * rbar[(s, a)] for a in (0, 1)) for s in (0, 1)]
    M = [[(1.0 if i == j else 0.0) - GAMMA * Ppi[i][j] for j in (0, 1)] for i in (0, 1)]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    inv = [[M[1][1] / det, -M[0][1] / det], [-M[1][0] / det, M[0][0] / det]]
    v = [inv[i][0] * rpi[0] + inv[i][1] * rpi[1] for i in (0, 1)]
    d = [(1 - GAMMA) * (NU0[0] * inv[0][j] + NU0[1] * inv[1][j]) for j in (0, 1)]
    qf = {(s, a): rbar[(s, a)] + GAMMA * sum(k[(s, a, t)] * v[t] for t in (0, 1)) for s in (0, 1) for a in (0, 1)}
    return rbar, v, d, qf


def _psi(L):
    _, v, _, _ = _solve(L)
    return (1 - GAMMA) * (NU0[0] * v[0] + NU0[1] * v[1])


def _atoms(L, o):
    rbar, v, d, qf = _solve(L)
    s, a = o["S"], o["A"]
    return {"R": o["R"], "w_S": d[s] / L.prob(S=s), "eta": pie(a, s, 0) / cond_prob(L, "A", a, S=s),
            "q_SA": qf[(s, a)], "v_next": v[o["S2"]], "v_S": v[s], "qb_SA": rbar[(s, a)], "psi": _psi(L)}


CASE = CaseRef(
    original_id="F04_infinite_discounted", family="F_rl", category="EIF_POSITIVE",
    title="Infinite-horizon discounted policy value",
    atoms=[obs("R", "reward"),
           nui("w_S", "w(S) = d d^e/dP_S (normalised discounted visitation ratio)", r"w(S)",
               r"\frac{d d^e}{d P_S}(S)"),
           nui("eta", "eta(S,A) = pi^e/pi^b", r"\eta(S,A)", r"\frac{\pi^e(A \mid S)}{\pi^b(A \mid S)}"),
           nui("q_SA", "q(S,A): un-normalised discounted Q-function of pi^e", r"q(S,A)", r"E[R \mid S, A] + \gamma\int v(s')\,k(s' \mid S,A)\,\sigma_{\mathcal S}(ds')"),
           nui("v_next", "v(S') = int pi^e(a|S') q(S',a)", r"v(S')", r"\int \pi^e(a \mid S') q(S',a)\,\sigma_{\mathcal A}(da)"),
           nui("v_S", "v(S) (wrong answers only)", r"v(S)", r"\int \pi^e(a \mid S) q(S,a)\,\sigma_{\mathcal A}(da)"),
           nui("qb_SA", "E[R|S,A] (wrong answers only)", r"\bar r(S,A)", r"E[R \mid S, A]"),
           const("gam", "discount factor gamma = 1/2", r"\gamma", "1/2"),
           tgt("psi", "psi(P)", r"\psi")],
    reference=REF, reference_latex=r"w(S)\,\eta(S,A)\,\bigl(R + \gamma\,v(S') - q(S,A)\bigr)", centered=True,
    target=["psi"],
    controls=[
        ctrl("F04_missing_one_minus_gamma", OTHER_ERROR, "un-normalised visitation ratio (no 1-gamma)",
             w / (1 - gam) * eta * (R + gam * vn - q)),
        ctrl("F04_missing_gamma_next_value", MISSING_TERM, "R + v(S') - q", w * eta * (R + vn - q)),
        ctrl("F04_initial_state_term", OTHER_ERROR, "adds v(S) - psi", REF + vS - psi),
        ctrl("F04_minus_psi", CENTERING_ERROR, "adds -psi", REF - psi),
        ctrl("F04_no_state_ratio", MISSING_TERM, "omits w", eta * (R + gam * vn - q)),
        ctrl("F04_behaviour_regression_q", OTHER_ERROR, "q = E[R|S,A]", w * eta * (R + gam * vn - qb)),
    ],
    oracle=NumericOracle(True, "finite S, A, R, S' with R _||_ S' | (S,A): in M_3; gamma = 1/2, nu_0 = (0.3, 0.7)",
                         _laws, _psi, _atoms, project=lambda L, g: project_factors(L, g, FACTORS)),
    audit="Agrees with literature_eif F_rl.INF_MDP (Kallus & Uehara 2022 Thm 3) and the case record.",
    literature_reference="benchmarks/literature_eif/references/F_rl.py:INF_MDP",
)
