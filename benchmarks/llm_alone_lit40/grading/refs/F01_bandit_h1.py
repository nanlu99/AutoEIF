"""F01_bandit_h1: O = (S, A, R), pi^e known; psi = E_{P^e}[R].

EIF = eta(S,A)(R - q(S,A)) + v(S) - psi, eta = pi^e/pi^b, q = E[R|S,A],
v(s) = int pi^e(a|s) q(s,a).
Audit: literature_eif F_rl.H1 (agrees). Oracle: finite S, A (in model; all
factors free so the Gateaux derivative is the EIF).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, OTHER_ERROR, CaseRef, NumericOracle
from ._common import S, ctrl, nui, obs, tgt
from ._rl import cond_prob, factorized_law, pie

R, eta, q, v, psi = S("R", "eta", "q_SA", "v_S", "psi")
REF = eta * (R - q) + v - psi


def _laws():
    spec = [("S", [], [0, 1]), ("A", ["S"], [0, 1]), ("R", ["S", "A"], [0, 1, 2])]
    return [factorized_law(spec, s) for s in (901, 902, 903)]


def _q(L, s, a):
    return L.cond_E(lambda o: o["R"], S=s, A=a)


def _v(L, s):
    return sum(pie(a, s) * _q(L, s, a) for a in (0, 1))


def _psi(L):
    return sum(L.prob(S=s) * _v(L, s) for s in L.values("S"))


def _atoms(L, o):
    s, a = o["S"], o["A"]
    return {"R": o["R"], "eta": pie(a, s) / cond_prob(L, "A", a, S=s), "q_SA": _q(L, s, a), "v_S": _v(L, s),
            "psi": _psi(L)}


CASE = CaseRef(
    original_id="F01_bandit_h1", family="F_rl", category="EIF_POSITIVE", title="Contextual bandit value",
    atoms=[obs("R", "reward"),
           nui("eta", "eta(S,A) = pi^e(A|S)/pi^b(A|S)", r"\eta(S,A)", r"\frac{\pi^e(A \mid S)}{\pi^b(A \mid S)}",
               alt=r"w(S,A)"),
           nui("q_SA", "q(S,A) = E[R|S,A]", r"q(S,A)", r"E[R \mid S, A]"),
           nui("v_S", "v(S) = int pi^e(a|S) q(S,a)", r"v(S)", r"\int \pi^e(a \mid S) q(S,a)\,\sigma_{\mathcal A}(da)"),
           tgt("psi", "psi(P) = E_{P^e}[R]", r"\psi", def_latex=r"E_{P^e}[R]")],
    reference=REF, reference_latex=r"\eta(S,A)\,(R - q(S,A)) + v(S) - \psi(P)", centered=True,
    target=["psi"],
    controls=[
        ctrl("F01_uncentered", CENTERING_ERROR, "omits -psi", REF + psi),
        ctrl("F01_ipw_only", MISSING_TERM, "eta R - psi", eta * R - psi),
        ctrl("F01_direct_method_only", MISSING_TERM, "v(S) - psi", v - psi),
        ctrl("F01_inverted_ratio", OTHER_ERROR, "pi^b/pi^e weight", (R - q) / eta + v - psi),
    ],
    oracle=NumericOracle(True, "finite S, A, R: in the model", _laws, _psi, _atoms),
    audit="Agrees with literature_eif F_rl.H1.",
    literature_reference="benchmarks/literature_eif/references/F_rl.py:H1",
)
