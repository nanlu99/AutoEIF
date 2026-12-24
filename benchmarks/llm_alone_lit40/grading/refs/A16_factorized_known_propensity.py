"""A16_factorized_known_propensity: O = (X, A, Y), p(x) pi_0(a|x) p(y|x,a) with
pi_0 KNOWN (A in a general space); Psi(P) = E_P[Y].

EIF =
    (Y - mu(X, A)) + (m(X) - Psi),   mu(X,A) = E[Y|X,A],  m(X) = E[Y|X].
It is the projection of the nonparametric gradient Y - Psi onto
T_X (+) T_{Y|X,A}; the T_{A|X} component mu(X,A) - m(X) is removed because
pi_0 is known. Y - Psi is the WRONG-MODEL answer.

Canonical alphabet: mu_XA = mu(X,A) and m_X = m(X) are single atoms (A is not
assumed binary). An answer writing m(X) as int mu(X,a) pi_0(da|X) maps that
integral to m_X (definition form below).
Audit: literature_eif A_classical.FACTORIZED_KNOWN_PROPENSITY (agrees); verified
numerically by projection on finite laws (binary A is a member of the general-A model).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, WRONG_MODEL, CaseRef, NumericOracle
from ._common import S, ctrl, law_family, no_eif, nui, obs, tgt
from ..finite_law import project_factors

Y, muXA, m, psi = S("Y", "mu_XA", "m_X", "psi")


def _laws():
    return law_family(["X", "A", "Y"], {"X": [0, 1, 2], "A": [0, 1], "Y": [0, 1, 2]}, [601, 602, 603])


def _atoms(L, o):
    x = o["X"]
    return {"Y": o["Y"], "mu_XA": L.cond_E(lambda q: q["Y"], X=x, A=o["A"]),
            "m_X": L.cond_E(lambda q: q["Y"], X=x), "psi": L.E(lambda q: q["Y"])}


REF = (Y - muXA) + (m - psi)

CASE = CaseRef(
    original_id="A16_factorized_known_propensity", family="A_classical", category="EIF_POSITIVE",
    title="Mean with known propensity (factorised model)",
    atoms=[obs("Y", "the outcome"),
           nui("mu_XA", "mu(X, A) = E[Y | X, A] at the observed (X, A)", r"\mu(X,A)", r"E[Y \mid X, A]"),
           nui("m_X", "m(X) = E[Y | X] = int mu(X,a) pi_0(da|X) at the observed X", r"m(X)",
               r"E[Y \mid X]", forms=[r"\int \mu(X,a)\,\pi_0(da \mid X)", r"\int \mu(X,a) \pi_0(da|X)"]),
           tgt("psi", "Psi(P) = E_P[Y]", r"\psi", def_latex=r"E[Y]")],
    reference=REF, reference_latex=r"\{Y - \mu(X,A)\} + \{m(X) - \Psi(P)\}", centered=True,
    target=["psi"],
    controls=[
        ctrl("nonparametric_gradient_Y_minus_psi", WRONG_MODEL,
             "Y - Psi: the nonparametric EIF ignoring the known propensity", Y - psi),
        ctrl("residual_only_Y_minus_mu", MISSING_TERM, "Y - mu(X,A): drops m(X) - Psi", Y - muXA),
        ctrl("covariate_term_only", MISSING_TERM, "m(X) - Psi: drops Y - mu(X,A)", m - psi),
        ctrl("uncentered", CENTERING_ERROR, "(Y - mu(X,A)) + m(X)", REF + psi),
        no_eif(),
    ],
    oracle=NumericOracle(True, "finite X, binary A; propensity treated as known (projection onto "
                         "T_X + T_{Y|X,A})", _laws, lambda L: L.E(lambda o: o["Y"]), _atoms,
                         project=lambda L, g: project_factors(L, g, [(["X"], []), (["Y"], ["X", "A"])])),
    audit=("Agrees with literature_eif A_classical.FACTORIZED_KNOWN_PROPENSITY and the case record: "
           "EIF = (Y - mu(X,A)) + (m(X) - psi). Verified by projection on finite laws."),
    literature_reference="benchmarks/literature_eif/references/A_classical.py:FACTORIZED_KNOWN_PROPENSITY",
)
