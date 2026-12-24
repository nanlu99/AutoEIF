"""A06_covariance: Psi(P) = Cov_P(Y, Z). EIF = (Y - mu_Y)(Z - mu_Z) - Cov.

Audit: literature_eif A_classical.COVARIANCE (agrees; raw-moment spelling there).
"""
from ._base import CENTERING_ERROR, MISSING_TERM, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, law_family, no_eif, nui, obs, tgt

Y, Z, cov, muY, muZ, mYZ = S("Y", "Z", "cov", "muY", "muZ", "mYZ")


def _laws():
    return law_family(["Y", "Z"], {"Y": [0, 1, 2], "Z": [0, 1, 3]}, [201, 202, 203])


def _m(L):
    return L.E(lambda o: o["Y"]), L.E(lambda o: o["Z"]), L.E(lambda o: o["Y"] * o["Z"])


def _psi(L):
    my, mz, myz = _m(L)
    return myz - my * mz


def _atoms(L, o):
    my, mz, myz = _m(L)
    return {"Y": o["Y"], "Z": o["Z"], "muY": my, "muZ": mz, "mYZ": myz, "cov": myz - my * mz}


CASE = CaseRef(
    original_id="A06_covariance", family="A_classical", category="EIF_POSITIVE", title="Covariance",
    atoms=[obs("Y", "first observed coordinate"), obs("Z", "second observed coordinate"),
           tgt("cov", "Psi(P) = Cov_P(Y, Z)", r"\sigma_{YZ}", def_latex=r"\mathrm{Cov}(Y,Z)",
               alt=r"\psi", forms=[r"\mathrm{Cov}_P(Y,Z)", r"Cov(Y,Z)"]),
           nui("muY", "E_P[Y]", r"\mu_Y", r"E[Y]"), nui("muZ", "E_P[Z]", r"\mu_Z", r"E[Z]"),
           nui("mYZ", "E_P[YZ]", r"m_{YZ}", r"E[YZ]")],
    reference=(Y - muY) * (Z - muZ) - cov, reference_latex=r"(Y-\mu_Y)(Z-\mu_Z) - \mathrm{Cov}_P(Y,Z)",
    centered=True, target=["cov"],
    identities=[ident_expr("covariance_raw_moments", "Cov_P(Y,Z) = E[YZ] - E[Y]E[Z] (definition)",
                           {cov: mYZ - muY * muZ})],
    controls=[
        ctrl("uncentered_product", CENTERING_ERROR, "(Y-muY)(Z-muZ) without -Cov", (Y - muY) * (Z - muZ)),
        ctrl("missing_mean_terms_YZ", MISSING_TERM, "YZ - E[YZ]", Y * Z - mYZ),
        ctrl("single_cross_term", MISSING_TERM, "YZ - E[YZ] - muZ (Y - muY): one cross term dropped",
             Y * Z - mYZ - muZ * (Y - muY)),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric; finite laws in the model", _laws, _psi, _atoms),
    audit="Agrees with literature_eif A_classical.COVARIANCE.",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:COVARIANCE",
)
