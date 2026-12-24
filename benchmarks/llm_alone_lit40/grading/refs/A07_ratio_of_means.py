"""A07_ratio_of_means: Psi(P) = E[Y]/E[Z] (E[Z] != 0). EIF = (Y - Psi Z)/E[Z].

Audit: literature_eif A_classical.RATIO_OF_MEANS = (Y - (E_Y/E_Z) Z)/E_Z (agrees;
here the ratio is the target atom psi with identity psi = muY/muZ).
"""
from ._base import MISSING_TERM, OTHER_ERROR, SIGN_ERROR, CaseRef, NumericOracle
from ._common import S, ctrl, ident_expr, law_family, no_eif, nui, obs, tgt

Y, Z, psi, muY, muZ = S("Y", "Z", "psi", "muY", "muZ")


def _laws():
    return law_family(["Y", "Z"], {"Y": [0, 1, 2], "Z": [1, 2, 3]}, [211, 212, 213])


def _atoms(L, o):
    my, mz = L.E(lambda q: q["Y"]), L.E(lambda q: q["Z"])
    return {"Y": o["Y"], "Z": o["Z"], "muY": my, "muZ": mz, "psi": my / mz}


CASE = CaseRef(
    original_id="A07_ratio_of_means", family="A_classical", category="EIF_POSITIVE",
    title="Ratio of means",
    atoms=[obs("Y", "numerator coordinate"), obs("Z", "denominator coordinate"),
           tgt("psi", "Psi(P) = E[Y]/E[Z]", r"\psi", def_latex=r"\frac{E[Y]}{E[Z]}"),
           nui("muY", "E_P[Y]", r"\mu_Y", r"E[Y]"), nui("muZ", "E_P[Z]", r"\mu_Z", r"E[Z]")],
    reference=(Y - psi * Z) / muZ, reference_latex=r"\frac{1}{E[Z]}\left(Y - \frac{E[Y]}{E[Z]}Z\right)",
    centered=True, target=["psi"],
    identities=[ident_expr("ratio_definition", "Psi = E[Y]/E[Z] (definition of the target)",
                           {psi: muY / muZ})],
    controls=[
        ctrl("missing_denominator_term", MISSING_TERM, "(Y - E Y)/E Z: drops the derivative of 1/E[Z]",
             (Y - muY) / muZ),
        ctrl("sign_flipped_Z_term", SIGN_ERROR, "(Y + Psi Z)/E[Z]", (Y + psi * Z) / muZ),
        ctrl("ratio_of_ifs", OTHER_ERROR, "(Y - E Y)/(Z - E Z)", (Y - muY) / (Z - muZ)),
        no_eif(),
    ],
    oracle=NumericOracle(True, "nonparametric; finite laws with E Z != 0 are in the model", _laws,
                         lambda L: L.E(lambda o: o["Y"]) / L.E(lambda o: o["Z"]), _atoms),
    audit="Agrees with literature_eif A_classical.RATIO_OF_MEANS.",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:RATIO_OF_MEANS",
)
