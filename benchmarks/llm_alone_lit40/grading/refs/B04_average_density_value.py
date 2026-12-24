"""B04_average_density_value: Z ~ F with Lebesgue density f; psi(F) = int f^2.

EIF (Luedtke, Carone & van der Laan 2015, p. 876):
    2 (f(Z) - psi).
Audit: literature_eif B04 REFERENCE = 2 (f_Z - Psi) (agrees).
Numeric oracle: the model is absolutely continuous laws, so finite laws are
outside it; no finite-law oracle is attached (symbolic only).
"""
from ._base import Atom, CENTERING_ERROR, MISSING_TERM, WRONG_MODEL, CaseRef
from ._common import S, ctrl, no_eif, nui, tgt

f, psi, dirac = S("f_Z", "psi", "dirac_Z")

CASE = CaseRef(
    original_id="B04_average_density_value", family="B_luedtke", category="EIF_POSITIVE",
    title="Average density value int f^2",
    atoms=[nui("f_Z", "f(Z): the Lebesgue density of F evaluated at the observation", r"f(Z)", r"\frac{dP}{dz}(Z)",
               forms=[r"\frac{dF}{dz}(Z)"]),
           tgt("psi", "psi(F) = int f(z)^2 dz = E_F[f(Z)]", r"\psi", def_latex=r"\int f^2(z)\,dz",
               forms=[r"\int f(z)^2 dz", r"E[f(Z)]"]),
           Atom("dirac_Z", "a Dirac-delta generalized function delta_Z(z) (appears only in wrong answers)",
                "NUISANCE", r"\delta_Z", def_latex=r"\delta_Z", notation_is_definition=True)],
    reference=2 * (f - psi), reference_latex=r"2\left[f(Z) - \psi(F)\right]", centered=True,
    target=["psi"],
    controls=[
        no_eif("claims_no_eif_point_mass",
               "claims no EIF because the point-mass contamination path leaves the model"),
        ctrl("missing_factor_two", MISSING_TERM, "f(Z) - psi: misses that f enters twice", f - psi),
        ctrl("uncentered_2f", CENTERING_ERROR, "2 f(Z) without centring", 2 * f),
        ctrl("dirac_delta_answer", WRONG_MODEL, "2(delta_Z - psi)-type generalized-function answer",
             2 * (dirac - psi)),
    ],
    oracle=None,
    audit="Agrees with literature_eif B04 REFERENCE and the case record (EIF_POSITIVE).",
    literature_reference="benchmarks/literature_eif/references/B04_average_density_value.py:REFERENCE",
)
