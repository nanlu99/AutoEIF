"""A15_score_span_mean: Psi = E[Y] on a model whose tangent space at P is
span{Y - E_P[Y]}.

EIF = Y - E_P[Y]: the nonparametric gradient already lies in the tangent space.

Audit: literature_eif A_classical (MEAN reused for A15; agrees).
Oracle: Gateaux derivative, then L2(P)-projection onto span{Y - E Y}; a finite
law is a member of the exponential-tilt model through itself (whose scores are
exactly a(Y - E Y)), so the oracle is in-model.
"""
import sympy as sp

from ._base import CENTERING_ERROR, OTHER_ERROR, CaseRef, NumericOracle
from ._common import S, ctrl, no_eif, nui, obs, tgt
from ._univariate import moment, uni_laws
from ..finite_law import project_span

Y, psi, sigma2 = S("Y", "psi", "sigma2")


def _project(L, g):
    m = moment(L, 1)
    return project_span(L, g, [{pt: pt[0] - m for pt in L.pmf}])


CASE = CaseRef(
    original_id="A15_score_span_mean", family="A_classical", category="EIF_POSITIVE",
    title="Mean on a score-span model",
    atoms=[obs("Y", "the outcome"),
           tgt("psi", "Psi(P) = E_P[Y]", r"\psi", def_latex=r"E[Y]", alt=r"\mu"),
           nui("sigma2", "Var_P(Y) (appears only in wrong answers)", r"\sigma^2", r"\mathrm{Var}(Y)")],
    reference=Y - psi, reference_latex=r"Y - E_P[Y]", centered=True, target=["psi"],
    controls=[
        ctrl("inverse_variance_scaled", OTHER_ERROR, "(Y - E Y)/Var(Y)", (Y - psi) / sigma2),
        ctrl("variance_scaled", OTHER_ERROR, "Var(Y)(Y - E Y)", sigma2 * (Y - psi)),
        ctrl("uncentered_Y", CENTERING_ERROR, "Y without centring", Y),
        ctrl("zero_function", OTHER_ERROR, "0", sp.Integer(0)),
        no_eif(),
    ],
    oracle=NumericOracle(True, "finite law lies in the tilt model through itself; projection onto "
                         "span{Y - EY}", uni_laws, lambda L: moment(L, 1),
                         lambda L, o: {"Y": o["Y"], "psi": moment(L, 1),
                                       "sigma2": moment(L, 2) - moment(L, 1) ** 2},
                         project=_project),
    audit="Agrees with literature_eif (A15 uses the MEAN reference).",
    literature_reference="benchmarks/literature_eif/references/A_classical.py:MEAN",
)
