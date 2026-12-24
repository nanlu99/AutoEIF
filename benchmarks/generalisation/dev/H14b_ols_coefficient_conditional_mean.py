"""H14b Linear-regression coefficient in the RESTRICTED mean model E[Y|X]=X'beta.

Citation: Chernozhukov et al. (2018), Double/debiased machine learning for treatment and structural parameters, Econometrics J. 21(1):C1-C68; arXiv:1608.00060v7 (Chamberlain 1987/1992 not read; text read cites Chamberlain 1992)
Source location: Sec. 2.2.4, eqs. (2.22)-(2.28) specialised (no nuisance h)
Reference (class B: general printed formulas specialised, bound not printed): E[X~X~'/s2(X)]^{-1} X~ (Y-X~'beta)/s2(X); equals the H14a EIF only when sigma^2 is constant
INPUT UNEXPRESSIBLE: The DSL's DSLModelDeclaration accepts tangent=RESTRICTED only as a label that is refused as a basis for derivation (src/autoeif/dsl_report.py), so a conditional-moment restriction E[U|X,D]=0 cannot be declared such that the tangent space is derived from it; EfficientScoreEstimand would need a user-supplied TangentSpace object, which contradicts deriving T from the model and would be an invented encoding.
No numeric plan: surface is "none" (nothing is derived by AutoEIF).
"""
from __future__ import annotations

from benchmarks.literature_eif.harness.case import case

from ._common import DevItem

ITEM = DevItem(
    item_id="H14b", slug="ols_coefficient_conditional_mean", category="model_restriction",
    citation='Chernozhukov et al. (2018), Double/debiased machine learning for treatment and structural parameters, Econometrics J. 21(1):C1-C68; arXiv:1608.00060v7 (Chamberlain 1987/1992 not read; text read cites Chamberlain 1992)',
    source_location='Sec. 2.2.4, eqs. (2.22)-(2.28) specialised (no nuisance h)',
    estimand_text="beta in E[Y|X]=X~'beta, X~=(1,X) scalar X",
    model_text="E[Y-X~'beta|X]=0; conditional law of Y|X otherwise free (sigma^2(X) free)",
    reference_eif_text="E[X~X~'/s2(X)]^{-1} X~ (Y-X~'beta)/s2(X); equals the H14a EIF only when sigma^2 is constant",
    expected_label="PASS-EQUIVALENT",
    assumptions=['(2.22) holds', 'E||X||^2<inf and E[1/sigma^4]<inf (Lemma 2.6)', "E[X~X~'/sigma^2] positive definite (not stated)"],
    counted=True,
    uncounted_reason='',
    input_status="UNEXPRESSIBLE",
    unexpressible_reason="The DSL's DSLModelDeclaration accepts tangent=RESTRICTED only as a label that is refused as a basis for derivation (src/autoeif/dsl_report.py), so a conditional-moment restriction E[U|X,D]=0 cannot be declared such that the tangent space is derived from it; EfficientScoreEstimand would need a user-supplied TangentSpace object, which contradicts deriving T from the model and would be an invented encoding.")

CASE = case(benchmark_id=ITEM.benchmark_id, surface="none",
            unsupported_reason=ITEM.unexpressible_reason)
