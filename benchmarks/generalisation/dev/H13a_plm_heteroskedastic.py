"""H13a Partially linear model, heteroskedastic (efficient) variant.

Citation: Chernozhukov et al. (2018), Double/debiased machine learning for treatment and structural parameters, Econometrics J. 21(1):C1-C68; arXiv:1608.00060v7; cites Robinson (1988), Chamberlain (1992), not read
Source location: Example 1.1 (1.1)-(1.2); Sec. 2.2.4 efficient score; Assumption 4.1
Reference (class B: printed efficient score, normalisation by the item's author): psi/E[{D-E[D/s2|X]/E[1/s2|X]}^2/s2], psi = (1/s2){D-E[D/s2|X]/E[1/s2|X]}{Y-D theta-g(X)}
INPUT UNEXPRESSIBLE: The DSL's DSLModelDeclaration accepts tangent=RESTRICTED only as a label that is refused as a basis for derivation (src/autoeif/dsl_report.py), so a conditional-moment restriction E[U|X,D]=0 cannot be declared such that the tangent space is derived from it; EfficientScoreEstimand would need a user-supplied TangentSpace object, which contradicts deriving T from the model and would be an invented encoding.
No numeric plan: surface is "none" (nothing is derived by AutoEIF).
"""
from __future__ import annotations

from benchmarks.literature_eif.harness.case import case

from ._common import DevItem

ITEM = DevItem(
    item_id="H13a", slug="plm_heteroskedastic", category="model_restriction",
    citation='Chernozhukov et al. (2018), Double/debiased machine learning for treatment and structural parameters, Econometrics J. 21(1):C1-C68; arXiv:1608.00060v7; cites Robinson (1988), Chamberlain (1992), not read',
    source_location='Example 1.1 (1.1)-(1.2); Sec. 2.2.4 efficient score; Assumption 4.1',
    estimand_text='theta in Y = D theta + g(X) + U, E[U|D,X]=0',
    model_text='Conditional mean restriction E[U|D,X]=0; law of (D,X) and sigma^2(D,X) free',
    reference_eif_text='psi/E[{D-E[D/s2|X]/E[1/s2|X]}^2/s2], psi = (1/s2){D-E[D/s2|X]/E[1/s2|X]}{Y-D theta-g(X)}',
    expected_label="PASS-EQUIVALENT",
    assumptions=['(1.1)-(1.2) hold', '||Y||_q+||D||_q<=C', 'E[V^2]>=c', 'sigma^2(D,X) bounded away from 0 and infinity (not numbered)'],
    counted=True,
    uncounted_reason='',  # design default (lead): both variants registered; EIF is a B item (derived from a printed score)
    input_status="UNEXPRESSIBLE",
    unexpressible_reason="The DSL's DSLModelDeclaration accepts tangent=RESTRICTED only as a label that is refused as a basis for derivation (src/autoeif/dsl_report.py), so a conditional-moment restriction E[U|X,D]=0 cannot be declared such that the tangent space is derived from it; EfficientScoreEstimand would need a user-supplied TangentSpace object, which contradicts deriving T from the model and would be an invented encoding.")

CASE = case(benchmark_id=ITEM.benchmark_id, surface="none",
            unsupported_reason=ITEM.unexpressible_reason)
