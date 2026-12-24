"""H13b Partially linear model, homoskedastic / Robinson variant.

Citation: Chernozhukov et al. (2018), Double/debiased machine learning for treatment and structural parameters, Econometrics J. 21(1):C1-C68; arXiv:1608.00060v7; cites Robinson (1988), not read
Source location: Sec. 2.2.4 (Omega=1 score); Theorem 4.1 variance
Reference (class B: influence function whose variance is the printed sigma^2): V U / E[V^2], V = D - E[D|X], U = Y - D theta - g(X)
INPUT UNEXPRESSIBLE: The DSL's DSLModelDeclaration accepts tangent=RESTRICTED only as a label that is refused as a basis for derivation (src/autoeif/dsl_report.py), so a conditional-moment restriction E[U|X,D]=0 cannot be declared such that the tangent space is derived from it; EfficientScoreEstimand would need a user-supplied TangentSpace object, which contradicts deriving T from the model and would be an invented encoding.
No numeric plan: surface is "none" (nothing is derived by AutoEIF).
"""
from __future__ import annotations

from benchmarks.literature_eif.harness.case import case

from ._common import DevItem

ITEM = DevItem(
    item_id="H13b", slug="plm_homoskedastic", category="model_restriction",
    citation='Chernozhukov et al. (2018), Double/debiased machine learning for treatment and structural parameters, Econometrics J. 21(1):C1-C68; arXiv:1608.00060v7; cites Robinson (1988), not read',
    source_location='Sec. 2.2.4 (Omega=1 score); Theorem 4.1 variance',
    estimand_text='theta in Y = D theta + g(X) + U, E[U|D,X]=0, evaluated on laws with constant sigma^2',
    model_text="Conditional mean restriction E[U|D,X]=0; efficient only if sigma(X,D) constant (paper's caveat)",
    reference_eif_text='V U / E[V^2], V = D - E[D|X], U = Y - D theta - g(X)',
    expected_label="PASS-EQUIVALENT",
    assumptions=['(1.1)-(1.2) hold', '||Y||_q+||D||_q<=C', 'E[V^2]>=c', '||E[U^2|X]||_inf<=C'],
    counted=False,
    uncounted_reason='source does not cover it: the paper is silent on a model that restricts the variance to be constant',
    input_status="UNEXPRESSIBLE",
    unexpressible_reason="The DSL's DSLModelDeclaration accepts tangent=RESTRICTED only as a label that is refused as a basis for derivation (src/autoeif/dsl_report.py), so a conditional-moment restriction E[U|X,D]=0 cannot be declared such that the tangent space is derived from it; EfficientScoreEstimand would need a user-supplied TangentSpace object, which contradicts deriving T from the model and would be an invented encoding.")

CASE = case(benchmark_id=ITEM.benchmark_id, surface="none",
            unsupported_reason=ITEM.unexpressible_reason)
