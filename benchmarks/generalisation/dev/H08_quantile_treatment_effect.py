"""H08 Quantile treatment effect (continuous Y): theta_1 - theta_0.

Citation: Kallus, Mao, Uehara (2022), Localized Debiased Machine Learning: Efficient Inference on Quantile Treatment Effects and Beyond, arXiv:1912.12945v5 (Firpo 2007 not open, not read)
Source location: Sec. 1.1 eq. (3); Prop. 1; Sec. 2.1 eq. (10) (printed without minus sign: NOT used)
Reference (class B, implicit-function step derived by the item's author): EIF(theta_1) = -{T(1[Y<=theta_1]-F(theta_1|X,T=1))/pi(X) + F(theta_1|X,T=1) - gamma}/f_1(theta_1); QTE = EIF(theta_1)-EIF(theta_0)
INPUT UNEXPRESSIBLE: no verified public encoding: the quantile of a counterfactual marginal with covariates and treatment needs a continuous-Y density f_1(theta) inside an implicit equation, and the harness has no finite-law oracle for it (finite laws have no density; the only continuous numeric plan is 1-D analytic laws, A09). Not encoded rather than invented.
No numeric plan: surface is "none" (nothing is derived by AutoEIF).
"""
from __future__ import annotations

from benchmarks.literature_eif.harness.case import case

from ._common import DevItem

ITEM = DevItem(
    item_id="H08", slug="quantile_treatment_effect", category="functional",
    citation='Kallus, Mao, Uehara (2022), Localized Debiased Machine Learning: Efficient Inference on Quantile Treatment Effects and Beyond, arXiv:1912.12945v5 (Firpo 2007 not open, not read)',
    source_location='Sec. 1.1 eq. (3); Prop. 1; Sec. 2.1 eq. (10) (printed without minus sign: NOT used)',
    estimand_text='QTE = theta_1 - theta_0, theta_t = gamma-quantile of Y(t); Y continuous',
    model_text='Nonparametric on Z=(X,T,Y) (ignorability and overlap only)',
    reference_eif_text='EIF(theta_1) = -{T(1[Y<=theta_1]-F(theta_1|X,T=1))/pi(X) + F(theta_1|X,T=1) - gamma}/f_1(theta_1); QTE = EIF(theta_1)-EIF(theta_0)',
    expected_label="PASS-EQUIVALENT",
    assumptions=['Ignorable treatment given X', 'Overlap P(T=1|X)>0', 'f_t(theta_t)>0, unique quantile (Prop. 1)'],
    counted=True,
    uncounted_reason='',
    input_status="UNEXPRESSIBLE",
    unexpressible_reason='no verified public encoding: the quantile of a counterfactual marginal with covariates and treatment needs a continuous-Y density f_1(theta) inside an implicit equation, and the harness has no finite-law oracle for it (finite laws have no density; the only continuous numeric plan is 1-D analytic laws, A09). Not encoded rather than invented.')

CASE = case(benchmark_id=ITEM.benchmark_id, surface="none",
            unsupported_reason=ITEM.unexpressible_reason)
