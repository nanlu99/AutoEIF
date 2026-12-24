"""Registry of grading references: one module ``refs/<original_id>.py`` per case."""
from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Dict, List

from ._base import CaseRef

CASE_IDS: List[str] = [
    "A01_constant", "A02_mean", "A03_second_moment", "A04_third_moment", "A05_variance",
    "A06_covariance", "A07_ratio_of_means", "A08_cdf_at_point", "A09_quantile", "A10_mar_mean",
    "A11_potential_outcome_mean", "A12_ate", "A13_iterated_mean", "A15_score_span_mean",
    "A16_factorized_known_propensity",
    "B01_reference_population_mean", "B02_frangakis_mar_mean", "B03_frangakis_mar_mean_typed",
    "B04_average_density_value", "B05_optimal_rule_value_exceptional",
    "B06_max_of_two_means_exceptional", "B07_reference_population_mean_discrete",
    "C01_cox_beta_ift", "C02_cox_beta_score_operator",
    "D01_ipsi_single", "D02_ipsi_longitudinal", "D03_ipsi_delta_one",
    "E01_lmtp_single_time", "E02_lmtp_longitudinal", "E03_stochastic_mediation",
    "E04_transported_mediation", "E05_lmtp_threshold_negative", "E06_lmtp_shift_continuous",
    "E07_dose_response_point_negative", "E08_stochastic_dose_response",
    "F01_bandit_h1", "F02_finite_h2_mdp", "F03_finite_h3_mdp", "F04_infinite_discounted",
    "F05_finite_h2_nmdp",
]

#: Audited split (36 EIF_POSITIVE, 4 OBSTRUCTION).
OBSTRUCTION_IDS = {"B05_optimal_rule_value_exceptional", "B06_max_of_two_means_exceptional",
                   "E05_lmtp_threshold_negative", "E07_dose_response_point_negative"}


@lru_cache(maxsize=None)
def load_case(original_id: str) -> CaseRef:
    if original_id not in CASE_IDS:
        raise KeyError(f"unknown case {original_id}")
    mod = importlib.import_module(f"{__name__}.{original_id}")
    case = mod.CASE
    if case.original_id != original_id:
        raise ValueError(f"{original_id}: module defines {case.original_id}")
    expected = "OBSTRUCTION" if original_id in OBSTRUCTION_IDS else "EIF_POSITIVE"
    if case.category != expected:
        raise ValueError(f"{original_id}: category {case.category} != audited {expected}")
    return case


def all_cases() -> Dict[str, CaseRef]:
    return {cid: load_case(cid) for cid in CASE_IDS}
