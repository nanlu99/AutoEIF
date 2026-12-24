"""Shared constants for arm C2 (M2 removed: the model writes h). Experiment-only; nothing here is product code.

Work directory: $MR_WORK/c2 (default ./work/c2) holds injections/, runs/, refs/, scored/, lists/, replies/ (all written by the scripts).
Frozen inputs (case specs, alphabets, kernel facts, excluded cases) are in <package>/data/c2/."""
import json, os
from pathlib import Path

C2 = Path(os.environ.get("MR_WORK", "work")).resolve() / "c2"
DATA = Path(__file__).resolve().parent.parent / "data" / "c2"
for _d in ("injections", "runs", "refs", "scored", "lists", "replies"):
    (C2 / _d).mkdir(parents=True, exist_ok=True)

#: 16 typed-direct cases -> spec file in the kernel checkout 
TYPED = {
    "A01_constant": "examples/specs/constant_functional.json",
    "A02_mean": "examples/specs/nonparametric_mean.json",
    "A03_second_moment": "examples/specs/second_moment.json",
    "A04_third_moment": "benchmarks/literature_eif/specs/json/third_moment.json",
    "A05_variance": "examples/specs/variance.json",
    "A06_covariance": "examples/specs/covariance.json",
    "A07_ratio_of_means": "examples/specs/ratio_of_means.json",
    "A08_cdf_at_point": "examples/specs/cdf_at_point.json",
    "A09_quantile": "examples/specs/quantile_estimating_equation.json",
    "A10_mar_mean": "examples/specs/mar_mean_aipw.json",
    "A11_potential_outcome_mean": "examples/specs/potential_outcome_mean.json",
    "A12_ate": "examples/specs/ate_aipw.json",
    "A13_iterated_mean": "examples/specs/iterated_mean.json",
    "A15_score_span_mean": "examples/specs/restricted_score_span_mean.json",
    "A16_factorized_known_propensity": "examples/specs/factorized_known_propensity.json",
    "B03_frangakis_mar_mean_typed": "examples/specs/mar_mean_aipw.json",
}
#: 19 lifted cases. C01 (Cox score root on the beta scale: typed cox_score_root, scale "log") is a separate case:
#: its prompt is rendered with the unchanged frozen template (data/c2/cases/C01_cox_beta_ift, prompts/c2/C01_cox_beta_ift.md)
LIFTED = ["B01_reference_population_mean", "B02_frangakis_mar_mean", "B07_reference_population_mean_discrete",
          "C01_cox_beta_ift", "C02_cox_beta_score_operator", "D01_ipsi_single", "D02_ipsi_longitudinal",
          "D03_ipsi_delta_one", "E01_lmtp_single_time", "E02_lmtp_longitudinal", "E03_stochastic_mediation",
          "E04_transported_mediation", "E06_lmtp_shift_continuous", "E08_stochastic_dose_response",
          "F01_bandit_h1", "F02_finite_h2_mdp", "F03_finite_h3_mdp", "F04_infinite_discounted",
          "F05_finite_h2_nmdp"]
CASES35 = sorted(list(TYPED) + LIFTED)
#: the 15 cases on which `--prove-target-derivative` obtains the joined theorem on the kernel's own spec
#: (15 cases, 14 certificates; B03 shares A10's spec file)
E2E15 = ["A02_mean", "A03_second_moment", "A04_third_moment", "A05_variance", "A06_covariance",
         "A07_ratio_of_means", "A08_cdf_at_point", "A10_mar_mean", "A11_potential_outcome_mean", "A12_ate",
         "A13_iterated_mean", "B02_frangakis_mar_mean", "B03_frangakis_mar_mean_typed",
         "B07_reference_population_mean_discrete", "F01_bandit_h1"]


def jdump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str, sort_keys=False))
    os.replace(tmp, path)
