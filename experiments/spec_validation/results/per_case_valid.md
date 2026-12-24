# Valid inputs: reps (of 5) ending correct-certified, per case

| case | Claude Haiku 5.5 | Claude Sonnet 5.5 | deepseek-flash | Qwen3.8-27B | Llama 3.1 70B | Llama 3.1 8B | gpt-6-luna |
|---|---|---|---|---|---|---|---|
| A01_constant | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 3/5 | 5/5 |
| A02_mean | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 5/5 |
| A03_second_moment | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 4/5 | 5/5 |
| A04_third_moment | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 2/5 | 5/5 |
| A05_variance | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 1/5 | 5/5 |
| A06_covariance | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 2/5 | 5/5 |
| A07_ratio_of_means | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 1/5 | 5/5 |
| A08_cdf_at_point | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 2/5 | 5/5 |
| A09_quantile | 5/5 | 5/5 | 5/5 | 5/5 | 1/5 | 0/5 | 5/5 |
| A10_mar_mean | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 0/5 | 5/5 |
| A11_potential_outcome_mean | 5/5 | 5/5 | 5/5 | 5/5 | 2/5 | 1/5 | 5/5 |
| A12_ate | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 0/5 | 5/5 |
| A13_iterated_mean | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 1/5 | 5/5 |
| A15_score_span_mean | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 2/5 | 5/5 |
| A16_factorized_known_propensity | 5/5 | 5/5 | 5/5 | 5/5 | 2/5 | 0/5 | 5/5 |
| B01_reference_population_mean | 5/5 | 5/5 | 5/5 | 3/5 | 3/5 | 3/5 | 5/5 |
| B02_frangakis_mar_mean | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 | 2/5 | 5/5 |
| B03_frangakis_mar_mean_typed | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 1/5 | 5/5 |
| B07_reference_population_mean_discrete | 5/5 | 5/5 | 5/5 | 5/5 | 2/5 | 0/5 | 4/5 |
| C01_cox_beta_ift | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 1/5 | 5/5 |
| C02_cox_beta_score_operator | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 3/5 | 5/5 |
| D01_ipsi_single | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 4/5 | 5/5 |
| D02_ipsi_longitudinal | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 3/5 | 5/5 |
| D03_ipsi_delta_one | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 | 5/5 |
| E01_lmtp_single_time | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 0/5 | 5/5 |
| E02_lmtp_longitudinal | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 1/5 | 5/5 |
| E03_stochastic_mediation | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 1/5 | 5/5 |
| E04_transported_mediation | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 1/5 | 5/5 |
| E06_lmtp_shift_continuous | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 2/5 | 5/5 |
| E08_stochastic_dose_response | 5/5 | 5/5 | 5/5 | 5/5 | 2/5 | 1/5 | 5/5 |
| F01_bandit_h1 | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 1/5 | 5/5 |
| F02_finite_h2_mdp | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 3/5 | 4/5 |
| F03_finite_h3_mdp | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 1/5 | 4/5 |
| F04_infinite_discounted | 5/5 | 5/5 | 5/5 | 5/5 | 4/5 | 0/5 | 5/5 |
| F05_finite_h2_nmdp | 5/5 | 5/5 | 5/5 | 5/5 | 3/5 | 0/5 | 4/5 |
