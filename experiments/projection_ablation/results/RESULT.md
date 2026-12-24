# M3 removed (no model): result

System run on the 35 reference specifications with module M3 bypassed (`AUTOEIF_M3_OFF=1`), compared with the M3-on runs (`data/E_per_case.csv`, `data/ref_runs/<case>/summary.json`).

| case | tangent class | M3 on: certified | M3 on: verdict | M3 on: route | M3 off: certified | M3 off: verdict | M3 off: route | changed? | first warning/error (changed cases) |
|---|---|---|---|---|---|---|---|---|---|
| A01_constant | FULL | True | FORMALLY_VERIFIED | constant_functional_full_tangent | True | FORMALLY_VERIFIED | constant_functional_full_tangent | no |  |
| A02_mean | FULL | True | FORMALLY_VERIFIED | representer_full_tangent | True | FORMALLY_VERIFIED | representer_full_tangent | no |  |
| A03_second_moment | FULL | True | FORMALLY_VERIFIED | representer_full_tangent | True | FORMALLY_VERIFIED | representer_full_tangent | no |  |
| A04_third_moment | FULL | True | FORMALLY_VERIFIED | representer_full_tangent | True | FORMALLY_VERIFIED | representer_full_tangent | no |  |
| A05_variance | FULL | True | FORMALLY_VERIFIED | representer_full_tangent | True | FORMALLY_VERIFIED | representer_full_tangent | no |  |
| A06_covariance | FULL | True | FORMALLY_VERIFIED | representer_full_tangent | True | FORMALLY_VERIFIED | representer_full_tangent | no |  |
| A07_ratio_of_means | FULL | True | FORMALLY_VERIFIED | representer_full_tangent | True | FORMALLY_VERIFIED | representer_full_tangent | no |  |
| A08_cdf_at_point | FULL | True | FORMALLY_VERIFIED | representer_full_tangent | True | FORMALLY_VERIFIED | representer_full_tangent | no |  |
| A09_quantile | FULL | True | FORMALLY_VERIFIED | scalar_estimating_equation_threshold | True | FORMALLY_VERIFIED | scalar_estimating_equation_threshold | no |  |
| A10_mar_mean | FULL | True | FORMALLY_VERIFIED | mar_mean_library_adapter | True | FORMALLY_VERIFIED | mar_mean_library_adapter | no |  |
| A11_potential_outcome_mean | FULL | True | FORMALLY_VERIFIED | mar_mean_library_adapter | True | FORMALLY_VERIFIED | mar_mean_library_adapter | no |  |
| A12_ate | FULL | True | FORMALLY_VERIFIED | contrast_of_arms | True | FORMALLY_VERIFIED | contrast_of_arms | no |  |
| A13_iterated_mean | FULL | True | FORMALLY_VERIFIED | representer_full_tangent | True | FORMALLY_VERIFIED | representer_full_tangent | no |  |
| A15_score_span_mean | RESTRICTED | True | FORMALLY_VERIFIED | representer_spanned_tangent | True | FORMALLY_VERIFIED | representer_spanned_tangent | no |  |
| A16_factorized_known_propensity | RESTRICTED | True | FORMALLY_VERIFIED | retained_chain_projection_geometry | False | CANDIDATE_NOT_EFFICIENT_FOR_MODEL | retained_chain_projection_geometry | yes | continuous numerical verification not attempted: the continuous layer has no score directions for tangent kind 'factorized': its directions are defined by an L²(P) projection that is currently impl... |
| B01_reference_population_mean | FULL | True | FORMALLY_VERIFIED | fixed_reference_selected_mean | True | FORMALLY_VERIFIED | fixed_reference_selected_mean | no |  |
| B02_frangakis_mar_mean | FULL | True | FORMALLY_VERIFIED | mar_mean_library_adapter | True | FORMALLY_VERIFIED | mar_mean_library_adapter | no |  |
| B03_frangakis_mar_mean_typed | FULL | True | FORMALLY_VERIFIED | mar_mean_library_adapter | True | FORMALLY_VERIFIED | mar_mean_library_adapter | no |  |
| B07_reference_population_mean_discrete | FULL | True | FORMALLY_VERIFIED | fixed_reference_selected_mean | True | FORMALLY_VERIFIED | fixed_reference_selected_mean | no |  |
| C01_cox_beta_ift | FULL | True | FORMALLY_VERIFIED | cox_score_root | True | FORMALLY_VERIFIED | cox_score_root | no |  |
| C02_cox_beta_score_operator | RESTRICTED | True | FORMALLY_VERIFIED | cox_score_operator | True | FORMALLY_VERIFIED | cox_score_operator | no |  |
| D01_ipsi_single | FULL | True | FORMALLY_VERIFIED | incremental_propensity_mean | True | FORMALLY_VERIFIED | incremental_propensity_mean | no |  |
| D02_ipsi_longitudinal | FULL | True | FORMALLY_VERIFIED | incremental_propensity_longitudinal | True | FORMALLY_VERIFIED | incremental_propensity_longitudinal | no |  |
| D03_ipsi_delta_one | FULL | True | FORMALLY_VERIFIED | incremental_propensity_mean | True | FORMALLY_VERIFIED | incremental_propensity_mean | no |  |
| E01_lmtp_single_time | FULL | True | FORMALLY_VERIFIED | modified_treatment_policy_mean | True | FORMALLY_VERIFIED | modified_treatment_policy_mean | no |  |
| E02_lmtp_longitudinal | FULL | True | FORMALLY_VERIFIED | modified_treatment_policy_longitudinal | True | FORMALLY_VERIFIED | modified_treatment_policy_longitudinal | no |  |
| E03_stochastic_mediation | FULL | True | FORMALLY_VERIFIED | stochastic_mediation_tilt | True | FORMALLY_VERIFIED | stochastic_mediation_tilt | no |  |
| E04_transported_mediation | FULL | True | FORMALLY_VERIFIED | transported_mediation | True | FORMALLY_VERIFIED | transported_mediation | no |  |
| E06_lmtp_shift_continuous | FULL | True | FORMALLY_VERIFIED | shifted_policy_mean | True | FORMALLY_VERIFIED | shifted_policy_mean | no |  |
| E08_stochastic_dose_response | FULL | True | FORMALLY_VERIFIED | stochastic_dose_response | True | FORMALLY_VERIFIED | stochastic_dose_response | no |  |
| F01_bandit_h1 | FULL | True | FORMALLY_VERIFIED | trajectory_policy_value | True | FORMALLY_VERIFIED | trajectory_policy_value | no |  |
| F02_finite_h2_mdp | RESTRICTED | True | FORMALLY_VERIFIED | trajectory_policy_value | False | CANDIDATE_NOT_EFFICIENT_FOR_MODEL | trajectory_policy_value | yes | proof-failure diagnostic: the candidate is not, almost surely, Theorem 3's function: the projection of the compiled representer onto T_M2 minus ρ. Usual causes: the unprojected weight λ_1 = η_0 η_1... |
| F03_finite_h3_mdp | RESTRICTED | True | FORMALLY_VERIFIED | trajectory_policy_value | False | CANDIDATE_NOT_EFFICIENT_FOR_MODEL | trajectory_policy_value | yes | proof-failure diagnostic: the candidate is not, almost surely, Theorem 3's function at T = 2: the projection of the compiled representer onto T_M2 minus ρ. Usual causes: an unprojected weight λ_1 =... |
| F04_infinite_discounted | RESTRICTED | True | FORMALLY_VERIFIED | discounted_policy_value | True | FORMALLY_VERIFIED | discounted_policy_value | no |  |
| F05_finite_h2_nmdp | FULL | True | FORMALLY_VERIFIED | trajectory_policy_value | True | FORMALLY_VERIFIED | trajectory_policy_value | no |  |

## Summary

- Complete: 35 / 35
- Missing: none
- Unchanged (certified, verdict, route all equal to M3-on): 32
- Changed: 3 (A16_factorized_known_propensity, F02_finite_h2_mdp, F03_finite_h3_mdp)
- Certified in M3-on -> not certified in M3-off: A16_factorized_known_propensity, F02_finite_h2_mdp, F03_finite_h3_mdp
- Not certified in M3-on -> certified in M3-off: none
- candidate_sha differs from baseline in an unchanged case: none
- Certified in M3-off with candidate_sha different from baseline: none

