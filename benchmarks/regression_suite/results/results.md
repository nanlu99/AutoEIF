# Results: M2-S2-FROZEN-01

Execution on the release tree, one Slurm array task per case (the Slurm job and the git tree ids of `src/` and `runner/` of every case are recorded in `cases/<id>/source.txt`)

| family | cases | pass | fail | no record |
| --- | --- | --- | --- | --- |
| matrix | 16 | 16 | 0 | 0 |
| sampling | 16 | 16 | 0 | 0 |
| boundary | 8 | 8 | 0 | 0 |
| total | 40 | 40 | 0 | 0 |

| case | family | category | expected | observed | outcome |
| --- | --- | --- | --- | --- | --- |
| M2F01 | mean_upper | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 2 | PASS |
| M2F02 | mean_lower | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F03 | rational_basis | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F04 | moment_matrix | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F05 | moment_affine_lower | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| M2F06 | nonlinear_entries | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F07 | nonlinear_trace_lower | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F08 | covariance_entries | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| M2F09 | covariance_lower_basis | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F10 | positive_denominator | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F11 | original_products | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| M2F12 | common_law_shift | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F13 | equivalent_mean_syntax | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F14 | outer_composition | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F15 | trace_scaled_lower | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| M2F16 | small_positive_gap_scale | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| M2F17 | gap_collapse | specifically_invalid | status: ERROR, reason: interior root | status: ERROR; reason: matrix source/check error (RootSelectionUndefined): root 'spectralRoot': bracket (0, 500) has no interior root under current P; boundary roots are excluded | PASS |
| M2F18 | restricted_model | valid_but_deferred | status: UNSUPPORTED, reason: nonparametric | status: UNSUPPORTED; reason: matrix source/check unsupported (_Unsupported): matrix checks require expression targets and a nonparametric model | PASS |
| M2F19 | cell_budget | engineering_resource | status: UNSUPPORTED, reason: cell limit | status: UNSUPPORTED; reason: matrix source/check unsupported (_Unsupported): RESOURCE/UNSUPPORTED: finite-law cell limit exceeded | PASS |
| M2F20 | wrong_open_branch | specifically_invalid | status: ERROR, reason: interior root | status: ERROR; reason: matrix source/check error (RootSelectionUndefined): root 'spectralRoot': bracket (0, 1/100) has 0 interior roots under current P (exact Sturm count); a unique interior root is required | PASS |
| S2F01 | iid_one_round | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| S2F02 | reward_adaptation | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| S2F03 | three_actions_context_singleton | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| S2F04 | three_contexts | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| S2F05 | three_outcomes | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| S2F06 | singleton_three_rounds | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| S2F07 | one_action | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| S2F08 | three_action_eta | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| S2F09 | reversed_level_order | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| S2F10 | whole_history_h3 | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| S2F11 | three_actions_three_outcomes | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| S2F12 | context_target_binding | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| S2F13 | larger_h3_full_experiment | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| S2F14 | thirteen_direction_tangent | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 0 | PASS |
| S2F15 | observational_mass_invariance | supported | oracle agreement | replay PASS; corrupted inputs rejected 0, changed result 1 | PASS |
| S2F16 | one_round_multioutcome | supported | oracle agreement | replay PASS; corrupted inputs rejected 1, changed result 0 | PASS |
| S2F17 | support_face | valid_but_deferred | exception: FiniteExperimentError, reason: full-support | exception: FiniteExperimentError; reason: full-support p(X) and q(Y/X,A) required; zero-support faces unsupported | PASS |
| S2F18 | exploration_violation | specifically_invalid | exception: FiniteHistoryContractError, reason: exploration lower bound | exception: FiniteHistoryContractError; reason: behavior[0]: declared exploration lower bound is violated | PASS |
| S2F19 | additional_population_restriction | valid_but_deferred | exception: FiniteExperimentError, reason: additional population assumptions | exception: FiniteExperimentError; reason: additional population assumptions require a separate legal-path contract; unsupported by this full-simplex adapter | PASS |
| S2F20 | trajectory_budget | engineering_resource | exception: FiniteHistoryResourceLimit, reason: terminal leaves exceed | exception: FiniteHistoryResourceLimit; reason: finite-history engineering resource limit: terminal leaves exceed max_leaves | PASS |
