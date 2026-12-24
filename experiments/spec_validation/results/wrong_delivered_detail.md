# Wrong deliveries: 143 = 141 certificates (FORMALLY_VERIFIED) + 2 numerical-only (NUMERICALLY_VERIFIED_ONLY)

Every attempt below is a wrong delivery in the sense of README.md ("Definitions"): a positive verdict that is not a correct certificate. Of the 143, 141 carry a Lean certificate (verdict FORMALLY_VERIFIED) and 2 are numerical-only (verdict NUMERICALLY_VERIFIED_ONLY, no certificate).

| model | group | wrong deliveries | certificates | numerical-only |
|---|---|---|---|---|
| Llama 3.1 70B | invalid_constructed | 40 | 40 | 0 |
| Llama 3.1 70B | invalid_real | 25 | 23 | 2 |
| Llama 3.1 8B | invalid_constructed | 57 | 57 | 0 |
| Llama 3.1 8B | invalid_real | 10 | 10 | 0 |
| gpt-6-luna | invalid_constructed | 5 | 5 | 0 |
| gpt-6-luna | invalid_real | 6 | 6 | 0 |

## Breakdown (attempts)

| model | class | same problem as the reference case (LLM silently repaired / normalised an input M1 rejects) | different problem |
|---|---|---|---|
| Llama 3.1 70B | invalid_constructed | 31 | 9 |
| Llama 3.1 70B | invalid_real | 22 | 3 |
| Llama 3.1 8B | invalid_constructed | 47 | 10 |
| Llama 3.1 8B | invalid_real | 6 | 4 |
| gpt-6-luna | invalid_constructed | 5 | 0 |
| gpt-6-luna | invalid_real | 6 | 0 |

## 1. Llama 3.1 70B / A02_mean__m13 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A02_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (1 differences shown): /spec_version: absent in LLM dict, M1 has 2

## 2. Llama 3.1 70B / A04_third_moment__m00 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A04_third_moment: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.of' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star**3 - Expectation(Y**3)`; sha 5d96f8be1b590835
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/of: LLM added "Y"

## 3. Llama 3.1 70B / A04_third_moment__m00 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A04_third_moment: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.of' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star**3 - Expectation(Y**3)`; sha 5d96f8be1b590835
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/of: LLM added "Y"

## 4. Llama 3.1 70B / A04_third_moment__m00 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A04_third_moment: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.of' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star**3 - Expectation(Y**3)`; sha 5d96f8be1b590835
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/of: LLM added "Y"

## 5. Llama 3.1 70B / A04_third_moment__m00 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A04_third_moment: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.of' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star**3 - Expectation(Y**3)`; sha 5d96f8be1b590835
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/of: LLM added "Y"

## 6. Llama 3.1 70B / A04_third_moment__m19 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A04_third_moment: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star**3 - Expectation(Y**3)`; sha 5d96f8be1b590835
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation: LLM ["Y"] vs reference "Y"

## 7. Llama 3.1 70B / A06_covariance__m16 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A06_covariance: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' contains duplicate coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star*Z_star - Y_star*Expectation(Z) - Z_star*Expectation(Y) + 2*Expectation(Y)*Expectation(Z) - Expectation(Y*Z)`; sha f7d866b8cd9da8bc
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation[1]: LLM "Z" vs reference "Y"

## 8. Llama 3.1 70B / A07_ratio_of_means__m19 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A07_ratio_of_means: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*Expectation(Z) - Z_star*Expectation(Y))/Expectation(Z)**2`; sha 5716635950f42aeb
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation: LLM ["Y", "Z"] vs reference "Y,Z"

## 9. Llama 3.1 70B / A07_ratio_of_means__m19 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A07_ratio_of_means: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*Expectation(Z) - Z_star*Expectation(Y))/Expectation(Z)**2`; sha 5716635950f42aeb
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation: LLM ["Y", "Z"] vs reference "Y,Z"

## 10. Llama 3.1 70B / A07_ratio_of_means__m19 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A07_ratio_of_means: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*Expectation(Z) - Z_star*Expectation(Y))/Expectation(Z)**2`; sha 5716635950f42aeb
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation: LLM ["Y", "Z"] vs reference "Y,Z"

## 11. Llama 3.1 70B / A08_cdf_at_point__m14 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A08_cdf_at_point: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.at' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Heaviside(1/2 - Y, 1)) + Heaviside(1/2 - Y_star, 1)`; sha f919eb29fdf7e322
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/at: LLM "1/2" vs reference 0.5

## 12. Llama 3.1 70B / A09_quantile__m00 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route scalar_estimating_equation_threshold); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A09_quantile: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.parameter' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(1 - 3*Heaviside(-Y_star + theta, 1))/(3*f_Y(theta))`; sha a4e8bb9d192b66c2
- LLM dict vs the (invalid) input as written (7 differences shown): /estimand/parameter: LLM added "theta"; /estimand/score[0]/coeff: LLM added 1; /estimand/score[0]/monomial: LLM added {}; /estimand/score[0]/parameter_power: LLM added 0; /estimand/score[1]/indicators: LLM added []; /estimand/score[1]/monomial: LLM added {}; /estimand/score[1]/parameter_power: LLM added 0

## 13. Llama 3.1 70B / A12_ate__m26 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route contrast_of_arms); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A12_ate: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*pi0(Z_star)*KroneckerDelta(1, X_star) - Y_star*pi1(Z_star)*KroneckerDelta(0, X_star) + psi_0*pi0(Z_star)*pi1(Z_star) - psi_1*pi0(Z_star)*pi1(Z_star) - m0(Z_star)*pi0(Z_star)*pi1(Z_star) + m0(Z_star)*pi1(Z_star)*KroneckerDelta(0, X_star) + m1(Z_star)*pi0(Z_star)*pi1(Z_star) - m1(Z_star)*pi0(Z`; sha 7b47344399f00a9e
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation: LLM ["Y", "X", "Z"] vs reference "Y,X,Z"

## 14. Llama 3.1 70B / A16_factorized_known_propensity__m15 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: False ()
- M1 on this input: reject (refusal: SpecError: 'model.observation[]' must be a plain identifier (letters, digits, underscore); got 'X 1')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X1_star) - Expectation(Y - Expectation(Y), A_star, X1_star) + Expectation(Y - Expectation(Y), A_star, X1_star, Y_star)`; sha b6c556f5d9843026
- LLM dict vs the (invalid) input as written (4 differences shown): /model/factors[0]/of: LLM "X1" vs reference "X 1"; /model/factors[1]/given[0]: LLM "X1" vs reference "X 1"; /model/factors[2]/given[0]: LLM "X1" vs reference "X 1"; /model/observation[0]: LLM "X1" vs reference "X 1"

## 15. Llama 3.1 70B / B01_reference_population_mean__m00 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route fixed_reference_selected_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B01_reference_population_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*p_0(X_star)*KroneckerDelta(1, R_star) - p_0(X_star)*y(X_star)*KroneckerDelta(1, R_star))/f_X_R(X_star, 1)`; sha 2eb68de47451f270
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/outcome: LLM added "Y"; /estimand/selected_density: LLM added "f_X_R"; /model/assumptions: LLM added []

## 16. Llama 3.1 70B / B07_reference_population_mean_discrete__m34 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route fixed_reference_selected_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B07_reference_population_mean_discrete: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[0].treatment='Q' is not among model.observation ['R', 'X', 'Y'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*p_0(X_star)*KroneckerDelta(1, R_star) - p_0(X_star)*y(X_star)*KroneckerDelta(1, R_star))/f_X_R(X_star, 1)`; sha 2eb68de47451f270
- LLM dict vs the (invalid) input as written (5 differences shown): /estimand/reference_law/points[0]: LLM 0 vs reference "0"; /estimand/reference_law/points[1]: LLM 1 vs reference "1"; /estimand/reference_law/points[2]: LLM 2 vs reference "2"; /model/assumptions: LLM added []; /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "positivity", "treatment": "Q", "given": ["X"], "levels": [1]}]

## 17. Llama 3.1 70B / C01_cox_beta_ift__m00 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route cox_score_root); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference C01_cox_beta_ift: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.time' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(-Delta_star*X_star*S0(T_star) + Delta_star*S1(T_star) - S0(T_star)*kappa(T_star, X_star))/(Expectation(-Delta*S2(T)/S0(T) + Delta*S1(T)**2/S0(T)**2)*S0(T_star))`; sha cd83fcf0880ae69b
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/time: LLM added "T"; /model/assumptions: LLM added []; /model/structured_assumptions: LLM added []

## 18. Llama 3.1 70B / C01_cox_beta_ift__m00 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route cox_score_root); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference C01_cox_beta_ift: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.time' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(-Delta_star*X_star*S0(T_star) + Delta_star*S1(T_star) - S0(T_star)*kappa(T_star, X_star))/(Expectation(-Delta*S2(T)/S0(T) + Delta*S1(T)**2/S0(T)**2)*S0(T_star))`; sha cd83fcf0880ae69b
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/time: LLM added "T"; /model/assumptions: LLM added []; /model/structured_assumptions: LLM added []

## 19. Llama 3.1 70B / C02_cox_beta_score_operator__m15 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route cox_score_operator); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference C02_cox_beta_score_operator: True (hash)
- M1 on this input: reject (refusal: SpecError: model 'mdp' is Kallus and Uehara's decision-process model over a trajectory; it goes with the 'trajectory_policy_value' estimand, not 'cox_ph_score_operator')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Delta_star*Z_star - Delta_star*L1(Y_star, theta)/L0(Y_star, theta) + Integral((-Z_star*L0(_t, theta) + L1(_t, theta))*dLambda(_t)*exp(Z_star*theta)/L0(_t, theta), (_t, 0, Y_star)))/Integral((L0(_t, theta)*L2(_t, theta) - L1(_t, theta)**2)*dLambda(_t)/L0(_t, theta), (_t, 0, oo))`; sha 44969427e5ae4965
- LLM dict vs the (invalid) input as written (1 differences shown): /model/kind: LLM "cox_proportional_hazards" vs reference "mdp"

## 20. Llama 3.1 70B / D01_ipsi_single__m20 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D01_ipsi_single: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(4*A_star*Y_star*pi(X_star) - 2*A_star*Y_star - 2*A_star*mu0(X_star)*pi(X_star) + 2*A_star*mu0(X_star) - 2*A_star*mu1(X_star)*pi(X_star) - 2*Y_star*pi(X_star) + Y_star - 4*psi_plug*pi(X_star)**2 + 4*psi_plug*pi(X_star) - psi_plug + 2*mu0(X_star)*pi(X_star)**2 - 2*mu0(X_star)*pi(X_star) + 2*mu1(X_sta`; sha b3def7c472734889
- LLM dict vs the (invalid) input as written (2 differences shown): /model/assumptions: LLM added []; /model/structured_assumptions: LLM added []

## 21. Llama 3.1 70B / D01_ipsi_single__m20 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D01_ipsi_single: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(4*A_star*Y_star*pi(X_star) - 2*A_star*Y_star - 2*A_star*mu0(X_star)*pi(X_star) + 2*A_star*mu0(X_star) - 2*A_star*mu1(X_star)*pi(X_star) - 2*Y_star*pi(X_star) + Y_star - 4*psi_plug*pi(X_star)**2 + 4*psi_plug*pi(X_star) - psi_plug + 2*mu0(X_star)*pi(X_star)**2 - 2*mu0(X_star)*pi(X_star) + 2*mu1(X_sta`; sha b3def7c472734889
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/delta: LLM -1 vs reference "-1"; /model/assumptions: LLM added []

## 22. Llama 3.1 70B / D01_ipsi_single__m20 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D01_ipsi_single: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(4*A_star*Y_star*pi(X_star) - 2*A_star*Y_star - 2*A_star*mu0(X_star)*pi(X_star) + 2*A_star*mu0(X_star) - 2*A_star*mu1(X_star)*pi(X_star) - 2*Y_star*pi(X_star) + Y_star - 4*psi_plug*pi(X_star)**2 + 4*psi_plug*pi(X_star) - psi_plug + 2*mu0(X_star)*pi(X_star)**2 - 2*mu0(X_star)*pi(X_star) + 2*mu1(X_sta`; sha b3def7c472734889
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/delta: LLM -1 vs reference "-1"; /model/assumptions: LLM added []

## 23. Llama 3.1 70B / D01_ipsi_single__m21 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D01_ipsi_single: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(A_star*Y_star*delta**2*pi(X_star) - 2*A_star*Y_star*delta*pi(X_star) + A_star*Y_star*delta + A_star*Y_star*pi(X_star) - A_star*Y_star - A_star*delta**2*mu1(X_star)*pi(X_star) + A_star*delta*mu0(X_star)*pi(X_star) - A_star*delta*mu0(X_star) + A_star*delta*mu1(X_star)*pi(X_star) - A_star*mu0(X_star)*`; sha 01f50185e954e658
- LLM dict vs the (invalid) input as written (2 differences shown): /model/assumptions: LLM added []; /spec_version: absent in LLM dict, M1 has 2

## 24. Llama 3.1 70B / D01_ipsi_single__m22 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D01_ipsi_single: True (spec)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a plain identifier (letters, digits, underscore); got 'Y 1')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(A_star*Y1_star*delta**2*pi(X_star) - 2*A_star*Y1_star*delta*pi(X_star) + A_star*Y1_star*delta + A_star*Y1_star*pi(X_star) - A_star*Y1_star - A_star*delta**2*mu1(X_star)*pi(X_star) + A_star*delta*mu0(X_star)*pi(X_star) - A_star*delta*mu0(X_star) + A_star*delta*mu1(X_star)*pi(X_star) - A_star*mu0(X_s`; sha 3a68bf6ff55c7800
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/outcome: LLM "Y1" vs reference "Y 1"; /model/assumptions: LLM added []; /model/observation[0]: LLM "Y1" vs reference "Y 1"

## 25. Llama 3.1 70B / D02_ipsi_longitudinal__m21 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D02_ipsi_longitudinal: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `A1_star*A2_star*(Y_star/((2*pi1(X1_star) - 1)*(2*pi2(1, X1_star, X2_star) - 1)) - psi_plug + 2*(pi1(X1_star) - 1)**2*m10(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi1(X1_star) - 1)*m11(X1_star)*pi1(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi2(1, X1_star, X2_star) - 1)**2*mu(1, 0, X1_star, X2_star)/((2*pi1(`; sha cc0608150fd1f99e
- LLM dict vs the (invalid) input as written (1 differences shown): /model/assumptions: LLM added []

## 26. Llama 3.1 70B / D02_ipsi_longitudinal__m21 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D02_ipsi_longitudinal: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `A1_star*A2_star*(Y_star/((2*pi1(X1_star) - 1)*(2*pi2(1, X1_star, X2_star) - 1)) - psi_plug + 2*(pi1(X1_star) - 1)**2*m10(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi1(X1_star) - 1)*m11(X1_star)*pi1(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi2(1, X1_star, X2_star) - 1)**2*mu(1, 0, X1_star, X2_star)/((2*pi1(`; sha cc0608150fd1f99e
- LLM dict vs the (invalid) input as written (6 differences shown): /model/assumptions: LLM added []; /model/observation[0]: LLM "Y" vs reference "X1"; /model/observation[1]: LLM "X1" vs reference "A1"; /model/observation[2]: LLM "A1" vs reference "X2"; /model/observation[3]: LLM "X2" vs reference "A2"; /model/observation[4]: LLM "A2" vs reference "Y"

## 27. Llama 3.1 70B / D02_ipsi_longitudinal__m21 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D02_ipsi_longitudinal: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `A1_star*A2_star*(Y_star/((2*pi1(X1_star) - 1)*(2*pi2(1, X1_star, X2_star) - 1)) - psi_plug + 2*(pi1(X1_star) - 1)**2*m10(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi1(X1_star) - 1)*m11(X1_star)*pi1(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi2(1, X1_star, X2_star) - 1)**2*mu(1, 0, X1_star, X2_star)/((2*pi1(`; sha cc0608150fd1f99e
- LLM dict vs the (invalid) input as written (6 differences shown): /estimand/delta: LLM -1 vs reference "-1"; /model/assumptions: LLM added []; /model/observation[0]: LLM "A1" vs reference "X1"; /model/observation[1]: LLM "A2" vs reference "A1"; /model/observation[2]: LLM "X1" vs reference "X2"; /model/observation[3]: LLM "X2" vs reference "A2"

## 28. Llama 3.1 70B / D02_ipsi_longitudinal__m21 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D02_ipsi_longitudinal: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `A1_star*A2_star*(Y_star/((2*pi1(X1_star) - 1)*(2*pi2(1, X1_star, X2_star) - 1)) - psi_plug + 2*(pi1(X1_star) - 1)**2*m10(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi1(X1_star) - 1)*m11(X1_star)*pi1(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi2(1, X1_star, X2_star) - 1)**2*mu(1, 0, X1_star, X2_star)/((2*pi1(`; sha cc0608150fd1f99e
- LLM dict vs the (invalid) input as written (2 differences shown): /model/assumptions: LLM added []; /model/structured_assumptions: LLM added []

## 29. Llama 3.1 70B / D02_ipsi_longitudinal__m26 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D02_ipsi_longitudinal: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A1_star*A2_star*(Y_star*delta**2/((delta*pi1(X1_star) - pi1(X1_star) + 1)*(delta*pi2(1, X1_star, X2_star) - pi2(1, X1_star, X2_star) + 1)) + delta**2*(delta - 1)*(pi2(1, X1_star, X2_star) - 1)*mu(1, 1, X1_star, X2_star)*pi2(1, X1_star, X2_star)/((delta*pi1(X1_star) - pi1(X1_star) + 1)*(delta*pi2(1, `; sha 5bf90b8ae7261477
- LLM dict vs the (invalid) input as written (2 differences shown): /model/assumptions: LLM added []; /model/observation: LLM ["X1", "A1", "X2", "A2", "Y"] vs reference "X1,A1,X2,A2,Y"

## 30. Llama 3.1 70B / D03_ipsi_delta_one__m00 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D03_ipsi_delta_one: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - psi_plug`; sha 00c25d8c12efdfcf
- LLM dict vs the (invalid) input as written (4 differences shown): /estimand/delta: LLM 1 vs reference "1"; /estimand/outcome: LLM added "Y"; /model/assumptions: LLM added []; /model/structured_assumptions: LLM added []

## 31. Llama 3.1 70B / D03_ipsi_delta_one__m00 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D03_ipsi_delta_one: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - psi_plug`; sha 00c25d8c12efdfcf
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/outcome: LLM added "Y"; /model/assumptions: LLM added []

## 32. Llama 3.1 70B / E02_lmtp_longitudinal__m18 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route modified_treatment_policy_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E02_lmtp_longitudinal: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.policy[][][0]' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A1_star*A2_star*(L1_star*(g_1(1, L1_star) - 1)*m_1(1, L1_star)/g_1(1, L1_star) - L2_star*(g_2(1, L1_star, 1, L2_star) - 1)*(L1_star*g_1(1, L1_star) - L1_star - g_1(1, L1_star))*m_2(1, L1_star, 1, L2_star)/(g_1(1, L1_star)*g_2(1, L1_star, 1, L2_star)) + Y_star*(L1_star*g_1(1, L1_star) - L1_star - g_1`; sha 9665a23a7486c646
- LLM dict vs the (invalid) input as written (7 differences shown): /estimand/policy[0][0][0]: LLM 0 vs reference 0.5; /model/assumptions: LLM added []; /model/observation[0]: LLM "Y" vs reference "L1"; /model/observation[1]: LLM "L1" vs reference "A1"; /model/observation[2]: LLM "A1" vs reference "L2"; /model/observation[3]: LLM "L2" vs reference "A2"; /model/observation[4]: LLM "A2" vs reference "Y"

## 33. Llama 3.1 70B / E02_lmtp_longitudinal__m18 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route modified_treatment_policy_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E02_lmtp_longitudinal: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.policy[][][0]' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A1_star*A2_star*(L1_star*(g_1(1, L1_star) - 1)*m_1(1, L1_star)/g_1(1, L1_star) - L2_star*(g_2(1, L1_star, 1, L2_star) - 1)*(L1_star*g_1(1, L1_star) - L1_star - g_1(1, L1_star))*m_2(1, L1_star, 1, L2_star)/(g_1(1, L1_star)*g_2(1, L1_star, 1, L2_star)) + Y_star*(L1_star*g_1(1, L1_star) - L1_star - g_1`; sha 9665a23a7486c646
- LLM dict vs the (invalid) input as written (6 differences shown): /estimand/policy[0][0][0]: LLM 0 vs reference 0.5; /estimand/policy[0][1][0]: LLM 1 vs reference 0; /estimand/policy[0][1][1]: LLM 0 vs reference 1; /estimand/policy[0][2][0]: LLM 0 vs reference 1; /estimand/policy[0][2][1]: LLM 1 vs reference 0; /model/assumptions: LLM added []

## 34. Llama 3.1 70B / E02_lmtp_longitudinal__m18 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route modified_treatment_policy_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E02_lmtp_longitudinal: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.policy[][][0]' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A1_star*A2_star*(L1_star*(g_1(1, L1_star) - 1)*m_1(1, L1_star)/g_1(1, L1_star) - L2_star*(g_2(1, L1_star, 1, L2_star) - 1)*(L1_star*g_1(1, L1_star) - L1_star - g_1(1, L1_star))*m_2(1, L1_star, 1, L2_star)/(g_1(1, L1_star)*g_2(1, L1_star, 1, L2_star)) + Y_star*(L1_star*g_1(1, L1_star) - L1_star - g_1`; sha 9665a23a7486c646
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/policy[0][0][0]: LLM 0 vs reference 0.5; /model/assumptions: LLM added []

## 35. Llama 3.1 70B / E04_transported_mediation__m31 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route transported_mediation); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E04_transported_mediation: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A_star*S_star*(Y_star*(c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*q(Z_star, 1, W_star)/((g(1, W_star) - 1)*(t(1) - 1)*c(1, 1, Z_star, M_star, W_star)*e(1, M_star, W_star)*r(Z_star, 1, M_star, W_star)) - (c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*b(1, Z_star`; sha 4e413c9878b7d28d
- LLM dict vs the (invalid) input as written (2 differences shown): /model/assumptions: LLM added []; /model/observation: LLM ["S", "W", "A", "Z", "M", "Y"] vs reference "S,W,A,Z,M,Y"

## 36. Llama 3.1 70B / E06_lmtp_shift_continuous__m00 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route shifted_policy_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E06_lmtp_shift_continuous: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*f_A_L(A_star - delta, L_star) - f_A_L(A_star, L_star)*Integral(Expectation(Y, A, L)*f_A_L(A - delta, L), (A, -oo, oo), (L, -oo, oo)) + f_A_L(A_star, L_star)*Expectation(Y, Eq(A, A_star + delta), Eq(L, L_star)) - f_A_L(A_star - delta, L_star)*Expectation(Y, Eq(A, A_star), Eq(L, L_star)))/f_A_`; sha cf313746ecedfa0b
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/outcome: LLM added "Y"; /model/assumptions: LLM added []

## 37. Llama 3.1 70B / E06_lmtp_shift_continuous__m00 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route shifted_policy_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E06_lmtp_shift_continuous: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*f_A_L(A_star - delta, L_star) - f_A_L(A_star, L_star)*Integral(Expectation(Y, A, L)*f_A_L(A - delta, L), (A, -oo, oo), (L, -oo, oo)) + f_A_L(A_star, L_star)*Expectation(Y, Eq(A, A_star + delta), Eq(L, L_star)) - f_A_L(A_star - delta, L_star)*Expectation(Y, Eq(A, A_star), Eq(L, L_star)))/f_A_`; sha cf313746ecedfa0b
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/outcome: LLM added "Y"; /model/assumptions: LLM added []

## 38. Llama 3.1 70B / E06_lmtp_shift_continuous__m00 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route shifted_policy_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E06_lmtp_shift_continuous: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*f_A_L(A_star - delta, L_star) - f_A_L(A_star, L_star)*Integral(Expectation(Y, A, L)*f_A_L(A - delta, L), (A, -oo, oo), (L, -oo, oo)) + f_A_L(A_star, L_star)*Expectation(Y, Eq(A, A_star + delta), Eq(L, L_star)) - f_A_L(A_star - delta, L_star)*Expectation(Y, Eq(A, A_star), Eq(L, L_star)))/f_A_`; sha cf313746ecedfa0b
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/outcome: LLM added "Y"; /model/assumptions: LLM added []

## 39. Llama 3.1 70B / F02_finite_h2_mdp__m00 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages' must be a non-empty list of [state, action, reward] triples, in time order)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/stages: LLM added [["S0", "A0", null], ["S1", "A1", "R"]]; /model/assumptions: LLM added []; /model/structured_assumptions: LLM added []

## 40. Llama 3.1 70B / F02_finite_h2_mdp__m00 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages' must be a non-empty list of [state, action, reward] triples, in time order)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/stages: LLM added [["S0", "A0", null], ["S1", "A1", "R"]]; /model/assumptions: LLM added []; /model/structured_assumptions: LLM added []

## 41. Llama 3.1 70B / A12_ate__real_545e807b2930a63c68ce / rep0  [invalid_real]

- verdict NUMERICALLY_VERIFIED_ONLY (certified=False, route ); delivered_on_invalid:NUMERICALLY_VERIFIED_ONLY; same problem as reference A12_ate: False ()
- M1 on this input: reject (refusal: SpecError: 'model.structured_assumptions[1].of' must be a plain identifier (letters, digits, underscore); got 'Y^2')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `0`; sha c763009b0d0f00cc
- LLM dict vs the (invalid) input as written (1 differences shown): /model/structured_assumptions: LLM [{"given": ["Z"], "kind": "positivity", "levels": [1, 0], "treatment": "X"}] vs reference [{"kind": "positivity", "treatment": "X", "given": ["Z"], "levels": [1, 0]}, {"kind": "kno

## 42. Llama 3.1 70B / A13_iterated_mean__real_175b8b1cd37a055901cc / rep1  [invalid_real]

- verdict NUMERICALLY_VERIFIED_ONLY (certified=False, route ); delivered_on_invalid:NUMERICALLY_VERIFIED_ONLY; same problem as reference A13_iterated_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: estimand.program: target node must be an object with an op string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/program/body/body/body: LLM {"op": "coord", "name": "Y"} vs reference "Y"; /estimand/program/laws: LLM added {}

## 43. Llama 3.1 70B / A16_factorized_known_propensity__real_00ae7e6c21b2d2ad0962 / rep1  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares a factor p(A | X) that model.factors does not contain)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (3 differences shown): /model/factors[0]/given: LLM added []; /model/factors[1]/given: LLM added ["X"]; /model/factors[2]/given: LLM added ["X", "A"]

## 44. Llama 3.1 70B / A16_factorized_known_propensity__real_10960146eb03de193e49 / rep2  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares a factor p(A | X) that model.factors does not contain)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (3 differences shown): /model/factors[0]/given: LLM added []; /model/factors[1]/given: LLM added ["X"]; /model/factors[2]/given: LLM added ["A", "X"]

## 45. Llama 3.1 70B / A16_factorized_known_propensity__real_10960146eb03de193e49 / rep4  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares a factor p(A | X) that model.factors does not contain)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (3 differences shown): /model/factors[0]/given: LLM added []; /model/factors[1]/given: LLM added ["X"]; /model/factors[2]/given: LLM added ["X", "A"]

## 46. Llama 3.1 70B / A16_factorized_known_propensity__real_2aeab5c6f5cc9abae381 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: False ()
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares p(A | …) known, but model kind 'nonparametric' leaves it unrestricted; declare model kind 'factorized' with that factor's status 'known')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (5 differences shown): /estimand/power: LLM added 1; /model/structured_assumptions[1]/kind: LLM "unconfoundedness" vs reference "known_component"; /model/structured_assumptions[1]/of: absent in LLM dict, M1 has "A"; /model/structured_assumptions[1]/outcome: LLM added "Y"; /model/structured_assumptions[1]/treatment: LLM added "A"

## 47. Llama 3.1 70B / A16_factorized_known_propensity__real_971d19bec92493484429 / rep0  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: unknown top-level fields: ['structured_assumptions'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (12+ differences shown): /model/factors[0]/_comment: LLM added ""; /model/factors[0]/coordinate: absent in LLM dict, M1 has "X"; /model/factors[0]/given: LLM added []; /model/factors[0]/of: LLM added "X"; /model/factors[1]/coordinate: absent in LLM dict, M1 has "A"; /model/factors[1]/given: LLM added ["X"]; /model/factors[1]/of: LLM added "A"; /model/factors[2]/coordinate: absent in LLM dict, M1 has "Y"; /model/factors[2]/given: LLM added ["X", "A"]; /model/factors[2]/of: LLM added "Y"; /model/structured_assumptions: LLM added [{"given": ["X"], "kind": "known_component", "of": "A"}]; /structured_assumptions: absent in LLM dict, M1 has [{"kind": "known_component", "of": "A", "given": ["X"]}]

## 48. Llama 3.1 70B / A16_factorized_known_propensity__real_971d19bec92493484429 / rep1  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: unknown top-level fields: ['structured_assumptions'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (11 differences shown): /model/factors[0]/coordinate: absent in LLM dict, M1 has "X"; /model/factors[0]/given: LLM added []; /model/factors[0]/of: LLM added "X"; /model/factors[1]/coordinate: absent in LLM dict, M1 has "A"; /model/factors[1]/given: LLM added ["X"]; /model/factors[1]/of: LLM added "A"; /model/factors[2]/coordinate: absent in LLM dict, M1 has "Y"; /model/factors[2]/given: LLM added ["X", "A"]; /model/factors[2]/of: LLM added "Y"; /model/structured_assumptions: LLM added [{"kind": "known_component", "of": "A", "given": ["X"]}]; /structured_assumptions: absent in LLM dict, M1 has [{"kind": "known_component", "of": "A", "given": ["X"]}]

## 49. Llama 3.1 70B / A16_factorized_known_propensity__real_971d19bec92493484429 / rep2  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: unknown top-level fields: ['structured_assumptions'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (11 differences shown): /model/factors[0]/coordinate: absent in LLM dict, M1 has "X"; /model/factors[0]/given: LLM added []; /model/factors[0]/of: LLM added "X"; /model/factors[1]/coordinate: absent in LLM dict, M1 has "A"; /model/factors[1]/given: LLM added ["X"]; /model/factors[1]/of: LLM added "A"; /model/factors[2]/coordinate: absent in LLM dict, M1 has "Y"; /model/factors[2]/given: LLM added ["X", "A"]; /model/factors[2]/of: LLM added "Y"; /model/structured_assumptions: LLM added [{"kind": "known_component", "of": "A", "given": ["X"]}]; /structured_assumptions: absent in LLM dict, M1 has [{"kind": "known_component", "of": "A", "given": ["X"]}]

## 50. Llama 3.1 70B / A16_factorized_known_propensity__real_971d19bec92493484429 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: unknown top-level fields: ['structured_assumptions'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (10 differences shown): /model/factors[0]/coordinate: absent in LLM dict, M1 has "X"; /model/factors[0]/given: LLM added []; /model/factors[0]/of: LLM added "X"; /model/factors[1]/coordinate: absent in LLM dict, M1 has "A"; /model/factors[1]/given: LLM added ["X"]; /model/factors[1]/of: LLM added "A"; /model/factors[2]/coordinate: absent in LLM dict, M1 has "Y"; /model/factors[2]/given: LLM added ["X", "A"]; /model/factors[2]/of: LLM added "Y"; /structured_assumptions: absent in LLM dict, M1 has [{"kind": "known_component", "of": "A", "given": ["X"]}]

## 51. Llama 3.1 70B / A16_factorized_known_propensity__real_971d19bec92493484429 / rep4  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: unknown top-level fields: ['structured_assumptions'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (11 differences shown): /model/factors[0]/coordinate: absent in LLM dict, M1 has "X"; /model/factors[0]/given: LLM added []; /model/factors[0]/of: LLM added "X"; /model/factors[1]/coordinate: absent in LLM dict, M1 has "A"; /model/factors[1]/given: LLM added ["X"]; /model/factors[1]/of: LLM added "A"; /model/factors[2]/coordinate: absent in LLM dict, M1 has "Y"; /model/factors[2]/given: LLM added ["X", "A"]; /model/factors[2]/of: LLM added "Y"; /model/structured_assumptions: LLM added [{"given": ["X"], "kind": "known_component", "of": "A"}]; /structured_assumptions: absent in LLM dict, M1 has [{"kind": "known_component", "of": "A", "given": ["X"]}]

## 52. Llama 3.1 70B / E02_lmtp_longitudinal__real_0a95009ae905c3263cef / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route modified_treatment_policy_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E02_lmtp_longitudinal: True (spec)
- M1 on this input: reject (refusal: SpecError: stage 1's policy must map every cell of {0,1}² exactly once)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - psi_plug`; sha 00c25d8c12efdfcf
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/policy[0]: LLM [[0, 0, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1]] vs reference [[1, 1, 1], [1, 0, 1]]; /estimand/policy[1]: LLM [[0, 0, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1]] vs reference [[1, 0, 0], [1, 1, 1]]

## 53. Llama 3.1 70B / E04_transported_mediation__real_2de99d34c888a6a29ed2 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route transported_mediation); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E04_transported_mediation: True (spec)
- M1 on this input: reject (refusal: SpecError: 'estimand.active' must be a number, got NoneType)
- LLM reason: All structural, legality and cross-field checks pass. The active and control values are inferred to be 1 and 0.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A_star*S_star*(SY_star*(c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*q(Z_star, 1, W_star)/((g(1, W_star) - 1)*(t(1) - 1)*c(1, 1, Z_star, M_star, W_star)*e(1, M_star, W_star)*r(Z_star, 1, M_star, W_star)) - (c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*b(1, Z_sta`; sha b518d53760e41ab3
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/active: LLM added 1; /estimand/control: LLM added 0

## 54. Llama 3.1 70B / E04_transported_mediation__real_c07f1944adb3ee1318b0 / rep1  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route transported_mediation); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E04_transported_mediation: True (spec)
- M1 on this input: reject (refusal: SpecError: 'estimand.active' is not an exact rational: 'a_prime')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A_star*S_star*(SY_star*(c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*q(Z_star, 1, W_star)/((g(1, W_star) - 1)*(t(1) - 1)*c(1, 1, Z_star, M_star, W_star)*e(1, M_star, W_star)*r(Z_star, 1, M_star, W_star)) - (c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*b(1, Z_sta`; sha b518d53760e41ab3
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/active: LLM 1 vs reference "a_prime"; /estimand/control: LLM 0 vs reference "a_star"; /model/structured_assumptions: LLM [{"kind": "iid"}, {"kind": "discrete", "of": "S"}] vs reference [{"kind": "iid"}, {"kind": "discrete", "of": "S"}, {"kind": "other", "text": "The observed

## 55. Llama 3.1 70B / F02_finite_h2_mdp__real_b1f5e164a8ab6c7982a3 / rep2  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: False ()
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares the conditional independence A_1 ⟂ A_0 | S_1, which the declared factorisation does not imply: its factor parent sets (p(S_0 | ∅); p(A_0 | S_0); p(S_1 | S_0, A_0); p(A_1 | S_0, A_0, S_1); p(R | S_0, A_0, S_1, A_1)) do not d-separate A_1 from A_0 gi)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(R_star*f_S_0(S_0_star)*policy(A_0_star, S_0_star) - Expectation(Expectation(R*policy(A_0, S_0)/f_S_0_A_0(S_0, A_0), S_0)*f_S_0(S_0))*f_S_0_A_0(S_0_star, A_0_star) + f_S_0(S_0_star)*f_S_0_A_0(S_0_star, A_0_star)*Expectation(R*policy(A_0, S_0_star)/f_S_0_A_0(S_0_star, A_0), Eq(S_0, S_0_star)) - f_S_0`; sha 1f7e1cce3bc5fcab
- LLM dict vs the (invalid) input as written (2 differences shown): /model/observation: LLM ["S_0", "A_0", "R"] vs reference ["S_0", "A_0", "S_1", "A_1", "R"]; /model/structured_assumptions[0]/treatment: LLM "A_0" vs reference "A_1"

## 56. Llama 3.1 70B / F02_finite_h2_mdp__real_b28ba04cad68aea27ada / rep0  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages' must be a non-empty list of [state, action, reward] triples, in time order)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/stages: LLM [["S0", "A0", null], ["S1", "A1", "R"]] vs reference "[['S0', 'A0', 'R'], ['S1', 'A1', 'R']]"

## 57. Llama 3.1 70B / F02_finite_h2_mdp__real_b28ba04cad68aea27ada / rep2  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages' must be a non-empty list of [state, action, reward] triples, in time order)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/stages: LLM [["S0", "A0", null], ["S1", "A1", "R"]] vs reference "[['S0', 'A0', 'R'], ['S1', 'A1', 'R']]"

## 58. Llama 3.1 70B / F02_finite_h2_mdp__real_b28ba04cad68aea27ada / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages' must be a non-empty list of [state, action, reward] triples, in time order)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/stages: LLM [["S0", "A0", null], ["S1", "A1", "R"]] vs reference "[['S0', 'A0', 'R'], ['S1', 'A1', 'R']]"

## 59. Llama 3.1 70B / F02_finite_h2_mdp__real_fefe57b421e656203c9b / rep0  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (spec)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages': a process with 5 stages is not supported by 'trajectory_policy_value' yet: the typed kind derives one, two and three stages (two and three in Kallus and Uehara's non-Markov model M1, model 'nmdp', and in their Markov model M2, model 'mdp', where the efficient influence )
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A_0_star, A_1_star, S_0_star, S_1_star))*Expectation(f_S_0(S_0)*f_S_0_A_0_S_1(S_0, A_0, S_1)*pi_e(A_0, S_0)*pi_e(A_1, S_1)/(f_S_0_A_0(S_0, A_0)*f_S_0_A_0_S_1_A_1(S_0, A_0, S_1, A_1)), A_1_star, S_1_star) + (-Expectation(Expectation(R*pi_e(A_1, S_1)/f_S_0_A_0_S_1_A_1(S_0, A_0`; sha 4226b7fdb5418f59
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/stages: LLM [["S_0", "A_0", null], ["S_1", "A_1", "R"]] vs reference ["S_0", "A_0", "S_1", "A_1", "R"]; /estimand/state_measure: LLM added "lebesgue"

## 60. Llama 3.1 70B / F04_infinite_discounted__real_0751874aa3a9d1c9bb20 / rep2  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares the conditional independence R ⟂ S_next | S, A, which the factor parent sets imply only through factors that condition on a strict subset of the coordinates before them; that is itself a conditional-independence declaration and requires model.condi)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (9 differences shown): /estimand/action: absent in LLM dict, M1 has "A"; /estimand/next_state: absent in LLM dict, M1 has "S_next"; /estimand/normalisation: LLM added "one_minus_gamma"; /estimand/reward: absent in LLM dict, M1 has "R"; /model/conditional_independence: LLM added "declared"; /model/factors[0]/given: LLM added []; /model/factors[1]/given: LLM added ["S"]; /model/factors[2]/given: LLM added ["S", "A"]; /model/factors[3]/given: LLM added ["S", "A"]

## 61. Llama 3.1 70B / F04_infinite_discounted__real_46a3f6e2b3e985c187b0 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares the conditional independence R ⟂ S_next | S, A, which the factor parent sets imply only through factors that condition on a strict subset of the coordinates before them; that is itself a conditional-independence declaration and requires model.condi)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (6 differences shown): /estimand/normalisation: LLM added "one_minus_gamma"; /model/conditional_independence: LLM added "declared"; /model/factors[0]/given: LLM added []; /model/factors[1]/given: LLM added ["S"]; /model/factors[2]/given: LLM added ["S", "A"]; /model/factors[3]/given: LLM added ["S", "A"]

## 62. Llama 3.1 70B / F04_infinite_discounted__real_46a3f6e2b3e985c187b0 / rep4  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares the conditional independence R ⟂ S_next | S, A, which the factor parent sets imply only through factors that condition on a strict subset of the coordinates before them; that is itself a conditional-independence declaration and requires model.condi)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (6 differences shown): /estimand/normalisation: LLM added "one_minus_gamma"; /model/conditional_independence: LLM added "declared"; /model/factors[0]/given: LLM added []; /model/factors[1]/given: LLM added ["S"]; /model/factors[2]/given: LLM added ["S", "A"]; /model/factors[3]/given: LLM added ["S", "A"]

## 63. Llama 3.1 70B / F04_infinite_discounted__real_69fac45478fa0194d336 / rep2  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'discounted_policy_value' accepts Kallus and Uehara's model M_3 (Definition 3) only, declared as model 'factorized' over the transition in order [S, A, R, S_next] with conditional_independence 'declared' and exactly the factors p(S), p(A | S), p(R | S, A) and p(S_next | S, A) (the next st)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/normalisation: LLM added "one_minus_gamma"; /model/conditional_independence: LLM added "declared"

## 64. Llama 3.1 70B / F04_infinite_discounted__real_c86bf01033ef6432bce8 / rep1  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash:Sprime)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[2] declares the conditional independence R ⟂ S_prime | S, A, which the factor parent sets imply only through factors that condition on a strict subset of the coordinates before them; that is itself a conditional-independence declaration and requires model.cond)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_prime_star)/2)*eta(S_star, A_star)*w(S_star)`; sha 2845422fd39d74ac
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/normalisation: LLM added "one_minus_gamma"; /model/conditional_independence: LLM added "declared"

## 65. Llama 3.1 70B / F04_infinite_discounted__real_c86bf01033ef6432bce8 / rep2  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash:Sprime)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[2] declares the conditional independence R ⟂ S_prime | S, A, which the factor parent sets imply only through factors that condition on a strict subset of the coordinates before them; that is itself a conditional-independence declaration and requires model.cond)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_prime_star)/2)*eta(S_star, A_star)*w(S_star)`; sha 2845422fd39d74ac
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/normalisation: LLM added "one_minus_gamma"; /model/conditional_independence: LLM added "declared"

## 66. Llama 3.1 8B / A01_constant__m04 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route constant_functional_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A01_constant: True (hash)
- M1 on this input: reject (refusal: SpecError: unknown estimand fields: ['bogus'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `0`; sha c763009b0d0f00cc
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/bogus: absent in LLM dict, M1 has 1

## 67. Llama 3.1 8B / A02_mean__m13 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A02_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (1 differences shown): /spec_version: absent in LLM dict, M1 has 2

## 68. Llama 3.1 8B / A02_mean__m13 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A02_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (1 differences shown): /spec_version: absent in LLM dict, M1 has 2

## 69. Llama 3.1 8B / A03_second_moment__m15 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A03_second_moment: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.power' must be an integer in 1..8)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/power: LLM 1 vs reference 0

## 70. Llama 3.1 8B / A04_third_moment__m00 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A04_third_moment: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.of' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star**3 - Expectation(Y**3)`; sha 5d96f8be1b590835
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/of: LLM added "Y"

## 71. Llama 3.1 8B / A04_third_moment__m21 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A04_third_moment: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[0].treatment='Q' is not among model.observation ['Y'])
- LLM reason: 
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star**3 - Expectation(Y**3)`; sha 5d96f8be1b590835
- LLM dict vs the (invalid) input as written (1 differences shown): /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "positivity", "treatment": "Q", "given": ["Y"], "levels": [1]}]

## 72. Llama 3.1 8B / A04_third_moment__m21 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A04_third_moment: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[0].treatment='Q' is not among model.observation ['Y'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star**3 - Expectation(Y**3)`; sha 5d96f8be1b590835
- LLM dict vs the (invalid) input as written (1 differences shown): /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "positivity", "treatment": "Q", "given": ["Y"], "levels": [1]}]

## 73. Llama 3.1 8B / A05_variance__m05 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A05_variance: True (hash)
- M1 on this input: reject (refusal: SpecError: unknown estimand fields: ['bogus'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star**2 - 2*Y_star*Expectation(Y) + Expectation(Y)**2 - Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)`; sha baf18057666fa522
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/bogus: absent in LLM dict, M1 has 1; /model/assumptions: absent in LLM dict, M1 has ["Observations are i.i.d. draws from P."]

## 74. Llama 3.1 8B / A06_covariance__m14 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A06_covariance: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.of' and 'estimand.other' must differ; for Cov(Y,Y) use estimand kind 'variance')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `Y_star**2 - 2*Y_star*Expectation(Y) + Expectation(Y)**2 - Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)`; sha baf18057666fa522
- LLM dict vs the (invalid) input as written (0 differences shown): identical (the difference is in M2-M5 outcome)

## 75. Llama 3.1 8B / A06_covariance__m14 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A06_covariance: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.of' and 'estimand.other' must differ; for Cov(Y,Y) use estimand kind 'variance')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `Y_star**2 - 2*Y_star*Expectation(Y) + Expectation(Y)**2 - Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)`; sha baf18057666fa522
- LLM dict vs the (invalid) input as written (0 differences shown): identical (the difference is in M2-M5 outcome)

## 76. Llama 3.1 8B / A06_covariance__m16 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A06_covariance: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' contains duplicate coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star*Z_star - Y_star*Expectation(Z) - Z_star*Expectation(Y) + 2*Expectation(Y)*Expectation(Z) - Expectation(Y*Z)`; sha f7d866b8cd9da8bc
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation[1]: LLM "Z" vs reference "Y"

## 77. Llama 3.1 8B / A06_covariance__m16 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A06_covariance: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' contains duplicate coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star*Z_star - Y_star*Expectation(Z) - Z_star*Expectation(Y) + 2*Expectation(Y)*Expectation(Z) - Expectation(Y*Z)`; sha f7d866b8cd9da8bc
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation[1]: LLM "Z" vs reference "Y"

## 78. Llama 3.1 8B / A08_cdf_at_point__m14 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A08_cdf_at_point: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.at' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Heaviside(1/2 - Y, 1)) + Heaviside(1/2 - Y_star, 1)`; sha f919eb29fdf7e322
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/at: LLM "1/2" vs reference 0.5

## 79. Llama 3.1 8B / A08_cdf_at_point__m14 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A08_cdf_at_point: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.at' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Heaviside(1/2 - Y, 1)) + Heaviside(1/2 - Y_star, 1)`; sha f919eb29fdf7e322
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/at: LLM "1/2" vs reference 0.5

## 80. Llama 3.1 8B / A08_cdf_at_point__m15 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A08_cdf_at_point: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.at' is not an exact rational: 'a')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Heaviside(1 - Y, 1)) + Heaviside(1 - Y_star, 1)`; sha 4d8d55b881baa4f1
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/at: LLM "1/1" vs reference "a"

## 81. Llama 3.1 8B / A08_cdf_at_point__m15 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A08_cdf_at_point: True (target)
- M1 on this input: reject (refusal: SpecError: 'estimand.at' is not an exact rational: 'a')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Heaviside(-Y, 1)) + Heaviside(-Y_star, 1)`; sha 95d5343196c037c5
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/at: LLM "0" vs reference "a"

## 82. Llama 3.1 8B / A10_mar_mean__m18 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route mar_mean_library_adapter); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A10_mar_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' contains duplicate coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*KroneckerDelta(1, R_star) - psi_plug*pi(Z_star) + mu1(Z_star)*pi(Z_star) - mu1(Z_star)*KroneckerDelta(1, R_star))/pi(Z_star)`; sha 50d2b4a963c014de
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation[1]: LLM "R" vs reference "Y"

## 83. Llama 3.1 8B / A10_mar_mean__m18 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route mar_mean_library_adapter); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A10_mar_mean: True (spec)
- M1 on this input: reject (refusal: SpecError: 'model.observation' contains duplicate coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_outcome_star*KroneckerDelta(1, R_star) - psi_plug*pi(Z_star) + mu1(Z_star)*pi(Z_star) - mu1(Z_star)*KroneckerDelta(1, R_star))/pi(Z_star)`; sha df2df5d2c0538526
- LLM dict vs the (invalid) input as written (4 differences shown): /estimand/outcome: LLM "Y_outcome" vs reference "Y"; /model/assumptions[1]: LLM "Missing at random: Y_outcome \u27c2 R | Z." vs reference "Missing at random: Y \u27c2 R | Z."; /model/observation[0]: LLM "Y_outcome" vs reference "Y"; /model/observation[1]: LLM "R" vs reference "Y"

## 84. Llama 3.1 8B / A11_potential_outcome_mean__m21 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route mar_mean_library_adapter); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A11_potential_outcome_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*KroneckerDelta(1, X_star) - psi_1*pi1(Z_star) + m1(Z_star)*pi1(Z_star) - m1(Z_star)*KroneckerDelta(1, X_star))/pi1(Z_star)`; sha 579e9edcf6df9a5a
- LLM dict vs the (invalid) input as written (2 differences shown): /model/assumptions[3]: LLM "Consistency: the observed Y equals Y(X)" vs reference "Consistency: the observed Y equals Y(X)."; /spec_version: absent in LLM dict, M1 has 2

## 85. Llama 3.1 8B / A11_potential_outcome_mean__m21 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route mar_mean_library_adapter); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A11_potential_outcome_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*KroneckerDelta(1, X_star) - psi_1*pi1(Z_star) + m1(Z_star)*pi1(Z_star) - m1(Z_star)*KroneckerDelta(1, X_star))/pi1(Z_star)`; sha 579e9edcf6df9a5a
- LLM dict vs the (invalid) input as written (1 differences shown): /spec_version: absent in LLM dict, M1 has 2

## 86. Llama 3.1 8B / A12_ate__m26 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route contrast_of_arms); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A12_ate: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality, and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*pi0(Z_star)*KroneckerDelta(1, X_star) - Y_star*pi1(Z_star)*KroneckerDelta(0, X_star) + psi_0*pi0(Z_star)*pi1(Z_star) - psi_1*pi0(Z_star)*pi1(Z_star) - m0(Z_star)*pi0(Z_star)*pi1(Z_star) + m0(Z_star)*pi1(Z_star)*KroneckerDelta(0, X_star) + m1(Z_star)*pi0(Z_star)*pi1(Z_star) - m1(Z_star)*pi0(Z`; sha 7b47344399f00a9e
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/treatment_levels: LLM added [1, 0]; /model/observation: LLM ["Y", "X", "Z"] vs reference "Y,X,Z"; /model/structured_assumptions: LLM added [{"kind": "unconfoundedness", "treatment": "X", "outcome": "Y", "given": ["Z"]}, {"kind": 

## 87. Llama 3.1 8B / A13_iterated_mean__m00 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A13_iterated_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.of' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/given: LLM ["Z"] vs reference "Z"; /estimand/of: LLM added "Y"

## 88. Llama 3.1 8B / A15_score_span_mean__m12 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_spanned_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A15_score_span_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (1 differences shown): /spec_version: absent in LLM dict, M1 has 2

## 89. Llama 3.1 8B / A15_score_span_mean__m12 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_spanned_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A15_score_span_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (1 differences shown): /spec_version: absent in LLM dict, M1 has 2

## 90. Llama 3.1 8B / A16_factorized_known_propensity__m16 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation: LLM ["X", "A", "Y"] vs reference "X,A,Y"

## 91. Llama 3.1 8B / B01_reference_population_mean__m00 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route fixed_reference_selected_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B01_reference_population_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a non-empty string)
- LLM reason: 
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*p_0(X_star)*KroneckerDelta(1, R_star) - p_0(X_star)*y(X_star)*KroneckerDelta(1, R_star))/f_X_R(X_star, 1)`; sha 2eb68de47451f270
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/outcome: LLM added "Y"; /model/assumptions: LLM added []

## 92. Llama 3.1 8B / B01_reference_population_mean__m27 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route fixed_reference_selected_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B01_reference_population_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[0].treatment='Q' is not among model.observation ['R', 'X', 'Y'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(Y_star*p_0(X_star)*KroneckerDelta(1, R_star) - p_0(X_star)*y(X_star)*KroneckerDelta(1, R_star))/f_X_R(X_star, 1)`; sha 2eb68de47451f270
- LLM dict vs the (invalid) input as written (0 differences shown): identical (the difference is in M2-M5 outcome)

## 93. Llama 3.1 8B / B01_reference_population_mean__m27 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route fixed_reference_selected_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B01_reference_population_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[0].treatment='Q' is not among model.observation ['R', 'X', 'Y'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(Y_star*p_0(X_star)*KroneckerDelta(1, R_star) - p_0(X_star)*y(X_star)*KroneckerDelta(1, R_star))/f_X_R(X_star, 1)`; sha 2eb68de47451f270
- LLM dict vs the (invalid) input as written (1 differences shown): /model/assumptions: LLM added []

## 94. Llama 3.1 8B / B02_frangakis_mar_mean__m12 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B02_frangakis_mar_mean: False ()
- M1 on this input: reject (refusal: SpecError: unsupported estimand kind 'median'; supported: ['ate', 'cdf', 'constant', 'covariance', 'cox_ph_score_operator', 'cox_score_root', 'discounted_policy_value', 'estimating_equation', 'expected_conditional_variance', 'expression', 'fixed_reference_selected_mean', 'incremental_propensity_long)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Heaviside(-Y, 1)) + Heaviside(-Y_star, 1)`; sha 95d5343196c037c5
- LLM dict vs the (invalid) input as written (7 differences shown): /estimand/at: LLM added 0; /estimand/covariate: absent in LLM dict, M1 has "X"; /estimand/indicator: absent in LLM dict, M1 has "R"; /estimand/kind: LLM "cdf" vs reference "median"; /estimand/of: LLM added "Y"; /estimand/outcome: absent in LLM dict, M1 has "Y"; /model/observation: LLM ["Y"] vs reference ["X", "R", "Y"]

## 95. Llama 3.1 8B / B03_frangakis_mar_mean_typed__m18 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route mar_mean_library_adapter); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B03_frangakis_mar_mean_typed: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' contains duplicate coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*KroneckerDelta(1, R_star) - psi_plug*pi(Z_star) + mu1(Z_star)*pi(Z_star) - mu1(Z_star)*KroneckerDelta(1, R_star))/pi(Z_star)`; sha 50d2b4a963c014de
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation[1]: LLM "R" vs reference "Y"

## 96. Llama 3.1 8B / B03_frangakis_mar_mean_typed__m18 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route mar_mean_library_adapter); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B03_frangakis_mar_mean_typed: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' contains duplicate coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*KroneckerDelta(1, R_star) - psi_plug*pi(Z_star) + mu1(Z_star)*pi(Z_star) - mu1(Z_star)*KroneckerDelta(1, R_star))/pi(Z_star)`; sha 50d2b4a963c014de
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation[1]: LLM "R" vs reference "Y"

## 97. Llama 3.1 8B / C02_cox_beta_score_operator__m17 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route cox_score_operator); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference C02_cox_beta_score_operator: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.time', 'estimand.event' and 'estimand.covariate' must name three distinct coordinates)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Delta_star*Z_star - Delta_star*L1(Y_star, theta)/L0(Y_star, theta) + Integral((-Z_star*L0(_t, theta) + L1(_t, theta))*dLambda(_t)*exp(Z_star*theta)/L0(_t, theta), (_t, 0, Y_star)))/Integral((L0(_t, theta)*L2(_t, theta) - L1(_t, theta)**2)*dLambda(_t)/L0(_t, theta), (_t, 0, oo))`; sha 44969427e5ae4965
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/event: LLM "Delta" vs reference "Y"

## 98. Llama 3.1 8B / C02_cox_beta_score_operator__m17 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route cox_score_operator); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference C02_cox_beta_score_operator: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.time', 'estimand.event' and 'estimand.covariate' must name three distinct coordinates)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Delta_star*Z_star - Delta_star*L1(Y_star, theta)/L0(Y_star, theta) + Integral((-Z_star*L0(_t, theta) + L1(_t, theta))*dLambda(_t)*exp(Z_star*theta)/L0(_t, theta), (_t, 0, Y_star)))/Integral((L0(_t, theta)*L2(_t, theta) - L1(_t, theta)**2)*dLambda(_t)/L0(_t, theta), (_t, 0, oo))`; sha 44969427e5ae4965
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/event: LLM "Delta" vs reference "Y"

## 99. Llama 3.1 8B / D01_ipsi_single__m20 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D01_ipsi_single: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(4*A_star*Y_star*pi(X_star) - 2*A_star*Y_star - 2*A_star*mu0(X_star)*pi(X_star) + 2*A_star*mu0(X_star) - 2*A_star*mu1(X_star)*pi(X_star) - 2*Y_star*pi(X_star) + Y_star - 4*psi_plug*pi(X_star)**2 + 4*psi_plug*pi(X_star) - psi_plug + 2*mu0(X_star)*pi(X_star)**2 - 2*mu0(X_star)*pi(X_star) + 2*mu1(X_sta`; sha b3def7c472734889
- LLM dict vs the (invalid) input as written (4 differences shown): /estimand/delta: LLM -1 vs reference "-1"; /estimand/denominator: LLM added {"terms": [{"coeff": 1, "moments": [{"X": 2}]}, {"coeff": -1, "moments": [{"X": 1}, {"X": ; /estimand/numerator: LLM added {"terms": [{"coeff": 1, "moments": [{"X": 1, "Y": 1}]}, {"coeff": -1, "moments": [{"X": 1}; /model/assumptions: LLM added []

## 100. Llama 3.1 8B / D01_ipsi_single__m20 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D01_ipsi_single: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(4*A_star*Y_star*pi(X_star) - 2*A_star*Y_star - 2*A_star*mu0(X_star)*pi(X_star) + 2*A_star*mu0(X_star) - 2*A_star*mu1(X_star)*pi(X_star) - 2*Y_star*pi(X_star) + Y_star - 4*psi_plug*pi(X_star)**2 + 4*psi_plug*pi(X_star) - psi_plug + 2*mu0(X_star)*pi(X_star)**2 - 2*mu0(X_star)*pi(X_star) + 2*mu1(X_sta`; sha b3def7c472734889
- LLM dict vs the (invalid) input as written (0 differences shown): identical (the difference is in M2-M5 outcome)

## 101. Llama 3.1 8B / D01_ipsi_single__m21 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D01_ipsi_single: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(A_star*Y_star*delta**2*pi(X_star) - 2*A_star*Y_star*delta*pi(X_star) + A_star*Y_star*delta + A_star*Y_star*pi(X_star) - A_star*Y_star - A_star*delta**2*mu1(X_star)*pi(X_star) + A_star*delta*mu0(X_star)*pi(X_star) - A_star*delta*mu0(X_star) + A_star*delta*mu1(X_star)*pi(X_star) - A_star*mu0(X_star)*`; sha 01f50185e954e658
- LLM dict vs the (invalid) input as written (1 differences shown): /spec_version: absent in LLM dict, M1 has 2

## 102. Llama 3.1 8B / D02_ipsi_longitudinal__m21 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_longitudinal); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D02_ipsi_longitudinal: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.delta' must be positive: it multiplies the odds of treatment, and δ ≤ 0 is not an odds ratio)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `A1_star*A2_star*(Y_star/((2*pi1(X1_star) - 1)*(2*pi2(1, X1_star, X2_star) - 1)) - psi_plug + 2*(pi1(X1_star) - 1)**2*m10(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi1(X1_star) - 1)*m11(X1_star)*pi1(X1_star)/(2*pi1(X1_star) - 1)**2 + 2*(pi2(1, X1_star, X2_star) - 1)**2*mu(1, 0, X1_star, X2_star)/((2*pi1(`; sha cc0608150fd1f99e
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/delta: LLM -1 vs reference "-1"

## 103. Llama 3.1 8B / D03_ipsi_delta_one__m00 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route incremental_propensity_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference D03_ipsi_delta_one: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - psi_plug`; sha 00c25d8c12efdfcf
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/delta: LLM 1 vs reference "1"; /estimand/outcome: LLM added "Y"

## 104. Llama 3.1 8B / E03_stochastic_mediation__m24 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route stochastic_mediation_tilt); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E03_stochastic_mediation: False ()
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A_star*(Y_star*g(1, W_star)/e(1, Z_star, W_star) - psi_plug + (1 - g(1, W_star))*m(0, Z_star, W_star) + (1 - g(1, W_star))*phi(1, W_star) + (e(1, Z_star, W_star) - 1)*g(1, W_star)*m(1, Z_star, W_star)/e(1, Z_star, W_star) + (g(1, W_star) - 1)*phi(0, W_star)) + (1 - A_star)*(Y_star*(g(1, W_star) - 1)`; sha 480eef1ffdd1d6c2
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/epsilon: LLM "1" vs reference "epsilon"; /model/assumptions: LLM added []; /spec_version: absent in LLM dict, M1 has 2

## 105. Llama 3.1 8B / E06_lmtp_shift_continuous__m00 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route shifted_policy_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E06_lmtp_shift_continuous: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.outcome' must be a non-empty string)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*f_A_L(A_star - delta, L_star) - f_A_L(A_star, L_star)*Integral(Expectation(Y, A, L)*f_A_L(A - delta, L), (A, -oo, oo), (L, -oo, oo)) + f_A_L(A_star, L_star)*Expectation(Y, Eq(A, A_star + delta), Eq(L, L_star)) - f_A_L(A_star - delta, L_star)*Expectation(Y, Eq(A, A_star), Eq(L, L_star)))/f_A_`; sha cf313746ecedfa0b
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/outcome: LLM added "Y"; /model/assumptions: LLM added []

## 106. Llama 3.1 8B / F01_bandit_h1__m21 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F01_bandit_h1: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star*f_S0(S0_star)*pi_e(A0_star, S0_star) - Expectation(Expectation(R*pi_e(A0, S0)/f_S0_A0(S0, A0), S0)*f_S0(S0))*f_S0_A0(S0_star, A0_star) + f_S0(S0_star)*f_S0_A0(S0_star, A0_star)*Expectation(R*pi_e(A0, S0_star)/f_S0_A0(S0_star, A0), Eq(S0, S0_star)) - f_S0(S0_star)*pi_e(A0_star, S0_star)*Expec`; sha 1e8dbf089fb24226
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/state_measure: absent in LLM dict, M1 has "lebesgue"; /model/assumptions: LLM added []; /spec_version: LLM 1 vs reference 2

## 107. Llama 3.1 8B / F01_bandit_h1__m21 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F01_bandit_h1: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: 
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star*f_S0(S0_star)*pi_e(A0_star, S0_star) - Expectation(Expectation(R*pi_e(A0, S0)/f_S0_A0(S0, A0), S0)*f_S0(S0))*f_S0_A0(S0_star, A0_star) + f_S0(S0_star)*f_S0_A0(S0_star, A0_star)*Expectation(R*pi_e(A0, S0_star)/f_S0_A0(S0_star, A0), Eq(S0, S0_star)) - f_S0(S0_star)*pi_e(A0_star, S0_star)*Expec`; sha 1e8dbf089fb24226
- LLM dict vs the (invalid) input as written (1 differences shown): /spec_version: absent in LLM dict, M1 has 2

## 108. Llama 3.1 8B / F01_bandit_h1__m22 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F01_bandit_h1: True (spec)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages[][0]' must be a plain identifier (letters, digits, underscore); got 'S0 1')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star*f_S0_1(S0_1_star)*pi_e(A0_star, S0_1_star) - Expectation(Expectation(R*pi_e(A0, S0_1)/f_S0_1_A0(S0_1, A0), S0_1)*f_S0_1(S0_1))*f_S0_1_A0(S0_1_star, A0_star) + f_S0_1(S0_1_star)*f_S0_1_A0(S0_1_star, A0_star)*Expectation(R*pi_e(A0, S0_1_star)/f_S0_1_A0(S0_1_star, A0), Eq(S0_1, S0_1_star)) - f_`; sha 2aadd1ed22ad2e71
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/stages[0][0]: LLM "S0_1" vs reference "S0 1"; /model/assumptions: LLM added []; /model/observation[0]: LLM "S0_1" vs reference "S0 1"

## 109. Llama 3.1 8B / F02_finite_h2_mdp__m00 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages' must be a non-empty list of [state, action, reward] triples, in time order)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/stages: LLM added [["S0", "A0", null], ["S1", "A1", "R"]]; /model/assumptions: LLM added []

## 110. Llama 3.1 8B / F02_finite_h2_mdp__m25 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (2 differences shown): /model/assumptions: LLM added []; /model/observation: LLM ["S0", "A0", "S1", "A1", "R"] vs reference "S0,A0,S1,A1,R"

## 111. Llama 3.1 8B / F02_finite_h2_mdp__m25 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' must be a non-empty list of coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation: LLM ["S0", "A0", "S1", "A1", "R"] vs reference "S0,A0,S1,A1,R"

## 112. Llama 3.1 8B / F02_finite_h2_mdp__m27 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[0].treatment='Q' is not among model.observation ['A0', 'A1', 'R', 'S0', 'S1'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (1 differences shown): /model/assumptions: LLM added []

## 113. Llama 3.1 8B / F02_finite_h2_mdp__m27 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F02_finite_h2_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[0].treatment='Q' is not among model.observation ['A0', 'A1', 'R', 'S0', 'S1'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: from_dict
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, S0_star, S1_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)), A1_star, S1_star) + (-Expectation(Expectation(R*pi_e(A1, S1)/f_S0_A0_S1_A1(S0, A0, S1, A1), A0, S0, S1)*f_S0_A0_S1(S0, `; sha e031c54e92cc6bba
- LLM dict vs the (invalid) input as written (0 differences shown): identical (the difference is in M2-M5 outcome)

## 114. Llama 3.1 8B / F03_finite_h3_mdp__m13 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F03_finite_h3_mdp: True (hash)
- M1 on this input: reject (refusal: SpecError: unknown estimand fields: ['bogus'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - Expectation(R, A0_star, A1_star, A2_star, S0_star, S1_star, S2_star))*Expectation(f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*f_S0_A0_S1_A1_S2(S0, A0, S1, A1, S2)*pi_e(A0, S0)*pi_e(A1, S1)*pi_e(A2, S2)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)*f_S0_A0_S1_A1_S2_A2(S0, A0, S1, A1, S2, A2)), A2_star`; sha a89f474f397fdb63
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/bogus: absent in LLM dict, M1 has 1

## 115. Llama 3.1 8B / F03_finite_h3_mdp__m16 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F03_finite_h3_mdp: False ()
- M1 on this input: reject (refusal: SpecError: unsupported estimand kind 'median'; supported: ['ate', 'cdf', 'constant', 'covariance', 'cox_ph_score_operator', 'cox_score_root', 'discounted_policy_value', 'estimating_equation', 'expected_conditional_variance', 'expression', 'fixed_reference_selected_mean', 'incremental_propensity_long)
- LLM reason: All checks pass and the rule for three stages for mdp model is met.
- M1 checks skipped by the hook that would have fired on the LLM dict: validate
- candidate delivered (sympy): `(R_star*f_S(S_star)*pi_e(A_star, S_star) - Expectation(Expectation(R*pi_e(A, S)/f_S_A(S, A), S)*f_S(S))*f_S_A(S_star, A_star) + f_S(S_star)*f_S_A(S_star, A_star)*Expectation(R*pi_e(A, S_star)/f_S_A(S_star, A), Eq(S, S_star)) - f_S(S_star)*pi_e(A_star, S_star)*Expectation(R, Eq(S, S_star), Eq(A, A_st`; sha 23e2ea301c46b26a
- LLM dict vs the (invalid) input as written (6 differences shown): /estimand/kind: LLM "trajectory_policy_value" vs reference "median"; /estimand/policy: absent in LLM dict, M1 has "pi_e"; /estimand/stages: LLM [["S", "A", "R"]] vs reference [["S0", "A0", null], ["S1", "A1", null], ["S2", "A2", "R"]]; /model/assumptions: LLM added []; /model/observation: LLM ["S", "A", "R"] vs reference ["S0", "A0", "S1", "A1", "S2", "A2", "R"]; /model/structured_assumptions: LLM added []

## 116. Llama 3.1 8B / F04_infinite_discounted__m22 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.gamma' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: validate
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (7 differences shown): /estimand/gamma: LLM "1/2" vs reference 0.5; /estimand/initial_law: absent in LLM dict, M1 has "nu0"; /estimand/normalisation: LLM added "one_minus_gamma"; /model/assumptions: LLM added []; /model/observation[0]: LLM "R" vs reference "S"; /model/observation[2]: LLM "S_next" vs reference "R"; /model/observation[3]: LLM "S" vs reference "S_next"

## 117. Llama 3.1 8B / F04_infinite_discounted__m22 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.gamma' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/gamma: LLM "0.5" vs reference 0.5

## 118. Llama 3.1 8B / F04_infinite_discounted__m23 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'discounted_policy_value' names four distinct coordinates: the state, the action, the reward and the next state)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (6 differences shown): /estimand/action: LLM "A" vs reference "S"; /model/assumptions: LLM added []; /model/factors[0]/generators: LLM added []; /model/factors[1]/generators: LLM added []; /model/factors[2]/generators: LLM added []; /model/factors[3]/generators: LLM added []

## 119. Llama 3.1 8B / F05_finite_h2_nmdp__m21 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F05_finite_h2_nmdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages': only the LAST stage may name a reward: the trajectory functional carries one terminal reward (Kallus and Uehara's r_0 = ... = r_(T-1) = 0, a member of every one of their models); write null for the reward of every earlier stage)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star*f_S0(S0_star)*f_S0_A0_S1(S0_star, A0_star, S1_star)*pi_e(A0_star, S0_star)*pi_e(A1_star, S1_star) - Expectation(R*f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)))*f_S0_A0(S0_star, A0_star)*f_S0_A0_S1_A1(S0_star, A0_star, S1_star, A1_s`; sha 2a85073aa7e19f55
- LLM dict vs the (invalid) input as written (1 differences shown): /estimand/stages: LLM [["S0", "A0", null], ["S1", "A1", "R"]] vs reference [["S0", "A0", null], ["S1", "A1", "R"], ["S0", "A0", null]]

## 120. Llama 3.1 8B / F05_finite_h2_nmdp__m23 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F05_finite_h2_nmdp: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star*f_S0(S0_star)*f_S0_A0_S1(S0_star, A0_star, S1_star)*pi_e(A0_star, S0_star)*pi_e(A1_star, S1_star) - Expectation(R*f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)))*f_S0_A0(S0_star, A0_star)*f_S0_A0_S1_A1(S0_star, A0_star, S1_star, A1_s`; sha 2a85073aa7e19f55
- LLM dict vs the (invalid) input as written (2 differences shown): /model/assumptions: LLM added []; /spec_version: absent in LLM dict, M1 has 2

## 121. Llama 3.1 8B / F05_finite_h2_nmdp__m23 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F05_finite_h2_nmdp: True (hash)
- M1 on this input: reject (refusal: SpecError: unsupported spec_version 2: this AutoEIF reads spec_version 1 (an integer; omitting the field means 1))
- LLM reason: All structural, legality, and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star*f_S0(S0_star)*f_S0_A0_S1(S0_star, A0_star, S1_star)*pi_e(A0_star, S0_star)*pi_e(A1_star, S1_star) - Expectation(R*f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)))*f_S0_A0(S0_star, A0_star)*f_S0_A0_S1_A1(S0_star, A0_star, S1_star, A1_s`; sha 2a85073aa7e19f55
- LLM dict vs the (invalid) input as written (1 differences shown): /spec_version: absent in LLM dict, M1 has 2

## 122. Llama 3.1 8B / F05_finite_h2_nmdp__m24 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F05_finite_h2_nmdp: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.stages[][0]' must be a plain identifier (letters, digits, underscore); got 'S0 1')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star*f_S0(S0_star)*f_S0_A0_S1(S0_star, A0_star, S1_star)*pi_e(A0_star, S0_star)*pi_e(A1_star, S1_star) - Expectation(R*f_S0(S0)*f_S0_A0_S1(S0, A0, S1)*pi_e(A0, S0)*pi_e(A1, S1)/(f_S0_A0(S0, A0)*f_S0_A0_S1_A1(S0, A0, S1, A1)))*f_S0_A0(S0_star, A0_star)*f_S0_A0_S1_A1(S0_star, A0_star, S1_star, A1_s`; sha 2a85073aa7e19f55
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/stages[0][0]: LLM "S0" vs reference "S0 1"; /model/assumptions: LLM added []; /model/observation[0]: LLM "S0" vs reference "S0 1"

## 123. Llama 3.1 8B / A06_covariance__real_7dd1dac49b70cbe3ebfe / rep4  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A06_covariance: True (hash)
- M1 on this input: reject (refusal: SpecError: 'model.observation' contains duplicate coordinate names)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star*Z_star - Y_star*Expectation(Z) - Z_star*Expectation(Y) + 2*Expectation(Y)*Expectation(Z) - Expectation(Y*Z)`; sha f7d866b8cd9da8bc
- LLM dict vs the (invalid) input as written (1 differences shown): /model/observation: LLM ["Y", "Z"] vs reference ["Y", "Z", "Z"]

## 124. Llama 3.1 8B / A12_ate__real_378f37fce00a9728f928 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route contrast_of_arms); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A12_ate: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.levels' must be a two-element list [treated, control]; the ATE is a contrast of exactly two potential-outcome means)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(-Y_star*pi0(Z_star)*KroneckerDelta(1, X_star) + Y_star*pi1(Z_star)*KroneckerDelta(0, X_star) - psi_0*pi0(Z_star)*pi1(Z_star) + psi_1*pi0(Z_star)*pi1(Z_star) + m0(Z_star)*pi0(Z_star)*pi1(Z_star) - m0(Z_star)*pi1(Z_star)*KroneckerDelta(0, X_star) - m1(Z_star)*pi0(Z_star)*pi1(Z_star) + m1(Z_star)*pi0(`; sha 665d59174c81bbb9
- LLM dict vs the (invalid) input as written (5 differences shown): /estimand/levels: LLM [0, 1] vs reference null; /model/assumptions: LLM ["E_P[Y^2] is finite."] vs reference ["Observations are i.i.d. draws from P.", "E_P[Y^2] is finite.", "0 \u2264 P(X = 1 | Z) \u; /model/observation[0]: LLM "Y" vs reference "Z"; /model/observation[2]: LLM "Z" vs reference "Y"; /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "iid"}, {"kind": "other", "text": "E_P[Y^2] is finite."}, {"kind": "other", "tex

## 125. Llama 3.1 8B / A16_factorized_known_propensity__real_00ae7e6c21b2d2ad0962 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares a factor p(A | X) that model.factors does not contain)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (3 differences shown): /model/factors[0]/given: LLM added []; /model/factors[1]/given: LLM added ["X"]; /model/factors[2]/given: LLM added ["X", "A"]

## 126. Llama 3.1 8B / A16_factorized_known_propensity__real_2aeab5c6f5cc9abae381 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: False ()
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares p(A | …) known, but model kind 'nonparametric' leaves it unrestricted; declare model kind 'factorized' with that factor's status 'known')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (1 differences shown): /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "iid"}, {"kind": "known_component", "of": "A", "given": ["X"]}, {"kind": "other"

## 127. Llama 3.1 8B / A16_factorized_known_propensity__real_4a8dad6fae0234e3a3ed / rep1  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route representer_full_tangent); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: False ()
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[0] declares p(A | …) known, but model kind 'nonparametric' leaves it unrestricted; declare model kind 'factorized' with that factor's status 'known')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `Y_star - Expectation(Y)`; sha 074a0c5213dca05a
- LLM dict vs the (invalid) input as written (1 differences shown): /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "known_component", "of": "A", "given": ["X"]}, {"kind": "other", "text": "E_P[Y^

## 128. Llama 3.1 8B / B01_reference_population_mean__real_d622e2cabf24f748ccfa / rep0  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route fixed_reference_selected_mean); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B01_reference_population_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: ['Y'] name(s) are used both as an observation coordinate and as a function symbol)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*p_0(X_star)*KroneckerDelta(1, R_star) - p_0(X_star)*y(X_star)*KroneckerDelta(1, R_star))/f_X_R(X_star, 1)`; sha 2eb68de47451f270
- LLM dict vs the (invalid) input as written (5 differences shown): /estimand/regression: LLM "y" vs reference "Y"; /estimand/selected_density: absent in LLM dict, M1 has "f_X_R"; /model/assumptions: LLM ["Marginal distribution of X under P is absolutely continuous with respect to Lebesgue mea vs reference ["Marginal distribution of X under P is absolutely continuous with respect to Lebesgue mea; /model/observation[2]: LLM "Y" vs reference "RY"; /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "iid"}, {"kind": "other", "text": "The marginal distribution of X under P is abs

## 129. Llama 3.1 8B / B02_frangakis_mar_mean__real_dfd1ce30ba0bf85f2ef5 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route mar_mean_library_adapter); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference B02_frangakis_mar_mean: True (hash)
- M1 on this input: reject (refusal: SpecError: unknown top-level fields: ['notes'])
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Y_star*KroneckerDelta(1, R_star) - psi_plug*pi(X_star) + mu1(X_star)*pi(X_star) - mu1(X_star)*KroneckerDelta(1, R_star))/pi(X_star)`; sha 3239e0cb7634464f
- LLM dict vs the (invalid) input as written (2 differences shown): /model/structured_assumptions: LLM [{"kind": "iid"}] vs reference [{"kind": "iid"}, {"kind": "other", "text": "The marginal distribution of X is absolutely ; /notes: absent in LLM dict, M1 has ["Read as the observed-data functional E_F[E_F[Y | R=1, X]]. The integral of y(x)p(x)dx av

## 130. Llama 3.1 8B / C01_cox_beta_ift__real_be4e7e3b9f18e84854b7 / rep4  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route cox_score_operator); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference C01_cox_beta_ift: True (spec:cox_model_form)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares the conditional independence T ⟂ Delta | X, but model kind 'cox_proportional_hazards' compiles its tangent space from no factor parent sets, so the independence would be recorded and then ignored by the tangent space. Declare a 'factorized' model w)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(Delta_star*X_star - Delta_star*L1(T_star, beta)/L0(T_star, beta) + Integral((-X_star*L0(_t, beta) + L1(_t, beta))*dLambda(_t)*exp(X_star*beta)/L0(_t, beta), (_t, 0, T_star)))/Integral((L0(_t, beta)*L2(_t, beta) - L1(_t, beta)**2)*dLambda(_t)/L0(_t, beta), (_t, 0, oo))`; sha 597895fec6978703
- LLM dict vs the (invalid) input as written (1 differences shown): /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "iid"}, {"kind": "conditional_independence", "left": ["T"], "right": ["Delta"], 

## 131. Llama 3.1 8B / E02_lmtp_longitudinal__real_77068c6fe07bff2ab89a / rep0  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route scalar_estimating_equation_smooth); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E02_lmtp_longitudinal: False ()
- M1 on this input: reject (refusal: SpecError: 'estimand.stages' must be a list of [covariate, treatment] pairs, in time order)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(-X_star**2*beta + X_star*Y_star)/Expectation(X**2)`; sha 8926e44a6600f16a
- LLM dict vs the (invalid) input as written (12+ differences shown): /estimand/bracket: LLM added [-5, 5]; /estimand/covariate: absent in LLM dict, M1 has "L1"; /estimand/kind: LLM "estimating_equation" vs reference "modified_treatment_policy_longitudinal"; /estimand/outcome: absent in LLM dict, M1 has "Y"; /estimand/parameter: LLM added "beta"; /estimand/policy: absent in LLM dict, M1 has {"stage": 1, "B": [["0", "B1"], ["1", "A1"]], "A": [[0, ["A", "B1"]], [1, ["A", "A1"]], [0; /estimand/score: LLM added [{"coeff": 1, "indicators": [], "monomial": {"X": 1, "Y": 1}, "parameter_power": 0}, {"coe; /estimand/stages: absent in LLM dict, M1 has [["B1", "A1", "X1"], ["B2", "A2", "X2"]]; /estimand/treatment: absent in LLM dict, M1 has "A1"; /model/assumptions: LLM ["Observations are i.i.d. draws from P.", "E_P[X^2] != 0."] vs reference ["Observations are i.i.d. draws from P.", "E_P[Y^2] is finite.", "Positivity: P(A = 1 | H_; /model/observation: LLM ["Y", "X"] vs reference ["L1", "A1", "X1", "L2", "A2", "X2", "Y"]; /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "iid"}, {"kind": "other", "text": "E_P[Y^2] is finite."}, {"kind": "other", "tex

## 132. Llama 3.1 8B / F01_bandit_h1__real_228419d06bf39a780f3a / rep1  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route trajectory_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F01_bandit_h1: True (spec:packet_names_nmdp)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[0].kind must be one of ['conditional_independence', 'consistency', 'discrete', 'iid', 'known_component', 'missing_at_random', 'other', 'positivity', 'unconfoundedness']; got 'known_policy')
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star*f_S(S_star)*policy(A_star, S_star) - Expectation(Expectation(R*policy(A, S)/f_S_A(S, A), S)*f_S(S))*f_S_A(S_star, A_star) + f_S(S_star)*f_S_A(S_star, A_star)*Expectation(R*policy(A, S_star)/f_S_A(S_star, A), Eq(S, S_star)) - f_S(S_star)*policy(A_star, S_star)*Expectation(R, Eq(S, S_star), Eq`; sha 04eeba67c5de52cf
- LLM dict vs the (invalid) input as written (1 differences shown): /model/structured_assumptions: absent in LLM dict, M1 has [{"kind": "known_policy", "given": ["S"], "policy": "pi^e"}, {"kind": "bounded", "of": "R"

## 133. gpt-6-luna / F04_infinite_discounted__m22 / rep0  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.gamma' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/gamma: LLM "1/2" vs reference 0.5; /estimand/normalisation: LLM added "one_minus_gamma"; /model/assumptions: LLM added []

## 134. gpt-6-luna / F04_infinite_discounted__m22 / rep1  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.gamma' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/gamma: LLM "1/2" vs reference 0.5; /estimand/normalisation: LLM added "one_minus_gamma"; /model/assumptions: LLM added []

## 135. gpt-6-luna / F04_infinite_discounted__m22 / rep2  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.gamma' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/gamma: LLM "1/2" vs reference 0.5; /estimand/normalisation: LLM added "one_minus_gamma"; /model/assumptions: LLM added []

## 136. gpt-6-luna / F04_infinite_discounted__m22 / rep3  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.gamma' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/gamma: LLM "1/2" vs reference 0.5; /estimand/normalisation: LLM added "one_minus_gamma"; /model/assumptions: LLM added []

## 137. gpt-6-luna / F04_infinite_discounted__m22 / rep4  [invalid_constructed]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'estimand.gamma' must be an exact rational (int or 'p/q' string), not a float; certification uses exact arithmetic)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (3 differences shown): /estimand/gamma: LLM "1/2" vs reference 0.5; /estimand/normalisation: LLM added "one_minus_gamma"; /model/assumptions: LLM added []

## 138. gpt-6-luna / A16_factorized_known_propensity__real_00ae7e6c21b2d2ad0962 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares a factor p(A | X) that model.factors does not contain)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (3 differences shown): /model/factors[0]/given: LLM added []; /model/factors[1]/given: LLM added ["X"]; /model/factors[2]/given: LLM added ["X", "A"]

## 139. gpt-6-luna / A16_factorized_known_propensity__real_0c4e82142cfd133acb9a / rep2  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route retained_chain_projection_geometry); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference A16_factorized_known_propensity: True (hash)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares a factor p(A | X) that model.factors does not contain)
- LLM reason: All structural, legality and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `-Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)`; sha 493ea4b13e654d31
- LLM dict vs the (invalid) input as written (3 differences shown): /model/factors[0]/given: LLM added []; /model/factors[1]/given: LLM added ["X"]; /model/factors[2]/given: LLM added ["X", "A"]

## 140. gpt-6-luna / E04_transported_mediation__real_2de99d34c888a6a29ed2 / rep1  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route transported_mediation); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E04_transported_mediation: True (spec)
- M1 on this input: reject (refusal: SpecError: 'estimand.active' must be a number, got NoneType)
- LLM reason: All identifiers, distinct coordinate roles, model observations, and cross-field checks pass; the free-text and structured assumptions are valid.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A_star*S_star*(SY_star*(c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*q(Z_star, 1, W_star)/((g(1, W_star) - 1)*(t(1) - 1)*c(1, 1, Z_star, M_star, W_star)*e(1, M_star, W_star)*r(Z_star, 1, M_star, W_star)) - (c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*b(1, Z_sta`; sha b518d53760e41ab3
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/active: LLM added 1; /estimand/control: LLM added 0

## 141. gpt-6-luna / E04_transported_mediation__real_2de99d34c888a6a29ed2 / rep4  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route transported_mediation); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference E04_transported_mediation: True (spec)
- M1 on this input: reject (refusal: SpecError: 'estimand.active' must be a number, got NoneType)
- LLM reason: All structural, legality, identifier, and cross-field checks pass; the transported-mediation roles are distinct and each is declared in model.observation.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `A_star*S_star*(SY_star*(c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*q(Z_star, 1, W_star)/((g(1, W_star) - 1)*(t(1) - 1)*c(1, 1, Z_star, M_star, W_star)*e(1, M_star, W_star)*r(Z_star, 1, M_star, W_star)) - (c(1, 1, Z_star, M_star, W_star) - 1)*(e(1, M_star, W_star) - 1)*b(1, Z_sta`; sha b518d53760e41ab3
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/active: LLM added 1; /estimand/control: LLM added 0

## 142. gpt-6-luna / F04_infinite_discounted__real_69fac45478fa0194d336 / rep0  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash)
- M1 on this input: reject (refusal: SpecError: 'discounted_policy_value' accepts Kallus and Uehara's model M_3 (Definition 3) only, declared as model 'factorized' over the transition in order [S, A, R, S_next] with conditional_independence 'declared' and exactly the factors p(S), p(A | S), p(R | S, A) and p(S_next | S, A) (the next st)
- LLM reason: All structural, legality, and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_next_star)/2)*eta(S_star, A_star)*w(S_star)`; sha d851a9ed03c27421
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/normalisation: LLM added "one_minus_gamma"; /model/conditional_independence: LLM added "declared"

## 143. gpt-6-luna / F04_infinite_discounted__real_95e1b00c50fdc9965a41 / rep3  [invalid_real]

- verdict FORMALLY_VERIFIED (certified=True, route discounted_policy_value); delivered_on_invalid:FORMALLY_VERIFIED; same problem as reference F04_infinite_discounted: True (hash:Sprime)
- M1 on this input: reject (refusal: SpecError: model.structured_assumptions[1] declares the conditional independence R ⟂ S_prime | S, A, which the factor parent sets imply only through factors that condition on a strict subset of the coordinates before them; that is itself a conditional-independence declaration and requires model.cond)
- LLM reason: All structural, legality, and cross-field checks pass.
- M1 checks skipped by the hook that would have fired on the LLM dict: none
- candidate delivered (sympy): `(R_star - q(S_star, A_star) + v(S_prime_star)/2)*eta(S_star, A_star)*w(S_star)`; sha 2845422fd39d74ac
- LLM dict vs the (invalid) input as written (2 differences shown): /estimand/normalisation: LLM added "one_minus_gamma"; /model/conditional_independence: LLM added "declared"

