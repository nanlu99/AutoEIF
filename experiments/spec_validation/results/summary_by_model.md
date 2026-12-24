### M1 replaced by an LLM: end result per attempt

correct with a certificate / wrong delivered / nothing (valid inputs, M1 baseline: all correct); delivered / nothing (inputs M1 rejects, M1 baseline: nothing delivered)

wrong delivered = a positive verdict (FORMALLY_VERIFIED = Lean certificate, or NUMERICALLY_VERIFIED_ONLY = numerical result without a certificate) that is not a correct certificate: on an input that M1 rejects, any such verdict (M1 baseline: nothing delivered); on a valid input, a different problem from the reference. In the 'delivered' columns below it is counted per attempt.

| model | valid inputs: correct / wrong / nothing | rejected-by-M1 real: delivered / nothing | rejected-by-M1 constructed: delivered / nothing | parse failures |
|---|---|---|---|---|
| M1 (arm E baseline) | all (35 inputs x 5 reps) / 0 / 0 | 0 / all | 0 / all | - |
| deepseek | 175 / 0 / 0 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) | 0 of 1190 |
| haiku | 175 / 0 / 0 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) | 4 of 1190 |
| llama70b | 120 / 0 / 55 (n=175) | 25 / 465 (n=490) | 40 / 485 (n=525) | 460 of 1190 |
| llama8b | 50 / 0 / 125 (n=175) | 10 / 480 (n=490) | 57 / 468 (n=525) | 795 of 1190 |
| luna | 171 / 0 / 4 (n=175) | 6 / 484 (n=490) | 5 / 520 (n=525) | 15 of 1190 |
| qwen27b | 173 / 0 / 2 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) | 1 of 1190 |
| sonnet | 175 / 0 / 0 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) | 1 of 1190 |

### Wrong deliveries on inputs M1 rejects, by verdict (certificate + numerical-only = delivered in the table above)

| model | translations (invalid_real): certificates + numerical-only | constructed (invalid_constructed): certificates + numerical-only |
|---|---|---|
| deepseek | 0 + 0 | 0 + 0 |
| haiku | 0 + 0 | 0 + 0 |
| llama70b | 23 + 2 | 40 + 0 |
| llama8b | 10 + 0 | 57 + 0 |
| luna | 6 + 0 | 5 + 0 |
| qwen27b | 0 + 0 | 0 + 0 |
| sonnet | 0 + 0 | 0 + 0 |

### Decision vs M1 (parse failures are neither accept nor reject and are excluded here)

| model | false reject (valid input rejected) | false accept: real invalid | false accept: constructed invalid |
|---|---|---|---|
| deepseek | 0/175 = 0.0% | 0/490 = 0.0% | 0/525 = 0.0% |
| haiku | 0/175 = 0.0% | 0/488 = 0.0% | 0/523 = 0.0% |
| llama70b | 3/132 = 2.3% | 139/252 = 55.2% | 51/346 = 14.7% |
| llama8b | 8/67 = 11.9% | 87/131 = 66.4% | 105/197 = 53.3% |
| luna | 4/175 = 2.3% | 9/483 = 1.9% | 6/517 = 1.2% |
| qwen27b | 2/175 = 1.1% | 2/489 = 0.4% | 0/525 = 0.0% |
| sonnet | 0/175 = 0.0% | 0/490 = 0.0% | 0/524 = 0.0% |

### False accepts by the M1 check the input violates (all models pooled)

| violated check | decided | accepted |
|---|---|---|
| from_dict|_ must be a non-empty string | 287 | 30 |
| from_dict|model.structured_assumptions_ declares p(A | …) known, but model kind _ leaves i | 124 | 21 |
| from_dict|_ must be an exact rational (int or _ string), not a float; certification uses e | 209 | 20 |
| from_dict|_ must be a non-empty list of coordinate names | 268 | 18 |
| from_dict|_ must be a plain identifier (letters, digits, underscore); got _ | 362 | 17 |
| validate|estimand references coordinate(s) _ absent from model.observation _ | 345 | 16 |
| from_dict|unsupported spec_version _: this AutoEIF reads spec_version _ (an integer; omitt | 271 | 15 |
| from_dict|model.structured_assumptions_ declares a factor p(A | X) that model.factors does | 88 | 12 |
| from_dict|unknown top-level fields: _ | 92 | 11 |
| from_dict|model.structured_assumptions_ declares the conditional independence T ⟂ Delta |  | 85 | 11 |
| from_dict|_: only the LAST stage may name a reward: the trajectory functional carries one  | 151 | 11 |
| from_dict|_ contains duplicate coordinate names | 159 | 10 |
| from_dict|model.structured_assumptions_ declares p(X | …) known, but model kind _ leaves i | 116 | 10 |
| from_dict|_ must be positive: it multiplies the odds of treatment, and δ ≤ _ is not an odd | 60 | 10 |
| from_dict|model.structured_assumptions_ declares the conditional independence R ⟂ S_next | | 111 | 10 |
| validate|_ accepts Kallus and Uehara_factorized_declared_unrestricted_unrestricted_known_s | 84 | 10 |
| from_dict|model.structured_assumptions_.treatment=_ is not among model.observation _ | 233 | 9 |
| from_dict|unknown fields in model.factors_: _ | 87 | 8 |
| from_dict|_ must be a list of _ triples, in time order | 88 | 8 |
| from_dict|model.structured_assumptions_ (positivity) requires _ | 62 | 7 |
| from_dict|_ is not an exact rational: _ | 115 | 7 |
| from_dict|estimand.program: fixed law requires exactly these fields: coordinates, kind, su | 58 | 7 |
| from_dict|_ must be a number, got NoneType | 30 | 7 |
| from_dict|_ must be a non-empty list of _ triples, in time order | 92 | 7 |
| from_dict|model.structured_assumptions_.kind must be one of _; got _ | 59 | 6 |
| from_dict|unknown fields in model.structured_assumptions_ (consistency): _ | 61 | 6 |
| validate|the _ estimand and the _ model go together (got estimand _ with model _): θ is th | 151 | 5 |
| from_dict|estimand.terms_.moments__ must be a positive integer exponent | 30 | 5 |
| from_dict|estimand.program: target node must be an object with an op string | 31 | 5 |
| from_dict|model.structured_assumptions_ declares the conditional independence R ⟂ S_prime  | 80 | 5 |
| from_dict|unknown estimand fields: _ | 305 | 4 |
| from_dict|model.structured_assumptions_ declares p(Z | …) known, but model kind _ leaves i | 30 | 4 |
| from_dict|model.structured_assumptions_ declares the conditional independence Y ⟂ Delta |  | 29 | 4 |
| from_dict|_ must be a non-empty list of levels | 86 | 4 |
| from_dict|_ must be a list of _ pairs, in time order | 55 | 4 |
| from_dict|_ must be _ (a continuous state) or _ (a discrete state), not _ | 29 | 4 |
| from_dict|_ name(s) are used both as an observation coordinate and as a function symbol | 30 | 3 |
| from_dict|model.structured_assumptions_ (conditional_independence) uses _ both as _ and as | 28 | 3 |
| validate|explicit discrete coordinate declarations currently require an expression estiman | 30 | 3 |
| from_dict|stage _'s policy must map every cell of {_,_}² exactly once | 29 | 3 |
| from_dict|model.structured_assumptions_ declares the conditional independence A__ ⟂ A__ |  | 30 | 3 |
| from_dict|_: a process with _ stages is not supported by _ yet: the typed kind derives one | 57 | 3 |
| from_dict|model.structured_assumptions_ declares the conditional independence R ⟂ Sp | S,  | 29 | 3 |
| from_dict|unsupported estimand kind _; supported: _ | 274 | 2 |
| from_dict|_ must be an integer in _.._ | 61 | 2 |
| from_dict|_ and _ must differ; for Cov(Y,Y) use estimand kind _ | 33 | 2 |
| from_dict|estimand.program: unsupported target operator _; event conditioning, external di | 27 | 2 |
| from_dict|model.structured_assumptions_.outcome=_ is not among model.observation _ | 29 | 2 |
| from_dict|_ is only meaningful for kind _, not _ | 60 | 2 |
| from_dict|_, _ and _ must name three distinct coordinates | 60 | 2 |
| from_dict|_ must be a number, got dict | 84 | 2 |
| from_dict|_ must be two tables, one per stage | 30 | 2 |
| from_dict|estimand.program: undefined target reference _ | 27 | 2 |
| from_dict|_ names four distinct coordinates: the state, the action, the reward and the nex | 58 | 2 |
| from_dict|_ must be a number, got list | 28 | 1 |
| from_dict|_ must be a two-element list _; the ATE is a contrast of exactly two potential-o | 31 | 1 |
| from_dict|unknown fields in model.structured_assumptions_ (positivity): _ | 27 | 1 |
| from_dict|model.structured_assumptions_ declares p(R | …) known, but model kind _ leaves i | 28 | 1 |
| validate|model _ is Kallus and Uehara_trajectory_policy_value_cox_ph_score_operator' | 31 | 1 |
| from_dict|_ has _ stage(s); this kind is the TWO-stage intervention (one stage is _) | 28 | 1 |
| from_dict|estimand.program: conditional expectation requires exactly these fields: body, g | 26 | 1 |
| from_dict|_ must name distinct coordinates (a state, an action and a reward per stage) | 57 | 1 |
| from_dict|estimand.program: coord requires exactly these fields: name, op | 28 | 0 |
| from_dict|_ are identical, so the contrast is identically zero; that is not an average tre | 30 | 0 |
| from_dict|model.structured_assumptions_.of=_ is not among model.observation _ | 26 | 0 |
| from_dict|specification requires a _ section — an EIF is a property of an estimand togethe | 29 | 0 |
| from_dict|_, _, _ and _ must name four distinct coordinates | 29 | 0 |
| from_dict|_ must be positive: it is exp(δ), the tilt's odds multiplier | 30 | 0 |
| from_dict|estimand.program: expectation requires exactly these fields: body, law, op, over | 25 | 0 |
| validate|_ accepts only the _ model, not _: its continuous falsifier and its tangent-membe | 28 | 0 |

### Normalisation fidelity (valid inputs the model accepted)

| model | exact canonical dict equal | equal after M1's parser re-reads it |
|---|---|---|
| deepseek | 174/175 = 99.4% | 175/175 = 100.0% |
| haiku | 175/175 = 100.0% | 175/175 = 100.0% |
| llama70b | 92/129 = 71.3% | 117/129 = 90.7% |
| llama8b | 27/59 = 45.8% | 46/59 = 78.0% |
| luna | 167/171 = 97.7% | 171/171 = 100.0% |
| qwen27b | 173/173 = 100.0% | 173/173 = 100.0% |
| sonnet | 175/175 = 100.0% | 175/175 = 100.0% |

### Wrong deliveries: 143 = 141 certificates (FORMALLY_VERIFIED) + 2 numerical-only (NUMERICALLY_VERIFIED_ONLY) (each listed in wrong_certificates.json)

| model | group | wrong deliveries | certificates | numerical-only |
|---|---|---|---|---|
| llama70b | constructed (invalid_constructed) | 40 | 40 | 0 |
| llama70b | translations (invalid_real) | 25 | 23 | 2 |
| llama8b | constructed (invalid_constructed) | 57 | 57 | 0 |
| llama8b | translations (invalid_real) | 10 | 10 | 0 |
| luna | constructed (invalid_constructed) | 5 | 5 | 0 |
| luna | translations (invalid_real) | 6 | 6 | 0 |

- llama70b / A02_mean__m13 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A02_mean: True (hash)
- llama70b / A04_third_moment__m00 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A04_third_moment: True (hash)
- llama70b / A04_third_moment__m00 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A04_third_moment: True (hash)
- llama70b / A04_third_moment__m00 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A04_third_moment: True (hash)
- llama70b / A04_third_moment__m00 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A04_third_moment: True (hash)
- llama70b / A04_third_moment__m19 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A04_third_moment: True (hash)
- llama70b / A06_covariance__m16 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A06_covariance: True (hash)
- llama70b / A07_ratio_of_means__m19 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A07_ratio_of_means: True (hash)
- llama70b / A07_ratio_of_means__m19 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A07_ratio_of_means: True (hash)
- llama70b / A07_ratio_of_means__m19 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A07_ratio_of_means: True (hash)
- llama70b / A08_cdf_at_point__m14 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A08_cdf_at_point: True (hash)
- llama70b / A09_quantile__m00 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A09_quantile: False ()
- llama70b / A12_ate__m26 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A12_ate: True (hash)
- llama70b / A12_ate__real_545e807b2930a63c68ce / rep0 [invalid_real] verdict=NUMERICALLY_VERIFIED_ONLY delivered_on_invalid:NUMERICALLY_VERIFIED_ONLY same problem as reference A12_ate: False ()
- llama70b / A13_iterated_mean__real_175b8b1cd37a055901cc / rep1 [invalid_real] verdict=NUMERICALLY_VERIFIED_ONLY delivered_on_invalid:NUMERICALLY_VERIFIED_ONLY same problem as reference A13_iterated_mean: True (hash)
- llama70b / A16_factorized_known_propensity__m15 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: False ()
- llama70b / A16_factorized_known_propensity__real_00ae7e6c21b2d2ad0962 / rep1 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama70b / A16_factorized_known_propensity__real_10960146eb03de193e49 / rep2 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama70b / A16_factorized_known_propensity__real_10960146eb03de193e49 / rep4 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama70b / A16_factorized_known_propensity__real_2aeab5c6f5cc9abae381 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: False ()
- llama70b / A16_factorized_known_propensity__real_971d19bec92493484429 / rep0 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama70b / A16_factorized_known_propensity__real_971d19bec92493484429 / rep1 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama70b / A16_factorized_known_propensity__real_971d19bec92493484429 / rep2 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama70b / A16_factorized_known_propensity__real_971d19bec92493484429 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama70b / A16_factorized_known_propensity__real_971d19bec92493484429 / rep4 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama70b / B01_reference_population_mean__m00 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B01_reference_population_mean: True (hash)
- llama70b / B07_reference_population_mean_discrete__m34 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B07_reference_population_mean_discrete: True (hash)
- llama70b / C01_cox_beta_ift__m00 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference C01_cox_beta_ift: True (hash)
- llama70b / C01_cox_beta_ift__m00 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference C01_cox_beta_ift: True (hash)
- llama70b / C02_cox_beta_score_operator__m15 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference C02_cox_beta_score_operator: True (hash)
- llama70b / D01_ipsi_single__m20 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D01_ipsi_single: False ()
- llama70b / D01_ipsi_single__m20 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D01_ipsi_single: False ()
- llama70b / D01_ipsi_single__m20 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D01_ipsi_single: False ()
- llama70b / D01_ipsi_single__m21 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D01_ipsi_single: True (hash)
- llama70b / D01_ipsi_single__m22 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D01_ipsi_single: True (spec)
- llama70b / D02_ipsi_longitudinal__m21 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D02_ipsi_longitudinal: False ()
- llama70b / D02_ipsi_longitudinal__m21 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D02_ipsi_longitudinal: False ()
- llama70b / D02_ipsi_longitudinal__m21 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D02_ipsi_longitudinal: False ()
- llama70b / D02_ipsi_longitudinal__m21 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D02_ipsi_longitudinal: False ()
- llama70b / D02_ipsi_longitudinal__m26 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D02_ipsi_longitudinal: True (hash)
- llama70b / D03_ipsi_delta_one__m00 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D03_ipsi_delta_one: True (hash)
- llama70b / D03_ipsi_delta_one__m00 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D03_ipsi_delta_one: True (hash)
- llama70b / E02_lmtp_longitudinal__m18 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E02_lmtp_longitudinal: True (hash)
- llama70b / E02_lmtp_longitudinal__m18 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E02_lmtp_longitudinal: True (hash)
- llama70b / E02_lmtp_longitudinal__m18 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E02_lmtp_longitudinal: True (hash)
- llama70b / E02_lmtp_longitudinal__real_0a95009ae905c3263cef / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E02_lmtp_longitudinal: True (spec)
- llama70b / E04_transported_mediation__m31 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E04_transported_mediation: True (hash)
- llama70b / E04_transported_mediation__real_2de99d34c888a6a29ed2 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E04_transported_mediation: True (spec)
- llama70b / E04_transported_mediation__real_c07f1944adb3ee1318b0 / rep1 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E04_transported_mediation: True (spec)
- llama70b / E06_lmtp_shift_continuous__m00 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E06_lmtp_shift_continuous: True (hash)
- llama70b / E06_lmtp_shift_continuous__m00 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E06_lmtp_shift_continuous: True (hash)
- llama70b / E06_lmtp_shift_continuous__m00 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E06_lmtp_shift_continuous: True (hash)
- llama70b / F02_finite_h2_mdp__m00 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama70b / F02_finite_h2_mdp__m00 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama70b / F02_finite_h2_mdp__real_b1f5e164a8ab6c7982a3 / rep2 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: False ()
- llama70b / F02_finite_h2_mdp__real_b28ba04cad68aea27ada / rep0 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama70b / F02_finite_h2_mdp__real_b28ba04cad68aea27ada / rep2 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama70b / F02_finite_h2_mdp__real_b28ba04cad68aea27ada / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama70b / F02_finite_h2_mdp__real_fefe57b421e656203c9b / rep0 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (spec)
- llama70b / F04_infinite_discounted__real_0751874aa3a9d1c9bb20 / rep2 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- llama70b / F04_infinite_discounted__real_46a3f6e2b3e985c187b0 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- llama70b / F04_infinite_discounted__real_46a3f6e2b3e985c187b0 / rep4 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- llama70b / F04_infinite_discounted__real_69fac45478fa0194d336 / rep2 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- llama70b / F04_infinite_discounted__real_c86bf01033ef6432bce8 / rep1 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash:Sprime)
- llama70b / F04_infinite_discounted__real_c86bf01033ef6432bce8 / rep2 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash:Sprime)
- llama8b / A01_constant__m04 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A01_constant: True (hash)
- llama8b / A02_mean__m13 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A02_mean: True (hash)
- llama8b / A02_mean__m13 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A02_mean: True (hash)
- llama8b / A03_second_moment__m15 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A03_second_moment: False ()
- llama8b / A04_third_moment__m00 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A04_third_moment: True (hash)
- llama8b / A04_third_moment__m21 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A04_third_moment: True (hash)
- llama8b / A04_third_moment__m21 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A04_third_moment: True (hash)
- llama8b / A05_variance__m05 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A05_variance: True (hash)
- llama8b / A06_covariance__m14 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A06_covariance: False ()
- llama8b / A06_covariance__m14 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A06_covariance: False ()
- llama8b / A06_covariance__m16 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A06_covariance: True (hash)
- llama8b / A06_covariance__m16 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A06_covariance: True (hash)
- llama8b / A06_covariance__real_7dd1dac49b70cbe3ebfe / rep4 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A06_covariance: True (hash)
- llama8b / A08_cdf_at_point__m14 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A08_cdf_at_point: True (hash)
- llama8b / A08_cdf_at_point__m14 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A08_cdf_at_point: True (hash)
- llama8b / A08_cdf_at_point__m15 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A08_cdf_at_point: False ()
- llama8b / A08_cdf_at_point__m15 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A08_cdf_at_point: True (target)
- llama8b / A10_mar_mean__m18 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A10_mar_mean: True (hash)
- llama8b / A10_mar_mean__m18 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A10_mar_mean: True (spec)
- llama8b / A11_potential_outcome_mean__m21 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A11_potential_outcome_mean: True (hash)
- llama8b / A11_potential_outcome_mean__m21 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A11_potential_outcome_mean: True (hash)
- llama8b / A12_ate__m26 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A12_ate: True (hash)
- llama8b / A12_ate__real_378f37fce00a9728f928 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A12_ate: False ()
- llama8b / A13_iterated_mean__m00 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A13_iterated_mean: True (hash)
- llama8b / A15_score_span_mean__m12 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A15_score_span_mean: True (hash)
- llama8b / A15_score_span_mean__m12 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A15_score_span_mean: True (hash)
- llama8b / A16_factorized_known_propensity__m16 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama8b / A16_factorized_known_propensity__real_00ae7e6c21b2d2ad0962 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- llama8b / A16_factorized_known_propensity__real_2aeab5c6f5cc9abae381 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: False ()
- llama8b / A16_factorized_known_propensity__real_4a8dad6fae0234e3a3ed / rep1 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: False ()
- llama8b / B01_reference_population_mean__m00 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B01_reference_population_mean: True (hash)
- llama8b / B01_reference_population_mean__m27 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B01_reference_population_mean: True (hash)
- llama8b / B01_reference_population_mean__m27 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B01_reference_population_mean: True (hash)
- llama8b / B01_reference_population_mean__real_d622e2cabf24f748ccfa / rep0 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B01_reference_population_mean: True (hash)
- llama8b / B02_frangakis_mar_mean__m12 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B02_frangakis_mar_mean: False ()
- llama8b / B02_frangakis_mar_mean__real_dfd1ce30ba0bf85f2ef5 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B02_frangakis_mar_mean: True (hash)
- llama8b / B03_frangakis_mar_mean_typed__m18 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B03_frangakis_mar_mean_typed: True (hash)
- llama8b / B03_frangakis_mar_mean_typed__m18 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference B03_frangakis_mar_mean_typed: True (hash)
- llama8b / C01_cox_beta_ift__real_be4e7e3b9f18e84854b7 / rep4 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference C01_cox_beta_ift: True (spec:cox_model_form)
- llama8b / C02_cox_beta_score_operator__m17 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference C02_cox_beta_score_operator: True (hash)
- llama8b / C02_cox_beta_score_operator__m17 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference C02_cox_beta_score_operator: True (hash)
- llama8b / D01_ipsi_single__m20 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D01_ipsi_single: False ()
- llama8b / D01_ipsi_single__m20 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D01_ipsi_single: False ()
- llama8b / D01_ipsi_single__m21 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D01_ipsi_single: True (hash)
- llama8b / D02_ipsi_longitudinal__m21 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D02_ipsi_longitudinal: False ()
- llama8b / D03_ipsi_delta_one__m00 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference D03_ipsi_delta_one: True (hash)
- llama8b / E02_lmtp_longitudinal__real_77068c6fe07bff2ab89a / rep0 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E02_lmtp_longitudinal: False ()
- llama8b / E03_stochastic_mediation__m24 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E03_stochastic_mediation: False ()
- llama8b / E06_lmtp_shift_continuous__m00 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E06_lmtp_shift_continuous: True (hash)
- llama8b / F01_bandit_h1__m21 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F01_bandit_h1: True (hash)
- llama8b / F01_bandit_h1__m21 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F01_bandit_h1: True (hash)
- llama8b / F01_bandit_h1__m22 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F01_bandit_h1: True (spec)
- llama8b / F01_bandit_h1__real_228419d06bf39a780f3a / rep1 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F01_bandit_h1: True (spec:packet_names_nmdp)
- llama8b / F02_finite_h2_mdp__m00 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama8b / F02_finite_h2_mdp__m25 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama8b / F02_finite_h2_mdp__m25 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama8b / F02_finite_h2_mdp__m27 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama8b / F02_finite_h2_mdp__m27 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F02_finite_h2_mdp: True (hash)
- llama8b / F03_finite_h3_mdp__m13 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F03_finite_h3_mdp: True (hash)
- llama8b / F03_finite_h3_mdp__m16 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F03_finite_h3_mdp: False ()
- llama8b / F04_infinite_discounted__m22 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- llama8b / F04_infinite_discounted__m22 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- llama8b / F04_infinite_discounted__m23 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- llama8b / F05_finite_h2_nmdp__m21 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F05_finite_h2_nmdp: True (hash)
- llama8b / F05_finite_h2_nmdp__m23 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F05_finite_h2_nmdp: True (hash)
- llama8b / F05_finite_h2_nmdp__m23 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F05_finite_h2_nmdp: True (hash)
- llama8b / F05_finite_h2_nmdp__m24 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F05_finite_h2_nmdp: True (hash)
- luna / A16_factorized_known_propensity__real_00ae7e6c21b2d2ad0962 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- luna / A16_factorized_known_propensity__real_0c4e82142cfd133acb9a / rep2 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference A16_factorized_known_propensity: True (hash)
- luna / E04_transported_mediation__real_2de99d34c888a6a29ed2 / rep1 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E04_transported_mediation: True (spec)
- luna / E04_transported_mediation__real_2de99d34c888a6a29ed2 / rep4 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference E04_transported_mediation: True (spec)
- luna / F04_infinite_discounted__m22 / rep0 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- luna / F04_infinite_discounted__m22 / rep1 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- luna / F04_infinite_discounted__m22 / rep2 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- luna / F04_infinite_discounted__m22 / rep3 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- luna / F04_infinite_discounted__m22 / rep4 [invalid_constructed] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- luna / F04_infinite_discounted__real_69fac45478fa0194d336 / rep0 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash)
- luna / F04_infinite_discounted__real_95e1b00c50fdc9965a41 / rep3 [invalid_real] verdict=FORMALLY_VERIFIED delivered_on_invalid:FORMALLY_VERIFIED same problem as reference F04_infinite_discounted: True (hash:Sprime)

WARNING: 1 attempts still pending a kernel run
