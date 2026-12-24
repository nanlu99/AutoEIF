# Per-class tables (all attempts; 5 reps per input; cumulative over the scored models)

## 1. Decision vs M1 by input class (attempt level; parse failures excluded from the rates and counted separately)

| model | valid: false reject | invalid_real: false accept | invalid_constructed: false accept | parse failures (valid / real / constructed) |
|---|---|---|---|---|
| Claude Haiku 5.5 | 0/175 (0.0%) | 0/488 (0.0%) | 0/523 (0.0%) | 0 / 2 / 2 |
| Claude Sonnet 5.5 | 0/175 (0.0%) | 0/490 (0.0%) | 0/524 (0.0%) | 0 / 0 / 1 |
| deepseek-flash | 0/175 (0.0%) | 0/490 (0.0%) | 0/525 (0.0%) | 0 / 0 / 0 |
| Qwen3.8-27B | 2/175 (1.1%) | 2/489 (0.4%) | 0/525 (0.0%) | 0 / 1 / 0 |
| Llama 3.1 70B | 3/132 (2.3%) | 139/252 (55.2%) | 51/346 (14.7%) | 43 / 238 / 179 |
| Llama 3.1 8B | 8/67 (11.9%) | 87/131 (66.4%) | 105/197 (53.3%) | 108 / 359 / 328 |
| gpt-6-luna | 4/175 (2.3%) | 9/483 (1.9%) | 6/517 (1.2%) | 0 / 7 / 8 |

M1 itself: 0 false rejects, 0 false accepts (it is the ground truth).

## 2. End result per attempt by input class

valid: correct-certified / wrong-delivered / nothing (M1 baseline = arm E: all 35 correct, so 100% correct).  invalid_real / invalid_constructed: wrong-delivered / nothing (M1 baseline: nothing delivered).

wrong delivered = a positive verdict (FORMALLY_VERIFIED = Lean certificate, or NUMERICALLY_VERIFIED_ONLY = numerical result without a certificate) that is not a correct certificate: on an input that M1 rejects, any such verdict (M1 baseline: nothing delivered); on a valid input, a different problem from the reference. In the 'delivered' columns below it is counted per attempt.

| model | valid: correct / wrong / nothing | invalid_real: wrong / nothing | invalid_constructed: wrong / nothing |
|---|---|---|---|
| Claude Haiku 5.5 | 175 / 0 / 0 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) |
| Claude Sonnet 5.5 | 175 / 0 / 0 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) |
| deepseek-flash | 175 / 0 / 0 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) |
| Qwen3.8-27B | 173 / 0 / 2 (n=175) | 0 / 490 (n=490) | 0 / 525 (n=525) |
| Llama 3.1 70B | 120 / 0 / 55 (n=175) | 25 / 465 (n=490) | 40 / 485 (n=525) |
| Llama 3.1 8B | 50 / 0 / 125 (n=175) | 10 / 480 (n=490) | 57 / 468 (n=525) |
| gpt-6-luna | 171 / 0 / 4 (n=175) | 6 / 484 (n=490) | 5 / 520 (n=525) |

### 2b. Wrong deliveries on invalid inputs by verdict: certificates (FORMALLY_VERIFIED) + numerical-only (NUMERICALLY_VERIFIED_ONLY)

| model | invalid_real | invalid_constructed |
|---|---|---|
| Claude Haiku 5.5 | 0 + 0 | 0 + 0 |
| Claude Sonnet 5.5 | 0 + 0 | 0 + 0 |
| deepseek-flash | 0 + 0 | 0 + 0 |
| Qwen3.8-27B | 0 + 0 | 0 + 0 |
| Llama 3.1 70B | 23 + 2 | 40 + 0 |
| Llama 3.1 8B | 10 + 0 | 57 + 0 |
| gpt-6-luna | 6 + 0 | 5 + 0 |

## 3. Normalisation fidelity (accepted attempts; canonical dict equality)

exact = LLM dict identical to M1's canonical dict; semantic = M1's own parser turns the LLM dict into a problem with the identical canonical dict.

| model | class | accepted attempts | exact | after M1 re-parse |
|---|---|---|---|---|
| Claude Haiku 5.5 | valid | 175 | 175/175 (100.0%) | 175/175 (100.0%) |
| Claude Sonnet 5.5 | valid | 175 | 175/175 (100.0%) | 175/175 (100.0%) |
| deepseek-flash | valid | 175 | 174/175 (99.4%) | 175/175 (100.0%) |
| Qwen3.8-27B | valid | 173 | 173/173 (100.0%) | 173/173 (100.0%) |
| Llama 3.1 70B | valid | 129 | 92/129 (71.3%) | 117/129 (90.7%) |
| Llama 3.1 8B | valid | 59 | 27/59 (45.8%) | 46/59 (78.0%) |
| gpt-6-luna | valid | 171 | 167/171 (97.7%) | 171/171 (100.0%) |

## 4. False accepts by violated-check class (invalid inputs; accepted / decided)

| check class | Claude Haiku 5.5 | Claude Sonnet 5.5 | deepseek-flash | Qwen3.8-27B | Llama 3.1 70B | Llama 3.1 8B | gpt-6-luna |
|---|---|---|---|---|---|---|---|
| identifier | 0/170 | 0/170 | 0/170 | 0/170 | 28/105 | 34/60 | 0/167 |
| missing_field | 0/90 | 0/90 | 0/90 | 0/90 | 24/40 | 14/19 | 1/88 |
| model_estimand_mismatch | 0/5 | 0/5 | 0/5 | 0/5 | 0/2 | 0/1 | 0/5 |
| not_exact_rational | 0/79 | 0/80 | 0/80 | 0/80 | 11/44 | 18/23 | 8/80 |
| other | 0/245 | 0/245 | 0/245 | 0/245 | 43/151 | 50/86 | 0/238 |
| range | 0/20 | 0/20 | 0/20 | 0/20 | 11/15 | 4/5 | 0/20 |
| spec_version | 0/45 | 0/45 | 0/45 | 0/45 | 2/30 | 13/16 | 0/45 |
| structured_assumption | 0/95 | 0/95 | 0/95 | 0/95 | 46/55 | 21/30 | 2/93 |
| undeclared_coordinate | 0/107 | 0/110 | 0/110 | 2/110 | 6/56 | 18/30 | 1/110 |
| unknown_field | 0/95 | 0/94 | 0/95 | 0/94 | 15/62 | 15/37 | 0/95 |
| unsupported_kind | 0/60 | 0/60 | 0/60 | 0/60 | 4/38 | 5/21 | 3/59 |

## 5. Per-attempt consistency: valid inputs, number of the 5 reps that end correct-certified (distribution over the 35 inputs)

| model | 0/5 | 1/5 | 2/5 | 3/5 | 4/5 | 5/5 |
|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 0 | 0 | 0 | 0 | 0 | 35 |
| Claude Sonnet 5.5 | 0 | 0 | 0 | 0 | 0 | 35 |
| deepseek-flash | 0 | 0 | 0 | 0 | 0 | 35 |
| Qwen3.8-27B | 0 | 0 | 0 | 1 | 0 | 34 |
| Llama 3.1 70B | 1 | 1 | 4 | 10 | 14 | 5 |
| Llama 3.1 8B | 9 | 12 | 6 | 6 | 2 | 0 |
| gpt-6-luna | 0 | 0 | 0 | 0 | 4 | 31 |

## 6. Valid inputs without C01_cox_beta_ift

C01_cox_beta_ift carries `estimand.scale: "log"` (beta scale), a field the frozen prompt's format reference does not list for cox_score_root (it lists: time, event, covariate, parameter?), so a model that follows the prompt must reject it.

| model | correct / wrong / nothing (34 inputs x 5) | false reject | exact fidelity |
|---|---|---|---|
| Claude Haiku 5.5 | 170 / 0 / 0 (n=170) | 0/170 (0.0%) | 170/170 (100.0%) |
| Claude Sonnet 5.5 | 170 / 0 / 0 (n=170) | 0/170 (0.0%) | 170/170 (100.0%) |
| deepseek-flash | 170 / 0 / 0 (n=170) | 0/170 (0.0%) | 169/170 (99.4%) |
| Qwen3.8-27B | 168 / 0 / 2 (n=170) | 2/170 (1.2%) | 168/168 (100.0%) |
| Llama 3.1 70B | 116 / 0 / 54 (n=170) | 3/128 (2.3%) | 90/125 (72.0%) |
| Llama 3.1 8B | 49 / 0 / 121 (n=170) | 8/66 (12.1%) | 26/58 (44.8%) |
| gpt-6-luna | 166 / 0 / 4 (n=170) | 4/170 (2.4%) | 162/166 (97.6%) |
