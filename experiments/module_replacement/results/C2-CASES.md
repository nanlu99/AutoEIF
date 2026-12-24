# Arm C2: cases and exclusions

C2 asks a model to write the derivative component h from the typed specification; the kernel's own h is injected through a hook and compared with the model's.
35 frozen prompts exist (C01 uses the same template as the others). 33 are scored.

Excluded for all models (the positive control failed, decided before any reply was scored):

* **C02_cox_beta_score_operator**: the case has no retained compiled derivative to inject (the Cox score-operator route has a template-defined derivative).
* **F04_infinite_discounted**: the kernel's own h, injected, does not reproduce the kernel's verdict on this route (`FORMAL_PROOF_FAILED` instead of the certificate of arm E).

**C01_cox_beta_ift** (typed `cox_score_root`, scale `log`). The kernel's own h injected through the hook certifies
(`FORMALLY_VERIFIED`, compiled-derivative basis, default and end-to-end mode); all models score 0 correct / 0 wrong / 5 nothing on C01 (Llama 3.1 70B included: 4 invalid replies, 1 parsed and failed the numerical layer).
Typical non-certified h (Sonnet, Qwen, Haiku): `(Delta*(X - S1/S0) + kappa) / E[Delta*(S2/S0 - (S1/S0)^2)]`, which is the kernel's h with numerator and denominator both negated; it passes the
numerical layer, then the template comparison answers "not shown equal" and the Lean certificate fails. This is the "correct h rejected" artefact class seen in other cases; it is scored as nothing.
The C01 slots are scored on the release `src/`.

The frozen case inputs (specification, alphabet, kernel facts) are in `data/c2/`; the exclusion reasons as data are in `data/c2/excluded_cases.json`.

## Controls

The deterministic controls of arm C2 (208 incorrect-derivative controls = 107 + 35 + 62 + 4, none certified in either proof setting; the centring
fallback, 9 of 32 problems pass; the positive control) are archived as CSV with the raw run records in `../c2/controls/`; `controls_table.py` there
rebuilds the counts from the CSV only. Two sets of control records (run 1 and a run on the release `src/`) are kept side by side, see `../c2/controls/README.md`.
