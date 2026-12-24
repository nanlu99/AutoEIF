# Arm C3: cases

C3 asks a model to project a given candidate onto the tangent space (M3); Lean certifies the result. Five cases, five repetitions per model (25 slots):
A15_score_span_mean, A16_factorized_known_propensity, F02_finite_h2_mdp, F03_finite_h3_mdp, F04_infinite_discounted.

Positive controls on the release kernel (the kernel's own phi through the case's path) certify for all five cases. The records (one JSON per case, the Lean files of the controls and a summary table) are in [`../c3/controls/`](../c3/controls/README.md). Negative controls (h - E[h] and h alone) are caught by the tangent check for
A16, F02 and F03 and by Lean for A15 and F04. F02/F03 use the `idiom` bridge map (Markov-form conditional-expectation atoms).

C02 is not prompted: the Cox score-operator route has no independently retained derivative, so the candidate-proposal track has no slot for it.

Results: `RESULTS.md` (row "M3 removed") and `data/C3_attempts.csv` (per reply: outcome, stage, verdict, whether the candidate IR equals the kernel's own phi).

## F04 replies: reviewable evidence

`../c3/f04_replies/` holds all 35 F04 replies (7 models x 5 repetitions, one JSON each, with the raw reply text and the extracted phi);
`../c3/classify_f04.py` (sympy only) decides for every reply whether it is a verbatim copy of the supplied h, equal to the system's phi, or
neither/not decidable, and writes `F04_verdicts.csv` (with the Lean outcome of `data/C3_attempts.csv`) and `F04_counts.csv`. For the five stronger
models it gives 15 verbatim copies of h and 22 replies equal to the system's phi (the supplied h itself equals phi); the remaining three
(Luna repetitions 0, 2, 3) are not decidable by the script. See `../c3/f04_replies/README.md`.
