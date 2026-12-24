# Proof records

Records of the proof experiments. In the four fixed tasks, the statement is fixed before the proof is written and a language model supplies the proof: in the feasibility test, the statement was written by one agent and reviewed by another; in the runs through the proof-task interface, it is the statement that `autoeif proof-task emit` produces from the system's statement template for the task's kind. In the fifteen external tasks, language models formulate the statistical statements as well as supplying proofs. All provers could read files and compile Lean code. Independent checks determine acceptance. The experiment directories are `experiments/proof_tasks/` and `experiments/proof_end_to_end/`; `experiments/README.md` gives the commands that rebuild their result tables.

## Four fixed tasks

### Feasibility test

Protocol: one agent wrote each statement and a separate agent reviewed it. Sonnet 5.5 received a proof hint, references to reusable lemmas, access to the repository's Lean library and a budget of 60 compilations or eight hours, with one attempt per theorem. A separate checking script (`check.sh`, shipped as `experiments/proof_tasks/runs/<task>/feasibility/checker/check.sh`) verified the frozen statement, compilation without placeholders, axiom dependencies and kernel replay for all four cases.

| Task | Development compilations | Approximate time | Proof lines | Script result |
|---|---:|---:|---:|---|
| Incremental intervention (D01) | 6 | 1.1 hours | 357 | Passed |
| Modified policy (E01) | 6 | 45 min | 196 | Passed |
| Quantile (A09) | 7 | 35 min | 246 | Passed |
| Mean under known assignment (A16) | 4 + 2 + 3 | Total unrecorded | 582 | Passed |

For the mean under known assignment (A16), three proofs established the in-model path and derivative claim, the inclusion in the closure of bounded scores, and closedness of the declared tangent space. The respective times were under one hour, about 25 minutes and about 30 minutes. One additional compilation checked the assembled proof. The quantile review found the statement faithful. The other reviews recorded qualifications concerning the assumptions or path class.

### Runs through the proof-task interface

Two runs per task (eight in all). AutoEIF emits the frozen statement from the specification (`autoeif proof-task emit`); Sonnet 5.5 writes the proof, using development compilations, and submits it to `autoeif proof-task check`. All eight runs were accepted on the first submission. The proofs, their `check.json` files and the prover logs are in `experiments/proof_tasks/runs/`.

Each archived proof is checked against the statement that the shipped system emits: the prover-written region is placed into the current frozen statement byte for byte (`autoeif proof-task splice`) and `autoeif proof-task check` runs it with the pinned Lean. All twelve archived proofs (the eight interface runs and the four feasibility-bridged proofs) are accepted; `experiments/proof_tasks/runs/runs.csv` records the result of each, and `collect_runs.py --check` reproduces the table from the shipped files. The statement each prover was given is kept next to its proof, and `statement-diffs/` shows how it differs from the current statement.

The records report three to nine development compilations per run, without a per-run breakdown. Time spans the first to last file written, including setup, compilation and checking. Lines count the prover-written region.

| Task | Run 1 minutes | Run 1 lines | Run 2 minutes | Run 2 lines |
|---|---:|---:|---:|---:|
| Incremental intervention (D01) | 38 | 427 | 65 | 631 |
| Modified policy (E01) | 41 | 250 | 78 | 220 |
| Quantile (A09) | 63 | 247 | 114 | 289 |
| Mean under known assignment (A16) | 69 | 695 | 174 | 595 |

For the mean under known assignment (A16), the user must explicitly accept the selected class of in-model paths; the maximality of this path class is open. Provers had access to the repository, StatLean and Mathlib files. Reasoning effort was not recorded. Only Sonnet was used on these four tasks.

## Fifteen external statements and proofs

Each verifier checks a statement embedding the core certificate of the examples. All 25 shipped proof files (15 Sonnet, 10 Haiku) were recompiled with the release toolchain: all 25 compile with exit code 0, none uses `sorry` or `sorryAx`, and every printed axiom list stays within `propext`, `Classical.choice` and `Quot.sound` (503 axiom lines). The per-file record is `experiments/proof_end_to_end/VERIFICATION.csv`; `python scripts/check_llm_example.py` rechecks the shipped files statically, and with `--lean` recompiles them (see `experiments/proof_end_to_end/README.md`).

### Statement preparation

Statement writers received the core certificate and reviewed examples for the incremental intervention (D01), the quantile (A09) and the mean under known assignment (A16), with a nominal 40-compilation budget. A separate LLM reviewed the proposed statement for statistical fidelity. It judged the Cox score-operator statement (C02) faithful and the other selected statements faithful with qualifications. These judgments have no line-by-line human audit.

Sonnet supplied 14 selected statements. Opus supplied the identity-intervention statement (D03). Its drafts for five other cases (the restricted score-span mean (A15), the reference-population mean (B01), the Cox score root (C01), the Cox score operator (C02) and the longitudinal incremental intervention (D02)) were not adopted and are not shipped; the shipped statements for those cases are Sonnet's (`experiments/proof_end_to_end/README.md`, "Who wrote what"). Opus did not serve as a prover.

Counterexamples found by the provers led to two amendments of the selected statements. For the unrestricted-history value (F05), both regressions need measurability. For transported mediation (E04), the first amendment requires a measurable weighting ratio and the second a measurable source regression. The amended statements were reviewed for these points only. No second complete fidelity review was made.

### Proof outcomes by case

Each model received one initial assignment per case. The prover could consult the frozen statement, writer notes, witness material and fidelity review, including proof hints. The nominal budget was 60 compilations; some runs continued with another agent or additional time, so the completion counts describe the resulting proofs under these conditions.

Entries give **added lines / compilations / minutes**. Added lines are the difference in length between the completed file and the frozen statement. Compilations and times are agent reports and may be approximate. NR denotes an unrecorded value. Incomplete proofs have no accepted file.

| Task | Statement writer | Sonnet | Haiku |
|---|---|---:|---:|
| Restricted score-span mean (A15) | Sonnet | 194 / 2 / 35 | 233 / 5 / 55 |
| Reference-population mean (B01) | Sonnet | 510 / 11 / 50 | 715 / 17 / 60 |
| Cox score root, hazard ratio (C01) | Sonnet | 1,028 / 22 / 120 | 1,857 / 16 / 106 |
| Cox score operator (C02) | Sonnet | 2,682 / 13 / 100 | Incomplete, 5 of 6 theorems |
| Longitudinal incremental intervention (D02) | Sonnet | 1,283 / 27 / 130 | 1,711 / about 60 in continuation / 105 |
| Identity intervention (D03) | Opus | 171 / 6 / 37 | 254 / 7 / 75 |
| Longitudinal modified policy (E02) | Sonnet | 938 / 22 / 93 | 1,677 / 56 / NR |
| Stochastic mediation (E03) | Sonnet | 1,147 / 21 / 60 | 2,259 / 58–59 / 270 |
| Transported mediation (E04) | Sonnet, amended after the proof stage | 3,784 / 63 / NR | Incomplete |
| Continuous shift (E06) | Sonnet | 738 / 12 / 58 | 719 / 7 / 60 |
| Stochastic dose response (E08) | Sonnet | 697 / 11 / 40 | 1,431 / 33 / 135 |
| Two-step Markov value (F02) | Sonnet | 1,163 / 33 / 105 | Incomplete |
| Three-step Markov value (F03) | Sonnet | 1,363 / 28 / 80 | Incomplete |
| Discounted policy value (F04) | Sonnet | 2,861 / 53 / 150 | Incomplete |
| Unrestricted-history value (F05) | Sonnet, amended after the proof stage | 1,408 / 24 / 90 | 1,308 / 31 / 120 |
| Completed | | 15 of 15 | 10 of 15 |

Notes to the table: Haiku stopped early on several tasks when it judged further progress infeasible. Continuation agents finished the longitudinal incremental intervention (D02), longitudinal modified policy (E02) and stochastic mediation (E03) proofs. Sonnet's unrestricted-history (F05) proof reuses Haiku lemmas. Its transported-mediation (E04) proof used two agents and an extended deadline. The final files contain 830 to 13,099 lines including the statement, embedded certificates and supporting declarations.

The Cox score root (C01) concerns the hazard ratio $e^\beta$ in this experiment; the system benchmark evaluates the coefficient $\beta$. The identity intervention (D03) uses $\delta=1$. The Cox score operator (C02) specifies its functional on score generators.

### Independent acceptance checks

The verifier compares the file byte for byte with the frozen statement outside proof bodies and a marked auxiliary-lemma block, while allowing appended imports and axiom inspection. It rejects `sorry`, `admit`, `axiom`, `native_decide`, `implemented_by`, `unsafe`, `opaque`, `macro`, `syntax`, `elab`, `notation`, `open private` and `set_option` except for heartbeat and recursion-depth limits. Each accepted proof passed fresh compilation with no `sorry` or `sorryAx`. The only permitted axiom dependencies were `propext`, `Classical.choice` and `Quot.sound`.
