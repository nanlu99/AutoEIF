# Worked examples: matrix means and adaptive sampling

| Example | Request | Driver | Values checked |
|---|---|---|---|
| Rank-one 2x2 Gaussian matrix mean, `psi(M) = tr(M M^T) + M_11^2/M_22` at `M = [[1,2],[3,6]]` | `matrix_request.json` | `run_matrix_example.py` | psi = 301/6; EIF coefficients -355/108, 1471/216, 2551/324, 7151/648; the eight Gaussian-moment checks; finite differences along three rank-preserving directions |
| Two-round adaptive experiment, one context, two actions, two outcomes, target `psi_1^2/psi_2` | `adaptive_request.json` | `run_adaptive_example.py` | psi_1 = 1/3, psi_2 = 3/4, target 4/27, chain partials 8/9 and -16/81; 16 history values; both score equations exact |

Each driver recomputes the values with `fractions` only, runs AutoEIF on the
request, compares both with the stated values, prints the target and the EIF
values, and exits non-zero (`RESULT: FAIL`) on any difference.

```bash
python examples/matrix_and_adaptive/run_matrix_example.py   --out-dir OUT/matrix            # no Lean
python examples/matrix_and_adaptive/run_adaptive_example.py --out-dir OUT/adaptive          # no Lean
python examples/matrix_and_adaptive/run_matrix_example.py   --out-dir OUT/matrix   --lean   # + conditional Lean certificate
python examples/matrix_and_adaptive/run_adaptive_example.py --out-dir OUT/adaptive --lean   # (pinned Lean environment, 2 to 8 min each)
python -m pytest -q tests/test_matrix_and_adaptive_examples.py                      # no Lean needed
```

## Inputs

* `matrix_request.json` (sha256 `38d822a838e764fa44eb7eeec97ae3d63b4f623d35470a02dd1834878082d836`):
  family `lowrank_gaussian`; fully observed 2x2 matrix of exact rank 1; known
  covariance of the row-wise vectorization with diagonal 2 and off-diagonal 1;
  the estimand above as a typed program.
* `adaptive_request.json` (sha256 `94d938568086cf3094e883df1e584bd4c071c49e954e9a466703abd34aba78c6`): family
  `predictable_functional`; context level 0, action levels 2 and 5, outcome
  levels -1 and 2, horizon 2 (16 histories); known assignment: round 1 uniform,
  round 2 (3/4, 1/4) after outcome -1 and (1/4, 3/4) after outcome 2; target
  policies eta_1 = (2/3, 1/3), eta_2 = (1/4, 3/4); evaluation law with cell
  masses 1/3, 1/6, 1/6, 1/3 on (a,y) = (2,-1), (2,2), (5,-1), (5,2), so
  E[y|a=2] = 0, E[y|a=5] = 1.

## Archived outputs (`outputs/`, hashes in `outputs/SHA256SUMS.txt`)

| Directory | Command | Result |
|---|---|---|
| `numerical_only/{matrix,adaptive}/` | drivers without `--lean` | `RESULT: PASS`; status `NUMERICALLY_VERIFIED_ONLY`, formal `SKIPPED`; `stdout.txt`, `*_summary.json`, `*_public_report.json`, `autoeif_leaf/{request,report}.json` |
| `with_lean/{matrix,adaptive}/` | drivers with `--lean` | `RESULT: PASS`; status `CONDITIONAL_CERTIFICATE`; as above plus `autoeif_leaf/conditional_score.lean` (checked source), `*.phases.json` (timings) and the runner receipt in `formal.runner` (status VERIFIED, axioms propext, Classical.choice, Quot.sound, toolchain `leanprover/lean4:v4.29.1`, certificate sha256: matrix `4756f3c3...`, adaptive `fa159a03...`). The Lean runner's build scratch (`_audit/`, with the compiled audit module) is neither copied nor listed. |

## What is verified, what is conditional

| Statement | Established by | Status |
|---|---|---|
| Target values 301/6 and 4/27, component values 1/3 and 3/4 | exact rational evaluation (AutoEIF and independent driver code) | checked |
| EIF coefficients (matrix), 16 history values (adaptive) | exact rational linear algebra (AutoEIF and independent driver code) | checked |
| Eight Gaussian-moment checks (matrix); score equations, centering, retained-derivative pairings (adaptive) | exact rational moment and pairing checks | `NUMERICALLY_VERIFIED_ONLY` |
| Decreasing finite-difference residuals along three rank-preserving directions (matrix) | original-target central differences at two radii | numerical evidence |
| For the declared score span, each candidate is the efficient influence function relative to its retained derivative, for each component and every fixed linear contrast | Lean theorem `AutoEIF.GeneratedFiniteScore.autoeif_certificate` (finite-score route `finite_score_span_lift`; `lowrank_score_artifact` for the matrix, `predictable_score_artifact` for the adaptive example); six acceptance gates; standard axioms only | `CONDITIONAL_CERTIFICATE`; opt-in via `--lean` |
| Hypothesis of that theorem: the observation coordinates are centered L2 variables with the stated Gram matrix (matrix: 4 residuals `Y_ij - M_ij`, 3 scores; adaptive: 16 centered history indicators with covariance `diag(w) - w w^T`, 2 scores) | not proved in Lean | assumed |
| The declared score span is the model's tangent space | nothing: no Gaussian rank-stratum tangent/QMD theorem (`gaussian_fixed_rank.py`: "No Gaussian Lean theorem"; `lowrank_gaussian.py`: "No Gaussian model Lean certificate in this API"); no shared-kernel experiment tangent theorem | assumed (`tangent_connection = DECLARED`) |
| Symbolic differentiation of the target and normalization of the emitted IR | compiler step, not proved in Lean; derivative retained separately and its pairings checked exactly | `functional_derivative_lean = NONE` |
| Compiled Lean dependencies | not authenticated | `compiled_dependencies_authenticated = false` |
| CLT, confidence intervals, sequential asymptotic efficiency, anytime validity | not claimed | flags false in both reports |

The adaptive horizon-3 version is numerically supported but exceeds the limits
of the Lean adapter (64 trajectory coordinates).
