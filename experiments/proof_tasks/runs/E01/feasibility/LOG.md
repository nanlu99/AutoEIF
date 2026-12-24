# prover-sonnet-1 LOG (one line per compile)
- c1 (dev scratch, logs/c1.out): part 1 (cells, integrability, base values) + sorry. 1 error: hmeasAL unification (beta-redex) in hWm. fix: pass explicit lambda.
- c2 (logs/c2.out): full skeleton with calculus. 1 error: `rw [integral_finset_sum ...]` pattern (`.add` produces `f + g` lambda form). final algebra left as simp + sorry.
- c3 (logs/c3.out): added explicit `hterm` integrability. 0 errors, 1 sorry (final algebra).
- c4 (logs/c4.out): replaced sorry by `done` to see goal: explicit rational identity in fAL, S, T, m (after simp with Fin.sum_univ_three/two, ratio, shiftedMass, dPol).
- c5 (logs/c5.out): `field_simp; ring` with fAL 1 0, 1 1, 2 0, 2 1 ≠ 0. 0 errors, 0 sorries (scratch, LEAN_EXIT=0).
- c6: ../check.sh Proof.lean (see below).
- c6: ../check.sh Proof.lean -> PASS (check_runs/Proof.20261206-001357.333109). Total: 5 dev compiles + 1 check run = 6 submissions.
