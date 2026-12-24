# LOG (T-B1 prover, sonnet)
- job 66538859: full proof of T-B1 (helpers copied/adapted from reference excerpt: trunc, blkApprox, dominated L2 convergence; direct MemBlock version, no IsBlk transport). Result: LEAN_EXIT=0, no errors; only the two untouched `sorry` warnings (T-A, T-B2).
- check.sh run (own job): see final reply.
- check.sh (2nd job): T-B1 PROVED, axioms propext/Classical.choice/Quot.sound; verdict PARTIAL (T-A, T-B2 untouched sorry).
