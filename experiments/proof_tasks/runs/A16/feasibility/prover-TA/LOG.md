# prover-sonnet-TA log (target: T-A only)
Dev setup: prefix of Statement.lean (lines 1-1739) compiled once to dev/FPrefix.olean; dev files `import FPrefix` (faster loop).
1. job 66538497: compile prefix to olean -> ok
2. job 66538921: first skeleton of T-A (inner sorry for knownFactor + derivative) -> only error in compProd_withDensity_fst (lintegral_compProd pattern mismatch)
3. job 66540007: fixed lemma, discharged both sorries -> LEAN_EXIT=0, no sorry warnings
4. check.sh prover-sonnet-TA/Proof.lean (own sbatch job): T-A PROVED, axioms propext/Classical.choice/Quot.sound; PARTIAL.
Total: 4 compile submissions. Proof file: Proof.lean (T-A region added: lines 1748-1862ish).
