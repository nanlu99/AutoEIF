# LOG (prover-sonnet-1), one line per compile submission
1. v1 (scratch, imports compiled D01Statement; job via run.sh, log logs/v1.log): basic facts, linearity lemmas e1/eW/eIY, hZ (zero-mass lemma), alg, hQ (psiFun at finite Q = selected-mean ratio), final `sorry` -> ONE error (hZ last line simp shape); all else compiled. 
2. v2 (logs/v2.log, first run): v1 + P-level closed forms fD, tow1, tow0, fA, pull, final sorry -> hZ indicator rw error only.
3. v2 rerun (hZ fix): job 66539117 -> exit 0, only the final sorry left (everything through pull compiles).
4. v3 (logs/v3.log): full proof draft (rate identification + hasDerivAt_selectedMean_affine + congr)
5. v4 (logs/v4.log): v3 + explicit lambdas for integrability sums, 'try ring' after field_simp
6. check.sh Proof.lean (Proof.lean = Statement.lean with v4.body as proof region)
   -> check.sh: PASS (axioms within propext/Classical.choice/Quot.sound, kernel replay ok). Total 6 compile submissions (5 scratch + 1 check.sh); ~1.1h wall.
