/-
  FROZEN STATEMENT FILE -- target-derivative proof task, kind `incremental_propensity_mean`.

  Layout:

    1. imports (those of the default certificate and of the inlined preludes);
    2. the default certificate, verbatim except that its `import` lines are moved
       to the top: `AutoEIF.Generated.autoeif_certificate` proves that the
       candidate is the EIF of `dψ = ⟨hRepr, ·⟩` on the full tangent space;
    3. reusable source-derivative preludes, inlined verbatim from `lean/proofs/`;
    4. the TARGET BLOCK: `psiFun` (Ψ as a functional of the measure, every nuisance
       recomputed under that measure), the theorem `target_derivative`, whose proof
       is the ONLY `sorry` in this file, and the joined theorem
       `autoeif_certificate_joined`, assembled from 2 and `target_derivative`.

  The blocks between the BEGIN / END BOUNDED-SCORE BRIDGE marker lines are
  system-generated and frozen like the rest.

  The proof of `target_derivative` is the only editable region (between the
  BEGIN PROOF / END PROOF marker lines). `autoeif proof-task check` accepts a
  proof file only if everything outside that region is byte-identical to this file.
-/
