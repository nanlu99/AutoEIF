/-
  FROZEN STATEMENT FILE -- target-derivative proof task, kind `quantile_threshold`.

  Estimand      : Ψ(P) = q_P = F_P⁻¹(1/3) = inf {y : F_P(y) ≥ 1/3}
                  (typed spec: the root of E_P[U(O, q)] = 0 with U(O, q) = 1{Y <= q} − 1/3)
  Model         : nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)
  Default route : scalar_estimating_equation_threshold
                  (certificate AutoEIFCertificate_@SHA12@.lean, inlined verbatim below)
  StatLean rev  : @REV@

  Canonical candidate (IR S-expression):
    @IR@

  Candidate hash (SHA-256): @SHA@

  WHAT THIS FILE IS.  The default certificate proves that the candidate is the
  efficient influence function of the functional s ↦ ⟪hRepr, s⟫ on T = ⊤.  It does
  not prove that this functional is the pathwise derivative of Ψ.  This file adds
  Ψ as a function of the measure (`psiFun`), the FROZEN statement of the missing
  half (`target_derivative`, the only `sorry`), and the joined theorem
  (`joined_certificate`), assembled from the two halves with no further `sorry`.

  RULE.  Everything up to and including the statement of `target_derivative`
  (through its `:= by`) is frozen, and so is everything after its proof.  A
  prover replaces the single `sorry` by a tactic proof and changes nothing else;
  `autoeif proof-task check` compares the frozen text byte for byte.
-/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
-- The whole of Mathlib is made available to the prover, because the prover may
-- not add imports (they would precede the frozen statement).
import Mathlib

open MeasureTheory
open AsymptoticStatistics.Core
open AsymptoticStatistics.Core.Hilbert
open scoped ENNReal

