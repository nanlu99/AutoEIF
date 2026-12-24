/- Prints Lean's token table, one token per line. The identifier-like tokens parse
as keywords and so cannot be used as binders; `derive_lean_reserved.py merge`
reads this output. Run with the pinned toolchain:

    lean scripts/lean_tokens.lean > tokens.txt -/
import StatLean.AsymptoticStatistics.Core.EIF
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
open Lean Parser

#eval show CoreM Unit from do
  let env ← getEnv
  let tbl := getTokenTable env
  for t in tbl.findPrefix "" do
    IO.println t
