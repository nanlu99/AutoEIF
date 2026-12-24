# Target adjudication before candidate construction

`autoeif.adjudication.adjudicate(spec)` decides, from the declared model and
the target alone, what a run may do before any candidate exists. It never
reads, builds or inspects a candidate, and a candidate override or proof
proposal cannot bypass it. The adjudicator issues three verdicts:

| verdict | meaning | `derive-report` exit |
|---|---|---|
| `NOT_IDENTIFIED` | two laws of the declared full-data model have the same observed law and different target values; the witness replayed exactly | 40 |
| `WITNESS_REPLAY_FAILED` | a witness was produced and did not replay; fail-closed, neither a refusal nor a result | 44 |
| `REGULAR_CANDIDATE_PROCEEDS` | everything else, with every open condition recorded | the exit of the run's own verdict |

The exit codes 40-49 form their own band, separate from the verdict table of the
other commands.
`autoeif solve` and `autoeif execute` map the same two statuses to 40 and 44.

"No witness found" never refuses. A refusal stands only on an exactly
replayed witness whose two laws are verified members of the declared model.

## Declaring a full-data model

`model.full_data` is optional. A specification without it does not change its
serialisation or hashes (`spec_record`, the DSL model record,
`nonregular_target.model_sha256` and the path-semantics model id).

```text
"model": {
  "kind": "nonparametric",
  "observation": ["A", "Y"],
  "full_data": {
    "coordinates": ["A", "Y0", "Y1"],
    "support": {"A": [0, 1], "Y0": [0, 1], "Y1": [0, 1]},
    "restrictions": [],
    "observation": {
      "kind": "coarsening",
      "support": {"A": [0, 1], "Y": [0, 1]},
      "map": {"A": {"op": "coord", "name": "A"},
              "Y": <A*Y1 + (1-A)*Y0 in the target-program grammar>}
    }
  }
}
```

With the estimand `E[Y1]` as an `expression` program over the full-data
coordinate `Y1` and no restriction, this model is not identified (consistency
alone gives only the Manski bounds), so

```sh
autoeif derive-report --spec spec.json --no-formal --out-dir out
```

exits 40, prints the replayed witness and builds no candidate.

* `coordinates` and `support`: a finite full-data support `F` (the Cartesian
  product of exact rational levels; at most 4096 cells).
* `restrictions`, a closed vocabulary:
  * linear, used by the exact LP: `known_marginal` (`P(of = cell) = prob`),
    `known_conditional` (`P(of = cell | given = g) = prob`, written as the
    linear equality `P(of = cell, given = g) - prob * P(given = g) = 0`) and
    `linear` (`sum coefficient * P(partial cell) (==|<=|>=) rhs`; also
    expresses support restrictions such as "no individual effect");
  * bilinear, search-only: `independence` (`left ⟂ right | given`) and
    `missing_at_random` (`indicator ⟂ outcome | given` on the full data).
    Membership of a law is checked exactly; the LP sees only the linear
    relaxation, so a relaxation pair that violates the restriction is "not
    decided", never a refusal.
* `observation`, the mechanism `K` onto exactly `model.observation`:
  `{"kind": "coarsening", "map": {...}}` (pointwise expressions using `const`,
  `coord`, `add`, `sub`, `mul`, `div`, `pow` over full-data coordinates),
  `{"kind": "coarsening", "table": [{"full": ..., "observed": ...}]}`, or
  `{"kind": "kernel", "table": [{"full": ..., "observed": [{"cell", "prob"}]}]}`.

Validation refuses, never repairs (`SpecError`, CLI exit 2): a non-total
coarsening (a missing cell or a division by zero), a multi-valued one, an
image outside the declared observed support, a kernel row that is negative or
does not sum to 1, any undeclared coordinate or level, a restriction set that
admits no law (exact LP), a model kind other than `nonparametric`, and an
estimand other than a scalar `expression` program over the full-data
coordinates. The DSL takes the same declaration through
`DSLModelDeclaration(full_data=autoeif.full_data.parse_full_data(...))`; the
builder's RVs are then the full-data coordinates, discrete and in order.

## The identification decision

With `F` finite, `M = {p in Δ(F): Ap = b, Gp <= h}` and a linear `K`, a target
`psi(p) = c.p` is identified on `M` exactly when the exact rational LP

    maximise c.(p1 - p2)  subject to  p1, p2 in M,  K p1 = K p2

has value 0. `c` is obtained by evaluating the target program on unit masses
(affine targets are linear on the simplex), checked against the target
evaluator at two interior laws; the affinity analysis is syntactic and sound,
not complete. A positive value yields a rational vertex `(p1, p2)`, the
witness. A linear-fractional target `n.p / d.p` is decided completely when
the denominator is identified (one more LP, searched on `{d.p >= max d / 2}`,
which spans the same directions); otherwise a bounded search (pair LPs and
Charnes-Cooper fibre bounds) runs and "no witness" means `search_complete:
false`. A deterministic injective mechanism (for example the identity map)
is identified for every target without an LP. Everything else (nonlinear
targets, conditional expectations, more than 64 full-data cells, an LP pivot
budget) proceeds with the open condition "identification on the declared
full-data model was not decided".

`identified_set(spec, observed_law)` returns the sharp bounds `min/max c.p`
over `{p in M: K p = q}` at a declared observed law (Charnes-Cooper for a
linear-fractional target); for `P(Y(1) = 1)` under consistency alone these are
the Manski bounds, width `P(A = 0)`.

## The record and its replay

`AdjudicationRecord` carries `verdict`, `identification` (`IDENTIFIED`,
`NOT_IDENTIFIED`, `NOT_DECIDED`, `ASSUMED_IN_PROSE`, `OBSERVED_DATA_TARGET`),
`mechanism`, `scope`, `structural_reason`, `theorem_reference`,
`open_conditions`, `search_complete`, `witness` (both laws and the observed law
as exact rational strings, the target values, the search record), `controls`
(the replay), `request_sha256` (equal to the pipeline's `source_spec_sha256`),
`target_sha256`, `model_sha256`, `adjudicator_version`,
`witness_sha256 = sha256(request_sha256 || canonical(witness))` and
`certified: false`.

`replay_witness(spec, record)` recomputes everything and trusts no stored
value: the three bindings and the witness digest, the cells, nonnegativity and
total mass, exact membership in `M` including bilinear restrictions, `K p1 =
K p2` and the recorded observed law, and both target values with the target
evaluator (never the LP's `c`). The refusal is issued only when replay passes;
otherwise the verdict is `WITNESS_REPLAY_FAILED`.

## Hooks

* `autoeif.derive(estimand, model=M)`: `NOT_IDENTIFIED` raises
  `AdjudicatedRefusal` (a `NonregularTargetError`); a failed replay raises
  `AdjudicationReplayFailed`. The record is `result.adjudication`.
* `derive_report`: outcome `ADJUDICATED_REFUSAL` (or `WITNESS_REPLAY_FAILED`)
  with the record, before lowering.
* `pipeline.run` (hence `derive-report`, `solve`, `execute`, the web UI):
  verdicts `NOT_IDENTIFIED` / `WITNESS_REPLAY_FAILED` with no candidate;
  `PipelineResult.adjudication` and `open_conditions` otherwise.
* A full-data target that is identified (or undecided) but not observed
  through an unrestricted identity map ends `DERIVATION_FAILED` with an
  explicit limitation: the observed-data identifying functional and the
  induced model's tangent space are not constructed.

## Open conditions

Every `autoeif.derive` call records each quotient denominator and
fractional-power base of its lowered target, compiled derivative and returned
expression (`EIFResult.open_condition_records`). A base is recorded as
`positivity` when it carries a density or probability head and as
`nonzero_denominator` otherwise. The records are for reporting only; they change
no verdict, assumption, dependency contract or hash. The typed pipeline adds the
target program's own quotient and positivity conditions and those of the
checked candidate. Identification kinds such as `ate`, `potential_outcome_mean`
and `mar_mean`, and any identification assumption declared without a full-data
model, get the open condition "identification assumed as declared in prose; not
checked".

## Limits

* Ties and other nonlinear directional derivatives are not detected at this stage: there is no one-sided derivative witness at tie laws (a nonregular target is refused later by the numerical layer, exit 21).
* Targets without an L2 gradient (point evaluations on continuous coordinates)
  and weak overlap are not detected: there are no law-level witnesses with
  truncated scores.
* Claims about the sampling design are not adjudicated.
* Continuous full-data coordinates are not supported, bilinear restrictions are
  not used inside the LP, no candidate is constructed for an identified
  full-data target, and `inference.confidence_interval` does not read a refusal
  record.
* There is no Lean lemma for `NOT_IDENTIFIED` (two members of `M` with equal
  `K p` and different targets exclude every `g` with `psi = g o K` on `M`;
  decidable on finite rational vectors), so every record says `certified: false`.

## Notes

* Declaring missing at random without positivity does not identify `E[Y]`:
  the declared model then contains point masses with `P(R = 1) = 0`, both of
  which satisfy the independence restriction, and the adjudicator refuses with
  that witness. With a declared positivity bound (a `linear` restriction) the
  bilinear search finds no witness inside the model and the run proceeds with
  identification "not decided".
* Prose is never parsed into a refusal.
