# Models and tangent spaces

An EIF is a property of an estimand **together with a model**. The model enters
through its tangent space `T ⊆ L²₀(P)`, and `T` determines three things at once:

* which perturbations the numerical verifiers are allowed to use;
* which StatLean entry point the formal layer may apply;
* whether `φ ∈ T` is a free consequence or a separate obligation.

AutoEIF therefore refuses a spec without a model, and `spec.model.tangent` is a
first-class object (`autoeif.tangent_space.TangentSpec`) that every layer
consults — not a boolean.

## Why the model matters

Restricting the model **enlarges** the set of influence functions and **shrinks**
the efficiency bound. Two failure modes follow, and both are structurally
prevented:

1. **Treating a restricted model as nonparametric** would certify the wrong
   object. `tangent_for` raises for any model kind with no encoded semantics
   rather than falling back to `FullTangent`.
2. **Perturbing along a direction the model excludes** tests a different
   statistical problem, which a verifier that chose its own score directions
   would do. Both verifiers take their directions from `spec.model.tangent`, and a test asserts
   that a restricted model receives exactly its declared generators while a
   nonparametric one receives many.

## Supported model kinds

### `nonparametric` — `T = L²₀(P)`

Every mean-zero square-integrable direction is a valid score.

```json
{"kind": "nonparametric", "observation": ["Y", "Z"]}
```

| | |
|---|---|
| tangent | `FullTangent`, `is_full = True` |
| formal entry point | `candidate_isEIF_of_full_tangent` |
| `φ ∈ T` | free — `T` is everything |
| discrete score directions | differences of point masses, which span `L²₀` on a finite support |
| continuous score directions | centred low-order monomials, cross terms, `sin(πx)`, and one half-space indicator, so the probe is not confined to analytic scores |

### `factorized` — `T = ⊕_j T_j`, **derived** from the factor statuses

A factorisation `p(v₁…v_n) = ∏_j p(v_j | pa(v_j))` listed in a topological order,
with each factor marked `unrestricted`, `known` or `parametric`. A factor that
conditions on all preceding coordinates gives a chain; a factor that conditions
on a strict subset, declared with `"conditional_independence": "declared"`,
gives a DAG model (see [Declared conditional
independence](#declared-conditional-independence-dag-models)). The tangent space
of this kind is *derived* from the factorisation rather than declared.

```json
{"kind": "factorized", "observation": ["X", "A", "Y"],
 "factors": [
   {"of": "X", "given": [],         "status": "unrestricted"},
   {"of": "A", "given": ["X"],      "status": "known"},
   {"of": "Y", "given": ["X", "A"], "status": "unrestricted"}]}
```

The tangent space decomposes as an orthogonal direct sum

```
T = ⊕_j T_j,   T_j = {s(v₁…v_j) : E[s | v₁…v_{j−1}] = 0}
Π_{T_j} f = E[f | v₁…v_j] − E[f | v₁…v_{j−1}]
```

and the compiler decides **which blocks are present**:

| status | contribution |
|---|---|
| `unrestricted` | the whole block `T_j` |
| `known` | nothing — a known factor cannot be perturbed, so `T` shrinks |
| `parametric` | the span of its declared scores, a proper subspace of `T_j` |

With every factor unrestricted the blocks telescope to `f − E[f]`, so
`T = L²₀(P)` and `is_full` is `True`. That case reports `TANGENT_PROVED`: the
blocks telescope to `L²₀(P)` by the machine-checked `block_sum_eq_centred`.

**The chain case and the explicit declaration.** The factor order is the model's
topological order: a factor may condition only on coordinates listed before it.
A factor that conditions on **all** preceding coordinates is a chain factor, and
the telescoping sum above applies. A factor that conditions on a strict subset
declares a conditional independence, which is a smaller model with a different
tangent space (next section). The declaration must be explicit. Without
`"conditional_independence": "declared"` on the model, the compiler refuses the
strict subset by name, because an omitted coordinate is far more often a typo
than a model:

```
factor p(Y | A) must condition on exactly the preceding coordinates ['A', 'X'].
Conditioning on a strict subset declares a conditional independence, which is a
different and smaller model whose tangent space is not the telescoping sum of a
chain. It is compiled only when the independence is declared explicitly
(declared_independence=True; in a spec, model.conditional_independence:
"declared"); written without that declaration it is refused rather than read as
a model nobody declared.
```

**What is proved about this decomposition, and what is not.** The distinction
matters more here than anywhere else in the system, because a compiled tangent
space is the one object AutoEIF *derives* rather than being told.

`lean/proofs/FactorizedTangent.lean` machine-checks the algebra of the
decomposition against the pinned Mathlib, with no `sorryAx`:

| theorem | what it establishes |
|---|---|
| `blocks_orthogonal` | two distinct blocks of the chain are orthogonal in `L²(P)` |
| `block_projection_memBlock` | `E[f \| F_j] − E[f \| F_{j−1}]` is genuinely an element of block `j` — measurable, and centred given `F_{j−1}` |
| `block_sum_eq_centred` | the blocks telescope to `f − E[f]`, which is the theorem behind `is_full` |
| `norm_zero_of_mem_span_other_blocks` | a direction in a dropped block that also lies in the sum of the retained blocks has zero norm — known-factor exclusion, so the space genuinely shrinks |

What is **not** proved is *score attainability*: that every element of a block
is the score of an actual submodel of the declared factorisation, and that a
declared parametric generator arises from a real path of its factor. Orthogonal
decomposition says the blocks are mutually orthogonal and sum correctly; it does
not connect them to the model. A declared parametric score generator is a
**model declaration**, not something derived and proved from a likelihood
family.

So the status a compiled tangent space reports depends on which of these it
needs (`TANGENT_STATUSES` in `autoeif.model_compiler`):

| compiled space | status | why |
|---|---|---|
| every factor `unrestricted` | `TANGENT_PROVED` | it *is* `L²₀(P)`; the telescoping identity is the proved `block_sum_eq_centred` |
| every factor `known` | `TANGENT_STRUCTURAL` | "no factor varies ⟹ no score" is immediate from the definition of a submodel; `T = {0}` |
| **anything genuinely restricted in between** | **`TANGENT_UNVERIFIED`** | the pieces are proved, but score attainability is not, so the status does not move |

A restricted compiled space therefore stays at `TANGENT_UNVERIFIED` and the
certificate's `tangent_connection` is not promoted to `proved`. What backs it
instead is numerical: `autoeif.tangent_verify` checks, exactly and on every
reference law, that the compiled projection is idempotent, self-adjoint,
mean-zero-ranged and block-orthogonal, and that each excluded direction is
wholly orthogonal to `T`. That is evidence the compiler is right. It is not a
proof about the model.

### Declared conditional independence (DAG models)

A `factorized` model whose factors condition on strict subsets of the preceding
coordinates, together with `"conditional_independence": "declared"`, states a
directed graphical model `v_j ⟂ ({v₁…v_{j−1}} ∖ pa_j) | pa_j`.

```json
{"kind": "factorized", "observation": ["W", "A"],
 "factors": [{"of": "W", "given": [], "status": "unrestricted"},
             {"of": "A", "given": [], "status": "unrestricted"}],
 "conditional_independence": "declared"}
```

The compiler derives the tangent space

```
T = ⊕_j B_j,   B_j = {u(v_j, pa_j) : E[u | pa_j] = 0}
Π_{B_j} f = E[f | v_j, pa_j] − E[f | pa_j]
```

over the free factors (`known` factors contribute nothing). `Π_{B_j}` is the
orthogonal projection onto `B_j` at every law, but distinct blocks are mutually
orthogonal only at laws that satisfy the declared independences. The projection
therefore refuses a law outside the model (`LawOutsideModelError`, naming the
violated statement), and the numerical falsifier keeps only laws of the model.

What the system does with such a model:

* **Admission.** The `expression` estimand kind accepts a factorisation with
  `known` or `unrestricted` factors, a chain or a DAG. A parametric factor and
  `root` programs are refused on this input route.
* **Candidate.** The derivation produces the nonparametric candidate; when it
  lies outside `T`, `project_factorized` replaces it with
  `Σ_j (E[φ | v_j, pa_j] − E[φ | pa_j])` and the report says the reported EIF is
  a projection.
* **Status.** The compiled tangent is `TANGENT_UNVERIFIED` and the scope is the
  *declared* DAG tangent (`tangent: declared_dag`, `connection: DECLARED`,
  `full_model_claim: false`): block orthogonality under the declared
  independences and score attainability of every block element are not proved in
  general.
* **Formal route.** The route `dag_block_projection` proves, in Lean, that the
  emitted candidate equals the blockwise projection of the compiled derivative,
  lies in the span of the DAG blocks and satisfies the normal equations against
  every block, with the declared independences as hypotheses of the theorem. It
  applies to `expression` estimands whose factors are `known` or `unrestricted`
  and at least one is `unrestricted`. The verdict is `FORMALLY_VERIFIED` with
  `tangent_connection=DECLARED`: a conditional certificate, relative to the
  declared DAG tangent. When the route does not apply, the report
  gives the reason and the candidate is checked numerically against the declared
  tangent only.
* **Assumptions.** A structured `conditional_independence` assumption on the
  model must be implied by the declared factor parent sets (d-separation);
  otherwise the specification is refused.

The Markov decision-process model kinds are factorisations of this form. `mdp`
(Kallus and Uehara's Markov model) generates its Markov factorisation from the
trajectory order and compiles it with the independences declared; `nmdp` (the
non-Markov model) generates the full-history chain. Both go with the
`trajectory_policy_value` estimand and have their own formal routes.

See [declared DAG models](system-generality/dag-models.md) for the specification
format, the report fields and the complete-basis checks.

### `score_span` — `T = span{g − E[g]} ⊊ L²₀(P)`

A restricted submodel whose tangent space is the closed span of declared centred
coordinates.

```json
{"kind": "score_span", "observation": ["Y", "Z"], "generator": {"of": "Y"}}
```

| | |
|---|---|
| tangent | `SpannedTangent` |
| formal entry point | `candidate_isEIF_of_membership` |
| `φ ∈ T` | **a separate obligation**, proved, not assumed |
| score directions | exactly the declared generators, centred under the evaluation law |

The generator is declared as **data** — a coordinate name — never as
user-supplied code. `SpannedTangent` also reports two obligations that appear in
the report:

> The candidate must lie IN the tangent space `T`, not merely represent the
> derivative on it — a restricted model admits many influence functions and only
> the one inside `T` is efficient.
>
> The generators must span a closed subspace of `L²₀(P)`.

The second is labelled an assumption. Closedness of the span of
finitely many `L²` functions is true and provable, but it is not discharged in
the generated Lean.

### `cox_proportional_hazards` — van der Vaart's Cox model

Van der Vaart's (1998, §25.12.1) Cox proportional-hazards model under right
censoring, for the `cox_ph_score_operator` estimand only. `T` is **derived** from
the model: the closed linear span of the scores of its four one-dimensional
submodel families (the θ-shift, `dΛ_t = (1 + t a) dΛ`, the covariate law, the
censoring law), each proved in Lean to be the score of a submodel differentiable
in quadratic mean. Its route, `cox_score_operator`, records
`tangent_connection=PROVED`. `model.observation` lists exactly the estimand's
time, event and covariate.

### `gaussian_fixed_rank` — a fixed-rank Gaussian matrix mean

A fully observed 2×2 rank-one Gaussian matrix mean with a known symmetric
positive-definite noise covariance. The model block carries an explicit entry
layout, and the unknown mean is supplied separately as an evaluation point
(`derive-report --gaussian-point`; in Python
`autoeif.matrix_pipeline.run_matrix(spec, gaussian_point=...)`). The checks are
exact Gaussian moment and score-span computations at that point only: no Lean
certificate, no quadratic-mean-differentiability claim and no confidence
interval.

## The `TangentSpec` interface

```python
class TangentSpec:
    kind: str
    def describe(self) -> str: ...
    @property
    def is_full(self) -> bool: ...
    def score_directions(self, law) -> list[tuple[str, list[Fraction]]]: ...
    def project(self, law, f) -> list[Fraction]: ...
    def formal_entry_point(self) -> str: ...
    def obligations(self) -> tuple[str, ...]: ...
```

Consumers:

| layer | uses |
|---|---|
| `numeric.py` | `score_directions` on a discrete law |
| `numeric_continuous.py` | `continuous_score_directions`, which reads `is_full` and `generators` |
| `formal/routes.py` | `is_full` to choose between the full-tangent and membership routes |
| `report.py` | `describe()` and `obligations()` |

## Projection, and why it matters

Every tangent space can project onto itself (`autoeif.projection`), in exact
rational arithmetic on finitely supported laws. Three jobs need it:

* the **efficient** influence function is the projection of any influence
  function onto `T`, so a restricted model's EIF is not the nonparametric one;
* `φ ∈ T` is a genuine obligation for a proper subspace, checked by measuring
  `‖φ − Π_T φ‖²`;
* a compiled tangent space is only trustworthy if it *behaves* like one.

`autoeif.tangent_verify` checks, exactly and on every reference law, that the
projection is idempotent, self-adjoint, has mean-zero range, and that the blocks
are mutually orthogonal — plus that each **excluded** direction is wholly
orthogonal to `T`. That last check is the one that distinguishes a genuinely
smaller space from a smaller *description* of the same space.

A tangent kind with no encoded projection raises rather than falling back to
centring, which would silently treat a restricted model as nonparametric.

## Two results the compiler produced, not the other way round

**Known propensity, MAR/AIPW mean.** The AIPW influence function lies *exactly*
inside the smaller tangent space (`‖φ − Π_T φ‖² = 0`). This reproduces Hahn
(1998): knowing the propensity does not change the efficiency bound for that
functional. The compiler was not told this.

**Known propensity, `Ψ = E[Y]`.** Here the bound genuinely *does* improve, and
`Y − E[Y]` has a nonzero component in the dropped block: it is a valid influence
function but not the efficient one (`‖φ − Π_T φ‖² > 0` on the skewed and
near-degenerate reference laws). By default the compiler then replaces it with
its projection onto `T`, because the projection *is* the efficient influence
function, and the report says so (`THE REPORTED EIF IS A PROJECTION`). The
projected candidate passes its own membership check (`IN_TANGENT`) and both
numerical layers that apply, and the verdict is `NUMERICALLY_VERIFIED_ONLY`
(or `FORMALLY_VERIFIED` with Lean, via `retained_chain_projection_geometry`;
see [example-outputs.md](example-outputs.md)). With
`run(..., project_onto_tangent=False)` the unprojected candidate is kept and the
verdict is `CANDIDATE_NOT_EFFICIENT_FOR_MODEL`, rather than
`NUMERICAL_VERIFICATION_FAILED`, because the candidate is not *wrong*, it is the
wrong *object*.

## Limits

**The derivation does not consult the tangent space.** AutoEIF derives the
nonparametric influence function and then *checks* membership. For a restricted
model where the candidate falls outside `T`, it applies the closed-form
projection when one exists (a finite span, or the retained unrestricted blocks
of a factorisation, chain or DAG; `project_symbolic`) and reports that it did. A
parametric block of a factorisation needs a conditional-score Gram solve and is
refused: no exact projection can be substituted, the candidate is reported as
`CANDIDATE_NOT_EFFICIENT_FOR_MODEL` with that reason, and no certificate is
issued.

**The continuous verifier covers only full tangent spaces.** A compiled
factorisation's directions are defined by an L²(P) projection implemented for
finitely supported laws only. The continuous layer reports `UNSUPPORTED` with
that reason rather than returning an empty direction list, which would look like
"nothing to test" and let a PASS through on no evidence.

**No general score-operator representation.** The representation
`T = closure(range A)`, `Π_T g = A(A*A)⁻¹A*g` is not implemented. A model kind
with no encoded semantics (for example a graphical-model kind other than a
declared factorisation) raises rather than guessing.

## Adding a model kind

See [adding-a-model.md](adding-a-model.md). In outline: implement a
`TangentSpec` subclass with real `score_directions`, add a builder for it to
`_TANGENT_BUILDERS` in `src/autoeif/tangent_space.py` (which `tangent_for`
dispatches on), decide the correct StatLean entry point, and state every
obligation you cannot discharge. Do not label an undischarged density or
closure theorem "structural".
