# Adding a model kind

A model kind is an entry in `SUPPORTED_MODELS` plus a `TangentSpec` that every
layer can consult. Getting this wrong is more dangerous than getting an estimand
wrong, because a too-large tangent space certifies the *wrong object* rather
than failing.

## The rule

> **Never let Python announce a tangent space and then ask Lean to trust it.**

If you cannot prove that the compiled tangent representation is valid, say so
with a status, not with silence.

## Checklist

1. **Add the kind to `SUPPORTED_MODELS`** in `src/autoeif/spec.py`, with a
   one-line description that states the tangent space explicitly.
2. **Parse and validate its parameters** in `ModelSpec.from_dict`
   (`src/autoeif/spec.py`) — as data, never as user-supplied code. Reject
   unknown fields.
3. **Implement a `TangentSpec` subclass** in `src/autoeif/tangent_space.py`
   (or, if the kind *derives* its tangent space rather than representing a
   declared one, in its own module — `FactorizedTangent` lives in
   `src/autoeif/model_compiler.py`):
   * `describe()` — shown in every report;
   * `is_full` — `True` only when `T = L²₀(P)` exactly;
   * `score_directions(law)` — **real** model-valid directions, centred;
   * `formal_entry_point()` — which StatLean theorem applies;
   * `project(law, f)` — `Π_T f` in exact rational arithmetic; the base class
     raises rather than falling back to centring, which would silently treat a
     restricted model as nonparametric;
   * `obligations()` — everything the tangent imposes that is not discharged.
4. **Register a builder in `_TANGENT_BUILDERS`** in
   `src/autoeif/tangent_space.py`. The table maps `kind -> (description,
   builder)`, where the builder is a callable taking the model's declaration as
   keyword arguments and returning the `TangentSpec`. `tangent_for` dispatches on
   this table and nothing else, and `SUPPORTED_TANGENTS` is derived from it, so
   a kind absent from the table raises instead of falling back to `FullTangent`.
   A kind whose tangent space is derived from other model fields (as `mdp` and
   `nmdp` derive theirs from the `factorized` builder) is dispatched in
   `ModelSpec.tangent` in `src/autoeif/spec.py`.
5. **Add continuous score directions** in
   `numeric_continuous._score_functions`, which
   `numeric_continuous.continuous_score_directions` calls. A restricted tangent
   with no declared generator functions raises there, and the continuous layer
   reports `UNSUPPORTED`.
6. **Choose the formal route.** `T = L²₀(P)` admits
   `candidate_isEIF_of_full_tangent`. A proper subspace requires
   `candidate_isEIF_of_membership` *and* a membership proof — `φ ∈ T` is a
   separate obligation, not a formality.
7. **Write the exclusion test.** Construct a score direction the model forbids
   and assert the system does not use it. This is the test that catches a
   too-large tangent space, and it is the most important one you will write.

## Label undischarged facts

Distinguish, in the report:

| label | meaning |
|---|---|
| `TANGENT_PROVED` | the decomposition the compiler used is machine-checked (`lean/proofs/FactorizedTangent.lean`); reported only when the compiled `T` is all of `L²₀(P)` |
| `TANGENT_STRUCTURAL` | follows from the declared structure by construction |
| `TANGENT_MODEL_ASSUMPTION` | the user asserted it as part of the model |
| `TANGENT_UNVERIFIED` | believed, not established |
| `TANGENT_UNSUPPORTED` | no encoded semantics |

**Do not hide a density or closure theorem behind the word "structural."**
`SpannedTangent` reports "the generators must span a closed subspace of
`L²₀(P)`" as an obligation precisely because it is true, provable, and *not
proved in the generated Lean*.

## The model compiler: what it derives, and where it stops

`src/autoeif/model_compiler.py` takes a declared **factorisation**

```
p(v₁ … v_n) = ∏_j p(v_j | pa(v_j)) ,   pa(v_j) ⊆ {v₁ … v_{j−1}}
```

listed in a topological order. When every factor conditions on all preceding
coordinates it is a chain; a factor conditioning on a strict subset declares a
conditional independence (below). Each factor is marked `unrestricted`, `known` or `parametric`, and the
compiler *derives* the tangent space instead of accepting one as a declaration.
It is reached through the `factorized` model kind, which `tangent_for` dispatches to
`compile_factorized`:

```json
{"kind": "factorized", "observation": ["X", "A", "Y"],
 "factors": [
   {"of": "X", "given": [],         "status": "unrestricted"},
   {"of": "A", "given": ["X"],      "status": "known"},
   {"of": "Y", "given": ["X", "A"], "status": "unrestricted"}]}
```

The derived object is

```
T = ⊕_j T_j ,   T_j = {s(v₁…v_j) : E[s | v₁…v_{j−1}] = 0} ,
Π_{T_j} f = E[f | v₁…v_j] − E[f | v₁…v_{j−1}] ,
```

with `known` factors dropping their block entirely and `parametric` factors
contributing the span of their declared score generators — projected onto the
block first, so a stray generator cannot enlarge `T` past what the
factorisation permits. Every factor unrestricted makes the blocks telescope to
`f − E[f]`, i.e. `T = L²₀(P)`.

### Chain factors and declared conditional independence

A factor that conditions on **exactly** the preceding coordinates is a chain
factor. A factor that conditions on a strict subset declares a conditional
independence, `v_j ⟂ ({v₁…v_{j−1}} ∖ pa_j) | pa_j`, and the compiler derives

```
T = ⊕_j B_j ,   B_j = {u(v_j, pa_j) : E[u | pa_j] = 0} ,
Π_{B_j} f = E[f | v_j, pa_j] − E[f | pa_j] ,
```

which is a smaller space than the telescoping sum. The declaration must be
explicit: a strict subset is compiled only when the model carries
`"conditional_independence": "declared"`, and is otherwise refused by name,
because an omitted coordinate is far more often a typo than a model:

```
factor p(A | ∅) must condition on exactly the preceding coordinates ['X'].
Conditioning on a strict subset declares a conditional independence, which is a
different and smaller model whose tangent space is not the telescoping sum of a
chain. It is compiled only when the independence is declared explicitly
(declared_independence=True; in a spec, model.conditional_independence:
"declared"); written without that declaration it is refused rather than read as
a model nobody declared.
```

Distinct blocks are orthogonal only at laws that satisfy the declared
independences, so the projection refuses a law outside the model
(`LawOutsideModelError`). Markov models are factorisations of this form: the
`mdp` kind generates the Markov trajectory factorisation (`π^b(a_t | s_t)`,
`p(s_{t+1} | s_t, a_t)`) and compiles it with the independences declared, and
`nmdp` generates the full-history chain. A compiled DAG tangent is
`TANGENT_UNVERIFIED`; the formal route `dag_block_projection` certifies the
blockwise projection relative to the declared DAG tangent, as a
`CONDITIONAL_CERTIFICATE` with `tangent_connection=DECLARED`, for `expression`
estimands with `known` or `unrestricted` factors. See
[declared DAG models](system-generality/dag-models.md).

**An all-`known` factorisation is accepted.** A *vacuous* derivative is not a
*missing* one. A singleton model `{P}` has no nonconstant submodel, hence no scores, hence
`T = {0}` — a perfectly well-defined tangent space on which every functional has
the zero derivative and the EIF is identically `0`. The pinned StatLean records
the same degenerate behaviour (`TangentAbstract.tangentSpace`). Supporting it
adds a refusal in the *other* direction: a non-zero candidate against a zero
tangent FAILs instead of being unreachable. See
the NOTE in `model_compiler.compile_factorized`.

### What the connection from model to `T` actually rests on

* **Score attainability is not derived.** The orthogonal decomposition
  `T = ⊕_j T_j` for a chain factorisation is standard (Bickel, Klaassen, Ritov &
  Wellner; Tsiatis). Its algebra is machine-checked in
  `lean/proofs/FactorizedTangent.lean`, but that every block element is the
  score of a submodel is not proved in general. `compile_factorized` therefore
  stamps a restricted model `TANGENT_UNVERIFIED`. The only status it promotes to
  `TANGENT_PROVED` is the case where it concludes `T = L²₀(P)`, which needs no
  decomposition theorem at all.
* **Numerically checked.** `projection.tangent_diagnostics` verifies the
  compiled projection is idempotent, self-adjoint, mean-zero-ranged and
  block-orthogonal, in exact rational arithmetic, on every law it is used with.
  `FactorizedTangent.excluded_directions` additionally hands the test suite the
  directions a dropped block would have allowed, so a test can assert the
  tangent space really shrank rather than acquiring a smaller-looking
  description of the same space. This is numerical evidence about the
  compiler; it is not a proof about the model.
* **Scope of the certificate.** The scope vocabulary is defined in
  `src/autoeif/formal/scope.py` and is not restated here, so that this page
  cannot drift from it. The routes for a restricted factorisation
  (`retained_chain_projection_geometry`, `dag_block_projection`) and for a
  `score_span` model (`representer_spanned_tangent`) ship
  `tangent_connection=DECLARED`. Routes for a model declared locally
  nonparametric ship `STRUCTURAL`, and `PROVED` is reached only by
  model-specific certificates whose Lean proof connects the tangent to the model
  (the Markov decision-process routes and the Cox score-operator route on
  `cox_proportional_hazards`).
* **Ψ → DΨ.** The symbolic derivative Ψ → DΨ is a formal symbolic calculation by
  the compiler. The target-derivative certificate (requested by default in the
  CLI) proves this step in Lean along the bounded affine score paths where it is
  obtained; where it is requested and not obtained, the report says "requested, NOT obtained" with the
  reason, and the step is checked by independent numerical falsification and by
  AutoEIF's regression and mutation test suites; the Lean representer certificate
  starts at the compiled derivative. See [trust-model.md](trust-model.md),
  [formal-verification.md](formal-verification.md) and
  [security-and-trust.md](security-and-trust.md).

Closing the gap needs, in order: block spaces and their conditional-expectation
operators in Lean, two-block orthogonality by conditioning, closedness of each
block and of the finite sum, the unrestricted decomposition by martingale
telescoping, then score attainability for the actual declared model.

### A restricted factorised model gets a projected candidate

A restricted model's efficient influence function is the projection of the
nonparametric one. For the `{X unrestricted, A known, Y unrestricted}`
factorisation above with `Ψ(P) = E[Y]`, `run()` therefore projects by default
(`project_onto_tangent=True`) and the projected candidate is released. Measured
with this version and `skip_formal=True` (see
[example-outputs.md](example-outputs.md) for the Lean-backed run):

```
tangent    T = T_X ⊕ T_Y ⊊ L²₀(P); block(s) A removed as known
status     TANGENT_UNVERIFIED
membership IN_TANGENT
verdict    NUMERICALLY_VERIFIED_ONLY
warning    THE REPORTED EIF IS A PROJECTION
```

With `project_onto_tangent=False` the unprojected candidate is kept and the same
run reports the diagnosis instead:

```
membership NOT_IN_TANGENT
verdict    CANDIDATE_NOT_EFFICIENT_FOR_MODEL
```

The planner prepends the `retained_chain_projection_geometry` route for a
`factorized` model (see [formal-verification.md](formal-verification.md)); the
two routes that discharge a *non-trivial* membership obligation for a
`score_span` model are `representer_spanned_tangent` and
`projected_spanned_tangent`, and **both are wired to `score_span` only**. For a
factorisation that declares a conditional independence, the planner offers
`dag_block_projection` after the retained-chain route, which refuses it. The
tangent status stays `TANGENT_UNVERIFIED`: the projection is a sum over the
declared unrestricted blocks, and score attainability for the declared model is
not proved.

`project_symbolic` returns the projection through `project_factorized`, which
builds the sum of conditional-expectation differences (over the blocks
`B(v_j | pa_j)` for a DAG) with `ir.CondExp`; it refuses a factorisation with a
`parametric` block (that needs a conditional-score Gram solve). `ir.CondExp`
exists, and `expected_conditional_variance` is a `SUPPORTED_ESTIMANDS` kind that
derives and reaches `NUMERICALLY_VERIFIED_ONLY`. Row 8 of the primitive
checklist is open: `integral_linearity.is_omega_free` raises
`LinearityError: unknown IR node for ω-dependence: CondExp`, so the generated
integral-linearity route does not apply to a candidate containing a `CondExp`.
The projection routes `retained_chain_projection_geometry` and
`dag_block_projection` render `CondExp` themselves. See
[adding-a-primitive.md](adding-a-primitive.md) for the measured row-by-row state
of the primitive.

### Not implemented

The operator representation — `A : h ↦ s_h`, `T = closure(range A)`,
`Π_T g = A(A*A)⁻¹A*g` — is not implemented. It is the representation the
projection machinery would use for a model that is not a factorisation.
Conditional-independence models are supported only as declared factorisations
(above). A model kind with no encoded semantics raises rather than guessing:

```
no tangent semantics encoded for model kind 'graphical';
supported: cox_proportional_hazards, factorized, nonparametric, score_span, spanned
```
