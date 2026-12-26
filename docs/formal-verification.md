# Formal verification

AutoEIF generates a Lean 4 file from the canonical IR of the candidate, compiles
it against [StatLean](https://github.com/nanlu99/AutoEIF/blob/main/lean/README.md) at the revision recorded for the run,
and audits the result. A `FORMALLY_VERIFIED` verdict means the Lean kernel
accepted that file and the axioms its theorem rests on — read out of the
compiled module, not out of the file's own output — are only Lean's standard
three.

Two scoping facts, stated here because every later sentence depends on them:
the Lean *toolchain* is checked against `lean --version` before compilation,
while the StatLean and Mathlib revisions are **recorded and not authenticated**
([security-and-trust.md](security-and-trust.md#what-pinned-does-and-does-not-establish));
and the kernel both *replays* every declaration the module introduced and
collects axiom sets for every one of them, with the headline theorem and its
typed witness additionally required to be present.

## What is proved

StatLean's own characterisation, unchanged:

```lean
Pathwise.IsEfficientInfluenceFunction P T dψ φ
```

which unfolds to `φ ∈ L²₀(P)`, `⟪φ, g⟫ = dψ(g)` for every `g ∈ T`, and `φ ∈ T`.
Routes differ in *how* they reach that; never in what it means.

## Proof scope: a kernel-accepted certificate is not automatically a proof of the declared estimand's EIF

Read this before reading the route table. The proposition above is about `dψ`
and `T`. Whether *those* are the derivative and the tangent space of the
estimand and model **you declared** is a separate question, and different routes
answer different amounts of it. A theorem can compile, print a clean axiom list,
and still concern the wrong functional.

The symbolic derivative Ψ→DΨ is a formal calculation by the compiler. The core
certificate starts at the compiled derivative. The end-to-end certificate,
requested by default in the CLI, proves the step in Lean along the bounded
affine score paths where it is obtained (15 basic cases and further `expression` programs; proof-task cases with
an accepted proof). Where it is requested and not obtained, the report says "requested, NOT
obtained" with the reason, and the step is checked by numerical falsification,
with the Lean certificate starting from the compiled derivative; see [trust-model.md](trust-model.md).

`src/autoeif/formal/scope.py` makes the rest explicit instead of leaving it to
prose. Every route ships a `ProofScope` alongside its generated artifact, with
one value on each of several independent dimensions.

**The dimension names and their permitted values are not reproduced here.**
They live in `src/autoeif/formal/scope.py`, they carry a
`SCOPE_CONTRACT_VERSION` (`3`), and every report, bundle and web
payload renders them from that module. The vocabulary is not copied here, so
that this page cannot drift from it. Read the vocabulary from `scope.py` and the meaning of a
particular run from its own report.

Properties of the design, independent of the vocabulary:

* The dimensions are deliberately **not collapsed into one score**. A single derived decision
  answers "may we say the declared estimand's EIF was proved?", and it is the
  only place that question is answered.
* Three tangent connections license the core verdict. *Structural*: a locally
  nonparametric model's `T = L²₀(P)` *is* the model rather than a theorem about
  it. *Declared*: the user supplied the tangent geometry, and the resulting
  claim is then explicitly relative to it, which is what `headline()` says.
  *Proved*: a kernel-checked theorem connects the declared model to `T` (the
  Markov decision process routes and the Cox score-operator route); see [adding-a-model.md](adding-a-model.md).

Three properties of the mechanism:

* **Defaults are the weakest values.** A route that forgets to declare a
  dimension gets `UNVERIFIED` / `FAIL` / `NONE` / `False` (and a numerical check
  `UNSUPPORTED`), never the strongest reading. The
  failure mode is understatement.
* **The kernel overrides the claim.** A scope is what a route *intends* to
  prove. `pipeline.run` resolves it with
  `declared_scope.resolved(kernel_status=formal.status, ...)`, and on anything
  but `VERIFIED` every link below the bare existence of a Lean definition
  collapses, with a note saying so.
* **The Boolean cannot be asserted from outside; the DIMENSIONS can.**
  `ProofScope.from_dict` ignores any
  `certified_eif_relative_to_compiled_derivative` in the payload and recomputes
  it — but it recomputes it *from the dimensions supplied*, so a
  payload that simply names the strongest value in every row gets a certified
  Boolean back. A hand-edited bundle can therefore assert the conclusion.
  What a scope payload is, precisely: REPORTED METADATA. Trust in it comes from
  having resolved it in-process against a real run, or from re-deriving the
  evidence with `scripts/verify_bundle.sh`, never from reading it. A version mismatch against
  `SCOPE_CONTRACT_VERSION` is refused rather than reinterpreted, and
  `scope.require` makes a missing or malformed scope a hard reporting failure —
  a verdict is never printed without a statement of what it covers.

### What the routes actually establish

The selectable routes are the entries of `ALL_ROUTES` in
`src/autoeif/formal/routes.py`, plus the two routes `route_planner.plan_routes`
prepends for a `factorized` model (`retained_chain_projection_geometry`, and
`dag_block_projection` when the factorisation declares a conditional
independence): **24 + 2 = 26** names; the code is the source of truth. The full
inventory is the table under [Proof routes](#proof-routes), and what each route establishes is stated below
in terms of the `ProofScope` fields.

The **measured** per-route breakdown is published rather than written: it is in
the [capability page](capability.md)'s table and scoped counts (regenerated by
`scripts/capability_table.py --write-docs`), and per case in
[example-outputs.md](example-outputs.md). Those are produced by running the
pipeline.

Some routes define `dψ` from the declared Ψ inside Lean, and others define it as
`⟪h, ·⟫` for a representer `h` emitted by Python and certify the candidate
against *that*. For the second kind, whether `h` is the representer of the
declared estimand is checked numerically, not formally.

`representer_full_tangent` has a middle tier. For the kinds in
`formal/functional_codegen.COVERED_KINDS` — the linear ones (`constant`, `mean`,
`moment`, `cdf`), the moment polynomials (`variance`, `covariance`,
`polynomial_moment`), the quotients (`ratio_of_means`, `ratio_of_polynomials`)
and `iterated_mean` — the certificate additionally defines Ψ in Lean from the
specification (`psiFun`) and proves its derivative, plus a bridge theorem tying
`hRepr` to that derivative (on a core certificate, `--no-prove-target-derivative`,
every covered kind carries `psiFun` and reports `PROVED_NAMED_PATH_CLASS`; with the
default request the end-to-end certificate below is reported instead). The bridge elaborates only if the two are definitionally
equal, so substituting a different functional's representer becomes a *compile*
error rather than something only the numerical layers catch. It is still
short of a proof for the declared model: the
derivative is proved **only along bounded affine paths** `dP_t/dP = 1 + t·s`, whereas
StatLean's `derivative_spec` quantifies over every QMD path with score in `T`.
No theorem here bridges the two, and the score must be bounded.

It is also held to a **weaker evidential standard than the headline**, and the
`functional_derivative_lean` dimension should be read accordingly. The bridge is
kernel-replayed like every other declaration and normally has a printed axiom
line, but its expected type is not re-elaborated outside the artifact the way
the headline's is, and with `routes.STRONG_BRIDGE_HEADLINE` at its default
`False` the headline's type does not quote it — so deleting the whole functional
block leaves a file that still compiles. Under the standard applied to the
headline, this dimension is *route-reported*; it is informational and the core
verdict does not read it.

For a nonlinear estimand — variance,
covariance, `ratio_of_means`, `ratio_of_polynomials`, `polynomial_moment`,
`iterated_mean` — the certificate carries `psiFun` and the affine-path bridge as well (product, sum and
quotient rules composed from `psiMean_hasDerivAt_affine`; the tower property
for the iterated mean). For every **core** certificate the paragraph above
holds: the bridge is not part of the headline, so the row is route-reported and
a core certificate is never called end-to-end. Routes
with no functional block (`contrast_of_arms`, `mar_mean_library_adapter`, the
law-level routes) report `NONE` by default.

### End to end relative to the bounded-score affine paths (on by default)

With `prove_target_derivative=True` (the CLI default; route
`expression_target_derivative_full_tangent`), the bridge moves INTO the
headline and the headline is closed in StatLean's own vocabulary. For the kinds
in the table below the certificate's theorem ends in

```lean
Nonempty (NondominatedPathwiseDifferentiableAt P (boundedScoreCone P) (fun Q => Ψ Q)) ∧
tangentSpace (boundedScoreCone P) = ⊤ ∧
∀ hpd : NondominatedPathwiseDifferentiableAt P (boundedScoreCone P) (fun Q => Ψ Q),
  Pathwise.IsEfficientInfluenceFunction P (tangentSpace (boundedScoreCone P))
    hpd.derivative φ ∧
  ∀ v, hpd.derivative v = dψ ⟨v, _⟩
```

with `Ψ` the declared functional expanded from the specification (every
plug-in mean, conditional expectation, propensity and cell mass recomputed
under `Q`), `φ` the candidate and `dψ` the compiled derivative. In words:
**φ is the efficient influence function of Ψ relative to the bounded-score
affine paths `dP_t = (1 + t g) dP`, whose scores are dense in `L²₀(P)`, under
the certificate's hypotheses.** The scope row is then
`functional_derivative_lean = PROVED_BOUNDED_SCORE_PATH_CLASS`, and
`--require-end-to-end` accepts it ([trust-model.md](trust-model.md)).

`NondominatedPathwiseDifferentiableAt P C ψ` is StatLean's selected-path
definition (`Core/NondominatedPathwise.lean`): a continuous linear derivative on
the closed span of the cone's scores, and the right difference quotient
`(ψ(P_t) − ψ(P))/t → derivative(g)` along the path the cone selects for each
score `g` — van der Vaart's §25.3 definition, relative to a chosen set of
submodels. `AutoEIF.BoundedScorePath.boundedScoreCone P`
(`lean/proofs/BoundedScorePath.lean`) is the cone whose scores are the
essentially bounded elements of `L²₀(P)` and whose path for `g` is StatLean's
`boundedDensityPath g`, i.e. `(1 + t·g)·P` near zero, proved there to be
differentiable in quadratic mean with score `g`; these are affine submodels as in
van der Vaart (1998), Example 25.16. `tangentSpace_boundedScoreCone` is StatLean's
`bounded_score_span_dense`. The bridge theorem
`isEIF_relative_to_boundedScorePaths` takes exactly two inputs, both proved in
the certificate about its own objects: "φ is the EIF of `dψ` on `⊤`", and the
affine-path derivative of Ψ for every bounded measurable mean-zero score.

**What is not covered.** Other paths with the same score (an exponential tilt,
say), paths with an unbounded score, general QMD paths, and restricted models.
The headline is not `Pathwise.PathwiseDifferentiableAt P ⊤ Ψ` (all QMD paths),
which is false in general — the mean of an unbounded outcome is not
differentiable along every QMD path. Nothing is claimed about an efficiency
bound or an estimator. `isEIF_of_pathwiseDifferentiableAt` records the
conditional statement only: *if* Ψ is differentiable along all QMD paths, the
EIF of that derivative is φ.

**Hypotheses, per kind.** Each is a hypothesis of the Lean theorem; the report
lists them under Assumptions and in the proof-scope notes. Several are stronger
than the textbook or literature statement of the same result, and that is part
of what the certificate says.

| Target kind (literature cases) | Hypotheses of the end-to-end theorem | Stronger than the usual statement? |
|---|---|---|
| `mean`, `moment`, `cdf` (A02, A03, A04, A08) | `hRepr ∈ L²(P)`; each moment kernel of Ψ and of its derivative is `P`-integrable | no; the outcome need not be bounded |
| `variance`, `covariance` (A05, A06) | as above, for `Y`, `Y²` (and `Z`, `YZ`) | no |
| `ratio_of_means` (A07) | as above, and `E_P[Z] ≠ 0` | no |
| `iterated_mean` (A13) | as above, and the conditioning coordinate is measurable | no |
| `expression` programs of full-observation moments (not a literature case) | as above, and every source denominator is non-zero at `P` | no |
| `mar_mean`, `potential_outcome_mean`, `ate` and selected-mean compositions (A10, A11, A12, B02, B03) | measurable indicator and conditioning coordinates; the selected outcome `1{arm}·Y` is integrable; `hRepr ∈ L²(P)`; **uniform overlap** `E_P[1{arm} \| Z] ≥ ε > 0` a.s. for some `ε`, in each arm | **yes**: the literature assumes only overlap `> 0`. The target is the observed-data functional `E_Q[E_Q(Y \| arm, Z)]` with the regression and propensity recomputed under `Q`; identification is not part of the theorem |
| `fixed_reference_selected_mean`, counting reference measure (B07) | the outcome is **pointwise bounded**, `\|Y\| ≤ K`; measurable covariate and selection event; non-zero selected mass in every positive-weight row | **yes**: bounded, not square-integrable, outcome; and the theorem is about the literal declared reference table (for B07: weights 1/2, 1/4, 1/4), not an arbitrary reference law |
| `trajectory_policy_value`, one stage, nonparametric (F01) | `PolicyValueLaw`: Kallus–Uehara's **Assumption 1** (bounded density ratio) and **Assumption 2** (bounded rewards); history σ-algebras are the coordinate comaps; domination by the reference measures; an integrable envelope for the weighted reward; non-vanishing after-action reference density | **yes** relative to an unrestricted nonparametric statement; they are Kallus–Uehara's own assumptions plus technical law-level premises. No per-score premise remains: σ-finiteness of the tilted pushforwards and positivity of the tilted coordinate density are proved for every bounded score |

B03 is the same specification file as A10 (`examples/specs/mar_mean_aipw.json`)
and therefore the same certificate; the fifteen literature cases are fourteen
certificates. The conditional-square families the same route also serves
(current-law and fixed-law averages of a squared conditional expectation) do
**not** carry the final clause and keep `PROVED_NAMED_PATH_CLASS`.

**Non-vacuity.** `lean/witnesses/bounded_path/mean.lean` and `ate.lean` are
appended to the generated certificate of `nonparametric_mean.json` and
`ate_aipw.json` by `tests/test_bounded_path_bridge.py` (`REQUIRE_LEAN=1`) and
discharge every hypothesis on a finite probability space: `Bool` with the
uniform law for the mean (where the pathwise derivative at the score `(+1, −1)`
is evaluated: `1`), and the four-atom space with `Z` and the treatment on
different coordinates for the ATE (uniform overlap `1/2` in both arms; the
conditioning σ-algebra is strictly between `⊥` and the full one).

**Environment.** The final clause is stated against five StatLean modules the
default routes do not import (`Core.NondominatedPathwise`,
`Core.NondominatedTangent`, `Core.NondominatedQMDPath`, `Core.PathwiseVec`,
`ForMathlib.PairwiseQMDAnalytic`). `scripts/setup_lean.sh` builds them because
`lean/proofs/BoundedScorePath.lean` imports them; an environment without them
reports the target-derivative certificate as `UNAVAILABLE`, naming the module.

### The joined theorem: `--prove-target-derivative`

The route that carries the end-to-end certificate,
`expression_target_derivative_full_tangent`, is not in `ALL_ROUTES`; it is
selected only through the target-derivative request, which the CLI makes by
default. Its headline is a conjunction:

1. `Pathwise.IsEfficientInfluenceFunction P T dψ φ`, as on every route; and
2. for every `g ∈ T` and every bounded, measurable, mean-zero `s` representing
   it: the affine path `dP_t = (1 + t s) dP` equals `P` at `t = 0`, is a
   probability measure dominated by `P` for `|t| < 1/M`, and `t ↦ Ψ(P_t)` has
   derivative `dψ(g)` at 0 (`HasDerivAt`), where Ψ is the declared target
   written out in Lean.

Both conjuncts are in the declared statement, so both are re-elaborated outside
the artifact; the scope records `functional_derivative_lean =
PROVED_BOUNDED_SCORE_PATH_CLASS` for the kinds in the table above and
`PROVED_NAMED_PATH_CLASS` for the others (the conditional-square families), with
`functional_derivative_statement_bound = true`.
This covers nonlinear expression targets too (variance, covariance, ratios,
conditional squares, the selected-source and MAR forms). It is **one
path class**: not every QMD path, not `PathwiseDifferentiableAt`, and not
`PROVED_DECLARED_MODEL`.

The route refuses instead of falling back (for example "the estimand is not an
expression program", or "named source derivative proof requires the
nonparametric model"), which is why it is not in the default route registry;
the request adds the fallback. Two ways to use it:

| interface | behaviour when the joined route does not deliver |
|---|---|
| `--prove-target-derivative` (the default; `--no-prove-target-derivative` disables) on `derive-report`, `execute`, `execute-request`; in Python `target_derivative_request.run_requesting_target_derivative` | **falls back**: the core certificate's result is reported unchanged (same verdict, certificate and exit code), and the report and `target_derivative_request` in the JSON record say "requested, NOT obtained" with the route's reason; with `--no-formal` the default request does not apply, and an explicit request attempts no proof (`"attempted": false` in the JSON record, nothing in the report); where the default certificate already records `PROVED_DECLARED_MODEL` the report says "not needed" |
| `pipeline.run(..., prove_target_derivative=True)` | **strict**: no weaker certificate is produced; the result is the refusal |

#### A user-supplied proof for four other kinds: `proof-task`

The route above serves expression targets. Four typed kinds it does not serve
(incremental propensity mean, single-time modified treatment policy mean, the
1/3-quantile threshold root, and the mean under a factorized model with a known
mechanism) have an intake instead of a route: `autoeif proof-task emit` writes a
frozen `Statement.lean` (the core certificate verbatim, `psiFun`, the
theorem with `sorry`, the joined theorem, and the bridge to the bounded-score
affine paths for the nonparametric kinds), and `autoeif proof-task check` (or
`--target-derivative-proof` on `derive-report` / `execute`) accepts a proof of
it only if the runner does:

1. everything outside the proof region is byte-identical to the emitted
   statement (rules out a changed theorem, hypothesis, definition,
   joined theorem or axiom print, and a proof for another task), where "the
   emitted statement" is the one REGENERATED from the user's spec (the task
   directory is compared with it and never trusted);
2. `formal.runner.check_artifact` with the task's recorded expected type,
   binding equations and prelude pins (the runner of every certificate): the source scan
   (no `sorry`, `admit`, `axiom`, metaprogramming, other `set_option`; only
   `set_option maxHeartbeats|maxRecDepth <n> in` is let through, for these
   tasks), the prelude drift check, one compile under the pinned toolchain,
   the audit driver's kernel replay and axiom walk of every declaration, the
   joined theorem's declared type and the `psiFun` binding re-elaborated
   outside the file against a reference rebuilt from the repository's
   preludes, and the allow-list `propext`, `Classical.choice`, `Quot.sound`;
   the candidate and derivative bindings must both hold and the run must have been
   contained (the proof file executes code at check time; the text scan is an
   early refusal, not the defence; see [trust-model.md](trust-model.md)).

The scope on acceptance is `PROVED_BOUNDED_SCORE_PATH_CLASS` (three
nonparametric kinds) or `PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL` (factorized
kind; plain `--require-end-to-end` accepts only the first, the second needs
`--accept-in-model-path-class`), `proof_body: proposal`. The statements come
from one hand-written template per kind; the test suite pins the SHA-256 of the
generated statement on one example specification per kind; see [LLM assistance](llm-assistance.md#6-target-derivative-proof-exists-for-four-typed-kinds)
for the hypotheses and caveats of each kind. Not covered: all QMD paths,
unbounded-score paths, the maximality of the in-model path class, and any
instance the template does not cover (refused, with the reason).

In the request form a failed attempt publishes nothing: its certificate is
generated in a private directory and removed before the core pipeline runs,
so the artifact directory of a fallback holds the core certificate only. A
report of an obtained request always names the path class next to the verdict,
and the generic rendering reads the scope's own row for
`functional_derivative_lean`, so a value added to the scope vocabulary is
reported without a change to the reporting code. `--require-end-to-end` is not
relaxed by the request; see [getting-started.md](getting-started.md) for the
combination table.

Every report prints this link by link, including a list of what was *not*
established, so a reader never has to open the Lean source to find out.

## Proof routes

A route is chosen by **mathematical applicability** — what the model's tangent
space is and what family the estimand belongs to — not by trying theorem names
until one compiles. An estimand with no encoded proof route gets the reason
(every route's declining message), never a guess. Its verdict is
`NUMERICALLY_VERIFIED_ONLY` (exit 10) when the numerical layers pass, and
`FORMAL_VERIFICATION_UNSUPPORTED` (exit 11) when they do not.

Routes are tried in the order the planner builds: the factorized-model routes
first (only for a `factorized` model), then `ALL_ROUTES` in its listed order,
and the first whose mathematical preconditions hold wins. Each route's
`applies`, `name`, `description` and `derivative_binding` live on its class; the
table below is derived from them and from `formal/request_declarations.py`
(the `ProofScope` each route ships), and lists all 26 selectable routes in
planner order. "Relative to the compiled derivative" means the certificate is
stated against the derivative the compiler produced
(`derivative_binding=compiled`; Ψ → DΨ is proved in Lean where an end-to-end
certificate is obtained and is not otherwise, see [trust-model.md](trust-model.md)). Status is read from `tangent_connection`
and `derivative_binding`: a `DECLARED` tangent is reported with scope
CONDITIONAL; this includes the two factorized-model routes.

| Route | Estimand / model it serves | What the generated Lean proves | What it assumes or leaves open | Resulting status (from the route's `ProofScope`) |
|---|---|---|---|---|
| `retained_chain_projection_geometry` | planner-prepended for `factorized` models; the estimand is the one the retained compiled derivative is for (no kind test of its own); the corpus case is the mean with a known `p(A\|X)` (A16), certified through this route with the projection on and not certified with it off (`experiments/projection_ablation`) | Candidate = Σ over the declared retained blocks of E[h\|F_{j+1}] − E[h\|F_j]; membership and normal equations on the geometric span of those blocks | DECLARED retained-block tangent (model-score attainability not proved); relative to the compiled derivative | `FORMALLY_VERIFIED`, scope CONDITIONAL (`tangent_connection=DECLARED`) |
| `dag_block_projection` | planner-prepended for `factorized` models whose factorisation declares a conditional independence | Candidate = Σ_j (E[h\|K_j] − E[h\|G_j]); lies in the span of the DAG blocks; normal equations against every block | The declared independences (hypotheses of the Lean theorem); DECLARED DAG tangent, score attainability not proved; relative to the compiled derivative | `FORMALLY_VERIFIED`, scope CONDITIONAL (`tangent_connection=DECLARED`) |
| `constant_functional_full_tangent` | `constant`; `T = L²₀(P)` | Pathwise derivative of Ψ = c proved to be 0, then the full-tangent theorem | Nothing about the candidate | `FORMALLY_VERIFIED` (`tangent_connection=STRUCTURAL`) |
| `scalar_estimating_equation_threshold` | `estimating_equation` with U = c1·1{Y ≤ θ} + c0 (the quantile); `T = L²₀(P)` | Representer −U/A rendered from the score; A bound to ∂θE[U] by a `HasDerivAt` hypothesis; `candidate_isEIF_of_full_tangent` | A ≠ 0 and `hA`; the implicit-function step (−L/A is the derivative of the root) is **not** proved | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `scalar_estimating_equation_smooth` | `estimating_equation` with U polynomial in θ and fixed thresholds (mean as Z-estimand, least squares through the origin, method of moments); `T = L²₀(P)` | As above, but Lean computes A = ∫∂ₜU(θ) from `hA` by uniqueness of derivatives | `hA`; implicit-function step **not** proved | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `representer_spanned_tangent` | `score_span` model; estimand is the `mean` of the span's own generator | Derivative from the representer, plus a proved membership φ ∈ T; `candidate_isEIF_of_membership` | DECLARED span; the representer is checked numerically against the estimand | `FORMALLY_VERIFIED`, scope CONDITIONAL (`tangent_connection=DECLARED`) |
| `projected_spanned_tangent` | `score_span` model; any estimand with an encoded Riesz representer (`representer_for`) not served by the route above | Normal equations Σᵢ cᵢE[bᵢbⱼ] = E[(h−E[h])bⱼ] and membership; the reusable `AutoEIF.Projection` theorem gives the EIF of ⟪h,·⟫ on T | DECLARED span; det G ≠ 0 (Gram determinant); Lean Ψ only where a functional block exists, otherwise `functional_derivative_lean=NONE` | `FORMALLY_VERIFIED`, scope CONDITIONAL (`tangent_connection=DECLARED`) |
| `representer_full_tangent` | `mean`, `moment`, `ratio_of_means`, `covariance`, `variance`, `iterated_mean`, `cdf`, `polynomial_moment`, `ratio_of_polynomials` (the kinds `representer_for` encodes); `T = L²₀(P)` | dψ = ⟪h,·⟫ built from the estimand; candidate = h − ∫h proved by `ring` plus generated integral linearity; `candidate_isEIF_of_full_tangent`. For every kind in `functional_codegen.COVERED_KINDS` (every kind listed here) also Ψ in Lean and a bridge to `hRepr` | Derivative proved only along bounded affine paths dP_t/dP = 1 + t·s (`PROVED_NAMED_PATH_CLASS`, route-reported); that h represents the declared estimand is otherwise checked numerically | `FORMALLY_VERIFIED` (`tangent_connection=STRUCTURAL`) |
| `expression_representer_full_tangent` | `expression` programs (polynomial/ratio, no `root`/`parameter` nodes) on the `nonparametric` model | Candidate = h − E[h] and membership, for the separately frozen compiler representer h; full-tangent theorem | Relative to the frozen compiled derivative; no Lean proof that D_h is the derivative of the input target; the target-derivative request (on by default in the CLI) uses `expression_target_derivative_full_tangent` for that, see below | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `mar_mean_library_adapter` | `mar_mean`; `potential_outcome_mean` at level 1 | Proved pointwise identity autoeifRaw π m ψ = marMean_eif π m ψ (`field_simp; ring`), then StatLean `marMean_isEIF` transported onto the candidate | π(X) ≠ 0 and the library's MAR hypotheses; tangent is StatLean's coarsening tangent, its correspondence with the declared model is not proved; derivative holds on paths where the clip is inactive | `FORMALLY_VERIFIED`, scope CONDITIONAL (`tangent_connection=DECLARED`) |
| `contrast_of_arms` | `ate`; `T = L²₀(P)` | Each arm certified separately against its own representer, composed by `AutoEIF.Contrast.isEfficientInfluenceFunction_sub` | Overlap π_a ≠ 0 and each arm's centring identity as hypotheses; scope is the meet of the arms (representer-only) | `FORMALLY_VERIFIED` (`tangent_connection=STRUCTURAL`) |
| `nuisance_representer_full_tangent` | `potential_outcome_mean`, `ate` (the families `nuisance_representer_for` encodes); `T = L²₀(P)` | AIPW-family representer h with nuisance functions as Lean binders; candidate = h − centring; `candidate_isEIF_of_full_tangent` | π_a(Z) ≠ 0 and ∫h = centring as hypotheses; that h represents the declared estimand is checked numerically | `FORMALLY_VERIFIED` (`tangent_connection=STRUCTURAL`) |
| `fixed_reference_selected_mean` | `fixed_reference_selected_mean`; `T = L²₀(P)` (restricted tangents refused) | Centring and L² from law-level hypotheses; `hRepr` rendered from the estimand; full-tangent theorem | Law-level hypotheses on the reference population; relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `optimal_rule_value_strict` | `optimal_rule_value` under the declared `unique_argmax_almost_surely`; `T = L²₀(P)` | Centring and L² proved from eighteen law-level fields; full-tangent theorem | The declared uniqueness; says nothing about exceptional (tie) laws, where the target has no gradient | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `incremental_propensity_mean` | `incremental_propensity_mean`; `T = L²₀(P)` | Weighted arm residuals, propensity term and plug-in centred; L² from bounded weights; full-tangent theorem | Law-level hypotheses, no positivity; relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `modified_treatment_policy_mean` | `modified_treatment_policy_mean` (single time, discrete treatment and covariate, policy table); `T = L²₀(P)` | Proved lemmas of the route's prelude through a thin full-tangent adapter | Law hypotheses; relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `incremental_propensity_longitudinal` | `incremental_propensity_longitudinal` (two stages); `T = L²₀(P)` | Representer of Kennedy (2019), Theorem 2 at two stages, bound on each of four treatment cells; telescoping centring, L² from bounded weights | Law hypotheses, no positivity; relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `modified_treatment_policy_longitudinal` | `modified_treatment_policy_longitudinal` (two stages); `T = L²₀(P)` | Representer of Díaz, Williams, Hoffman and Schenck (2023), Theorem 2 at two stages, bound on sixteen cells; centring by the regression and their Theorem 1 recursion; L² from bounded density ratios | Positivity of both stage propensities as a law hypothesis; relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `stochastic_mediation_tilt` | `stochastic_mediation_tilt`; `T = L²₀(P)` | Representer of Díaz and Hejazi (2020), Theorem 2 with the tilt of their Lemma 2, bound on both exposure cells; the tilt identities derived in the prelude; L² from bounded weights | Positivity of the exposure mechanisms and ε > 0 as law hypotheses; relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `transported_mediation` | `transported_mediation`; `T = L²₀(P)` | Representer of Rudolph, Williams and Díaz (2024), Theorem 2, bound on four (population, treatment) cells; v̄ = ū derived by Fubini | Positivity of the selection model and target laws, the regressions' defining conditional expectations; relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `shifted_policy_mean` | `shifted_policy_mean` (continuous treatment shifted by δ); `T = L²₀(P)` | Representer bound almost surely; translation invariance for the compiled target; centring iff the constant is θ | Domination of the translated law by the observed one and a bounded density ratio (law hypotheses, stronger than Diaz et al.'s Assumption 1 alone); relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `stochastic_dose_response` | `stochastic_dose_response`; `T = L²₀(P)` | Representer bound almost surely; domination of the product of marginals derived; centring constant 2ψ | Positivity on the treatment support and a bounded marginal density ϖ (law hypotheses); relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `cox_score_root` | `cox_score_root` (closed risk sets); `T = L²₀(P)`. Target **w = e^β (hazard-ratio scale) by default, not the Cox coefficient β**; with `scale: "log"` the target is β = log w | Representer −(U+κ)/A with the compensator κ and the Jacobian A computed in Lean from the risk-set definitions; E[κ] = 0 by Fubini. Log scale: the same certificate composed with the derivative of log (representer h/w, Jacobian by the chain rule through exp, `lean/proofs/CoxScoreRootLog.lean`) | Implicit-function step **not** proved (either scale); relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `cox_score_operator` | `cox_ph_score_operator` on the `cox_proportional_hazards` model (van der Vaart §25.12.1) | Tangent space derived from the model in Lean (QMD submodel scores, closed span); normal equation B*B a = B*ℓ̇ solved; `candidate_isEIF_of_membership` | Derivative specified on the generators (a coordinate the template fixes); Ψ → DΨ not formalised | `FORMALLY_VERIFIED`, relative to the estimand template (`derivative_binding=estimand_template`) |
| `trajectory_policy_value` | `trajectory_policy_value` (one stage; two stages in the non-Markov model `nmdp`, or the Markov `mdp`) | Representer bound almost surely; bounded ratios and rewards give the weights and L²; centring telescopes to ρ. Markov two-stage case: the compiled representer is projected onto T_M2 and membership and orthogonality proved | Kallus-Uehara Assumptions 1 and 2 are assumed (a sub-class of the theorem's laws); relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |
| `discounted_policy_value` | `discounted_policy_value` (Kallus-Uehara 2022, models M₃ and M₃,b) | Value fixed point, occupancy and its adjoint derived; φ ∈ T₃ ⊕ T₄; tangent derived from the model's clauses | Kallus–Uehara's clauses plus w ≤ C_w, η ≤ C_η; relative to the compiled derivative | `FORMALLY_VERIFIED`, relative to the compiled derivative |

Two further `Route` subclasses are **not selectable**: they are absent from
`ALL_ROUTES` and from the planner, and the pipeline instantiates them itself
with a frozen declaration snapshot (`pipeline.py`). `selected_composition_core`
(`SelectedCompositionCore`) certifies selected-mean expression programs relative
to the retained compiled derivative on `T = L²₀(P)`.
`expression_target_derivative_full_tangent`
(`ExpressionTargetDerivativeFullTangent`) is selected through the
target-derivative request (requested by default in the CLI;
`--no-prove-target-derivative` turns it off; in Python only with
`prove_target_derivative=True`). It adds the source-derivative claim on bounded mean-zero affine paths (not every QMD path)
to the certificate and, for the kinds listed under
[End to end relative to the bounded-score affine paths](#end-to-end-relative-to-the-bounded-score-affine-paths-on-by-default),
closes it in StatLean's selected-path vocabulary.

The restricted-tangent route is checked *before* the full one, and the library
adapter *before* the nuisance representer: where StatLean's own MAR theorem
applies it is strictly stronger, because it builds the derivative from the
functional rather than from a representer AutoEIF supplied. What each of these
establishes differs — see the proof-scope section above.

### The representer schema

This is the one that reuses. For an estimand whose derivative is
`dψ(g) = ⟪h, g⟫` with `h` computable **from the estimand**:

1. define `h` in Lean, rendered from the IR;
2. define `dψ(g) = ∫ h·g dP` as a continuous linear functional — bounded because
   `h ∈ L²(P)`;
3. prove the candidate's L² class equals `h − (∫h)·1`;
4. observe `⟪h − (∫h)·1, g⟫ = ⟪h, g⟫` because `⟪1, g⟫ = 0` on the mean-zero
   subspace — exactly StatLean's `L2ZeroMean = ker integralL2`;
5. apply `candidate_isEIF_of_full_tangent`.

Step 3 is where a wrong candidate dies. It is proved by `ring` (plus generated
linearity, below) against the IR rendering *verbatim*, not by substituting a
textbook formula. Adding a family to this route means supplying its Riesz
representer in `representer_for` — nothing else. That is the test of whether the
abstraction is real, and `tests/test_generality.py` asserts it by certifying raw
moments "without any new Lean".

### The adapter route, and why it is labelled one

`mar_mean_library_adapter` does not re-prove the MAR result; StatLean already
has `marMean_isEIF`. The route *connects* AutoEIF's candidate to it via a
**proved** pointwise identity `autoeifRaw π m ψ = marMean_eif π m ψ`, discharged
by `field_simp; ring` under `π(X) ≠ 0`. Had AutoEIF derived something different,
that equality would fail to compile and no certificate would be issued.

It is deliberately called an adapter: it demonstrates that generated candidates
can be certified against existing formal work, but it applies only where a
matching library theorem exists. It is not a general schema.

## Generated integral linearity

The representer route closes step 3 with `ring`, which treats every `∫…` as an
opaque atom. That works only when the candidate's centring term *is* the single
atom `E[h]`.

Derivations routinely distribute it. For `Ψ = Cov(Y,Z)` the representer
`h = YZ − E[Y]·Z − E[Z]·Y` integrates to one atom, while the derived candidate
carries `−E[YZ] + 2E[Y]E[Z]`. Those agree, but only *because the integral is
linear* — and linearity is a theorem with integrability side conditions, not an
algebraic identity `ring` knows.

`autoeif.formal.integral_linearity` closes that gap by emitting, for each
decomposable expectation body, a Lean theorem proving

```
∫ Σᵢ cᵢ·kᵢ = Σᵢ cᵢ·∫kᵢ
```

from Mathlib's `integral_add`, `integral_const_mul` and `integral_const`.
Integrability of each distinct kernel is an **explicit hypothesis** of the
generated theorem and appears in the report as a regularity assumption.

The trust split matters: Python decides *how to split* the expression, and Lean
decides whether the split is *correct*. A wrong decomposition fails to compile
rather than certifying something false. The generated lemma never mentions the
candidate — a test asserts the word does not appear in its Lean code — so it
cannot smuggle in the conclusion.

With it covariance is `FORMALLY_VERIFIED`, and the third central moment
certifies with no hand-written Lean.

## The audit

`autoeif.formal.runner` does not simply check the exit code.

* It records the **SHA-256 of the exact bytes** handed to Lean, so a report can
  prove the proof it *displays* is the proof that was *checked*.
* It scans the generated source against a **restricted certificate language**:
  a deny-list of command heads (`axiom`, `set_option`, `elab`, `macro`,
  `syntax`, `attribute`, … — `runner._FORBIDDEN_COMMANDS`), checked on *every*
  command token after comments and string literals are removed, an allow-list of
  attributes (`@[simp]`, `@[reducible]`; `runner._ALLOWED_ATTRS`), the single
  permitted `#`-command `#print axioms`, plus regex refusals for
  `sorry`, `admit`, a bespoke `axiom`, `#eval`, any `set_option`, `open Lean`,
  any `#print` other than `#print axioms`, and a hypothesis that assumes the
  conclusion. Such a file is `REJECTED`, not merely un-verified.

  **This is defence in depth, not a capability bound.** The scan is lexical. It
  rejects known-dangerous source forms; it does not define a Lean sublanguage
  and it does not prevent metaprogramming from happening inside a tactic block
  or through a fully qualified API. It is not proof validation either — that is
  the kernel replay's job, below. What it is actually good for is narrower and
  real: it limits which extensions the expected-statement process will load, it
  reduces elaboration-time side effects, and it keeps the certificate's printed
  transcript usable, which is what the transcript/kernel agreement check
  compares against.

* It **replays** the compiled module through the kernel: `AuditDriver.replay`
  re-adds every declaration the module introduced with
  `addDeclCore … (doCheck := true)`, in an environment built only from that
  module's imports. This is the check that establishes the proof terms are
  well-typed, and it is reached by a code path `debug.skipKernelTC` cannot
  disable, because that option is consulted by `Lean.addDecl`.

* It re-elaborates the **declared statement outside the artifact**
  (`AuditDriver.checkBinds`), in the replayed environment, so the certificate does
  not choose the proposition it is checked against. The re-elaborated
  statement names the certificate's own `candidate`, `hRepr` and `deriv`
  definitions, so on its own it establishes the headline's *outer shape*, not
  that those definitions render the canonical IR the report shows. A route may
  additionally supply a `candidate_binding`, which the same external
  elaboration checks as `(candidate …).raw = <IR-rendered term> := rfl`; where a
  route supplies one, that dimension is closed for that route, and where it does
  not, nothing closes it. See "The candidate hash is provenance, not a binding"
  below.
* It reads the main theorem's axioms **from the kernel**, by running
  `lean/audit/AuditDriver.lean` against the compiled module (`importModules` +
  `Lean.collectAxioms`). Anything beyond `propext`, `Classical.choice`,
  `Quot.sound` — in particular `sorryAx` — fails the audit.

  The driver reports `collectAxioms` for **every declaration
  the module introduces**, and `runner` applies the allow-list to every line it
  gets back — so axiom collection and replay have the same coverage, and it
  fails closed at both ends: `check_artifact` *requires* reports for the
  headline theorem and its typed witness and rejects an audit that comes back
  without them, and a `collectAxioms` failure on any other declaration is an
  `ERROR` and a non-zero driver exit rather than a silent omission. The
  allow-list is also applied to every `#print axioms` line the certificate
  printed, but those are the artifact's own output.

  The certificate's own `#print axioms` output is parsed too, and the two must
  agree; a mismatch is a rejection. It is not the evidence, though. A file that
  redefines `#print axioms` prints whatever it likes, and a second file that
  *imports* the certificate inherits that redefinition, because importing an
  artifact makes its elaborator extensions active while the importing file is
  elaborated. The driver never imports the certificate.

  An audit that could not be run — for example a missing driver, a timeout or
  interrupted compilation — is unavailable or incomplete, never a pass. This
  does not refute the candidate; actual audit refusals remain distinct from
  missing resources or incomplete checks.

`report_pdf.audit_certificate` re-checks all of this at typeset time and raises
`CertificateMismatch` on a missing artifact, a stale hash, a candidate-hash
mismatch, a displayed proof that differs from the compiled one, missing axioms,
or `sorryAx`.

### The candidate hash is provenance, not a binding

The candidate's SHA-256 and its canonical IR are emitted into the certificate as
a **comment**. Lean never reads them, and the statement re-elaborated outside
the artifact quotes the certificate's own `candidate` and `deriv` definitions.
So the hash establishes that this file was emitted for this candidate, and its
absence is conclusive — a certificate with no provenance block is refused — but
its presence does not bind the term the kernel checked. A code-generation fault
that emitted a different definition while carrying the same comment would pass
every hash check in the pipeline and the bundle verifier alike; what would catch
it is the numerical layer, or reading the Lean source.

The check that *does* bind it is the route-supplied `candidate_binding`
described above, and it is **per route**: a route that supplies none leaves the
dimension open, and a reader cannot infer from the hash alone that it was
closed.

### A candidate proposal in another arrangement

A candidate submitted through `candidate_override` (a user's formula, a model's
proposal, a shorter form from Simplify) is checked by the **same route and the same
statement** as the system's own candidate; only the term bound by `candidate_binding`
differs. A route proves that the rendered term equals the route's canonical candidate
(`candidate_raw_eq` / `candidate_raw_ae_eq`) and transports the EIF clause along that
equality. The equality proofs do not depend on how the submitted term is arranged: a
correct candidate written differently (another grouping of the same fractions, a
regression written through the data instead of the nuisance, a value function written
as a conditional expectation) is certified as the same function. **What is certified is
the same as for the system's own candidate**, except for one widening of the trusted
base on the quantile route (last bullet; see also [the trust model](trust-model.md),
"Derivative-binding comparison"):

* the certificate is still about the *submitted* candidate: `candidate_binding` is the
  `rfl` equation `(candidate …).raw = <submitted term>`, and the equation to the
  canonical form is proved *in Lean*, with the route's own non-zero-denominator facts;
* no new axiom, no new hypothesis on the law, and no candidate-dependent statement. The
  theorem's type is rendered from the specification;
* where the equality cannot be proved the outcome is a refusal. The two ways it
  can be proved are a case split on the cells the route enumerates (the single-time
  modified treatment policy, transported mediation and incremental propensity routes, for
  a binary treatment) and an almost-sure identity between conditional expectations
  (pull-out, tower, linearity: the policy-value routes and the factorized known-mechanism
  mean), each a Lean lemma in the route's
  prelude (`condExp_weight_q`, `condExp_W1_q1`, `condExp_W0_q0`,
  `condExp_const_add_ae`);
* a literal conditional expectation given the state / a history prefix is rendered
  against the route law's own σ-algebra symbol (`sS`, `sS0 … sH1`): the symbol the law's
  nuisance identities are stated against, so the theorem quantifies over every such
  σ-algebra, in particular the generated one;
* the sympy step proposes only. The coefficients of the `linear_combination` and the
  recognition of a value-function atom are untrusted search; Lean checks the result. For
  the full-tangent threshold route (`scalar_estimating_equation_threshold`, the
  quantile) the *retained derivative binding* of a submitted candidate that is not
  hash-identical to the compiled derivative is the same SymPy comparison every
  template route uses (`EQUAL` / `EQUAL_MOD_CONSTANT`), recorded as a symbolic step
  that Lean does not prove (field `trusted_symbolic_step`) and never reported as Lean-proved; a hash-identical candidate is bound without
  it. The SymPy comparison is then applied to
  a *submitted* term (of untrusted origin), not only to a template rendered from the
  specification. It is the same kind of trust as the template routes, listed in
  `docs/trust-model.md`. The Lean statement about the submitted candidate is unchanged
  and an uncentred or wrong candidate still fails it; the comparison only ties the
  certificate to the compiled derivative.

Refused: a candidate that divides by the propensity in the IPSI route
(`incremental_propensity_mean`: the compiled weight needs no positivity, and the numerical
layer cannot evaluate `1/π` at `π = 0`); the Cox score-operator route (a candidate that
splits the Stieltjes integrals needs integrability and `L0 > 0` on the risk window, which
the law does not state); the Markov routes (`trajectory_policy_value` on `mdp`: the projected weight
`E[η₀η₁ | S₁, A₁]` written as a product of conditional expectations needs the Markov
conditional independence as a Lean lemma). An arrangement that writes the complement of a
registered probability as `1 - p` (for `ate`: `P(X=0 | Z)` as `1 - pi1`, `1{X=0}` as
`1 - 1{X=1}`; for `mar_mean`: `1{R=0}`) is refused unless the specification declares the
binary support (`estimand.treatment_levels` / `indicator_levels` with exactly two levels);
see "Binary support" below.

### Binary support (declared levels)

When the specification declares exactly two levels for the treatment / response indicator,
the core certificate states the binary support and Lean uses it to rewrite complement forms to
the canonical candidate. The end-to-end certificate has no hypothesis about the support. Nothing is added to the trusted base; a specification that declares
no levels produces byte-identical certificates.

* **Contrast (`ate`, route `contrast_of_arms`)**: the theorem gains two explicit hypotheses,
  placed after the arm hypotheses (levels shown for `treatment_levels = [0, 1]`):

  ```lean
  (hbin : ∀ᵐ ω ∂P, X ω = (0 : ℝ) ∨ X ω = (1 : ℝ))
  (hcompl : ∀ᵐ ω ∂P, pi0 (Z ω) = (1 : ℝ) - pi1 (Z ω))
  ```

  `hcompl` is a hypothesis, not a lemma, because the route's propensities are free function
  binders that the statement does not tie to the law of `X`. The bridge `ate_raw_eq`
  becomes `ate_raw_ae_eq` (an almost-sure identity, `candidateATE` transports `MemLp` and
  the mean along it): first the pointwise proof, then a proof that substitutes
  `pi0 = 1 - pi1` and splits on `hbin`. Lean checks every step.
  `hcompl` is not the definition `pi0 := 1 - pi1` because the arm certificates take
  `pi0` and `pi1` as independent registered nuisances (one `_arm_representer` per arm), so
  a definition would change the arm signatures and the undeclared certificate; `hbin` is
  needed for the indicator complement either way.
* **MAR mean (`mar_mean`, and `potential_outcome_mean` at level 1; route
  `mar_mean_library_adapter`)**: no hypothesis is added. The indicator is `ind o.r` built
  from a `Bool`, so binary support is a **theorem** (`coordTrt_binary`), and
  `armComplement : 1{R=0} = 1 - ind o.r` is proved from it; `autoeif_eq_statlean` gains a
  second proof alternative that uses it.
* Not covered: `potential_outcome_mean` at a level other than 1 (route
  `nuisance_representer_full_tangent`) does not state the support; a complement form
  there is still refused.

The report and the certificate's assumptions list state this in words, in a line of their own that
starts with "Binary support (declared by the specification".
A candidate that needs more than these hypotheses (an uncentred or wrong-weight complement
form) is still refused.

## Assumptions

Generated theorems carry hypotheses, and the report lists every one. They fall
into typed kinds (`autoeif.assumptions`): `PROVED`, `STRUCTURAL`, `MODEL`,
`IDENTIFICATION`, `REGULARITY`, `UNVERIFIED`.

Legitimate hypotheses constrain the **model**: `P` is a probability measure;
`h ∈ L²(P)`; a kernel is integrable; `π(X) ≠ 0`; missing at random.

Illegitimate hypotheses constrain the **candidate**. `check_not_circular`
rejects them, and `pipeline.run` enforces it before any certificate is issued.

## Estimands without a proof route

An estimand with no encoded proof route gets the reason. Its verdict is
`NUMERICALLY_VERIFIED_ONLY` (exit 10) when the numerical layers pass, and
`FORMAL_VERIFICATION_UNSUPPORTED` (exit 11) when they do not. A route is never improvised to make a
case pass; `unsupported_reason(spec, candidate)` returns
every route's declining message, joined with `; ` and each prefixed by the
route name. For `expected_conditional_variance` on a nonparametric model, one
of them reads

```
representer_full_tangent: no Riesz representer is encoded for estimand kind
'expected_conditional_variance'; the derivative's representer must be derivable
from the estimand for this route
```

The kind in that message depends on which representers are encoded. A refusal
names the kind and states a reason.

`scripts/stress_matrix.py` regenerates the full picture, including which layer
refused for every probe.

## Re-checking a certificate by hand

This is the only check that requires trusting nothing AutoEIF wrote in Python.
It does still require trusting that the Lean environment in front of you is the
recorded one; see
[security-and-trust.md](security-and-trust.md#what-pinned-does-and-does-not-establish)
for what is checked and what is merely recorded.
See [`lean/README.md`](https://github.com/nanlu99/AutoEIF/blob/main/lean/README.md) for the recorded revision and the exact
`lean` + `LEAN_PATH` invocation. Never run `lake` against a shared StatLean
tree: it treats `.lake/packages` as disposable and will try to delete and
re-clone Mathlib.
