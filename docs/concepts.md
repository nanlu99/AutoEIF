# Concepts

What an efficient influence function is, how AutoEIF (a certifying system for
deriving efficient influence functions) derives one, and — the part
that matters for reading a verdict — what the Lean theorem actually says.

## The object

Let `Ψ` be a functional of a distribution `P`, and let `P_t` be a smooth path
through `P` in a statistical model `𝓜`, with score `s = d/dt log dP_t|₀`. `Ψ` is
**pathwise differentiable** at `P` relative to the tangent space `T ⊆ L²₀(P)` if
there is a `φ ∈ L²₀(P)` with

```
d/dt Ψ(P_t)|₀ = ⟪φ, s⟫ = ∫ φ·s dP     for every s ∈ T.
```

Such a `φ` is an **influence function**. It is unique only up to `T^⊥`, so the
*efficient* influence function is the one that also lies **in** `T` — equivalently
the projection of any influence function onto `T`. Its variance is the
semiparametric efficiency bound.

Three consequences worth internalising, because they explain most of AutoEIF's
design:

1. **An EIF is a property of an estimand *together with a model*.** Change the
   model and you change `T`, and with it both the EIF and the bound. AutoEIF
   therefore refuses a spec without a model, and echoes the model in every
   report.
2. **Restricting the model enlarges the set of influence functions and shrinks
   the bound.** So silently widening a declared tangent space would certify the
   wrong object. Nothing in AutoEIF ever does.
3. **`φ ∈ T` is a separate obligation from `⟪φ, s⟫ = dΨ(s)`.** When `T = L²₀(P)`
   it is free; for a proper subspace it is not, which is why restricted models
   route through `candidate_isEIF_of_membership` and carry an explicit
   membership obligation.

## How AutoEIF derives it

Via the **Gâteaux / von Mises point-mass derivative** — the only one of the
four standard derivation methods (point-mass, tangent-space projection,
conditional-expectation factorisation, Riesz representer; see
[theory](theory.md#why-this-approach)) that reduces to operations a computer
algebra system performs natively.

Perturb toward a point mass at an observation `o*`:

```
P_t = (1 − t)·P + t·δ_{o*},      candidate(o*) = d/dt Ψ(P_t)|₀.
```

This is a formal calculation of a candidate. On a restricted model the
candidate is then checked against `T` and, where it lies outside, projected onto
it. The other methods need steps a CAS cannot perform in general (Riesz
representers and orthogonal projections onto infinite-dimensional subspaces,
heuristic factorisations); AutoEIF uses projection only where a closed form
exists (a finite span, the retained blocks of a factorisation; `autoeif.tangent`,
`autoeif.project_symbolic`). The point-mass calculation needs the product rule,
the quotient rule, the chain rule, and integration against Dirac deltas. All
four are AST operations.

The derivation (`autoeif.derive`) is a compiler with five passes; `autoeif.pipeline.run`
then canonicalises its result into the IR:

| step | module | what it does |
|---|---|---|
| lower | `_pipeline/compiler.py` | `E[·]` and conditionals → nested integrals of joint densities |
| differentiate | `_pipeline/engine.py` | substitute `f_t = (1−t)f + t·δ`, then `diff(·, t).subs(t, 0)` |
| sift | `_pipeline/sifter.py` | evaluate integrals against Dirac deltas |
| refold | `_pipeline/refolder.py` | fractions of marginals → registered nuisances `π(Z)`, `μ(Z)` |
| identities | `identities/_core.py` (`apply_identities`) | fix-point loop over user rules + expectation recognition |
| canonicalise (`pipeline.run`) | `ir.py` | SymPy → closed constructor set, with a provenance hash |

The AIPW example is the clean illustration. Lowering `E_Z[E[Y|R=1,Z]]` produces
a fraction; the quotient rule's `−f·f` and `+f·f` terms cancel algebraically;
sifting the delta isolates `1(R*=1)/π(Z*)·(Y* − μ(Z*))`; and the product rule on
the outer marginal supplies `μ(Z*) − Ψ`. No causal heuristics are involved.

## The canonical IR is the trust boundary

Unrestricted SymPy is not a contract. `autoeif.ir` is: a closed constructor set
(`Const, Obs, Nuisance, ScalarParam, Indicator, Step, StrictStep, Select, Exp,
Expectation, CondExp, EventCondExp, Density, Add, Mul, Pow`, plus the
modified-measure and Stieltjes integral nodes and the `Raw*` nodes; the list is
`autoeif.ir.__all__`), a deterministic S-expression serialisation, and a
SHA-256 over it.

Everything downstream consumes the IR, so the expression shown in the report,
the one the verifiers attack, and the one inside the Lean theorem are renderings
of a single node, so they agree with each other (one generator produced them),
and each quotes its hash. The hash is provenance, not a binding: it appears inside the
certificate as a comment. What ties the Lean definition to the node is the
audit elaborating `(candidate …).raw = <the node's term> := rfl` outside
the artifact, which only the routes that supply a `candidate_binding` do
(see [formal verification](formal-verification.md)).

The IR is also where unsupported constructs are refused. `Heaviside` with value 1 at zero
becomes `Step`, value 0 becomes `StrictStep`, and a conditional expectation
becomes `CondExp`; but a `Heaviside` with any other value at zero (SymPy's
default is 1/2), a surviving `DiracDelta`, or a conditioning set that is not a
list of declared coordinates raises `UnsupportedConstruct` naming the
construct, rather than being approximated.

Floats are refused. Certification is exact, and a float would put rounding into
the hash.

## Verification, and the division of labour

```
SymPy          proposes a candidate           (derivation)
numeric*.py    independently try to falsify   (refutation)
Lean/StatLean  certifies                      (proof)
report.py      states which of those happened (reporting)
```

**AutoEIF proposes an answer; it does not certify itself.** SymPy deciding
`simplify(a − b) == 0` is a heuristic check rather than a proof:
`simplify` is a heuristic normaliser inside the same system that produced the
candidate.

So the verifiers are written directly against the typed spec and share no code
with the derivation. A compiler bug then shows up as *disagreement* rather than
being reproduced on both sides. A fault in a verifier shows up the same way: a
forward difference with `O(h)` error would give a numerical FAIL against a Lean
PASS, which is why central differences are used and not a looser tolerance.

## What the Lean theorem says

```lean
Pathwise.IsEfficientInfluenceFunction P T dψ φ
```

with `dψ` constructed from the estimand or its compiled derivative as
`g ↦ ∫ h·g dP`, never from the candidate as `⟪φ, ·⟫` — the latter would make the
theorem vacuously true.

It does not say anything about your data, about a different model, or about an
estimator's asymptotics. It does carry regularity hypotheses
(square-integrability, kernel integrability, positivity), which are listed in
every report and constrain the *model*, never the candidate.

See [security-and-trust.md](security-and-trust.md) for the full statement of
what is and is not established, and [concepts of the tangent
layer](models-and-tangent-spaces.md) for how `T` is determined.

## Further reading

The [estimand corpus](estimand-corpus.md) lists which estimands reach a typed
kind with a Lean route and names the blocker for each one that does not (for
example the average derivative).
