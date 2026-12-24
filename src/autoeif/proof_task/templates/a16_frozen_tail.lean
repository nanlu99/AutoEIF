-- ===== END PROVER REGION (frozen from this line to the end of the file; do not edit) =====

/-! # FROZEN TAIL — type re-check of the three proofs, and the joined theorems

Each `AutoEIF.Final.T*` below elaborates only if the prover-region theorem has EXACTLY the frozen
statement as its type (the statements were elaborated above, before any prover text). -/

theorem _root_.AutoEIF.Final.TA :
    _root_.AutoEIF.Generated.TargetDerivativeAlongModelPaths_Statement.{u} :=
  @_root_.AutoEIF.LLM.target_derivative_along_model_paths

theorem _root_.AutoEIF.Final.TB1 :
    _root_.AutoEIF.Generated.TangentLePathTangent_Statement.{u} :=
  @_root_.AutoEIF.LLM.tangent_le_pathTangent

theorem _root_.AutoEIF.Final.TB2 :
    _root_.AutoEIF.Generated.PathTangentLeTangent_Statement.{u} :=
  @_root_.AutoEIF.LLM.pathTangent_le_tangent

/-- **JOINED CERTIFICATE (end to end).**

Established, for every law `P` of the known-propensity model
`{Q : Q probability, E_Q[Y²] < ∞, law of A given X = π₀ (known)}` satisfying the hypotheses of
the default certificate:

`φ = Y − μ(X, A) + m(X) − Ψ(P)` (the certificate's `candidate`) **is the efficient influence
function of `Ψ(P) = E_P[Y]` relative to the class of bounded-score affine paths
`dP_t = (1 + t·(a(X) + b(X, A, Y))) dP` with `E_P a = 0`, `E_P[b | X, A] = 0`, every one of which
is proved to lie inside the known-propensity model**; that is:

* `φ` lies in the closed linear span of the scores of these paths, which is the closure of the
  certificate's declared tangent space;
* along each such path `t ↦ Ψ(P_t)` (the ORIGINAL target, `∫ Y dP_t`) is differentiable at `0`
  with derivative `⟪φ, s⟫_{L²(P)} = ⟪hRepr, s⟫_{L²(P)}`, `s` the score of the path.

NOT established: that these are ALL the bounded-score affine paths inside the model (maximality
of the tangent set), and differentiability along non-affine or unbounded-score (general QMD)
paths. See `AutoEIF.Generated.Joined_Statement` for the exact formal content. -/
theorem _root_.AutoEIF.Final.joined_certificate : _root_.AutoEIF.Generated.Joined_Statement.{u} :=
  _root_.AutoEIF.Generated.joined_of_frozen _root_.AutoEIF.Final.TA _root_.AutoEIF.Final.TB1

/-- **The declared tangent space IS the tangent space of the path class** (needs T-B1 and T-B2):
`tangent P c0 c1 c2 = pathTangent P c0 c1 c2`. -/
theorem _root_.AutoEIF.Final.declared_tangent_eq_path_tangent :
    _root_.AutoEIF.Generated.DeclaredTangentEqPathTangent_Statement.{u} :=
  _root_.AutoEIF.Generated.declaredTangent_eq_of_frozen
    _root_.AutoEIF.Final.TB1 _root_.AutoEIF.Final.TB2

#print axioms _root_.AutoEIF.Final.TA
#print axioms _root_.AutoEIF.Final.TB1
#print axioms _root_.AutoEIF.Final.TB2
#print axioms _root_.AutoEIF.Final.joined_certificate
#print axioms _root_.AutoEIF.Final.declared_tangent_eq_path_tangent
