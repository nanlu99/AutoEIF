/-!
# Witness: the prelude's hypotheses are satisfiable, not degenerately, the audit mutants
  fail, and the propensity's binding is needed

WHY THIS SECTION EXISTS. A theorem whose hypotheses nothing satisfies compiles and
says nothing. `stochastic_mediation_tilt_isEIF` quantifies over `TiltLaw`; this
section exhibits one finite law at which EVERY field holds jointly (the prelude
above is embedded verbatim, not restated), applies the headline there, shows the
candidate is not zero, and shows that the four audit mutants of
`tests/test_stochastic_mediation.py` (`arm_swap`, `marginal_for_conditional`,
`frozen_tilt`, `lemma_1_block`) FAIL to represent the compiled derivative at the
same law. The two tilt identities are not fields of
`TiltLaw`: the prelude derives them from `E[A | σ(W)] = g` (`nuisance_g`) and the
definitions of the tilt weight, `Φ` and `Φ̄`. §N shows that `nuisance_g` is
load-bearing.

## The law (sixteen atoms `(W, A, Z, V)`)

`W` a fair bit; `g(1 | W) = P(A = 1 | W)` is `1/3` at `W = 0` and `1/2` at `W = 1`;
the mediator mechanism `P(Z = 1 | A, W)` is `1/4, 3/4` (`W = 0`, `A = 0, 1`) and
`1/2, 1/4` (`W = 1`) -- it moves with `(A, W)`, so `e(1 | Z, W) ≠ g(1 | W)`;
`Y = m(A, Z, W) + sgn V` with `m(a, z, w) = a + 2z + w + az` and `V` a fair sign;
the tilt is `ε = 2`. The objects are Boolean tables in the shape
`autoeif.formal.stochastic_mediation_codegen.law_args` gives them (that the codegen's
exact arguments are satisfied is `Generated.generated_law_inhabited`, at the end):
`r_Y = g_δ(A|W)/e(A|Z,W)`, `r_A = g_δ(A|W)/g(A|W)`, `M = m(A, Z, W)`,
`Φ = φ(A, W)`, `Φ̄ = Σ_a φ(a, W) g_δ(a|W)`, `M_ZW = Σ_a m(a, Z, W) g_δ(a|W)`,
`φ(1, W)`, `φ(0, W)`, with `g, e, m, φ` the law's TRUE nuisances -- proved here, not
trusted (`g_is_propensity`, `e_is_propensity_given_ZW`, `nuisance_m_W`,
`phi_def_one`, `phi_def_zero`). `θ = 101/48` (`theta_eq`). The tilt identities,
derived in general by the prelude, are also checked directly at this law
(`tilt_phi_W`, `tilt_one_W`).

Nothing in this section asserts efficiency beyond applying the prelude's headline
at the witness: it shows that the premise set is inhabited, non-degenerately,
that the audit is sharp there, and that the propensity's binding cannot be dropped.
-/
