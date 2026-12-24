# `autoeif._pipeline` (internals)

```{warning}
The pipeline modules are *internal*. Their interfaces are documented
here for understanding the engine; do not import from
`autoeif._pipeline.*` directly in user code — use the public
`autoeif.derive` instead. The names re-exported via this subpackage
may change without notice.
```

The five derivation passes (see {doc}`../theory`); the first four live in this
subpackage:

1. `lower` — AST lowering of `E[…]` / conditionals into nested
   integrals over the canonical joint density.
2. `gateaux_diff` — point-mass Gâteaux derivative.
3. `sift` — Dirac sifter (4 rules: sift / indicator / derivative-sift
   / residual zeroing).
4. `refold` — pattern-matches algebraic fractions back into named
   nuisances.
5. Unified identity loop — `apply_identities` iterates user identities
   together with the always-on `recognise_expectations` auto-identity
   to a fix-point (lives in `autoeif.identities`, not in this
   subpackage).

```{eval-rst}
.. automodule:: autoeif._pipeline.compiler
   :members:
.. automodule:: autoeif._pipeline.engine
   :members:
.. automodule:: autoeif._pipeline.sifter
   :members:
.. automodule:: autoeif._pipeline.refolder
   :members:
```
