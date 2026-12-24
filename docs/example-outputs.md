# Example outputs

Every block below is the real output of a real run. Regenerate with

```bash
PYTHONPATH=src python scripts/example_gallery.py
```

`tests/test_example_gallery.py` reruns each spec and asserts the verdict here is
still the verdict the pipeline produces, so this page cannot advertise a
capability that has regressed.

Read [getting-started.md](getting-started.md#reading-a-report) for what the
fields mean, and [security-and-trust.md](security-and-trust.md) for what each
verdict does and does not establish.

## `ate_aipw.json`

**Ψ(P) = E_Z[E_P[Y | X=1, Z]] − E_Z[E_P[Y | X=0, Z]]  (ATE)**

Model: nonparametric model on observation (Y, X, Z); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "ate",
    "outcome": "Y",
    "treatment": "X",
    "covariate": "Z",
    "levels": [
      1,
      0
    ],
    "treatment_levels": [
      0,
      1
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "X",
      "Z"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "No unmeasured confounding: Y(a) is independent of X given Z.",
      "Positivity: 0 < P(X = a | Z) for both a = 1 and a = 0.",
      "Consistency: the observed Y equals Y(X)."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          (Y_star*pi0(Z_star)*KroneckerDelta(1, X_star) - Y_star*pi1(Z_star)*KroneckerDelta(0, X_star) + psi_0*pi0(Z_star)*pi1(Z_star) - psi_1*pi0(Z_star)*pi1(Z_star) - m0(Z_star)*pi0(Z_star)*pi1(Z_star) + m0(Z_star)*pi1(Z_star)*KroneckerDelta(0, X_star) + m1(Z_star)*pi0(Z_star)*pi1(Z_star) - m1(Z_star)*pi0(Z_star)*KroneckerDelta(1, X_star))/(pi0(Z_star)*pi1(Z_star))
candidate sha256   7b47344399f00a9e19bb654029f7ef26e50f851037df15f0899699fc5bcf8073
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous UNSUPPORTED   (no continuous Ψ evaluator for estimand kind 'ate')
formal             VERIFIED
  route            contrast_of_arms
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

Warnings:
* continuous numerical verification not attempted: no continuous Ψ evaluator for estimand kind 'ate'; the continuous layer covers these estimand kinds: cdf, constant, covariance, estimating_equation, expected_conditional_variance, iterated_mean, mean, moment, polynomial_moment, ratio_of_means, variance

## `cdf_at_point.json`

**Ψ(P) = P(Y ≤ 1/2) = F_Y(1/2)**

Model: nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "cdf",
    "of": "Y",
    "at": "1/2"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          -Expectation(Heaviside(1/2 - Y, 1)) + Heaviside(1/2 - Y_star, 1)
candidate sha256   f919eb29fdf7e322bda692d280f6204ee5b7f73b3fcac76431bec636377c474a
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   24 score-direction × path checks
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `constant_functional.json`

**Ψ(P) = E_P[1]  (constant functional)**

Model: nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "constant",
    "value": 1
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          0
candidate sha256   c763009b0d0f00ccade455261840f41d566b0cfd7b2a13f3b798ab984db054ff
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   24 score-direction × path checks
formal             VERIFIED
  route            constant_functional_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `covariance.json`

**Ψ(P) = Cov_P(Y, Z)**

Model: nonparametric model on observation (Y, Z); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "covariance",
    "of": "Y",
    "other": "Z"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "Z"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          Y_star*Z_star - Y_star*Expectation(Z) - Z_star*Expectation(Y) + 2*Expectation(Y)*Expectation(Z) - Expectation(Y*Z)
candidate sha256   f7d866b8cd9da8bc7211f7c89b1afac418c25d7741d5e8e5775d693a3f7ea0aa
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   60 score-direction × path checks
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `factorized_known_propensity.json`

**Ψ(P) = E_P[Y]**

Model: factorized model on observation (X, A, Y); T = T_X ⊕ T_Y ⊊ L²₀(P); block(s) A removed as known — p(X) unrestricted; p(A | X) known; p(Y | X, A) unrestricted

```json
{
  "estimand": {
    "kind": "mean",
    "of": "Y"
  },
  "model": {
    "kind": "factorized",
    "observation": [
      "X",
      "A",
      "Y"
    ],
    "factors": [
      {
        "of": "X",
        "given": [],
        "status": "unrestricted"
      },
      {
        "of": "A",
        "given": [
          "X"
        ],
        "status": "known"
      },
      {
        "of": "Y",
        "given": [
          "X",
          "A"
        ],
        "status": "unrestricted"
      }
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "The treatment mechanism p(A | X) is known exactly, not estimated."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          -Expectation(Y - Expectation(Y)) + Expectation(Y - Expectation(Y), X_star) - Expectation(Y - Expectation(Y), A_star, X_star) + Expectation(Y - Expectation(Y), A_star, X_star, Y_star)
candidate sha256   493ea4b13e654d31f3cb9a61e9dad774495db2d36394ffaf7441c5a15679656d
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous UNSUPPORTED   (the continuous layer has no score directions for tangent kind 'factorized': its …)
formal             VERIFIED
  route            retained_chain_projection_geometry
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

Warnings:
* THE REPORTED EIF IS A PROJECTION. The derivation returns the nonparametric influence function, which for this restricted model is not the efficient one; it has been replaced by its projection onto the model's tangent space (conditional-expectation sum over retained unrestricted factor blocks; a projection only for square-integrable inputs at laws of the declared model). The expression that was derived is recorded under 'projected_from_canonical_ir'.
* continuous numerical verification not attempted: the continuous layer has no score directions for tangent kind 'factorized': its directions are defined by an L²(P) projection that is implemented only for finitely supported laws. The discrete layer covers this model.

## `fixed_reference_selected_mean_discrete.json`

**Ψ(P) = ∫ E_P[Y | R=1, X] p_0(X) dcounting(X)  (fixed reference population G_0)**

Model: nonparametric model on observation (X, R, Y); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "fixed_reference_selected_mean",
    "outcome": "Y",
    "indicator": "R",
    "covariate": "X",
    "reference_measure": "counting",
    "reference_law": {
      "points": [
        0,
        1,
        2
      ],
      "weights": [
        "1/2",
        "1/4",
        "1/4"
      ]
    }
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "X",
      "R",
      "Y"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "G_0 is fixed and known, and dominated by the law of X.",
      "Every covariate value with G_0 mass has selected (R = 1) units."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          (Y_star*p_0(X_star)*KroneckerDelta(1, R_star) - p_0(X_star)*y(X_star)*KroneckerDelta(1, R_star))/f_X_R(X_star, 1)
candidate sha256   2eb68de47451f270eba22fbb90e9a010d0dc8c2d9016c5eae9be4e13709f58dd
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous UNSUPPORTED   (no continuous Ψ evaluator for estimand kind 'fixed_reference_selected_mean')
formal             VERIFIED
  route            fixed_reference_selected_mean
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

Warnings:
* continuous numerical verification not attempted: no continuous Ψ evaluator for estimand kind 'fixed_reference_selected_mean'; the continuous layer covers these estimand kinds: cdf, constant, covariance, estimating_equation, expected_conditional_variance, iterated_mean, mean, moment, polynomial_moment, ratio_of_means, variance

## `iterated_mean.json`

**Ψ(P) = E_P[ E_P[Y | Z] ]**

Model: nonparametric model on observation (Y, Z); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "iterated_mean",
    "of": "Y",
    "given": "Z"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "Z"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          Y_star - Expectation(Y)
candidate sha256   074a0c5213dca05af6f61a9da72a675fd16483bc459914b1bc9aa7c796dca050
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   60 score-direction × path checks
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `mar_mean_aipw.json`

**Ψ(P) = E_P[ E_P[Y | R=1, Z] ]  (MAR / AIPW)**

Model: nonparametric model on observation (Y, R, Z); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "mar_mean",
    "outcome": "Y",
    "indicator": "R",
    "covariate": "Z",
    "indicator_levels": [
      0,
      1
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "R",
      "Z"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "Missing at random: Y \u27c2 R | Z.",
      "Positivity: P(R = 1 | Z) is bounded away from 0."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          (Y_star*KroneckerDelta(1, R_star) - psi_plug*pi(Z_star) + mu1(Z_star)*pi(Z_star) - mu1(Z_star)*KroneckerDelta(1, R_star))/pi(Z_star)
candidate sha256   50d2b4a963c014de2990e65c3483ed98ba1207b05b7f754963830bc930a6686e
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous UNSUPPORTED   (no continuous Ψ evaluator for estimand kind 'mar_mean')
formal             VERIFIED
  route            mar_mean_library_adapter
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

Warnings:
* continuous numerical verification not attempted: no continuous Ψ evaluator for estimand kind 'mar_mean'; the continuous layer covers these estimand kinds: cdf, constant, covariance, estimating_equation, expected_conditional_variance, iterated_mean, mean, moment, polynomial_moment, ratio_of_means, variance

## `nonparametric_mean.json`

**Ψ(P) = E_P[Y]**

Model: nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "mean",
    "of": "Y"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "Y is square-integrable under P."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          Y_star - Expectation(Y)
candidate sha256   074a0c5213dca05af6f61a9da72a675fd16483bc459914b1bc9aa7c796dca050
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   24 score-direction × path checks
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `ols_projection_slope.json`

**Ψ(P) = [E_P[X Y] − E_P[X]E_P[Y]] / [E_P[X^2] − E_P[X]E_P[X]]**

Model: nonparametric model on observation (Y, X); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "ratio_of_polynomials",
    "numerator": {
      "_comment": "Cov(X,Y) = E[XY] - E[X]E[Y]",
      "terms": [
        {
          "coeff": 1,
          "moments": [
            {
              "X": 1,
              "Y": 1
            }
          ]
        },
        {
          "coeff": -1,
          "moments": [
            {
              "X": 1
            },
            {
              "Y": 1
            }
          ]
        }
      ]
    },
    "denominator": {
      "_comment": "Var(X) = E[X^2] - E[X]E[X]",
      "terms": [
        {
          "coeff": 1,
          "moments": [
            {
              "X": 2
            }
          ]
        },
        {
          "coeff": -1,
          "moments": [
            {
              "X": 1
            },
            {
              "X": 1
            }
          ]
        }
      ]
    }
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "X"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "Var_P(X) != 0, so the projection slope is defined and pathwise differentiable.",
      "NO linear model is assumed. Psi is the L2 projection coefficient whatever E[Y|X] is."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          (X_star**2*Expectation(X)*Expectation(Y) - X_star**2*Expectation(X*Y) - X_star*Y_star*Expectation(X)**2 + X_star*Y_star*Expectation(X**2) - X_star*Expectation(X)**2*Expectation(Y) + 2*X_star*Expectation(X)*Expectation(X*Y) - X_star*Expectation(X**2)*Expectation(Y) + Y_star*Expectation(X)**3 - Y_star*Expectation(X)*Expectation(X**2) - Expectation(X)**2*Expectation(X*Y) + Expectation(X)*Expectation(X**2)*Expectation(Y))/(Expectation(X)**4 - 2*Expectation(X)**2*Expectation(X**2) + Expectation(X**2)**2)
candidate sha256   9bf9f50bda951197f54774cc5ced90a3a25d0809eb51651b3865c9650c300ab0
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous UNSUPPORTED   (no continuous Ψ evaluator for estimand kind 'ratio_of_polynomials')
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

Warnings:
* continuous numerical verification not attempted: no continuous Ψ evaluator for estimand kind 'ratio_of_polynomials'; the continuous layer covers these estimand kinds: cdf, constant, covariance, estimating_equation, expected_conditional_variance, iterated_mean, mean, moment, polynomial_moment, ratio_of_means, variance

## `polynomial_third_central_moment.json`

**Ψ(P) = E_P[Y^3] + -3·E_P[Y^2]E_P[Y] + 2·E_P[Y]E_P[Y]E_P[Y]**

Model: nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "polynomial_moment",
    "terms": [
      {
        "coeff": 1,
        "moments": [
          {
            "Y": 3
          }
        ]
      },
      {
        "coeff": -3,
        "moments": [
          {
            "Y": 2
          },
          {
            "Y": 1
          }
        ]
      },
      {
        "coeff": 2,
        "moments": [
          {
            "Y": 1
          },
          {
            "Y": 1
          },
          {
            "Y": 1
          }
        ]
      }
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          Y_star**3 - 3*Y_star**2*Expectation(Y) + 6*Y_star*Expectation(Y)**2 - 3*Y_star*Expectation(Y**2) - 6*Expectation(Y)**3 + 6*Expectation(Y)*Expectation(Y**2) - Expectation(Y**3)
candidate sha256   a880045d75282bf75990f4790cb961a220a572fc4d83251d7a5bb4f462cd7e59
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   24 score-direction × path checks
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `potential_outcome_mean.json`

**Ψ_1(P) = E_Z[ E_P[Y | X=1, Z] ]**

Model: nonparametric model on observation (Y, X, Z); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "potential_outcome_mean",
    "outcome": "Y",
    "treatment": "X",
    "covariate": "Z",
    "level": 1,
    "treatment_levels": [
      0,
      1
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "X",
      "Z"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "No unmeasured confounding: Y(1) is independent of X given Z.",
      "Positivity: P(X = 1 | Z) > 0 almost surely.",
      "Consistency: the observed Y equals Y(X)."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          (Y_star*KroneckerDelta(1, X_star) - psi_1*pi1(Z_star) + m1(Z_star)*pi1(Z_star) - m1(Z_star)*KroneckerDelta(1, X_star))/pi1(Z_star)
candidate sha256   579e9edcf6df9a5a512d7cdbbbfff1f462b6dcc7dc78fde26f4809b46e2f29f7
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous UNSUPPORTED   (no continuous Ψ evaluator for estimand kind 'potential_outcome_mean')
formal             VERIFIED
  route            mar_mean_library_adapter
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

Warnings:
* continuous numerical verification not attempted: no continuous Ψ evaluator for estimand kind 'potential_outcome_mean'; the continuous layer covers these estimand kinds: cdf, constant, covariance, estimating_equation, expected_conditional_variance, iterated_mean, mean, moment, polynomial_moment, ratio_of_means, variance

## `quantile_estimating_equation.json`

**Ψ(P) = q(P), the root in [-2, 2] of E_P[U(O, q)] = 0 with U(O, q) = 1{Y <= q} − 1/3**

Model: nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "estimating_equation",
    "parameter": "q",
    "bracket": [
      -2,
      2
    ],
    "score": [
      {
        "indicators": [
          {
            "of": "Y",
            "op": "<=",
            "at": "parameter"
          }
        ]
      },
      {
        "coeff": "-1/3"
      }
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y"
    ],
    "assumptions": [
      "The distribution of Y has a density that is continuous and strictly positive at its 1/3-quantile."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          (1 - 3*Heaviside(-Y_star + q, 1))/(3*f_Y(q))
candidate sha256   02a211cd87143b917d83a5620ba43b67c69b6c0521692013d22d7c7f12a6bbc6
numeric discrete   UNSUPPORTED   (exact rational arithmetic)
numeric continuous PASS   24 score-direction × path checks
formal             VERIFIED
  route            scalar_estimating_equation_threshold
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

Warnings:
* the discrete (exact) numerical layer is inapplicable to this estimand: the score has a threshold that moves with q, so under a finitely supported law E_P[U(O, q)] is a step function of q: the root is not an analytic root, ∂_q E_P[U] is a marginal density that such a law does not have, and the functional is not pathwise differentiable there. The continuous layer is therefore the only independent falsification of the compiled derivative.

## `ratio_of_means.json`

**Ψ(P) = E_P[Y] / E_P[Z]**

Model: nonparametric model on observation (Y, Z); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "ratio_of_means",
    "numerator": "Y",
    "denominator": "Z"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "Z"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "E_P[Z] != 0, so the ratio functional is defined and pathwise differentiable."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          (Y_star*Expectation(Z) - Z_star*Expectation(Y))/Expectation(Z)**2
candidate sha256   5716635950f42aeb231b94d10a145c9dc3a8662a0684bbfb003aa5cf102f0897
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   60 score-direction × path checks
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `restricted_score_span_mean.json`

**Ψ(P) = E_P[Y]**

Model: score_span model on observation (Y); T = closure span{Y_centred} ⊊ L²₀(P) (score span of Y; restricted model)

```json
{
  "estimand": {
    "kind": "mean",
    "of": "Y"
  },
  "model": {
    "kind": "score_span",
    "observation": [
      "Y"
    ],
    "generator": {
      "of": "Y"
    },
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "The submodel's score is the centred coordinate Y \u2212 E_P[Y]."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          Y_star - Expectation(Y)
candidate sha256   074a0c5213dca05af6f61a9da72a675fd16483bc459914b1bc9aa7c796dca050
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   6 score-direction × path checks
formal             VERIFIED
  route            representer_spanned_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `second_moment.json`

**Ψ(P) = E_P[Y^2]**

Model: nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "moment",
    "of": "Y",
    "power": 2
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          Y_star**2 - Expectation(Y**2)
candidate sha256   642c49913e2d0c296d94b4e78e8f45a2d85e405af2c241cdc41875e53be44d2b
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   24 score-direction × path checks
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `slope_through_origin_estimating_equation.json`

**Ψ(P) = beta(P), the root in [-5, 5] of E_P[U(O, beta)] = 0 with U(O, beta) = X Y − beta·X^2**

Model: nonparametric model on observation (Y, X); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "estimating_equation",
    "parameter": "beta",
    "bracket": [
      -5,
      5
    ],
    "score": [
      {
        "monomial": {
          "Y": 1,
          "X": 1
        }
      },
      {
        "coeff": -1,
        "parameter_power": 1,
        "monomial": {
          "X": 2
        }
      }
    ]
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "X"
    ],
    "assumptions": [
      "E_P[X^2] != 0."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          (-X_star**2*beta + X_star*Y_star)/Expectation(X**2)
candidate sha256   8926e44a6600f16a39e9f3111c051d7c28f1762e6e20907bafe3350512a2ebe4
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   60 score-direction × path checks
formal             VERIFIED
  route            scalar_estimating_equation_smooth
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `variance.json`

**Ψ(P) = Var_P(Y) = E_P[(Y − E_P[Y])²]**

Model: nonparametric model on observation (Y); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "variance",
    "of": "Y"
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          Y_star**2 - 2*Y_star*Expectation(Y) + Expectation(Y)**2 - Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)
candidate sha256   baf18057666fa52225c108042fa8ce76787cd896d7161ee5d3730ee1deea03da
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous PASS   24 score-direction × path checks
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

## `wald_late_ratio.json`

**Ψ(P) = [E_P[W Y] − E_P[Y]E_P[W]] / [E_P[W X] − E_P[X]E_P[W]]**

Model: nonparametric model on observation (Y, X, W); T = L²₀(P) (full; locally nonparametric model)

```json
{
  "estimand": {
    "kind": "ratio_of_polynomials",
    "numerator": {
      "_comment": "Cov(Y,W) = E[YW] - E[Y]E[W]",
      "terms": [
        {
          "coeff": 1,
          "moments": [
            {
              "Y": 1,
              "W": 1
            }
          ]
        },
        {
          "coeff": -1,
          "moments": [
            {
              "Y": 1
            },
            {
              "W": 1
            }
          ]
        }
      ]
    },
    "denominator": {
      "_comment": "Cov(X,W) = E[XW] - E[X]E[W]",
      "terms": [
        {
          "coeff": 1,
          "moments": [
            {
              "X": 1,
              "W": 1
            }
          ]
        },
        {
          "coeff": -1,
          "moments": [
            {
              "X": 1
            },
            {
              "W": 1
            }
          ]
        }
      ]
    }
  },
  "model": {
    "kind": "nonparametric",
    "observation": [
      "Y",
      "X",
      "W"
    ],
    "assumptions": [
      "Observations are i.i.d. draws from P.",
      "Relevance: Cov_P(X, W) != 0, so the Wald ratio is defined and pathwise differentiable.",
      "Instrument validity: W is independent of the potential outcomes and of the compliance type.",
      "Exclusion: W affects Y only through X.",
      "Monotonicity: there are no defiers.",
      "The last three are NOT established by AutoEIF. Without them the derived influence function is still correct for Cov(Y,W)/Cov(X,W), but that functional is not a treatment effect."
    ]
  }
}
```

```
verdict            FORMALLY_VERIFIED
candidate          (W_star*X_star*Expectation(W)*Expectation(Y) - W_star*X_star*Expectation(W*Y) - W_star*Y_star*Expectation(W)*Expectation(X) + W_star*Y_star*Expectation(W*X) + W_star*Expectation(X)*Expectation(W*Y) - W_star*Expectation(Y)*Expectation(W*X) - X_star*Expectation(W)**2*Expectation(Y) + X_star*Expectation(W)*Expectation(W*Y) + Y_star*Expectation(W)**2*Expectation(X) - Y_star*Expectation(W)*Expectation(W*X) - Expectation(W)*Expectation(X)*Expectation(W*Y) + Expectation(W)*Expectation(Y)*Expectation(W*X))/(Expectation(W)**2*Expectation(X)**2 - 2*Expectation(W)*Expectation(X)*Expectation(W*X) + Expectation(W*X)**2)
candidate sha256   9c7c6ed304724b8c9015602296463225e8cdf8dbcd3647b666966aecba55fc4c
numeric discrete   PASS   (exact rational arithmetic)
numeric continuous UNSUPPORTED   (no continuous Ψ evaluator for estimand kind 'ratio_of_polynomials')
formal             VERIFIED
  route            representer_full_tangent
  theorem          AutoEIF.Generated.autoeif_certificate
  #print axioms    propext, Classical.choice, Quot.sound
  sorryAx          no
```

> The Lean kernel accepted this certificate and the audit re-checked every declaration it introduces. Whether the certificate's `candidate` definition is the formula displayed above is established only where the report says `candidate_bound`.

Warnings:
* continuous numerical verification not attempted: no continuous Ψ evaluator for estimand kind 'ratio_of_polynomials'; the continuous layer covers these estimand kinds: cdf, constant, covariance, estimating_equation, expected_conditional_variance, iterated_mean, mean, moment, polynomial_moment, ratio_of_means, variance
