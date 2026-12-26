# Causal examples

Working typed specifications for causal estimands. Each block is a complete file:
save it as `spec.json` and run the command under it. The specs are not part of the
example gallery; they are listed here so that you can copy the shape of the
fields that the grammar output does not show (`stages`, `policy` tables,
`factors`, `known_marginal`, `independence`).

AutoEIF derives the influence function of the **observed-data functional**. The
identification assumptions you list in `model.assumptions` are reproduced in the
report and established by nobody: whether the functional is the causal effect you
mean is your claim.

| example | input kind | `--no-formal` | Lean on |
|---|---|---|---|
| [ATE, known propensity](#ate-with-a-known-propensity) | `ate`, `factorized` model | `NUMERICALLY_VERIFIED_ONLY`, 10 | 10, no proof route |
| [ATT](#average-treatment-effect-on-the-treated) | `expression` | `NUMERICALLY_VERIFIED_ONLY`, 10 | 10, no proof route |
| [Causal risk ratio](#causal-risk-ratio) | `expression` | `NUMERICALLY_VERIFIED_ONLY`, 10 | 10, no proof route |
| [Partially linear coefficient](#partially-linear-coefficient) | `expression` | `NUMERICALLY_VERIFIED_ONLY`, 10 | 10, no proof route |
| [Interventional mediation](#stochastic-interventional-mediation) | `stochastic_mediation_tilt` | `NUMERICALLY_VERIFIED_ONLY`, 10 | `FORMALLY_VERIFIED`, 0 |
| [Incremental propensity score intervention](#incremental-propensity-score-intervention) | `incremental_propensity_mean` | `NUMERICALLY_VERIFIED_ONLY`, 10 | `FORMALLY_VERIFIED`, 0 |
| [Modified treatment policy](#modified-treatment-policy) | `modified_treatment_policy_mean` | `NUMERICALLY_VERIFIED_ONLY`, 10 | `FORMALLY_VERIFIED`, 0 |
| [Two-period dynamic regime](#two-period-dynamic-regime) | `modified_treatment_policy_longitudinal` | `NUMERICALLY_VERIFIED_ONLY`, 10 | `FORMALLY_VERIFIED`, 0 |
| [Front-door functional](#front-door-functional) (no spec shown) | `expression` | does not run, `REQUIRED_CHECKS_INCOMPLETE`, 24 | 24 |
| [Not identified](#a-target-that-is-not-identified) | `expression` with `full_data` | `NOT_IDENTIFIED`, 40 | 40 |

Every command is `autoeif derive-report --spec spec.json --out-dir out --no-formal`
for the middle column. Without `--no-formal` (the right column) the run needs the
Lean environment of [getting started](getting-started.md#install); exit 10 then means that no
Lean route exists for the spec, see
[which exit code means what when Lean is on](getting-started.md#which-exit-code-means-what-when-lean-is-on).
The EIF printed by the system is shown as the report prints it, with `Y_star`,
`A_star`, ... the observation at which the function is evaluated and
`psi_plug`, `pi`, `m0`, ... the target and the nuisance functions. Where the
printed candidate is a raw expression, the equivalent textbook form is given; the
printed candidates of the ATE, ATT, risk-ratio, modified-treatment-policy and
dynamic-regime examples were compared with the pathwise derivative of Ψ computed
independently on random finite laws and agreed to better than 1e-8 at every atom.

## ATE with a known propensity

A randomised trial in which P(A = 1 | Z) is known by design: the factor `A | Z` of a
`factorized` model has status `known`. Knowing the propensity does not lower the
bound for the ATE, and the printed candidate is the AIPW function.

```json
{
  "estimand": {
    "kind": "ate",
    "outcome": "Y",
    "treatment": "A",
    "covariate": "Z",
    "levels": [1, 0],
    "treatment_levels": [0, 1]
  },
  "model": {
    "kind": "factorized",
    "observation": ["Z", "A", "Y"],
    "factors": [
      {"of": "Z", "given": [], "status": "unrestricted"},
      {"of": "A", "given": ["Z"], "status": "known"},
      {"of": "Y", "given": ["Z", "A"], "status": "unrestricted"}
    ],
    "assumptions": ["Randomised trial: P(A=1 | Z) is known by design.", "Positivity."]
  }
}
```

```bash
autoeif derive-report --spec spec.json --out-dir out --no-formal
```

Exit **10**, `NUMERICALLY_VERIFIED_ONLY`. The candidate, over the common denominator
π₀(Z)π₁(Z):

```text
(Y_star*pi0(Z_star)*KroneckerDelta(1, A_star) - Y_star*pi1(Z_star)*KroneckerDelta(0, A_star) + psi_0*pi0(Z_star)*pi1(Z_star) - psi_1*pi0(Z_star)*pi1(Z_star) - m0(Z_star)*pi0(Z_star)*pi1(Z_star) + m0(Z_star)*pi1(Z_star)*KroneckerDelta(0, A_star) + m1(Z_star)*pi0(Z_star)*pi1(Z_star) - m1(Z_star)*pi0(Z_star)*KroneckerDelta(1, A_star))/(pi0(Z_star)*pi1(Z_star))
```

that is φ = A(Y − m₁(Z))/π₁(Z) − (1 − A)(Y − m₀(Z))/π₀(Z) + m₁(Z) − m₀(Z) − Ψ.
`autoeif explain-spec` prints the derived tangent space of this model
(`T = T_Z ⊕ T_Y`, the block of `A` removed as known).

## Average treatment effect on the treated

Ψ = E[Y(1) − Y(0) | A = 1] = E[A(Y − m₀(Z))] / E[A], with m₀(z) = E[Y | A = 0, Z = z].
The program fixes the treatment at 0 with a point-mass law `Q0`, averages the
conditional mean over it, and divides by P(A = 1). All three coordinates, the
outcome included, are declared discrete (see
[the tip below](#declare-every-coordinate-discrete)).

```json
{
  "estimand": {
    "kind": "expression",
    "program": {
      "version": 1,
      "definitions": {
        "m0": {
          "op": "expectation",
          "body": {
            "op": "conditional_expectation",
            "body": {"op": "coord", "name": "Y"},
            "given": ["A", "Z"],
            "law": "P"
          },
          "over": ["A"],
          "law": "Q0"
        }
      },
      "body": {
        "op": "div",
        "args": [
          {
            "op": "expectation",
            "body": {
              "op": "mul",
              "args": [
                {"op": "coord", "name": "A"},
                {
                  "op": "sub",
                  "args": [{"op": "coord", "name": "Y"}, {"op": "ref", "name": "m0"}]
                }
              ]
            },
            "over": ["Y", "A", "Z"],
            "law": "P"
          },
          {"op": "expectation", "body": {"op": "coord", "name": "A"}, "over": ["A"], "law": "P"}
        ]
      },
      "laws": {
        "Q0": {"kind": "fixed_finite", "coordinates": ["A"], "support": [["0"]], "weights": ["1"]}
      }
    }
  },
  "model": {
    "kind": "nonparametric",
    "observation": ["Y", "A", "Z"],
    "assumptions": [
      "No unmeasured confounding of A and Y(0) given Z.",
      "Positivity: P(A=0 | Z) > 0 where A=1."
    ],
    "structured_assumptions": [
      {"kind": "discrete", "of": "Y"},
      {"kind": "discrete", "of": "A"},
      {"kind": "discrete", "of": "Z"}
    ]
  }
}
```

Exit **10**, `NUMERICALLY_VERIFIED_ONLY`. The printed candidate is a raw expression
in the joint density `f(Y, A, Z)`, beginning

```text
-(A_star + Integral(A*Integral(-f(Y, A, Z), (Y, -oo, oo), (Z, -oo, oo)), (A, -oo, oo)))*Integral(A*(Y …
```

It equals the textbook function
φ = [A(Y − m₀(Z)) − (1 − A)·π(Z)/(1 − π(Z))·(Y − m₀(Z)) − A·Ψ] / P(A = 1),
with π(z) = P(A = 1 | Z = z) (Hahn 1998).

## Causal risk ratio

Ψ = E[Y(1)] / E[Y(0)] under conditional ignorability, the ratio of two g-formula
means. Coordinates declared discrete, as above.

```json
{
  "estimand": {
    "kind": "expression",
    "program": {
      "version": 1,
      "definitions": {
        "m1": {
          "op": "expectation",
          "body": {
            "op": "conditional_expectation",
            "body": {"op": "coord", "name": "Y"},
            "given": ["A", "Z"],
            "law": "P"
          },
          "over": ["A"],
          "law": "Q1"
        },
        "m0": {
          "op": "expectation",
          "body": {
            "op": "conditional_expectation",
            "body": {"op": "coord", "name": "Y"},
            "given": ["A", "Z"],
            "law": "P"
          },
          "over": ["A"],
          "law": "Q0"
        }
      },
      "body": {
        "op": "div",
        "args": [
          {"op": "expectation", "body": {"op": "ref", "name": "m1"}, "over": ["Z"], "law": "P"},
          {"op": "expectation", "body": {"op": "ref", "name": "m0"}, "over": ["Z"], "law": "P"}
        ]
      },
      "laws": {
        "Q1": {"kind": "fixed_finite", "coordinates": ["A"], "support": [["1"]], "weights": ["1"]},
        "Q0": {"kind": "fixed_finite", "coordinates": ["A"], "support": [["0"]], "weights": ["1"]}
      }
    }
  },
  "model": {
    "kind": "nonparametric",
    "observation": ["Y", "A", "Z"],
    "assumptions": ["No unmeasured confounding given Z.", "Positivity.", "E[Y(0)] != 0."],
    "structured_assumptions": [
      {"kind": "discrete", "of": "Y"},
      {"kind": "discrete", "of": "A"},
      {"kind": "discrete", "of": "Z"}
    ]
  }
}
```

Exit **10**, `NUMERICALLY_VERIFIED_ONLY`. The printed candidate is a raw
expression in `f(Y, A, Z)`; it equals φ = (φ₁ − Ψ·φ₀) / ψ₀ with
φₐ = 1{A = a}(Y − mₐ(Z))/πₐ(Z) + mₐ(Z) − ψₐ.

## Partially linear coefficient

Ψ = E[Cov(X, Y | Z)] / E[Var(X | Z)], the slope of Y on X given Z. It equals θ when
E[Y | X, Z] = θX + g(Z). The program writes it as E[X(Y − E[Y | Z])] / E[X(X − E[X | Z])], and
it needs no `discrete` declaration.

```json
{
  "estimand": {
    "kind": "expression",
    "program": {
      "version": 1,
      "definitions": {},
      "body": {
        "op": "div",
        "args": [
          {
            "op": "expectation",
            "body": {
              "op": "mul",
              "args": [
                {"op": "coord", "name": "X"},
                {
                  "op": "sub",
                  "args": [
                    {"op": "coord", "name": "Y"},
                    {
                      "op": "conditional_expectation",
                      "body": {"op": "coord", "name": "Y"},
                      "given": ["Z"],
                      "law": "P"
                    }
                  ]
                }
              ]
            },
            "over": ["Y", "X", "Z"],
            "law": "P"
          },
          {
            "op": "expectation",
            "body": {
              "op": "mul",
              "args": [
                {"op": "coord", "name": "X"},
                {
                  "op": "sub",
                  "args": [
                    {"op": "coord", "name": "X"},
                    {
                      "op": "conditional_expectation",
                      "body": {"op": "coord", "name": "X"},
                      "given": ["Z"],
                      "law": "P"
                    }
                  ]
                }
              ]
            },
            "over": ["X", "Z"],
            "law": "P"
          }
        ]
      }
    }
  },
  "model": {
    "kind": "nonparametric",
    "observation": ["Y", "X", "Z"],
    "assumptions": ["E[Var(X | Z)] > 0."]
  }
}
```

Exit **10**, `NUMERICALLY_VERIFIED_ONLY`. The printed candidate equals the textbook function
φ = (X − e(Z))·{Y − m(Z) − Ψ·(X − e(Z))} / E[(X − e(Z))²], with m(z) = E[Y | Z = z] and
e(z) = E[X | Z = z] (Robinson 1988); `tests/test_partially_linear_coefficient.py` compares the two
on finite laws in exact fractions.

Keep this spelling. With the product (X − E[X | Z])(Y − E[Y | Z]) in the numerator, the exact
finite-law check reaches its work limit and the run exits 24.

This is the influence function on the nonparametric model. Under the restriction
E[Y | X, Z] = θX + g(Z) on P, the efficient influence function has weights 1/Var(Y | X, Z)
([estimand corpus](estimand-corpus.md#3-blocked-with-a-named-cause)).

## Stochastic interventional mediation

The stochastic interventional mediation parameter of Díaz and Hejazi (2020), kind
`stochastic_mediation_tilt`: θ = E[Σₐ m(a, Z, W)·g_δ(a | W)], where m(a, z, w) = E[Y | A = a, Z = z, W = w]
and the exposure propensity g(a | w) is tilted in its odds, g_δ(1 | w) = ε·g(1 | w) / (ε·g(1 | w) + g(0 | w))
with ε = exp(δ), here ε = 2. The exposure `A` is binary, the mediator `Z` and the covariate `W`
discrete.

```json
{
  "estimand": {
    "kind": "stochastic_mediation_tilt",
    "outcome": "Y",
    "treatment": "A",
    "mediator": "Z",
    "covariate": "W",
    "epsilon": "2"
  },
  "model": {
    "kind": "nonparametric",
    "observation": ["Y", "A", "Z", "W"],
    "assumptions": [
      "No unmeasured confounding of treatment-outcome, mediator-outcome and treatment-mediator relations given W.",
      "Positivity of the treatment mechanism."
    ]
  }
}
```

Exit **10**, `NUMERICALLY_VERIFIED_ONLY`. The candidate, trimmed (`g(1, W)` is the
exposure propensity, `e(1, Z, W)` its mechanism given the mediator, `m` the
outcome regression and `phi` the mediator-averaged regression):

```text
A_star*(2*Y_star*g(1, W_star)/((g(1, W_star) + 1)*e(1, Z_star, W_star)) - psi_plug + 2*(e(1, Z_star, W_star) - 1)*g(1, W_star)*m(1, Z_star, W_star)/((g(1, W_star) + 1)*e(1, Z_star, W_star)) - (g(1, W_star) - 1)*m(0, Z_star, W_star)/(g(1, W_star) + 1) + 2*(g(1, W_star) - 1)*phi(0, W_star)/(g(1, W_star) + 1)**2 - 2*(g(1, W_star) - 1)*phi(1, W_star)/(g(1, W_star) + 1)**2) + (1 - A_star)*(Y_star*(g(1, W_star) - 1)/((e(1, Z_star, W_star) - 1)*(g(1, W_star) + 1)) - psi_plug + 2*g(1, W_star)*m(1, Z_star, W_star)/(g(1, W_star) + 1) + 2*g(1, W_star)*phi(0, W_star)/(g(1, W_star) + 1)**2 …
```

With Lean on the run exits 0 (`FORMALLY_VERIFIED`, route `stochastic_mediation_tilt`,
relative to the compiled derivative).

## Incremental propensity score intervention

Ψ_δ = E_X[(δπ(X)μ₁(X) + (1 − π(X))μ₀(X)) / (δπ(X) + 1 − π(X))]: the mean outcome when
the odds of the binary treatment are multiplied by δ (Kennedy 2019), here δ = 2. `delta`
is a positive rational or the name of a symbolic positive scalar. The
two-stage form is `incremental_propensity_longitudinal`
(`autoeif explain-input --grammar`).

```json
{
  "estimand": {
    "kind": "incremental_propensity_mean",
    "outcome": "Y",
    "treatment": "A",
    "covariate": "X",
    "delta": "2"
  },
  "model": {
    "kind": "nonparametric",
    "observation": ["Y", "A", "X"],
    "assumptions": ["No unmeasured confounding given X."]
  }
}
```

Exit **10**, `NUMERICALLY_VERIFIED_ONLY`. With `pi(x) = P(A = 1 | X = x)`,
`mu0` and `mu1` the arm regressions:

```text
(A_star*Y_star*pi(X_star) + A_star*Y_star + A_star*mu0(X_star)*pi(X_star) - A_star*mu0(X_star) - 2*A_star*mu1(X_star)*pi(X_star) + Y_star*pi(X_star) + Y_star - psi_plug*pi(X_star)**2 - 2*psi_plug*pi(X_star) - psi_plug - mu0(X_star)*pi(X_star)**2 + mu0(X_star)*pi(X_star) + 2*mu1(X_star)*pi(X_star)**2)/(pi(X_star)**2 + 2*pi(X_star) + 1)
```

With Lean on the run exits 0 (`FORMALLY_VERIFIED`, route `incremental_propensity_mean`,
relative to the compiled derivative).

## Modified treatment policy

The mean outcome when a dose `A ∈ {0, 1, 2}` is capped at 1: the policy table
`[[0, 0], [1, 1], [2, 1]]` maps each level to its image, `covariate_levels` lists the
support of the covariate `L`. Positivity of every (A, L) cell is assumed.

```json
{
  "estimand": {
    "kind": "modified_treatment_policy_mean",
    "outcome": "Y",
    "treatment": "A",
    "covariate": "L",
    "levels": [0, 1, 2],
    "covariate_levels": [0, 1],
    "policy": [[0, 0], [1, 1], [2, 1]]
  },
  "model": {
    "kind": "nonparametric",
    "observation": ["Y", "A", "L"],
    "assumptions": ["No unmeasured confounding given L.", "Positivity of every (A, L) cell."]
  }
}
```

Exit **10**, `NUMERICALLY_VERIFIED_ONLY`. The printed candidate is an expanded sum of
products of the cell probabilities `f_A_L(a, l)`, beginning

```text
(Y_star*f_A_L(1, 0)*f_A_L(1, 1)*KroneckerDelta(0, A_star)*KroneckerDelta(0, L_star) + Y_star*f_A_L(1, 0)*f_A_L(1, 1)*KroneckerDelta(0, A_star)*KroneckerDelta(1, L_star) + Y_star*f_A_L(1, 0)*f_A_L(1, 1)*KroneckerDelta(0, L_star)*KroneckerDelta(1, A_star) + Y_star*f_A_L(1, 0)*f_A_L(1, 1)*KroneckerDelta(1, A_star)*KroneckerDelta(1, L_star) + (-f_A_L(1, 0)*f_A_L(1, 1)*f_A_L(2, 0) …
```

It equals m(d(A), L) − Ψ + 1{A = 0}(Y − m(0, L)) + 1{A = 1}·(f(1, L) + f(2, L))/f(1, L)·(Y − m(1, L)).
With Lean on the run exits 0 (`FORMALLY_VERIFIED`, certified relative to the compiled derivative).

## Two-period dynamic regime

A longitudinal regime "treat in each period iff the current covariate is 1":
`stages` lists the (covariate, treatment) pairs in time order, and `policy` has one table
`[a, l, image]` per stage over every cell of {0, 1}².

```json
{
  "estimand": {
    "kind": "modified_treatment_policy_longitudinal",
    "outcome": "Y",
    "stages": [["L1", "A1"], ["L2", "A2"]],
    "policy": [[[0, 0, 0], [0, 1, 1], [1, 0, 0], [1, 1, 1]], [[0, 0, 0], [0, 1, 1], [1, 0, 0], [1, 1, 1]]]
  },
  "model": {
    "kind": "nonparametric",
    "observation": ["L1", "A1", "L2", "A2", "Y"],
    "assumptions": ["Sequential exchangeability.", "Positivity at each stage."]
  }
}
```

Exit **10**, `NUMERICALLY_VERIFIED_ONLY`. The candidate is the sequential-regression EIF
(Díaz et al. 2023, Theorem 1), beginning

```text
A1_star*A2_star*(L1_star*L2_star*Y_star/(g_1(1, L1_star)*g_2(1, L1_star, 1, L2_star)) + L1_star*L2_star*(g_2(1, L1_star, 1, L2_star) - 1)*m_2(1, L1_star, 1, L2_star)/(g_1(1, L1_star)*g_2(1, L1_star, 1, L2_star)) - L1_star*(L2_star - 1)*m_2(0, L1_star, 1, L2_star)/g_1(1, L1_star) + L1_star*(g_1(1, L1_star) - 1)*m_1(1, L1_star)/g_1(1, L1_star) - psi_plug + (1 - L1_star)*m_1(0, L1_star)) + A1_star*(1 …
```

With Lean on the run exits 0 (`FORMALLY_VERIFIED`, route
`modified_treatment_policy_longitudinal`, certified relative to the compiled derivative).

## Front-door functional

No spec is shown for this example. The front-door functional with a binary mediator,
written as an `expression` with a fixed law on the exposure, does not run. With the exposure, the mediator and the outcome
declared discrete the run exits 24 (`REQUIRED_CHECKS_INCOMPLETE`, reason code
`TARGET_CHECK_INCOMPLETE`) because the exact finite-law evaluation of the target does
not finish ("target evaluation work limit exceeded"); with the exposure and the mediator
only it exits 24 for the reason in [the tip below](#declare-every-coordinate-discrete). No
candidate is released in either case; this does not say that the front-door functional has no
EIF.

## A target that is not identified

When the target is a functional of unobserved potential outcomes, declare the
full-data model: `full_data` names the full-data coordinates and their supports, the
`restrictions` you assume, and the coarsening that maps full data to what is observed. With only
consistency (no restriction), the ATE is not identified, and the run says so before any
candidate exists:

```json
{
  "estimand": {
    "kind": "expression",
    "program": {
      "version": 1,
      "definitions": {},
      "body": {
        "op": "sub",
        "args": [
          {
            "op": "expectation",
            "body": {"op": "coord", "name": "Y1"},
            "over": ["Y1"],
            "law": "P"
          },
          {
            "op": "expectation",
            "body": {"op": "coord", "name": "Y0"},
            "over": ["Y0"],
            "law": "P"
          }
        ]
      }
    }
  },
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
        "map": {
          "A": {"op": "coord", "name": "A"},
          "Y": {
            "op": "add",
            "args": [
              {
                "op": "mul",
                "args": [{"op": "coord", "name": "A"}, {"op": "coord", "name": "Y1"}]
              },
              {
                "op": "mul",
                "args": [
                  {
                    "op": "sub",
                    "args": [{"op": "const", "value": "1"}, {"op": "coord", "name": "A"}]
                  },
                  {"op": "coord", "name": "Y0"}
                ]
              }
            ]
          }
        }
      }
    }
  }
}
```

Exit **40**, `NOT_IDENTIFIED`, in both modes: two full-data laws with the same observed law
and different target values (1 and 0) are exhibited and replayed exactly. Randomisation is
a restriction of the form

```json
"restrictions": [
  {"kind": "independence", "left": ["A"], "right": ["Y0", "Y1"], "given": []},
  {"kind": "known_marginal", "of": ["A"],
   "table": [{"cell": {"A": 0}, "prob": "1/2"}, {"cell": {"A": 1}, "prob": "1/2"}]}
]
```

Such a spec exits 22 (`DERIVATION_FAILED`): the full-data target is not decided on the declared
model and no candidate is derived. With `independence` alone the run exits 40, because the
exhibited witness has P(A = 1) = 0, where independence holds trivially and overlap fails.

## Declare every coordinate discrete

An `expression` program that composes conditional expectations (a conditional mean
at a fixed level, then averaged, divided or squared: the ATT, the risk ratio, the squared
outcome regression) yields a candidate containing raw integrals against the joint
density. The exact finite-law numerical layer cannot evaluate those integrals unless every
coordinate, **the outcome included**, is declared discrete. If one is not, the run exits
24 (`REQUIRED_CHECKS_INCOMPLETE`, reason code `NUMERICAL_UNSUPPORTED`), and the numerical
section says "current-law joint density binding is absent" (only `A` declared) or "raw
Lebesgue reference integral has no exact finite-law evaluator" (`A` and `Z` declared, `Y`
not). The fix is in `model.structured_assumptions`:

```json
"structured_assumptions": [{"kind": "discrete", "of": "A"}]
```

fails (exit 24), and

```json
"structured_assumptions": [
  {"kind": "discrete", "of": "Y"},
  {"kind": "discrete", "of": "A"},
  {"kind": "discrete", "of": "Z"}
]
```

runs (exit 10). Declaring `A` and `Z` but not `Y` fails in the same way. The same holds for the risk
ratio and for `E_Z[m₁(Z)²]` with `m₁(z) = E[Y | A = 1, Z = z]`. A program whose conditional
expectations are not composed with a fixed-level average, such as the expected conditional
covariance `E[Cov(X, Y | Z)]` or the partially linear coefficient, needs no declaration.
