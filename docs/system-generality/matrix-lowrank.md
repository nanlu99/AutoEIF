# General fixed-rank Gaussian mean adapter

The Python entry is `autoeif.lowrank_gaussian.derive_lowrank_gaussian`. It
takes a `TargetProgram`, a typed `LowRankGaussianModel`, and a separate
`LowRankGaussianPoint`. The same family is available as a version-1
[public request](public-requests.md) from the command line:
`autoeif solve --request REQUEST.json --out-dir DIR --output REPORT.json`,
followed by `autoeif replay-solve` to replay it.

The model has a real unknown mean matrix of fixed shape `(m, n)` and **exact**
rank `r`, with fully observed Gaussian observations and known, fixed positive
definite covariance of their row-major vectorization. The target
language bounds each axis to 1 through 4; every regular rank from 1 through
`min(m, n)` is admitted. This is an engineering bound, not a mathematical
rejection of larger dimensions. Evaluation uses exact rational mean and noise
inputs, with at most 1024 bits each for numerator and denominator and identical
Python/string admission; the parameter model and local paths are real. Unknown covariance,
completion, adaptive entry sampling, rank-zero/boundary points and arbitrary
Gaussian expectations are not supported.

## Geometry and target semantics

Explicit row and column permutations choose an invertible `r`-by-`r` pivot
`A`. In those coordinates the mean is

```text
M(A, R, S) = [[A, R], [S, S A⁻¹ R]].
```

The adapter checks the pivot and exact Schur-complement identity at the supplied
point. Its chart coordinates are the row-major entries of `A`, then `R`, then
`S`, with dimension `r(m+n-r)`. The lower block differential is
`dS A⁻¹ R − S A⁻¹ dA A⁻¹ R + S A⁻¹ dR`. The mean point is not stored inside
the known-model declaration. Permutations choose a chart without implicitly
reordering covariance coordinates. Rank loss and an invalid chart require an
explicit error or rechart, never a pseudoinverse.

Let `B` be the chart derivative in physical row-major coordinates, `Σ` the
known covariance, and `z = vec(Y−M)`. The Gaussian scores have coefficient
matrix `Q = Bᵀ Σ⁻¹`; their information is `G = Bᵀ Σ⁻¹ B`. For a target with
ambient mean Jacobian `J`, the candidate has coefficients

```text
C = J B G⁻¹ Bᵀ Σ⁻¹,       φ(Y) = C z.
```

The target compiler visits the original AST, accepts full current-law
expectations of affine observation integrands, and then composes arithmetic,
stack, transpose, outer product, matrix multiplication, trace and nonsingular
linear solves of the resulting means. It differentiates that function using
SymPy. Native arithmetic-work limits are checked before symbolic construction.
Expectations require structural affine degree after ordinary constructor
simplification; a nonexpanding guard runs before polynomial conversion. Simple
cancellations such as `Y²−Y²+Y` remain affine, while expansion of nonlinear
expressions to discover further cancellations is outside this subgrammar.
The symbolic compilation is a compiler step (see the
[trust model](../trust-model.md)) whose result is checked by the numerical layer. Products of
means are supported; second moments such as `E[Y²]` are refused. Full expectation coordinate order must
match the model's observation order. Denominators and solve determinants must
be nonzero at the point and therefore in a local neighborhood. Every source
node is checked before algebraic simplification can discard an undefined entry.

The separately retained ambient derivative is `J z`. It is emitted directly
from the target compiler's Jacobian, not recovered from the constrained
candidate. The report binds original source, model, point, chart, ordered
coordinates, target values, retained derivative, candidate and coefficient
contract. Replay recomputes all fields. Hashes identify consistent bytes and
do not authenticate an experiment or a mathematical proof.

## Assurance boundary

The result status is `NUMERICALLY_VERIFIED_ONLY`, even though the moment
computations use exact rational arithmetic. The emitted IR is decoded to
check centering, the independently retained target derivative, all tangent
pairings, membership in the declared score span and joint covariance. Known
SPD covariance makes these affine candidates square-integrable. The finite
score-span moment identities are not themselves a kernel certificate.

The `coefficient_contract` exports `center`, `noise_covariance`, `tangent_basis`,
`score_coefficients`, `information`, `target_jacobian`,
`retained_derivative_coefficients`, `derivative_on_chart`, `span_weights`,
`candidate_coefficients` and `candidate_covariance`, all as exact rational
strings. It labels the tangent connection
`DECLARED_GAUSSIAN_EXACT_RANK_SCORE_SPAN`. The finite-span Lean theorem proves
representation and membership conditional on its centered-observation and
covariance hypotheses and this declared tangent; it does not claim the separate
Gaussian score/QMD/rank-stratum tangent theorem. The API supplies no
Gaussian-model Lean certificate, CLT or confidence interval.

The finite-score code generator has separate contract bounds
`1<=n<=64`, `1<=q<=16`, `1<=d<=32`, and `n*n*q*d<=200000`. These bounds describe
the parameterized finite contract; they do not promise that every dimension
within them completes in Lean. Joint Lean certification is exercised at q=6
(2-by-3 rank one) and q=4 (2-by-2 rank two), each conditional on the declared
common score span and covariance.

## Public use

```python
from fractions import Fraction
from autoeif.lowrank_gaussian import (
    LowRankGaussianModel, LowRankGaussianPoint, derive_lowrank_gaussian,
    replay_lowrank_gaussian_report,
)
from autoeif.target import Node, TargetProgram

names = tuple(f"Y{i}{j}" for i in range(2) for j in range(3))
model = LowRankGaussianModel(
    shape=(2, 3), rank=1,
    entry_layout=tuple((name, divmod(k, 3)) for k, name in enumerate(names)),
    known_covariance=tuple(tuple(Fraction(i == j) for j in range(6)) for i in range(6)),
)
point = LowRankGaussianPoint(((1, 2, 3), (2, 4, 6)))
program = TargetProgram(2, (), Node("expectation", args=(
    Node("stack", shape=(2, 3), args=tuple(Node("coord", name=name) for name in names)),
), over=names))
result = derive_lowrank_gaussian(program, model, point)
report = result.to_dict()
assert replay_lowrank_gaussian_report(report).to_dict() == report
```

## Checks

`tests/test_lowrank_gaussian_general.py` and `tests/test_gaussian_fixed_rank.py`
differentiate literal rank-preserving paths and the Gaussian log-density
independently, for rectangular 2-by-3 rank-one, 3-by-4 rank-two, 4-by-3
rank-two, full-rank 3-by-3, row-vector and column-vector models. They cover
products and traces, contrasts and solves, recharting, physical coordinate
permutation with covariance transformation, and replay and IR mutations. A
deliberately wrong Frobenius candidate passes the derivative pairing but fails
the independent score-span and efficiency check under a covariance that mixes
tangent and normal directions. Invalid noise, rank loss, a malformed point or
layout, and unsupported observation semantics are separate refusals. The joint
Lean tests at q=6 and q=4 include a wrong-candidate control on the same route.
