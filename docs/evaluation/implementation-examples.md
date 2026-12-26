# Implementation examples and Lean declaration index

Worked details of the average treatment effect (ATE) example (differentiation, numerical checking, estimator output), a second projection example, the sequential policy-value constructions and an index of reusable Lean declarations. The ATE specification is [`examples/specs/ate_aipw.json`](../../examples/specs/ate_aipw.json); [numerical verification](../numerical-verification.md) describes the checks whose records this page illustrates, and [the quickstart](../quickstart.md) describes the estimation interface.

## Input and proof settings

For text fields, the restricted parser accepts declared names and exact constants in supported expressions. It does not execute user text or pass it to unrestricted `eval`, `exec`, or `sympify` calls. Deterministic serialization of the typed intermediate representation gives a reproducible identifier for each formula. Equivalent expressions can have different identifiers.

For supported nonparametric targets the command-line interface requests an original-target derivative proof by default, with fallback to the core certificate. The Python interface takes an explicit request for the additional proof. If the user requires the stronger scope, a core result alone leaves that requirement unmet.

## A second example of projection

Suppose $X$ and $Y$ are independent and square-integrable at $P$. Write $\mu_X=\mathbb E_P[X]$ and $\mu_Y=\mathbb E_P[Y]$. For $\psi(P)=\mathbb E_P[XY]$, the unrestricted EIF at this law is $XY-\mu_X\mu_Y$. In the independence model the EIF is
```math
\phi_{\mathrm{ind}}=\mu_Y(X-\mu_X)+\mu_X(Y-\mu_Y).
```
The removed product $(X-\mu_X)(Y-\mu_Y)$ is orthogonal to the independence model's tangent space.

## Differentiation and simplification

**Input.** The validated statistical specification, including
$\psi(P)=\mathbb E_P[m_1(Z)-m_0(Z)]$ and its distributional dependencies.

**Output.** The retained derivative representer $D_P$ and its simplified
candidate $\phi_{\mathrm{ATE}}$. To compute them, the compiler represents the
joint law by a density $f(z,a,y)$ and introduces
```math
 q_a(z)=\int f(z,a,y)\,dy,\qquad
 n_a(z)=\int y f(z,a,y)\,dy,\qquad f_Z=q_0+q_1,
```
with sums replacing integrals for discrete variables, and expands
$m_a=n_a/q_a$. For the choice $D_P=h_1-h_0$ with
$h_a(O)=\frac{\mathbf 1\lbrace A=a\rbrace f_Z(Z)}{q_a(Z)}\bigl(Y-\frac{n_a(Z)}{q_a(Z)}\bigr)+\frac{n_a(Z)}{q_a(Z)}$,
$\mathbb E_P[D_P]=\psi(P)$. The formal derivative along contamination
is the centered representer
$\phi_{\mathrm{ATE}}(o)=D_P(o)-\psi(P)=\left.\partial_t\psi((1-t)P+t\delta_o)\right\vert_{t=0}$.
After differentiation and integration against the point mass, its density form is
```math
\begin{aligned}
 \phi_{\mathrm{ATE}}(O)={}\sum_{a=0}^1(2a-1)
 \frac{\mathbf{1}\{A=a\}f_Z(Z)}{q_a(Z)}
 \left(Y-\frac{n_a(Z)}{q_a(Z)}\right)\\
 &+\frac{n_1(Z)}{q_1(Z)}-\frac{n_0(Z)}{q_0(Z)}-\psi(P).
\end{aligned}
```
Substituting $m_a=n_a/q_a$ and $e=q_1/f_Z$ gives the ATE EIF
```math
\phi_{\mathrm{ATE}}(O)=m_1(Z)-m_0(Z)+\frac{A\,(Y-m_1(Z))}{e(Z)}-\frac{(1-A)\,(Y-m_0(Z))}{1-e(Z)}-\psi(P).
```
The expressions are algebraically equivalent. Later checks retain the
compiled derivative functional $L(s)=\mathbb E_P[D_P(O)s(O)]$ alongside the candidate.

## Execution of the symbolic rules

The system differentiates the expanded expression using linearity, product
and power rules, and the perturbation of the joint density. It rewrites
division as multiplication by a negative power. When the same term appears
more than once, the system reuses its derivative and the conditions under
which it was obtained. It stops if it cannot differentiate a term that
depends on $P$. After integrating against the point mass, the system
substitutes familiar statistical quantities where possible. Otherwise,
the expanded expression remains available for numerical and formal checks.

## Numerical checks

Numerical checks assess centering, derivative pairings, and tangent
membership at specified test laws. The separately implemented target evaluator
recomputes the original functional under model-valid perturbations and compares
its finite differences with candidate score pairings. This tests the candidate
against the request independently of the compiler's derivative. Finite-law
evaluations use exact rational arithmetic; Gaussian-moment checks use the
model's moment formulas, and continuous checks use NumPy-based quadrature.
The effective tolerance for the finite-law
checks scales with the target's directional derivatives at each test law,
independently of the candidate. Step-size and quadrature refinement assess
numerical stability. The output records the tested laws, directions, errors,
and check statuses.

**Input.** The ATE EIF above, the original ATE target, and
the finite test law $Z\equiv0$, $P(A=1)=1/2$,
$Y\mid A=a\sim\operatorname{Bernoulli}((1+2a)/4)$.
Use the centered score $s=(8/3)\mathbf{1}\lbrace A=1,Y=1\rbrace-1$ and step sizes
$t=10^{-3}$, $5\times10^{-4}$, and $2.5\times10^{-4}$.
The perturbed laws $dP_{\pm t}=(1\pm ts)dP$ are nonnegative at these steps.

**Output.** A numerical record of centering, derivative agreement, and
membership at this test law. The checker recomputes both conditional means
and their outer average under $P_t$ and $P_{-t}$, and records the residuals
```math
 r_0(P)=\mathbb{E}_P[\phi_{\mathrm{ATE}}],\qquad
 r_s(P,t)=\frac{\psi(P_t)-\psi(P_{-t})}{2t}
             -\mathbb{E}_P[\phi_{\mathrm{ATE}}s].
```
The first measures departure from mean zero; the second compares the original
target's finite-difference derivative with the candidate's score pairing.
For this input, $\psi(P)=1/2$ and exact evaluation gives
```math
 r_0(P)=0,\qquad \mathbb{E}_P[\phi_{\mathrm{ATE}}s]=\tfrac12,\qquad
 r_s(P,t)=\frac{t^2}{2(1-t^2)}.
```
The three absolute pairing errors are approximately $5.00\times10^{-7}$,
$1.25\times10^{-7}$, and $3.13\times10^{-8}$.
Thus centering is exact, and the pairing error falls by about a factor of
four when the step is halved. The finite support and zero mean also give
$\phi_{\mathrm{ATE}}\in L^2_0(P)$ at this law.

## Estimator output

In this example, the one-step correction gives the augmented
inverse probability weighted (AIPW) estimator.
Given observations $(Z_i,A_i,Y_i)$ and user-supplied nuisance predictions
$\widehat m_{a,i}$ and $0<\widehat e_i<1$, the exported one-step code, with
plug-in $\widehat\psi_{\mathrm{plug}}=n^{-1}\sum_i(\widehat m_{1,i}-\widehat m_{0,i})$
and matching centering constants, computes
```math
 \widehat\psi_{\mathrm{AIPW}}
 =\frac1n\sum_{i=1}^n\left[
 \widehat m_{1,i}-\widehat m_{0,i}
 +\frac{A_i(Y_i-\widehat m_{1,i})}{\widehat e_i}
 -\frac{(1-A_i)(Y_i-\widehat m_{0,i})}{1-\widehat e_i}
 \right].
```
It also returns the sample standard deviation of the evaluated influence
values divided by $\sqrt n$ as a standard-error estimate.
Nuisance fitting and any cross-fitting occur outside the system.

The exported standard error evaluates the supplied influence values.
Consistency, asymptotic normality, and valid confidence intervals additionally
require the usual conditions on nuisance estimation and remainders; they
are not consequences of the formula certificate alone.

## Sequential policy-value constructions

For a finite horizon, AutoEIF combines rewards, transition laws, and a fixed known
evaluation policy. The model distinguishes Markov restrictions from a full
history-dependent law before projection.

The system handles one-round bandits, two- and three-stage
Markov trajectories, a two-stage full-history trajectory, and discounted
policy values.

For discounted values, the infinite Bellman recursion requires additional
operator rules. The fixed-point module applies implicit differentiation and
an adjoint occupancy identity, then reuses the scalar compiler on the Bellman
operator. Its observation model uses independent transition records, a known
initial law, and discount $0\le\gamma<1$. It also assumes overlap and
conditional independence of reward and next state given the current state
and action.

## Lean declaration index

Selected declarations from the eight extension modules under `lean/statlean_ext/StatLean/AsymptoticStatistics/` (`DQM/`: four modules; `Efficiency/`: one; `ForMathlib/`: three); common module prefixes are omitted in the table.

| Reusable result | Representative Lean declaration |
|---|---|
| Density curves and prescribed QMD scores | `densityCurve`; `exists_qmdPath_of_tendsto_diffQuot` |
| Dominated root-density derivative | `exists_qmdPath_of_dominated_sqrt_deriv` |
| Continuous Fisher information | `exists_qmdPath_of_continuous_fisherInformation` |
| EIF representation on the closure | `IsEfficientInfluenceFunction.topologicalClosure`; `IsEfficientInfluenceFunction.existsUnique_topologicalClosure` |
| General continuous linear extension | `existsUnique_extension_topologicalClosure` |
| $L^2$ convergence and root-density calculus | `tendsto_lintegral_sq_sub_of_tendsto_lintegral_sq`; `sqrt_deriv_eq_half_mul_sqrt`; `tendsto_eLpNorm_two_zero_of_dominated` |

The density-curve implementation extends the local path by setting it equal to the baseline law outside the parameter interval, so a probability measure is supplied for every real parameter without changing the local QMD claim.
