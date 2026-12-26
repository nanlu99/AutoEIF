# Nonregularity of point-evaluation targets

This page is a hand-written mathematical derivation, not a generated result.
`autoeif.nonregularity` and `autoeif.nonregular_target` cite it by section
(for example "§6, Theorem A") in the `theorem_reference` of every
nonregularity statement they emit. The exact constants of the explicit witness
laws are recorded in `results/evidence/nonregularity-witness-01/exact-constants.json`
(the witness law $P_0$ at four bandwidths) and
`results/evidence/nonregularity-witness-02/exact-constants.json` (which replays
witness-01 and adds a fifth bandwidth, the Cauchy-Schwarz ratio column, the QMD
remainder of §5(ii), the general-law coefficient bound of §5(iv), the negative
control $P_1$ of §7 and the singular-screen record of §8).

## 0. What this page is for

Two targets evaluate an outcome regression at a single level $c$ of a
continuous exposure: the point dose-response $\Psi_{\mathrm{pt}}$ and the
continuous-threshold policy value $\Psi_{\mathrm{thr}}$ (§2). An explicit
nonregularity witness for them has exact integral constants. This page binds
that witness to a model, a law and a claim. It does four things:

1. it states *which* of three commonly conflated claims the witness
   establishes, for *which* of the two targets, under *which* model;
2. it separates non-identification from nonregularity for
   $\Psi_{\mathrm{pt}}$, which a single combined "version/identification"
   condition would merge;
3. it executes, rather than asserts, every step of the submodel argument, in
   particular the quadratic-mean differentiability, which is proved here in
   closed form for Gaussian residuals;
4. it supplies a *negative control*: an explicit law at which the
   point-evaluation contribution of $\Psi_{\mathrm{thr}}$ cancels and the
   target is regular, so that the theorem for $\Psi_{\mathrm{thr}}$ is visibly
   conditional and not a universal nonexistence claim.

§12 states the general criterion (Theorem C) that `autoeif.nonregularity` cites
when neither template shape is recognised. Theorems A and B are its two template
instances, with the coefficient in closed form, and are proved directly without
its hypothesis (D).

## 1. Three statements that must not be conflated

For a target $\Psi$, a model $\mathcal{M}$ and a law $P\in\mathcal{M}$:

- **(S1) Non-identification.** $\Psi$ is not a well-defined function of $P$ at
  all: two admissible representations of the same law give different values.
  Nothing about gradients arises, because there is no functional to
  differentiate.
- **(S2) Nonregularity.** $\Psi$ *is* a well-defined functional on
  $\mathcal{M}$, but is not pathwise differentiable at $P$ relative to the
  tangent set of $\mathcal{M}$: no $\phi\in L^2_0(P)$ represents the derivative
  along every regular submodel. Then $\Psi$ has no influence function at $P$,
  hence no efficient one.
- **(S3) An invalid singular candidate.** A particular derivation returned an
  expression containing a Dirac in a continuous coordinate. That expression is
  not in $L^2(P)$ and may not be called an influence function. This says
  nothing about whether some *other* $\phi$ exists.

(S3) $\not\Rightarrow$ (S2): a singular expression alone does not prove that no
other EIF exists. `src/autoeif/regularity.py` is written to the same rule, and
its own verdict string says so; §8 records what it emits.

## 2. The observation and the targets as coded

$O=(L,A,Y)$, with $L$ discrete on the two fixture levels
$\mathcal{L}=\lbrace0,1\rbrace$, $A\in\mathbb{R}$ the continuous exposure/dose, and
$Y\in\mathbb{R}$. Write $f_{A,L}(a,l)$ for the joint exposure-covariate density
against (Lebesgue $\times$ counting), $p_L(l)=\int f_{A,L}(a,l)\thinspace da$,
$g(a\mid l)=f_{A,L}(a,l)/p_L(l)$, $g_A=\sum_l f_{A,L}(\cdot,l)$ for the
marginal exposure density, and $m_P(a,l)=E_P[Y\mid A=a,L=l]$. Let $c$ be the
threshold / dose level.

The two corpus inputs are

- `benchmarks/literature_eif/specs/E05_lmtp_threshold_negative.py` (the
  threshold policy, $\Psi_{\mathrm{thr}}$), and
- `benchmarks/literature_eif/specs/E07_dose_response_point_negative.py` (the
  point dose-response, $\Psi_{\mathrm{pt}}$).

The `input_fixture_sha256` block of both evidence files records the SHA-256 of
the input files the evidence was produced from; the files in the repository
need not hash to the same values. The constants depend only on the target
formulas displayed below, which the inputs code, and the lowered targets of the
inputs are pinned by alpha hash in
`tests/test_continuous_nonregularity_point_evaluation.py`. The evidence files key
their entries by these corpus ids (`psi05`, `E05_*` for $\Psi_{\mathrm{thr}}$;
`psi07`, `E07_*` for $\Psi_{\mathrm{pt}}$). Transcribing the inputs literally,
with $m(a,l)=\int y f(y,a,l)\thinspace dy \big/ \int f(y,a,l)\thinspace dy$ and
$f_{A,L}(a,l)=\int f(y,a,l)\thinspace dy$ as coded:

```math
\Psi_{\mathrm{thr}}(P)=\underbrace{\sum_{l}\int m_P(a,l)\,f_{A,L}(a,l)\,\mathbf{1}\{a\le c\}\,da}_{\text{smooth part}}
\;+\;\underbrace{\sum_{l} m_P(c,l)\,P(A>c,\,L=l)}_{\text{point-evaluation part}},
```

```math
\Psi_{\mathrm{pt}}(P)=\sum_{l} m_P(c,l)\,p_L(l).
```

Both evaluate the outcome regression at the single point $a=c$. In
$\Psi_{\mathrm{thr}}$ that evaluation carries the coefficient
$\kappa:=\sum_l P(A>c,L=l)=P(A>c)$; in $\Psi_{\mathrm{pt}}$ it carries the
coefficient $\sum_l p_L(l)=1$. **That asymmetry is the whole difference between
the two theorems below.**

## 3. Two models

**$\mathcal M_{\mathrm{ae}}$ (unrestricted).** All laws of $O$ dominated by
(counting $\times$ Lebesgue²) with $p_L(l)>0$ for $l\in\mathcal{L}$,
$A\mid L=l$ absolutely continuous, and $E_P[Y^2]<\infty$. No condition is placed
on the *version* of $m_P$.

**$\mathcal M_{\mathrm{cont}}$ (the model in which the targets are
functionals).** The sub-collection of $\mathcal M_{\mathrm{ae}}$ satisfying,
for some $\eta>0$ with $N=(c-\eta,c+\eta)$ and every $l\in\mathcal{L}$:

- **(M1) support:** $p_L(l)>0$;
- **(M2) positivity/domination:** $g(\cdot\mid l)$ exists, is continuous and
  strictly positive on $N$, and $\sup_{N}g(\cdot\mid l)<\infty$;
- **(M3) integrability:** $E_P[Y^2]<\infty$;
- **(M4) version/identification:** $a\mapsto m_P(a,l)$ admits a version
  continuous on $N$;
- **(M5) location smoothness:** the conditional density
  $f_{Y\mid A,L}(\cdot\mid a,l)$ is absolutely continuous with location score
  $\ell(y\mid a,l)=-\partial_y\log f_{Y\mid A,L}(y\mid a,l)$ satisfying
  $0<I_{\min}\le I(a,l):=E[\ell(Y\mid a,l)^2\mid A=a,L=l]\le I_{\max}<\infty$
  for $a\in N$, and the location-shift family
  $\beta\mapsto f_{Y\mid A,L}(\cdot-\beta\mid a,l)$ is differentiable in
  quadratic mean at $\beta=0$ with a remainder $O(\beta^4)$ uniform over
  $a\in N,\ l\in\mathcal{L}$.

$\mathcal M_{\mathrm{cont}}^-$ is the variant in which $N$ is replaced by the
one-sided neighbourhood $N^-=(c-\eta,c]$ in the continuity and positivity
requirements of (M2) and in (M4); the bound $\sup_N g(\cdot\mid l)<\infty$ of
(M2) and condition (M5) are kept on the two-sided $N$ wherever
$g(\cdot\mid l)>0$. Every law of $\mathcal M_{\mathrm{cont}}$ belongs to
$\mathcal M_{\mathrm{cont}}^-$.

*Convention.* From §5 onward, continuity and positivity on $N$ are read on $N^-$
in the one-sided model, while every supremum over $N$ and the constants of (M5)
refer to the two-sided $N$ in both models. Every bound below is an *upper* bound
on a quantity supported by the exposure, so each remains valid when the right
half of $N$ carries no exposure mass; and the two quantities that must not be
upper-bounded away, $b_h(c)=h^{-1/2}$ and the coefficient $\kappa$, are
unaffected.

**Why (M4) makes the targets functionals.** Under (M2), $g(\cdot\mid l)>0$ on
$N$, so $P$-a.e. on $N$ and Lebesgue-a.e. on $N$ coincide there. Two
versions of $m_P(\cdot,l)$ continuous on $N$ that agree Lebesgue-a.e. on $N$
agree at every point of $N$, $c$ included. Hence $m_P(c,l)$ is determined by
$P$ and $\Psi_{\mathrm{thr}},\Psi_{\mathrm{pt}}$ are well defined on
$\mathcal M_{\mathrm{cont}}$. The same holds on $\mathcal M_{\mathrm{cont}}^-$
because $c$ is a limit point of $N^-$, so
$m_P(c,l)=\lim_{a\uparrow c}m_P(a,l)$ is forced. Conditional means off the
support of $A$ may be assigned arbitrarily; the density-weighted integrands
there are defined to be $0$, so the coded ratios are not literal $0/0$.

## 4. (S1): both targets fail to be functionals on $\mathcal M_{\mathrm{ae}}$

**Proposition 1 (non-identification; $\Psi_{\mathrm{pt}}$ and the
point-evaluation part of $\Psi_{\mathrm{thr}}$).** Let
$P\in\mathcal M_{\mathrm{ae}}$ and let $\kappa_0=\sum_l p_L(l)>0$ for
$\Psi_{\mathrm{pt}}$, respectively $\kappa=P(A>c)$ for $\Psi_{\mathrm{thr}}$. If
the relevant coefficient is nonzero, then for every $v\in\mathbb{R}$ there is an
admissible version of $m_P$ under which the coded expression takes the value
$v$. Hence neither coded expression defines a function of $P$ on
$\mathcal M_{\mathrm{ae}}$.

*Proof.* $A\mid L=l$ is absolutely continuous, so $P(A=c)=0$ and $\lbrace A=c\rbrace$ is
$P$-null. If $m$ is a version of $E_P[Y\mid A,L]$ then so is $\tilde m$ with
$\tilde m(a,l)=m(a,l)$ for $a\ne c$ and $\tilde m(c,l)=\lambda_l$ for arbitrary
$\lambda_l\in\mathbb{R}$: the defining identity
$E[Y\mathbf 1_B]=E[\tilde m(A,L)\mathbf 1_B]$ is unaffected by a change on a
null set. The coded $\Psi_{\mathrm{pt}}$ then equals
$\sum_l\lambda_l p_L(l)$ and the coded $\Psi_{\mathrm{thr}}$ changes by
$\sum_l(\lambda_l-m(c,l))P(A>c,L=l)$; since the coefficients are nonzero, both
range over all of $\mathbb{R}$. The smooth part of $\Psi_{\mathrm{thr}}$ is
unchanged, being an integral. $\square$

This is (S1), and it is the *only* statement available in
$\mathcal M_{\mathrm{ae}}$. It is not a nonregularity result: there is nothing
to differentiate. Everything below therefore works in
$\mathcal M_{\mathrm{cont}}$, where Proposition 1 does not apply because (M4)
removes exactly the freedom it exploits.

## 5. The submodel family, with every step executed

The argument is a bump-submodel construction with five obligations: membership
in the declared model, quadratic-mean differentiability, normalisation of the
scores, the target along the path, and every limit step. Each is discharged
below.

Fix $P\in\mathcal M_{\mathrm{cont}}$ (resp. $\mathcal M_{\mathrm{cont}}^-$), let

```math
K(u)=(1-u^2)^2\,\mathbf{1}\{|u|\le1\},\qquad
b_h(a)=h^{-1/2}K\!\left(\frac{a-c}{h}\right),\qquad 0<h<\eta ,
```

and define $P_{t,h}$ by leaving the law of $(A,L)$ fixed and shifting the
outcome conditional:

```math
f^{(t,h)}_{Y\mid A,L}(y\mid a,l)=f_{Y\mid A,L}\big(y-t\,b_h(a)\,\big|\,a,l\big),
\qquad |t|<1 .
```

**(i) Model membership.** $K$ and $K'$ both vanish at $u=\pm1$, so
$b_h\in C^1(\mathbb{R})$ with $\operatorname{supp}b_h=[c-h,c+h]\subset N$
(because $h<\eta$), and $\lVert b_h\rVert_\infty=b_h(c)=h^{-1/2}<\infty$. The law of $(A,L)$ is untouched, so
(M1), (M2) hold verbatim. The shift is a pure location shift, so

```math
m_{t,h}(a,l)=m_P(a,l)+t\,b_h(a)
\tag{*}
```

*exactly*, which is continuous on $N$ (resp. $N^-$), so (M4) holds; and
$E_{t,h}[Y^2]\le 2E_P[Y^2]+2\lVert b_h\rVert_\infty^2<\infty$, so (M3) holds. (M5) is
invariant under a location shift by a bounded function. Hence
$P_{t,h}\in\mathcal M_{\mathrm{cont}}$ (resp. $\mathcal M_{\mathrm{cont}}^-$)
for every $|t|<1$ and every $0<h<\eta$. *Obligation "membership in the declared model": discharged.*

**(ii) QMD of each submodel with $h$ fixed.** Write $\beta=t\thinspace b_h(a)$ and let

```math
G(\beta)=\Big\|\sqrt{f(\cdot-\beta\mid a,l)}-\sqrt{f(\cdot\mid a,l)}
-\tfrac{\beta}{2}\,\ell(\cdot\mid a,l)\sqrt{f(\cdot\mid a,l)}\Big\|^2_{L^2(dy)}
```

be the univariate location remainder. By (M5), $G(\beta)\le C\beta^4$ uniformly
on $N\times\mathcal{L}$ for $|\beta|\le1$. Since only the $Y$-conditional moves,

```math
\Big\|\sqrt{p_{t,h}}-\sqrt{p_0}-\tfrac{t}{2}\,s_h\sqrt{p_0}\Big\|^2_{L^2(\mu)}
=E_P\big[G\big(t\,b_h(A)\big)\big]
\le C\,t^4\,E_P\big[b_h(A)^4\big]
= O(t^4)=o(t^2)
```

for each *fixed* $h$, because
$E_P[b_h(A)^4]=h^{-1}\int K^4(u)\thinspace g_A(c+hu)\thinspace du<\infty$. So $P_{t,h}$ is QMD at
$t=0$ with score

```math
s_h(O)=b_h(A)\,\ell(Y\mid A,L),\qquad E_P[s_h]=0 ,
```

the mean-zero property following from $E[\ell(Y\mid a,l)\mid A=a,L=l]=0$. No
uniformity in $h$ is claimed or needed: QMD is required of each submodel
separately, while it is the *score norms* that must be uniform, and they are
(next step). *Obligation "QMD": discharged.*

*The Gaussian instance, in closed form.* If $Y\mid A=a,L=l\sim N(m_P(a,l),1)$
then $\ell(y\mid a,l)=y-m_P(a,l)$, $I\equiv1$, and $G$ is computable exactly
from $\int\sqrt{\varphi_\beta\varphi_0}=e^{-\beta^2/8}$ and
$\int\tfrac{\beta}{2}\thinspace\varepsilon\sqrt{\varphi_0\varphi_\beta}=\tfrac{\beta^2}{4}e^{-\beta^2/8}$:

```math
G(\beta)=2+\frac{\beta^2}{4}-2e^{-\beta^2/8}-\frac{\beta^2}{2}e^{-\beta^2/8}
=\frac{3}{64}\beta^4-\frac{5}{1536}\beta^6+O(\beta^8),
```

and $\sup_{0<|\beta|\le1}G(\beta)/\beta^4=3/64$. So (M5) holds with $C=3/64$.
The $\beta^2$ terms cancel identically; that cancellation *is* quadratic mean
differentiability, and it is why the standard assertion is in fact true here.

**(iii) Normalisation of the scores.**

```math
\|s_h\|_{L^2(P)}^2=E_P\big[b_h(A)^2\, I(A,L)\big]
=\int K(u)^2\,\Big(\sum_l p_L(l)\,g(c+hu\mid l)\,I(c+hu,l)\Big)\,du
\;\le\; I_{\max}\Big(\sup_{N}g_A\Big)\int_{-1}^{1}K^2 ,
```

with $\int_{-1}^{1}(1-u^2)^4\thinspace du=\tfrac{256}{315}$. The bound is finite and
**independent of $h$**. At the witness law $P_0$ of §11 it is exact:
$\lVert s_h\rVert^2=256/315$ for every $h$. *Obligation "normalisation": discharged.*

**(iv) The target along the path, with no limit interchange.** By (*) and
because the law of $(A,L)$ is fixed, both targets are *affine* in $t$:

```math
\Psi_{\mathrm{pt}}(P_{t,h})=\Psi_{\mathrm{pt}}(P)+t\,b_h(c)=\Psi_{\mathrm{pt}}(P)+t\,h^{-1/2},
```

```math
\Psi_{\mathrm{thr}}(P_{t,h})=\Psi_{\mathrm{thr}}(P)
+t\Big[\underbrace{\sum_l p_L(l)\int_{c-h}^{c} b_h(a)\,g(a\mid l)\,da}_{=:R_h}
+\kappa\,h^{-1/2}\Big].
```

Affine, hence $\tfrac{d}{dt}\big\vert_{t=0}$ is exact and no differentiation under
an integral sign, dominated convergence, or interchange of limits is used
anywhere. *Obligation "target definition along the path": discharged.* The
remainder is controlled outright:

```math
|R_h|\le\Big(\sup_N g_A\Big)\,h^{-1/2}\int_{c-h}^{c}K\!\left(\tfrac{a-c}{h}\right)da
=\Big(\sup_N g_A\Big)\sqrt h\int_{-1}^{0}K
=\frac{8}{15}\Big(\sup_N g_A\Big)\sqrt h\;\longrightarrow\;0 .
```

*Obligation "every limit step": the only limits in the argument are
$\sqrt h\to0$ and $h^{-1/2}\to\infty$, both elementary and both displayed.*

## 6. (S2): the two theorems, and exactly how they differ

Recall the definition being negated: $\Psi$ is pathwise differentiable at $P$
relative to the tangent set $\mathcal{T}(P)$ of $\mathcal{M}$ iff there is
$\phi\in L^2_0(P)$ with $\tfrac{d}{dt}\Psi(P_t)\big\vert_{t=0}=E_P[\phi\thinspace s]$ for
every QMD submodel $\lbrace P_t\rbrace\subset\mathcal{M}$ with score $s$. Such a $\phi$ is
a gradient; an influence function is a gradient, and the EIF is the one lying in
the closed linear span of $\mathcal{T}(P)$. No gradient $\Rightarrow$ no
influence function $\Rightarrow$ no EIF.

**Theorem A (point dose-response).** Let $P\in\mathcal M_{\mathrm{cont}}$
(resp. $\mathcal M_{\mathrm{cont}}^-$) and let $\mathcal{M}$ be any model with
$P\in\mathcal{M}\subseteq\mathcal M_{\mathrm{cont}}$
(resp. $\mathcal M_{\mathrm{cont}}^-$) containing the submodels
$\lbrace P_{t,h}\rbrace$ of §5 for all small $h>0$. Then $\Psi_{\mathrm{pt}}$ is not
pathwise differentiable at $P$ relative to $\mathcal{T}(P)$, and has no
influence function, in particular no efficient one, at $P$.

*Proof.* Suppose $\phi\in L^2_0(P)$ were a gradient. By §5(iv) and
Cauchy-Schwarz with §5(iii),

```math
h^{-1/2}=\Big|\tfrac{d}{dt}\Psi_{\mathrm{pt}}(P_{t,h})\big|_{t=0}\Big|
=\big|E_P[\phi\,s_h]\big|\le\|\phi\|_2\,\|s_h\|_2
\le\|\phi\|_2\Big(I_{\max}\,\sup_N g_A\cdot\tfrac{256}{315}\Big)^{1/2}=:C_\phi<\infty
```

for every $0<h<\eta$. Letting $h\downarrow0$ gives $\infty\le C_\phi$. $\square$

**Remark A1 (unconditional within this model).** The coefficient of the point
evaluation in $\Psi_{\mathrm{pt}}$ is $\sum_l p_L(l)=1$, which cannot vanish.
There is therefore *no* cancelling law for $\Psi_{\mathrm{pt}}$ inside
$\mathcal M_{\mathrm{cont}}$ or $\mathcal M_{\mathrm{cont}}^-$: Theorem A
applies at every law of either model.

**Theorem B (threshold policy).** In the same setting, assume additionally the
**coefficient condition**

```math
\kappa=P(A>c)>0 .
```

Then $\Psi_{\mathrm{thr}}$ is not pathwise differentiable at $P$ relative to
$\mathcal{T}(P)$, and has no influence function at $P$.

*Proof.* As above, with
$\big|\tfrac{d}{dt}\Psi_{\mathrm{thr}}(P_{t,h})\big\vert_{t=0}\big|
\ge\kappa\thinspace h^{-1/2}-\tfrac{8}{15}\big(\sup_N g_A\big)\sqrt h\to\infty$ while the
right-hand bound $C_\phi$ is the same finite constant. $\square$

**Remark B1 (when the condition is automatic, and when it is not).** Under the
two-sided (M2), $g(\cdot\mid l)>0$ on $(c,c+\eta)$ forces $\kappa>0$, so inside
$\mathcal M_{\mathrm{cont}}$ the coefficient condition is automatic and
Theorem B is not vacuous at any law of that model. It is
$\mathcal M_{\mathrm{cont}}^-$ (one-sided positivity, $c$ at the right edge of
the exposure support) that admits $\kappa=0$. §7 exhibits such a law. This is
precisely why Theorem B carries a hypothesis and Theorem A does not, and why
neither is stated as a universal nonexistence claim.

## 7. The negative control: a law where the threshold target's point evaluation cancels

**The law $P_1\in\mathcal M_{\mathrm{cont}}^-$.** $L$ fair on $\lbrace0,1\rbrace$;
$A\mid L=l\sim\mathrm{Uniform}[0,\tfrac12]$ (density $2$);
$Y\mid A=a,L=l\sim N(a,1)$; $c=\tfrac12$. Then $g\equiv2>0$ on the support,
$g\le2$ everywhere, and
$m_{P_1}(a,l)=a$ is continuous on $N^-=(\tfrac12-\eta,\tfrac12]$, so
$\mathrm{(M2)}^-$, $\mathrm{(M4)}^-$ and (M5) hold and $m_{P_1}(c,l)=\tfrac12$ is identified as
$\lim_{a\uparrow c}a$. And $\kappa=P(A>\tfrac12)=0$.

**Proposition 2.** At $P_1$:

1. $\Psi_{\mathrm{thr}}(P_1)=\int_0^{1/2}a\cdot2\thinspace da+\tfrac12\cdot0=\tfrac14=E_{P_1}[Y]$,
   and indeed the point-evaluation term of $\Psi_{\mathrm{thr}}$ vanishes
   identically on a neighbourhood of $P_1$ in $\mathcal M_{\mathrm{cont}}^-$
   with $\operatorname{supp}A\subseteq(-\infty,c]$, so there
   $\Psi_{\mathrm{thr}}(\cdot)\equiv E[Y]$, which *is* pathwise differentiable
   with influence function $Y-\Psi_{\mathrm{thr}}$.
2. Along the very same paths $P_{t,h}$,
   $\tfrac{d}{dt}\Psi_{\mathrm{thr}}(P_{t,h})\big\vert_{t=0}=2\sqrt h\cdot\tfrac{8}{15}=\tfrac{16}{15}\sqrt h\to0$
   while $\lVert s_h\rVert^2=2\int_{-1}^{0}K^2=2\cdot\tfrac{128}{315}=\tfrac{256}{315}$,
   so the ratio $\big|\tfrac{d}{dt}\Psi_{\mathrm{thr}}\big|/\lVert s_h\rVert_2$
   *decreases* along the sequence $h\downarrow0$ and is bounded by its first
   entry. The Cauchy-Schwarz contradiction does not arise: the proof of
   Theorem B fails at $P_1$ exactly where its hypothesis fails.
3. $\Psi_{\mathrm{pt}}(P_1)=\tfrac12$ and
   $\tfrac{d}{dt}\Psi_{\mathrm{pt}}(P_{t,h})\big\vert_{t=0}=h^{-1/2}\to\infty$
   against the same bounded score norms. Theorem A still applies.

Exact values are in
`results/evidence/nonregularity-witness-02/exact-constants.json`, block
`negative_control_law_P1`.

**Remark 2 (a second, model-level cancellation, stated, not executed).** If the
model restricts $m(\cdot,l)$ to a finite-dimensional family, e.g.
$m(a,l)=\beta_0+\beta_1 a$, then the paths $P_{t,h}$ leave the model, the
theorems' hypotheses fail, and $\Psi_{\mathrm{pt}}=\beta_0+\beta_1c$ is a smooth
function of a Euclidean parameter and is regular. This is the parametric case
that Kennedy, Ma, McHugh and Small (*Non-parametric methods for doubly robust
estimation of continuous treatment effects*, JRSS-B 79(4), 2017) contrast with
their statement that the nonparametric $\theta(a)$ is not pathwise
differentiable. It is recorded here as a scope
limitation; that EIF is not derived here and no claim is made about it.

## 8. (S3): what the implementation reports, and why that is a different claim

Running the two corpus inputs through `autoeif.derive` yields, for both:

```text
eif_claim = NOT_AN_L2_FUNCTION
regularity.status = SINGULAR_TERM_SURVIVES
is_efficient_influence_function = False
```

together with four surviving `DiracDelta(A_star - c)` occurrences over the
continuous coordinate $A$, and the verdict string

> "... it is not an element of L2(P) and must NOT be presented as an efficient
> influence function. **Whether the target parameter admits an EIF at all is a
> separate question this check does not decide.**"

(recorded in the `engine_singular_screen` block of
`results/evidence/nonregularity-witness-02/exact-constants.json`). That is (S3)
and only (S3). The screen is a statement about the candidate; it is selected by
structure (a Dirac in a continuous coordinate, unsifted, with non-vanishing
coefficient), not by benchmark identity, and it deliberately stops short of
(S2). (S2) for these inputs is supplied by Theorems A and B above, which are
selected on the basis of the declared model and target, never by the presence
of a Dirac. Only the general route of §12, used when neither template shape is
recognised, reads the singular part of the compiled derivative, and it reaches
(S2) only through the declared model *and* hypothesis (D) of Theorem C; a
singular candidate alone never does.

## 9. Binding table

| Target | Model | Established | Not established here |
|---|---|---|---|
| $\Psi_{\mathrm{pt}}$ | $\mathcal M_{\mathrm{ae}}$ | (S1), Prop. 1 | none |
| $\Psi_{\mathrm{pt}}$ | $\mathcal M_{\mathrm{cont}}$, $\mathcal M_{\mathrm{cont}}^-$ | (S2), Thm. A, every law of the model | laws violating (M5) |
| $\Psi_{\mathrm{pt}}$ | the corpus input | (S3), §8 | none |
| $\Psi_{\mathrm{thr}}$ | $\mathcal M_{\mathrm{ae}}$ | (S1) for the point term, Prop. 1 | none |
| $\Psi_{\mathrm{thr}}$ | $\mathcal M_{\mathrm{cont}}$ | (S2), Thm. B ($\kappa>0$, automatic there) | laws violating (M5) |
| $\Psi_{\mathrm{thr}}$ | $\mathcal M_{\mathrm{cont}}^-$, $\kappa=0$ | **regular**: Prop. 2, IF $=Y-\Psi_{\mathrm{thr}}$ | none |
| $\Psi_{\mathrm{thr}}$ | the corpus input | (S3), §8 | none |

## 10. What remains unproved

1. **No Lean certificate.** Nothing here has been through a kernel. Under the
   repository's own rule this is at most `NUMERICALLY_VERIFIED_ONLY` plus
   human-checked mathematics, never `FORMALLY_VERIFIED`.
2. **(M5) is a hypothesis, verified only in the Gaussian case.** The closed form
   $G(\beta)=\tfrac{3}{64}\beta^4+O(\beta^6)$ discharges it for Gaussian
   residuals. For an arbitrary conditional law with finite location Fisher
   information the $O(\beta^4)$ uniform remainder is assumed, not proved. Laws
   with non-smooth residual densities are outside both theorems.
3. **No claim over all models.** Theorems A and B are relative to a declared
   model containing the stated paths. A smaller model can restore regularity;
   Remark 2 gives the standard example. To say that $\Psi_{\mathrm{pt}}$ has no EIF, full
   stop, would be false.
4. **No estimator statement is proved here.** That absence of a gradient rules
   out regular asymptotically linear estimators, and hence
   $n^{1/2}$-consistent regular ones, is the standard convolution-theorem
   consequence; it is cited, not reproved.
5. **The binding is by declaration.** `src/autoeif/nonregularity.py`
   recognises the two target shapes on the *lowered target* and selects
   Theorem A (coefficient $1$) or Theorem B (coefficient $\kappa=P(A>c)$, with
   the $\kappa=0$ exception of Proposition 2 stated as an open condition) only
   when the caller has declared `regression_version="continuous"` and a
   nonparametric joint tangent; an undeclared version yields (S1) only, and for
   the two template shapes the singular candidate (S3) is never an input. When
   neither shape is recognised, the general route of §12 takes the singular
   part of the compiled derivative as its input and is entitled to (S2) only
   through the declaration together with hypothesis (D) of Theorem C; when the
   derivative is not of the form Theorem C requires, it withholds and states
   neither (S1) nor (S2). A report is entitled to (S2) only through the
   declaration, which the run records and does not establish.
6. **The regularity claim of Proposition 2 is scoped.**
   $\Psi_{\mathrm{thr}}=E[Y]$ holds on the sub-collection of
   $\mathcal M_{\mathrm{cont}}^-$ with $\operatorname{supp}A\subseteq(-\infty,c]$.
   The largest model on which $\Psi_{\mathrm{thr}}$ is regular is not
   characterised.

## 11. Numerical corroboration (corroboration, not proof)

Separate from everything above. The constants are recorded in
`results/evidence/nonregularity-witness-01/exact-constants.json` and
`results/evidence/nonregularity-witness-02/exact-constants.json`.
`autoeif.nonregularity.witness_constants` recomputes the $P_0$ derivative of
the recognised shape (and, for the threshold shape, the $P_1$ control) in exact
arithmetic and reports whether the $P_0$ derivative and score norm agree with
the recorded file. `tests/test_nonregularity_witness_binding.py` recomputes the
closed forms of §5–§7 (the kernel integrals, the $P_0$ and $P_1$ targets, their
derivatives as functions of $h$, and the QMD leading coefficient), checks that
the $P_1$ ratios decrease, and requires both files to agree with these closed
forms and with each other. All arithmetic is exact (SymPy rationals and
radicals); no floating point enters any assertion, and the only floating-point
number recorded is the $\sup G/\beta^4$ grid value.

**Replay of witness-01 at $P_0$** ($L$ fair on $\lbrace0,1\rbrace$,
$A\sim\mathrm{Unif}[0,1]$ independent of $L$, $Y\mid A=a\sim N(a,1)$,
$c=1/2$; $\Psi_{\mathrm{thr}}=3/8$, $\Psi_{\mathrm{pt}}=1/2$, $\kappa=1/2$,
$\lVert s_h\rVert^2=256/315$ for all $h$):

| $h$ | $\lVert s_h\rVert^2$ | $\partial_t\Psi_{\mathrm{thr}}$ | $\partial_t\Psi_{\mathrm{pt}}$ | $\lvert\partial_t\Psi_{\mathrm{thr}}\rvert/\lVert s_h\rVert$ |
|---|---|---|---|---|
| $1/4$ | $256/315$ | $19/15$ | $2$ | $19\sqrt{35}/80$ |
| $1/16$ | $256/315$ | $32/15$ | $4$ | $2\sqrt{35}/5$ |
| $1/64$ | $256/315$ | $61/15$ | $8$ | $61\sqrt{35}/80$ |
| $1/256$ | $256/315$ | $241/30$ | $16$ | $241\sqrt{35}/160$ |
| $1/1024$ | $256/315$ | $961/60$ | $32$ | $961\sqrt{35}/320$ |

In the first four rows the columns $h$, $\lVert s_h\rVert^2$ and the two
derivatives are those of
`results/evidence/nonregularity-witness-01/exact-constants.json`; the ratio
column and the fifth row are added in witness-02. The score norm is constant, and both derivatives grow like
$h^{-1/2}$.

**QMD remainder.** $\int\sqrt{\varphi_\beta\varphi_0}=e^{-\beta^2/8}$; cross term
$=\tfrac{\beta^2}{4}e^{-\beta^2/8}$;
$G(\beta)=\tfrac{\beta^4(72-5\beta^2)}{1536}+O(\beta^8)$;
$\lim_{\beta\to0}G(\beta)/\beta^4=3/64$; the exact grid supremum over
$\beta\in\lbrace k/200\rbrace_{k=1}^{200}$ equals $0.046874918\ldots<3/64=0.046875$.

**Negative control at $P_1$** ($\kappa=0$; $\Psi_{\mathrm{thr}}=1/4=E[Y]$,
$\Psi_{\mathrm{pt}}=1/2$, $\lVert s_h\rVert^2=256/315$):

| $h$ | $\partial_t\Psi_{\mathrm{thr}}$ | $\lvert\partial_t\Psi_{\mathrm{thr}}\rvert/\lVert s_h\rVert$ | $\partial_t\Psi_{\mathrm{pt}}$ |
|---|---|---|---|
| $1/4$ | $8/15$ | $\sqrt{35}/10$ | $2$ |
| $1/16$ | $4/15$ | $\sqrt{35}/20$ | $4$ |
| $1/64$ | $2/15$ | $\sqrt{35}/40$ | $8$ |
| $1/256$ | $1/15$ | $\sqrt{35}/80$ | $16$ |
| $1/1024$ | $1/30$ | $\sqrt{35}/160$ | $32$ |

The $\Psi_{\mathrm{thr}}$ column *decreases* to $0$ (no contradiction, no
obstruction, consistent with $\Psi_{\mathrm{thr}}=E[Y]$ being regular there),
while the $\Psi_{\mathrm{pt}}$ column still diverges. This is the
discriminating pair: the same paths, the same score norms, opposite verdicts,
driven solely by the coefficient $\kappa$.

**Scope of these numbers.** They check the constants appearing in §5–§7. They
are not a proof of Theorems A or B, are not a Lean kernel run, and say nothing
about laws other than $P_0$, $P_1$ and the general bounds of §5(iii)–(iv).

## 12. The general criterion (Theorem C)

Theorems A and B evaluate the coefficient of the point evaluation in closed
form ($1$, resp. $\kappa$) for two recognised target shapes. When neither shape
is recognised, `autoeif.nonregularity` reads the same structure off the
compiled point-mass derivative instead, and its statement cites the following
criterion.

**Setting.** Write the observation as $O=(A_j,O_{-j})$ with $A_j$ a continuous
coordinate, and let $a_0$ be a fixed level. Let $p(a_j,o_{-j})$ be the density
of $P$ with respect to Lebesgue measure in $a_j$ times a dominating measure
$do_{-j}$ of $O_{-j}$. A version of $p$ is fixed (the one the declared
continuous version is built from), so that $p(a_0,\cdot)$ is defined. Let the
$A_j$-marginal $p_j$ be continuous, strictly positive and bounded on a
neighbourhood $N$ of $a_0$. For a bounded measurable $w(o_{-j})$ and $h>0$ small
enough that $[a_0-h,a_0+h]\subset N$, let

```math
s_{h,w}(O)=b_h(A_j)\,w(O_{-j})-E_P\big[b_h(A_j)\,w(O_{-j})\big],\qquad
b_h(a)=h^{-1/2}K\!\left(\frac{a-a_0}{h}\right),
```

with $K$ as in §5, and let $dP_t=(1+t\thinspace s_{h,w})\thinspace dP$ for
$|t|<1/(2\lVert s_{h,w}\rVert_\infty)$. Each such path is QMD at $t=0$ with score
$s_{h,w}$, because $s_{h,w}$ is bounded.

**Theorem C.** Let $\Psi$ be a well-defined functional on a model $\mathcal{M}$
that contains the paths $P_t$ above for every bounded $w$ and every small $h>0$.
Assume that the compiled point-mass derivative of $\Psi$ at $P$ has the form
$\phi(o)+\gamma(o_{-j})\thinspace\delta(a_j-a_0)$ with $\phi\in L^2(P)$ and
$\int|\gamma(o_{-j})|\thinspace p(a_0,o_{-j})\thinspace do_{-j}<\infty$, and that it represents
the derivative along these paths:

```math
\frac{d}{dt}\Psi(P_t)\Big|_{t=0}
=E_P\big[\phi\,s_{h,w}\big]+\int \gamma(o_{-j})\,s_{h,w}(a_0,o_{-j})\,p(a_0,o_{-j})\,do_{-j}.
\tag{D}
```

If $\gamma$ is not zero $p(a_0,\cdot)$-almost everywhere, then $\Psi$ is not
pathwise differentiable at $P$ relative to the tangent set of $\mathcal{M}$, and
has no influence function, in particular no efficient one, at $P$.

*Proof.* Write $T(w)=\int\gamma(o_{-j})\thinspace w(o_{-j})\thinspace p(a_0,o_{-j})\thinspace do_{-j}$ and
$\mu_{h,w}=E_P[b_h(A_j)w(O_{-j})]$. Since $K(0)=1$, (D) gives

```math
\frac{d}{dt}\Psi(P_t)\Big|_{t=0}
=h^{-1/2}\,T(w)+E_P\big[\phi\,s_{h,w}\big]-\mu_{h,w}\int\gamma(o_{-j})\,p(a_0,o_{-j})\,do_{-j}.
```

Here $|\mu_{h,w}|\le\lVert w\rVert_\infty\big(\sup_N p_j\big)\sqrt h\int_{-1}^{1}K$ and
$\lVert s_{h,w}\rVert_2^2\le E_P[b_h(A_j)^2w(O_{-j})^2]\le\lVert w\rVert_\infty^2\big(\sup_N p_j\big)\tfrac{256}{315}$,
so the last two terms are bounded uniformly in $h$, and so is
$\lVert s_{h,w}\rVert_2$. Take $w=\operatorname{sign}(\gamma)\thinspace\mathbf{1}\lbrace|\gamma|\le M\rbrace$
with $M$ large enough that
$T(w)=\int|\gamma|\thinspace\mathbf{1}\lbrace|\gamma|\le M\rbrace\thinspace p(a_0,\cdot)>0$; such an $M$
exists because $\gamma$ is not $p(a_0,\cdot)$-a.e. zero. If
$\tilde\phi\in L^2_0(P)$ were a gradient, Cauchy-Schwarz would give
$\big|\tfrac{d}{dt}\Psi(P_t)\vert_{t=0}\big|\le\lVert\tilde\phi\rVert_2\thinspace\lVert s_{h,w}\rVert_2$, a
bound uniform in $h$, while the left-hand side is at least
$h^{-1/2}T(w)-O(1)\to\infty$ as $h\downarrow0$. $\square$

Only the single direction $w=\operatorname{sign}(\gamma)\mathbf{1}\lbrace|\gamma|\le M\rbrace$
is used, and of the hypotheses on $p_j$ only its boundedness on $N$. For a model
that also requires a continuous regression version, containing these tilts is
an additional hypothesis. In the notation of §2, a tilt with $w$ depending on
$Y$ keeps $a\mapsto m(a,l)$ continuous near the level when
$a\mapsto E[w\mid A=a,L=l]$ and $a\mapsto E[wY\mid A=a,L=l]$ are continuous
there, and need not otherwise.

**Remark C1 (what is assumed).** Hypothesis (D) states that the compiled
point-mass derivative, paired with the score as a distribution, gives the
derivative of $\Psi$ along the bounded affine score paths
$dP_t=(1+t\thinspace s)\thinspace dP$. This is the path class on which the end-to-end certificate
proves the derivative step for the basic cases ([trust model](trust-model.md)).
For a singular compiled derivative there is no Lean representer certificate and
no end-to-end certificate, and the route makes no numerical check of (D). So (D)
rests on the formal symbolic calculation alone: it is a hypothesis of Theorem C
that this run neither proves nor checks. (D) is understood for the version of $p$ fixed by the declared
continuous version. The statement emitted for this criterion lists the
hypotheses of Theorem C as open conditions, never as discharged ones: the
density bound and the fixed version of $p$, the declared continuous version,
the paths in the model, the form with $\phi\in L^2(P)$ and
$\int|\gamma|\thinspace p(a_0,\cdot)<\infty$, hypothesis (D), and the non-vanishing of
$\gamma$. The run checks only the structural part of the form: that the
compiled derivative has exactly one singular term on a continuous coordinate
that the singular screen leaves uncleared, a Dirac at a fixed level that enters
as a plain linear factor. When that fails (for example a squared or nested
Dirac, or two surviving point masses), the route withholds and states neither
(S1) nor (S2). The run does not check $\phi\in L^2(P)$, the integrability of
$\gamma$ or (D). At a law where $\gamma$ vanishes
on the level set the target may be regular (the threshold shape at $\kappa=0$,
§7, is such a law). For the two template shapes, Theorems A and B need no (D):
they evaluate the derivative along the paths of §5 directly.

**Remark C2 (the exhibited witness of `autoeif.nonregular_target`).** For the
two template shapes, `autoeif.nonregular_target` runs the Cauchy-Schwarz
argument of §6 at one explicit law $W$ allowed by the declaration (continuous
joint density, continuous regression; the declaration does not impose (M5)), along the tilted paths
$dP_t=(1+t\thinspace s_h)\thinspace dP_W$ with $s_h=b_h(A)\thinspace(Y-m(A,L))$ instead of the location
shifts of §5, so (M5) is not used. At $W$ the residual $Y-m$ is bounded, so
$s_h$ is bounded; $E[s_h\mid A,L]=0$, so the law of $(A,L)$ is unchanged and
$m_t=m+t\thinspace\sigma^2 b_h$ with $\sigma^2=\operatorname{Var}(Y\mid A,L)$. The
target is then affine in $t$, and the module evaluates its derivative $D(s_h)$
twice (from the law's moments, and from the lowered target at the tilted law)
and checks $D(s_h)^2/\lVert s_h\rVert^2\ge C/h$ on $(0,1/4]$ as a polynomial inequality
in exact arithmetic. This is a statement at the exhibited law; it requires that
the declared model contain the tilted laws.

The witness law $W$ (and $W_0$, used for the point evaluation when the declared
support puts no mass above the level) has an Epanechnikov residual, whose
location Fisher information is infinite. So $W$ violates (M5) and lies outside
$\mathcal M_{\mathrm{cont}}$: the witness is not an instance of Theorem A or B
but a self-contained run of their Cauchy-Schwarz argument along tilted paths,
and "§6, Theorem A/B" in its `theorem_reference` cites that argument. The two
readings of $D(s_h)$ are compared at $h\in\lbrace1/4,1/16\rbrace$. The inequality on
$(0,1/4]$, with $C=21/64$ for the point evaluation and $C=21/256$ for the
threshold shape, is checked from the moment closed form.
