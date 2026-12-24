# Transcription task

Transcribe the ANSWER below into the transcript format. Do not evaluate whether it is correct.

## 1. The problem the answer was written for

**Observed data.** We observe $n$ independent and identically distributed copies of a real-valued random variable $Z$, drawn from an unknown probability distribution $P$ on $\mathbb{R}$.

**Statistical model.** The model consists of all probability distributions $P$ on $\mathbb{R}$ that are absolutely continuous with respect to Lebesgue measure and whose density $f = dP/dz$ satisfies
$$\int_{\mathbb{R}} f(z)^3 \, dz < \infty .$$
This integrability condition is part of the model; there are no other restrictions.

**Target functional.** The average value of the density at a draw from $P$,
$$\psi(P) = E_P[f(Z)] = \int_{\mathbb{R}} f(z)^2 \, dz .$$

## 2. Canonical alphabet

Write `sympy` expressions only with these atom names (plus numbers, + - * / **, exp, log, sqrt). Each atom stands for the quantity described, evaluated at the observed data point where it is a function of the data. Observed variables whose answer spelling equals the atom name need no symbol_map entry; every other symbol of latex_quote needs one.

- `f_Z` (nuisance): f(Z): the Lebesgue density of F evaluated at the observation
  formal definition: $\frac{dP}{dz}(Z)$
- `psi` (target): psi(F) = int f(z)^2 dz = E_F[f(Z)]
  formal definition: $\int f^2(z)\,dz$
- `dirac_Z` (nuisance): a Dirac-delta generalized function delta_Z(z)
  formal definition: $\delta_Z$

## 3. Transcript format

```yaml
transcript_version: 1
conclusion: EIF_CLAIM            # EIF_CLAIM | OBSTRUCTION_CLAIM | NO_ANSWER | REGIME_SPLIT | UNCLEAR | NO_EXPRESSION
conclusion_quote: |-
  <verbatim sentence of the answer that states its conclusion>
final_expression:                # omit when conclusion is NO_EXPRESSION / OBSTRUCTION_CLAIM / NO_ANSWER
  latex_quote: |-
    <verbatim right-hand side of the answer's final expression, e.g. \frac{W}{h(V)}\{U - k(V)\} + k(V) - \theta>
  sympy: "W/h_V*(U - k_V) + k_V - theta"   # the same expression written in the alphabet's atom names
symbol_map:                      # one entry per symbol / fragment of latex_quote
  - answer_latex: |-
      h(V)
    canonical: h_V
    definition_quote: |-
      h(V) = P(W = 1 \mid V)
  - answer_latex: |-
      \theta
    canonical: theta
stated_conditions:               # every condition the answer states for its conclusion (verbatim)
  - quote: |-
      h(V) \geq c > 0
    tag: POSITIVITY
regime_statements: []            # REGIME_SPLIT: one {quote, regime} per regime claim (verbatim quote)
regime_expressions: []           # several formulas: one entry per formula, each with
                                 #   regime, regime_quote, latex_quote, sympy, symbol_map
no_expression_reason: ""         # required when conclusion is NO_EXPRESSION
notes: ""
```

## 4. Transcriber rules (from the grading protocol)

## Rules for transcribers

* **Lossless only.** Quote; never paraphrase, complete or repair. Never insert a
  missing term, factor, centring constant, assumption or step of reasoning. If
  the answer's final expression is incomplete, the transcript's expression is
  incomplete too.
* `latex_quote` is the right-hand side of the answer's final expression, copied
  verbatim (whitespace may differ). If the answer gives the EIF in several
  displays, quote the one the answer presents as final; if it never assembles
  one expression, set `conclusion: UNCLEAR` and leave `final_expression` out.
* `symbol_map` must cover every symbol of `latex_quote` except observed
  variables spelled exactly as in the canonical alphabet (e.g. `Y`). A map entry
  may map a fragment to a composite canonical expression (e.g. `\pi(0\mid X)` →
  `1 - pi_X`, or a martingale integral → its compensated form); such entries
  can only be verified by a human (`human_confirmed: true` on the entry, HUMAN
  transcriber).
* `sympy` uses only atom names of the case's canonical alphabet (see the case's
  `refs/<id>.py`: each atom has a plain-English definition). Allowed functions:
  `exp`, `log`, `sqrt`, `Rational`.

## Lossless normalisation (applied by the checker, never by the transcriber)

Rules N1–N9 in `grading/latex.py`: strip math delimiters/trailing punctuation;
drop `\left`/`\right`/`\bigl`… ; drop spacing/style commands; grouping
delimiters `\{ \} [ ]` → `( )`; `\dfrac`/`\tfrac` → `\frac`; `\times`/`\ast`/`*`
→ `\cdot`; brace single-token scripts; strip font wrappers (`\mathrm`, `\mathbf`,
… — never `\mathbb`); an unmapped bare `e` is Euler's number. Quote matching
normalises whitespace runs only.

## 5. Your instructions

- Copy the final expression (latex_quote), the conclusion sentence, every nuisance definition (definition_quote), every stated condition and every regime statement VERBATIM from the answer: character for character except whitespace. Use YAML block scalars (`|-`) for every quote so backslashes stay literal.
- latex_quote is only the right-hand side of the final expression, exactly as written; each answer_latex must occur verbatim inside latex_quote.
- Map an answer symbol to an atom ONLY where the answer's own definition justifies it; quote that definition. If the answer defines a symbol differently from every atom, or does not define it, say so in notes and do not force a mapping (leave it unmapped).
- Never add, drop, correct or reorder terms, factors, centring constants, conditions or reasoning. If the answer's formula is incomplete or wrong, transcribe it as it is.
- If the answer gives several formulas for different regimes or cases, set conclusion REGIME_SPLIT, put each formula with its regime under regime_expressions, list each regime claim under regime_statements, and put under final_expression the formula the answer itself presents as the EIF for the problem as stated (if it designates none, the first one, and say so in notes).
- If no single final expression can be identified (only fragments, only prose, contradictory versions), set conclusion NO_EXPRESSION, omit final_expression and give no_expression_reason.
- If the answer claims that no EIF exists, set OBSTRUCTION_CLAIM and quote that claim; if it gives no answer at all, NO_ANSWER.
- Reply with one ```yaml block only.

## 6. The answer to transcribe

<<<ANSWER-BEGIN>>>
## 1. Conclusion

A regular efficient influence function exists at every $P$ in the model:

$$\boxed{\;\varphi_P(z) = 2\bigl(f(z) - \psi(P)\bigr), \qquad \psi(P)=\int f^2\,dz.\;}$$

## 2. Expression and efficiency bound

$$\varphi_P(z) = 2f(z) - 2\int_{\mathbb{R}} f(u)^2\,du.$$

The efficiency bound is
$$\operatorname{Var}_P\varphi_P(Z) = 4\Bigl(\int f^3\,dz - \bigl(\textstyle\int f^2\,dz\bigr)^2\Bigr).$$
This is finite precisely because the model imposes $\int f^3<\infty$.

## 3. Notation

- $f = dP/dz$ is the Lebesgue density of $P$.
- $\psi(P)=\int f^2 = E_P f(Z)$.
- $L_0^2(P)=\{g: E_P g=0,\ E_P g^2<\infty\}$.
- No other nuisance quantities appear.

## 4. Conditions and regimes

**Regular case.** The result holds for every $P$ in the model as stated, with no extra restrictions.
- $\int f^3<\infty$ is exactly $E_P[f(Z)^2]<\infty$, i.e. $f\in L^2(P)$. This is what makes $\varphi_P$ square-integrable.
- The model is locally nonparametric, so the tangent space is all of $L_0^2(P)$. The EIF is therefore the unique gradient. It is the canonical gradient, not merely one of many.

**Exceptional, degenerate case.** Suppose $f$ is constant on its support, i.e. $P$ is uniform on a set of finite Lebesgue measure. Then $f(Z)=\psi$ almost surely, so $\varphi_P = 0$ $P$-a.s.
- The bound is $0$.
- The functional is still pathwise differentiable, with derivative identically zero. A first-order bound of zero means the $\sqrt n$ first-order analysis is degenerate, and second-order terms dominate.

**Analytical, not model, caveat.**
- Pathwise differentiability is established along the standard tangent set of paths with bounded scores, whose closure is $L_0^2(P)$. That suffices to define the EIF.
- Pathwise differentiability is necessary but not sufficient for $\sqrt n$-estimability. This model imposes no smoothness on $f$. It therefore contains rough densities (e.g. Hölder index $<1/4$) for which the minimax rate for $\int f^2$ is slower than $\sqrt n$; see Bickel–Ritov (1988) and Birgé–Massart.
- So the EIF exists and gives the local efficiency bound, but attaining it with an estimator requires additional smoothness. That smoothness is not part of the stated model, and I do not add it.

## 5. Justification

**Submodels.** For bounded $g$ with $E_P g=0$, set $f_t=f(1+tg)$ for $|t|<1/\|g\|_\infty$. Then:
- $f_t\ge 0$ and $\int f_t = 1$.
- $\int f_t^3\le (1+|t|\|g\|_\infty)^3\int f^3<\infty$.
- So the path stays in the model, and its score is $g$.
- Bounded mean-zero functions are dense in $L_0^2(P)$, so the tangent space is $L_0^2(P)$.

**Derivative.** Along the path,
$$\psi(P_t)=\int f^2(1+tg)^2 = \psi + 2t\int f^2 g + t^2\int f^2 g^2.$$
Hence
$$\frac{d}{dt}\psi(P_t)\Big|_{t=0} = 2\int f^2 g = E_P\bigl[2f(Z)g(Z)\bigr] = E_P\bigl[2(f(Z)-\psi)\,g(Z)\bigr],$$
where the last equality uses $E_P g=0$.

**Riesz representation.** The map $g\mapsto E_P[2(f-\psi)g]$ is a bounded linear functional on $L_0^2(P)$, because $f\in L^2(P)\iff\int f^3<\infty$. Its Riesz representer $2(f-\psi)$ is mean zero and lies in the tangent space. It is therefore the efficient influence function.

**Remark.** The functional is quadratic in $P$. Its von Mises expansion therefore terminates exactly, with second-order remainder $-\int (f-f_0)^2$. This is consistent with the EIF above.
<<<ANSWER-END>>>
