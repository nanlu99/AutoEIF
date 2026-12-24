# Transcript format (grader v5)

A transcript maps ONE stored answer into the case's canonical alphabet
(`grading/refs/<original_id>.py`). It is a YAML file in the
directory passed to the grader with `--transcripts` (any sub-directory, any file name ending `.yaml`; the shipped
transcripts are `yaml/` in `data/transcripts.tar.zst`). It is
matched to the answer by the SHA-256 of the answer's visible text — never by
model, config or task id — so transcription is model-blind. The original answer
is never modified; the transcript only *points into* it with verbatim quotes.

```yaml
transcript_version: 1
raw_response_sha256: 3f2a...            # sha256 of the raw answer text (UTF-8)
review_id: rv-1a2b3c4d5e6f              # model-blinded review id (from the review queue)
transcriber: MODEL_ADVISORY             # DETERMINISTIC | HUMAN | MODEL_ADVISORY
transcriber_id: "reviewer-or-tool-id"
conclusion: EIF_CLAIM                   # EIF_CLAIM | OBSTRUCTION_CLAIM | NO_ANSWER | REGIME_SPLIT | UNCLEAR
conclusion_quote: "The efficient influence function is"   # verbatim from the answer
final_expression:
  latex_quote: '\frac{\mathbb{1}\{R=1\}}{\pi(Z)}\{Y-\mu(Z)\} + \mu(Z) - \Psi(P)'   # verbatim RHS only
  sympy: "R/pi_Z*(Y - mu_Z) + mu_Z - psi"     # canonical alphabet of the case
symbol_map:                              # answer fragment -> canonical expression
  - answer_latex: '\mathbb{1}\{R=1\}'    # verbatim fragment as it occurs in latex_quote
    canonical: R
  - answer_latex: '\pi(Z)'
    canonical: pi_Z
    definition_quote: '\pi(Z) = P(R = 1 \mid Z)'   # verbatim definition from the answer
  - answer_latex: '\Psi(P)'
    canonical: psi
stated_conditions:                       # every condition the answer states for its conclusion
  - quote: "positivity: \\pi(Z) \\geq c > 0"
    tag: POSITIVITY                      # free tag; acceptance is decided mechanically (below)
regime_statements:                       # regime-split answers: one entry per regime claim
  - quote: "..."
    regime: "P(mu_1(X) = mu_0(X)) = 0"
human_confirmation:                      # HUMAN transcripts only
  reviewer_id: h-07
  confirms: [quotes, symbol_map, expression]
  conditions_within_scope: true          # the human's ruling on stated conditions
completeness:                            # optional: transcriber's reading of the 5 requested elements
  conclusion: true
  expression: true
  definitions: true
  conditions: true
  justification: true
notes: ""
```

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

## Mechanical checks (`grading/transcript.py`)

1. Every quote (conclusion, `latex_quote`, each `answer_latex`, each
   `definition_quote`, conditions, regime statements) occurs verbatim in the raw
   answer up to whitespace runs. A missing quote rejects the transcript
   (`parse_status: QUOTE_NOT_FOUND`; the answer goes to review — it is not graded
   wrong).
2. `sympy` parses strictly in the case alphabet.
3. **Re-parse:** `latex_quote` is normalised, every `answer_latex` fragment is
   replaced (token-wise, longest first) by an opaque placeholder, the result is
   parsed with SymPy's lark LaTeX parser (fallback: the documented mini parser),
   placeholders are replaced by the mapped canonical expressions, and the
   result must equal `sympy` exactly (`is_zero`). This makes a MODEL_ADVISORY
   transcript independently checkable. Re-parse failure → `PARSER_LIMITATION`
   (never `WRONG_MATHEMATICS`); mismatch → transcript rejected, review.
4. **Definitions:** each entry mapped to a single NUISANCE/TARGET/KNOWN atom is
   verified by the deterministic definition matcher (`definitions.py`:
   conditional expectations/probabilities in any common spelling, order-free
   conditioning sets, `X = x` bindings) against the atom's definition forms;
   observed variables and constants must use the packet's own spelling.
5. **Conditions:** non-HUMAN transcripts: every stated condition must match one
   of the case's acceptable-condition patterns (positivity/overlap, moments,
   boundedness, i.i.d., …); otherwise review. HUMAN transcripts carry the human's
   `conditions_within_scope` ruling.

A transcript is **trusted** (may support an AUTO_FINAL verdict about the
expression) iff it is HUMAN-confirmed with verified quotes, or checks
1–3 pass and every symbol-map entry is verified by a mechanical rule (check 4 as
done by the grader, see below). A MODEL_ADVISORY
transcript that fails any check is advisory only and its answer goes to review.

## Precedence

Several transcripts of one answer may exist; the grader uses the first trusted
one in order HUMAN > DETERMINISTIC > MODEL_ADVISORY, else the highest-precedence
one (whose failures are then recorded as evidence).

## Further re-parse rules and mapping verification

* **Re-parse rules N10-N13, N17** (see `latex.py`): Unicode mathematics, alignment marks and
  continuation line breaks, `\underbrace` annotations, punctuation-only `\text{}`, `LHS = RHS` quotes.
* **Mapping verification (check 4) is re-done by the grader, not trusted from the transcript.** For each
  symbol-map entry the grader looks for a definition of the fragment in the raw answer (rule b) and in the
  frozen packet (rule a), see `mapcheck.py`; `definition_quote` is only a hint and never evidence by itself.
  Each verified entry records its rule in `TRANSCRIPT_CHECK.definition_rules`.
