# Asking in English

The typed JSON specification is the contract. A hand-written file is always
accepted and is the most reliable way to ask. This page is about the other
route: describing the problem in English and letting a language model propose
the specification.

```
English  ──LLM──▶  candidate JSON  ──spec.py──▶  ProblemSpec  ──▶  pipeline
         ^^^^^^^                    ^^^^^^^^^
         untrusted                  the boundary
```

**The translator is outside the trust boundary and stays there.** It guesses
*which question you are asking*. It takes no part in deriving, refuting,
proving, or reporting — those remain deterministic, and no language model takes
part in them.

Translation is one of several proposal slots, each an optional alternative
producer of one typed item; the others (rewrite, candidate, simplify, proof body
and target-derivative proof), the separate `lean-assist` command (slot 7) and the
single acceptance rule are described in
[LLM assistance](llm-assistance.md).

---

## The failure mode this is designed around

A mis-translation does not produce an error. It produces a **valid
specification of a different question**, which the pipeline then verifies
correctly, and which you believe.

Read "the spread of Y" as the second moment instead of the variance and you get
`{"kind": "moment", "of": "Y", "power": 2}`. That parses. It derives. Both
numerical layers pass. Lean certifies it. Every layer is working exactly as
designed, and the answer is to a question you did not ask.

No amount of downstream verification can catch this, because nothing downstream
knows what you meant. Three things are done about it instead.

### 1. The output is parsed, never trusted

A translation goes through the same `ProblemSpec.from_dict` and `validate()` a
hand-written file does — no `eval`, no `exec`, no `sympify`. If it does not
parse, it is **refused**. Apart from removing one enclosing ```` ```json ```` fence,
nothing patches a malformed translation, because a patched guess is still a guess.
A translation naming a coordinate the model
does not declare is rejected; `observation` is not quietly extended.

A refusal can be answered by **asking again**, a bounded number of times (see
[Repair rounds](#repair-rounds)): the translator is told what the parser refused and
replies anew, and the new reply goes through the same parser and the same confirmation.

### 2. You see the question before it is answered

The reading is echoed back as prose derived from the **parsed specification**,
never from the translator's own summary. For the description "the average
treatment effect of A on Y adjusting for W" and a reply whose `spec` is an `ate`
with those roles and two stated assumptions, `autoeif translate --text "…"
--response-file reply.json --out spec.json` prints first (the plain-English reading
and the JSON follow; see below):

```
Semantic audit is AUDIT_UNAVAILABLE: source correspondence is unresolved. Acceptance does not establish fidelity or mathematical assurance.

This is the question AutoEIF will answer:

  Estimand   Ψ(P) = E_W[E_P[Y | A=1, W]] − E_W[E_P[Y | A=0, W]]  (ATE)
  Model      nonparametric model on observation (Y, A, W); T = L²₀(P) (full; locally nonparametric model)
  Observed   Y, A, W
  Assumptions (reproduced in the report, established by nothing):
    - No unmeasured confounding: Y(a) is independent of A given W.
    - Positivity: 0 < P(A = a | W) for a in {0, 1} at every value of W.

  CHECK BEFORE CONFIRMING (deterministic consistency flags; nothing was changed):
    ! [missing_iid] the specification records no i.i.d. sampling assumption; the efficient influence function presumes i.i.d. observations

  Source-to-Spec semantic audit: AUDIT_UNAVAILABLE
  Separate from mathematical verification; no input was corrected.
    No independent audit model was configured. The deterministic checks found no contradiction, which is not a MATCH.
```

Nothing is derived until you accept it. `--yes` skips the prompt and is
documented as an assertion *by you* that the echoed reading is your question,
but only when the semantic audit below finds no problem: it cannot override a
`MISMATCH` and cannot accept unresolved semantics on its own.

#### The echo also carries two kinds of flag

* **Deterministic consistency flags** (`CHECK BEFORE CONFIRMING`, nothing is
  changed): `missing_iid` (no i.i.d. assumption recorded), `missing_<kind>`
  (the description mentions an assumption the specification does not record),
  `swapped_levels` (an ATE's `levels` contradict the contrast the description
  states) and `role_mismatch` (an assumption names a different treatment from
  the estimand's).
* **A source-to-specification semantic audit**, separate from mathematical
  verification, whose status is `MATCH`, `MISMATCH`, `AMBIGUOUS` or
  `AUDIT_UNAVAILABLE`. It compares your original text with the *parsed*
  specification on seven dimensions: contrast direction, roles, conditioning,
  averaging law, law dependence, root definition and stated assumptions. A
  grounded deterministic contradiction (for example a flag above that quotes your
  own words) gives `MISMATCH`. Otherwise a positive result needs an independent
  audit: a separate model chosen with `--audit-model` (and `--audit-provider`,
  default `openai`; `--audit-api-key`, otherwise the audit provider's environment
  variable; `--audit-base-url` for an `openai-compatible` auditor; the
  translator's model is never reused), or a reply you supply with
  `--audit-response-file`, which must be bound to the exact source and
  specification hashes and is recorded as supplied. Without `--audit-model` or
  `--audit-response-file` no audit request is sent and the status is
  `AUDIT_UNAVAILABLE`: absence of a flag is never a `MATCH`. A configured audit
  that cannot be completed (no key, an endpoint error, a reply that fails the
  structural or grounding checks) also gives `AUDIT_UNAVAILABLE`, with that reason
  in the echo and the record. There is no key-file option for the auditor.

`MISMATCH` blocks derivation, `--yes` included. For `AMBIGUOUS` and
`AUDIT_UNAVAILABLE` you must either clarify the input or take the risk
explicitly with `--accept-semantic-risk` (interactively, by typing
`accept semantic risk`) after reading the source and specification; `--yes`
alone is refused. The audit record, including how you confirmed, is written to
`semantic_audit.json` in `--out-dir` for `derive-report --ask`, and to a
`<stem>.semantic-audit.json` sidecar next to the specification for
`translate --out` (`spec.semantic-audit.json` for `spec.json`). A reading that is
not accepted leaves both files unchanged; `translate --out` records the refused
audit in `<stem>.semantic-audit-attempt-<16 hex digits>.json` instead.

**A translated file is confirmed again when it is used.** A later
`autoeif derive-report --spec spec.json` finds the sidecar, re-audits the parsed
specification against the saved source and asks for the same confirmation before
deriving. With no audit model the status is again `AUDIT_UNAVAILABLE`, so the run
needs `--yes --accept-semantic-risk` (or the typed answer at a terminal); otherwise it
prints `not accepted; nothing derived` and exits `3`. The `--audit-*` options of
`derive-report` configure the audit for that run.

#### The reading in plain English, next to the JSON

Raw JSON is hard to confirm, so the confirmation step also prints a
**deterministic plain-English rendering** of the parsed specification, followed
by the JSON it was generated from. No model is involved: it is a fixed function
of the typed spec, and it changes no verdict, certificate or report hash. It
states the observed data (coordinates, their roles, declared types and
supports), the model assumptions (sampling, independence, positivity,
conditional independence, restrictions, reference law), the target Ψ(P) written
out, and what AutoEIF takes as given. Every field of the specification is
accounted for: shown, rephrased as notation, or listed verbatim under **Fields
not rendered** (a field the renderer does not understand; read it in the JSON).
Defaults the parser fills in for omitted fields are shown too, and `_comment`
entries, which the parser ignores, are only counted.

The same text is available for any specification file, without a translator:

```bash
$ autoeif explain-spec examples/specs/mar_mean_aipw.json
```

```
PLAIN-ENGLISH READING OF THE SPECIFICATION
Generated by a fixed function from the typed specification; no model is involved.
It explains the specification and changes no verdict, certificate or report hash.

1. Observed data
   Each observation is O = (Y, R, Z), drawn from an unknown law P.
   Coordinates and their roles in the target:
   - Y: outcome
   - R: indicator
   - Z: covariate
   Types and supports:
   - R takes values in {0, 1} (declared support).
   - No other type or support is declared for: Y, R, Z.

2. Model assumptions
   Model class: nonparametric. No restriction on the law P beyond the assumptions listed below (a locally nonparametric model).
   Tangent space: T = L²₀(P) (full; locally nonparametric model).
   Sampling and independence:
   - No sampling design is declared, and absence does not declare i.i.d.; check the stated assumptions below for an independence statement.
   Assumptions stated in words (reproduced verbatim; not checked by AutoEIF):
   - Observations are i.i.d. draws from P.
   - Missing at random: Y ⟂ R | Z.
   - Positivity: P(R = 1 | Z) is bounded away from 0.

3. Target functional
   Kind: mar_mean. The target is the mean of Y among units with R=1, standardised over Z: the usual missing-at-random mean, which equals the full-data mean of Y only if the missing-at-random assumption holds.
   Written out: Ψ(P) = E_P[ E_P[Y | R=1, Z] ]  (MAR / AIPW)
   Settings as given:
   - outcome: Y
   - covariate: Z
   - indicator: R
   - indicator levels: takes values in {0, 1} (declared support)

4. What AutoEIF will assume
   - Everything listed under 'Model assumptions' is taken as given. AutoEIF reproduces it in the report and establishes none of it.
   - The efficient influence function is derived for the stated target in the stated model, not in a different one.
   - Conditions the target itself needs in order to be defined or pathwise differentiable:
      - Declared support: R ∈ {0, 1} (estimand.indicator_levels). The numerical test laws put mass only on these levels, so an identity that depends on the support (for {0, 1}: P(R=0 | ·) = 1 − P(R=1 | ·)) is tested where it holds. A declaration about the model; AutoEIF does not check it. Binary support in the certificate: R ∈ {0, 1} holds by construction (the response indicator is Bool-valued), so the Lean certificate proves it as a theorem and certifies a candidate written with 1{R=0} or 1 − 1{R=1}.

5. Fields not rendered
   (none)
   Comments (_comment) in the file: 1; the parser ignores them and they are not reproduced.
```

The wording is pinned by golden fixtures in `tests/fixtures/spec_english/`.

### 3. It asks instead of guessing

The prompt enumerates what may never be inferred. Each of these, guessed wrong,
gives a valid specification of a different problem:

* which variables are observed, and what they are called;
* which coordinate is the outcome, the treatment, the covariate, the
  instrument, the missingness indicator;
* the treatment level or levels a contrast compares;
* whether the model is nonparametric or restricted — the EIF is a property of
  the estimand **and** the model, so an undeclared model is an unanswered
  question, not a default;
* any numeric threshold;
* whether a quantity is the observed-data functional or a causal effect;
* which "regression coefficient" is meant — the least-squares projection slope
  `Cov(X,Y)/Var(X)` is well defined with no linear model and has a different
  influence function from a coefficient that presumes one.

Run `autoeif explain-input` for the full checklist, generated from the same
field tables the prompt uses.

The prompt is versioned (`autoeif.nl.PROMPT_VERSIONS`; the default is `v8`, and
`--prompt-version` selects a recorded one). A recorded version never changes its
text; a change to what the prompt lists is a new version. The default carries
sections that are generated from the parser's own tables, so they cannot describe a
grammar the parser does not accept:

* **which kind to choose**, most specific first: the named kind when the description
  is that target; `polynomial_moment` for a polynomial in unconditional moments;
  `ratio_of_polynomials` (or `ratio_of_means`) for a ratio of two such polynomials;
  `estimating_equation` for a root of an estimating equation; `expression` only for
  what no typed kind expresses (compositions of conditional expectations, fixed finite
  laws, selected roots). A typed kind carries the strongest certificate, and the same
  question spelled as an `expression` program can end in a weaker verdict;
* **the exact field names** of the nested objects (`model.factors[]`,
  `estimand.terms[]`, the score terms and their indicators);
* **where a declaration is accepted**: a `discrete` entry in
  `model.structured_assumptions` is consumed by `expression` only, accepted without
  effect (and dropped with a warning) by the kinds in `spec.DISCRETE_IGNORED_KINDS`, and
  refused by every other kind; `estimand.treatment_levels` belongs to
  `potential_outcome_mean` and `ate`, `estimand.indicator_levels` to `mar_mean`;
* **the estimands the expression grammar reaches**, with a complete program each: the
  ATT, the causal risk ratio, the expected conditional covariance and the partially linear
  coefficient are supported
  (`nl.EXPRESSION_RECIPES`; [estimand corpus](estimand-corpus.md), section 2);
* the out-of-scope table of the corpus (`nl.BLOCKED_FAMILIES`).

It also lists the optional fields that a faithful translation of some problems needs:
`model.conditional_independence` (the string `"declared"`, for a `factorized`
model whose factors condition on a strict subset of the coordinates before them),
`estimand.reference_law` (the fixed reference table of
`fixed_reference_selected_mean` with the counting measure), and the declared
supports `estimand.treatment_levels` (`potential_outcome_mean`, `ate`) and
`estimand.indicator_levels` (`mar_mean`).

The versions are `v1`, `v2`, `v6`, `v7` and `v8`. The default `v8` is generated from the
parser's tables. The recorded versions are `v1` (no structured-assumptions section),
`v2` (with it), `v6` (the sections above, with the kind descriptions and out-of-scope
table of its record) and `v7` (the partially linear coefficient in the out-of-scope table).
The package data directory `autoeif/translation_prompts/` (in a
checkout, `src/autoeif/translation_prompts/`) holds the text of each of the five versions
for an empty description, `translation_prompt_<version>.txt`, and its SHA-256,
`translation_prompt_hashes.json`; a recorded version is sent from that text, checked against
the hash, and the tests pin every hash. Without that directory a recorded version is refused
by name.

---

## Three outcomes, not two

| Status | Meaning | What you get |
|---|---|---|
| `ok` | The description determines the problem | A specification, echoed for confirmation |
| `needs_clarification` | Something in the list above was left open | Questions, one per open point |
| `out_of_scope` | The question is clear; no kind expresses it | The family name, the missing primitive, the reference, and whether a symbolic derivation exists anyway |

The third is the interesting one. Ask for the weighted average derivative
`E[w(X,Z)·∂ₓE[Y|X,Z]]` and you are told what it
is, that it needs the density as a nuisance and an integration by parts,
that the reference is Powell, Stock & Stoker (1989), and that a symbolic derivation *does*
exist in the Python DSL — which produces a candidate but **not a verdict**: no
canonical IR, no provenance hash, no independent falsification, no proof route.
(The ATT, the causal risk ratio, the expected conditional covariance and the partially
linear coefficient are in scope: the translation prompt maps them to an `expression`
program, which ends in `NUMERICALLY_VERIFIED_ONLY`; see the
[estimand corpus](estimand-corpus.md).)

That distinction is the whole point. "Here is a derivation you should check" and
"here is a machine-checked certificate" are different claims, and conflating
them is the thing this project exists to prevent.

---

## Bring your own key

AutoEIF ships no API key, stores none, and proxies nothing through any AutoEIF
service. The call goes from your machine to the endpoint you chose, with the
credential you supplied.

```bash
# your own key, from the environment, --api-key or --api-key-file
export ANTHROPIC_API_KEY=...
autoeif translate --text "..." --provider anthropic --model claude-sonnet-5-5

# any OpenAI-compatible endpoint: OpenRouter, Together, Groq...
export OPENAI_API_KEY=...
autoeif translate --text "..." --provider openai-compatible \
    --base-url https://openrouter.ai/api/v1 --model <model>

# ...or a local server, so the description never leaves your machine
export OPENAI_API_KEY=unused       # a value must be set; a local server may ignore it
autoeif translate --text "..." --provider openai-compatible \
    --base-url http://localhost:11434/v1 --model llama3.1
```

What `translate` and `derive-report --ask` need for a live call:

| `--provider` | key, when `--api-key` / `--api-key-file` is not given | Python package | `--model` default | also needed |
|---|---|---|---|---|
| `anthropic` (the default) | `ANTHROPIC_API_KEY` | `anthropic` | `claude-sonnet-5-5` | |
| `openai` | `OPENAI_API_KEY` | `openai` | `gpt-4o` | |
| `openai-compatible` | `OPENAI_API_KEY` | `openai` | none: `--model` is required | `--base-url` |

The vendor package is not a dependency of AutoEIF: install it yourself
(`pip install anthropic` or `pip install openai`). A missing key, package, model or base URL
is refused before any request is sent (exit 2). `--print-prompt` and `--response-file`
need none of these.

The `--model` string is passed through verbatim. Maintaining an allow-list of
model names would go stale, and a stale entry would block a model that works;
the endpoint is the authority on what it serves. `--base-url` here is any URL the
`openai` client accepts, `http://localhost:…` included; the `api_base_url` of a provider
file (used by `interpret`) is stricter: `https://`, or `http://` on a literal loopback IP
address such as `127.0.0.1` ([LLM assistance](llm-assistance.md#providers)).

### A key in a file

`translate`, `derive-report --ask` and `interpret` accept `--api-key-file PATH`: one
regular file of at most 8 KiB holding the key as ASCII (after surrounding whitespace is
stripped, 1 to 4096 characters from `A-Z a-z 0-9 . _ ~ + / = : -`, so no inner space), the
same file format as the
`api_key_file` of a provider file ([LLM assistance](llm-assistance.md#providers)). The
file is read inside the running program, when the request is made; the key is never
printed and never written to a report, a ledger, a record or an error message (an
unreadable file is named by its cause, for example `api_key_file_unreadable`). Pass at most
one of `--api-key` and `--api-key-file`. For `interpret` the option replaces the key
source (`api_key_env` or `api_key_file`) of an `openai_compatible_api` or
`anthropic_messages_api` provider file for that run.

```bash
autoeif translate --text "..." --provider anthropic --model claude-sonnet-5-5 \
    --api-key-file ~/.config/anthropic.key
```

### Repair rounds

`translate`, `derive-report --ask` and `interpret` re-ask when the parser refuses the
reply: malformed JSON, an unknown field, an invalid specification. One follow-up request
carries the original request, the refused reply and the parser's exact refusal message,
and asks for a corrected reply; the new reply is parsed by the same parser and
confirmed like any other. `--max-repairs N` sets the bound: 1 by default, 0 turns repair
off, at most 3. A clarification request or an out-of-scope answer is a valid reply and is
not repaired. Each follow-up is a further request. For `translate` and `derive-report --ask`
it is one more call to `--provider` (these commands use no provider file and keep no
ledger). For `interpret` it counts toward the provider file's `max_calls` and appears in
the ledger as its own attempt.

The follow-up contains the original request once, the refused reply cut at 8192 characters
(with a marker that says how much was omitted) and the parser's message cut at 2000
characters, so it is the original request plus a bounded amount. With the default prompt
(about 60 KB) a typical follow-up is about 61 KB; it is at most about 71 KB for an ASCII
reply and about 101 KB for any reply.

For `interpret`, a translation request and its follow-up may be up to 262144 bytes when
the provider file, of any of the five kinds, sets no `max_prompt_bytes`; a file that sets it
keeps its value (at most 1048576). A value of 65536 fits a first request with a description
of up to about 5 KB but not a follow-up; `"max_prompt_bytes": 102400` allows every
follow-up. A follow-up that exceeds the
limit is not sent, and the refusal before it stands. `translate` and `derive-report --ask`
set no byte limit of their own; the endpoint's limits apply.

The number of repair rounds used is stated on stderr when at least one was used
(`translation repair rounds used`), in the `semantic_audit.json` record and the sidecar
(`translation_repair_rounds`), and in the specification's `_comment` when at least one
was used; for `interpret` it is in the record's `translation_repairs` (the refusal of each
round) and in `assist-records.jsonl`.

### Exit codes of `translate` and `derive-report --ask`

| exit | `translate` | `derive-report --ask` |
|---|---|---|
| `0` | the reading was accepted (the specification is written to `--out`, or printed), or `--print-prompt` printed the prompt | `--print-prompt` printed the prompt; after an accepted reading the exit is that of the derivation ([exit table](getting-started.md#reading-a-report)) |
| `2` | no usable specification (a clarification request, an out-of-scope answer, a reply the parser still refuses after the repair rounds) or a usage error (no key, package, model or base URL, an unreadable `--text-file`, an endpoint error) | the same |
| `3` | the reading was not accepted (declined, `--yes` refused by the semantic audit, no terminal to answer on); no specification is written | the same; nothing is derived |

`derive-report --spec` of a translated file that has its `.semantic-audit.json` sidecar
also exits `3` when the reading is not accepted again, and `2` when the sidecar is unreadable.

### `autoeif interpret`

`interpret` sends the question through a provider file; `--text` takes a FILE:

```bash
echo "the average treatment effect of A on Y given Z" > question.txt
autoeif interpret --text question.txt --mode deterministic-first \
    --provider-config anthropic-provider.json --out-dir out --output out/interpret.json
```

It asks for the translation with the default prompt (`--prompt-version` selects a
recorded one), parses the reply with the same parser as a hand-written specification (with the repair
rounds above), and confirms it:

* Without `--yes` and `--confirmed-spec` nothing is run. The reading in plain words and the
  typed JSON go to stderr (stdout is the JSON record), the proposed specification is saved as
  `<out-dir>/interpret-proposed-spec.json`, and the next command to run is printed. That
  command repeats every option of the run (`--text`, `--mode`, `--provider-config`, `--out-dir`
  and, when given, `--output`, `--api-key-file`, `--max-repairs`, `--prompt-version`) and adds
  `--yes --accept-semantic-risk`. Running it sends a new translation request.
* `--yes` accepts the displayed reading and runs it. `interpret` has no `--audit-*` options,
  so its semantic audit is the deterministic one only: a contradiction between the
  description and the specification blocks even `--yes`, and otherwise the status is
  `AUDIT_UNAVAILABLE`, so `--yes` is accepted only together with `--accept-semantic-risk`,
  after you have read the reading. The confirmation record (the `semantic_audit` fields and
  `user_confirmation`) is in the JSON record as `confirmation`.
* `--confirmed-spec FILE` (an `interpret` option; `translate` has none) requires the
  translation to equal that specification exactly (otherwise `TRANSLATION_MISMATCH`); the
  confirmed problem is then run.

A confirmed problem runs in `deterministic-first` mode, which may also ask the provider for
proposals ([LLM assistance](llm-assistance.md)).

**The exit code 11 covers five states.** The first line on stderr names the state:
`status: <STATUS> (exit <code>)`, and the same name is `status` in the JSON record.

| Status | Exit | Meaning | What to do |
|---|---|---|---|
| `UNVERIFIED_TRANSLATION` | 11 | The translation parsed and is shown; nobody confirmed it (or `--yes` was refused by the audit) | Read the reading; rerun with `--yes` (and `--accept-semantic-risk`), or with `--confirmed-spec` |
| `TRANSLATION_MISMATCH` | 11 | The translation parsed but differs from the `--confirmed-spec` you gave | Compare the two; confirm the new one or rerun |
| `NEEDS_CLARIFICATION` | 11 | The model asked questions instead of translating | Answer them in the description file and rerun |
| `MALFORMED_TRANSLATION` | 11 | The parser refused the reply, after the repair rounds | Read the refusal on stderr; rerun, raise `--max-repairs`, or choose another model |
| `UNSUPPORTED_CAPABILITY` | 11 | No translation: `--mode deterministic-only` has no model, or the model answered `out_of_scope` | Use `deterministic-first` with `--provider-config`, or write the specification |
| `INFRASTRUCTURE_FAILURE` | 14 | The provider did not answer (a provider HTTP error is named on stderr with its status and message) | Check the provider file, the key and the limits |
| `TYPED_TASK_CONFIRMED` | 0, 10, 12, ... | The translation was confirmed and run | The exit code is the execution's |
| (no status line) | 15 | Confirmed, but the Lean toolchain was not found; no JSON record | Install Lean (`bash scripts/setup_lean.sh <dir>`) |

`NOT_RUN` (a provider that cannot start, or a provider file whose budgets are out of range)
exits 14 and `INVALID_INPUT` (a bad file or flag) exits 2; both also print `status:` first.
A confirmed problem needs Lean (`interpret` has no `--no-formal`): when the Lean toolchain
is not found, the run stops after the provider was called (last row above).

`max_calls` counts every attempt recorded in the provider file's ledger, over all runs that
use that ledger, so a rerun with the same file has fewer calls left.

### No key, no network

The prompt is self-contained. Print it, paste it into any assistant, and feed
the reply back:

```bash
autoeif translate --text "..." --print-prompt > prompt.txt
# paste prompt.txt somewhere, save the reply as reply.json
autoeif translate --text "..." --response-file reply.json --out spec.json
```

The reply is the single JSON object the prompt asks for (its last section, YOUR
OUTPUT): `{"status": "ok", "spec": {…}, "notes": […]}`, or
`{"status": "needs_clarification", "questions": […], "partial": {…}}`, or
`{"status": "out_of_scope", "family": …, "why": "…", "questions": […]}`. Any
other `status`, an `ok` reply without a `spec` object, or an `out_of_scope`
reply without a `why` is refused by the parser.

This route needs no package, no key and no network, and it is the right one on
a machine with no network egress.

### What is sent, and what is not

Only the prompt: the checklist, the grammar, and **your description** (and, in a
repair round, the refused reply and the parser's message). Not your data, not
results, not any file. A description is a research question, sometimes an
unpublished one, so `translate` and `derive-report --ask` print a notice
(`note: Your description will be sent to …`) before each outbound call, and the
local-model route exists for when that is not acceptable. `interpret` prints no such
notice: its endpoint is the one in the provider file you pass.

With `--audit-model`, the description and the parsed specification are also sent to
the audit endpoint (`--audit-provider`, default `openai`), after a notice of its own
(`audit note: …`).

Your key is read when each request is made, repair rounds included, and used for
that request only. It is never written to disk, never placed in the generated
specification, never logged, and — checked by a test — never echoed back in a web
response, because a credential that round-trips into a browser is one that leaks by
accident.

---

## Provenance

The generated specification records how it was made, in `_comment`, which the
parser accepts anywhere and ignores entirely:

```json
{
  "_comment": [
    "TRANSCRIBED FROM NATURAL LANGUAGE -- check it before relying on it.",
    "Translator: anthropic:claude-sonnet-5-5",
    "Repair rounds used: 1 (the parser refused an earlier reply)",
    "The translator is outside AutoEIF's trust boundary. ...",
    "Original description:",
    "  the average treatment effect of A on Y adjusting for W"
  ],
  "estimand": { "...": "..." },
  "model": { "...": "..." }
}
```

The `Repair rounds used` line appears only when a repair round was used. Because `_comment` is data the parser drops, the annotated and bare
specifications parse to the same object and produce the same candidate hash — a
test asserts it. Provenance is recorded without being able to change the
question.

---

## The whole path, end to end

```bash
$ autoeif explain-input                       # what you must state
$ autoeif translate --text-file ask.txt --model claude-sonnet-5-5 --out spec.json
  ... echo, confirm ...
$ autoeif derive-report --spec spec.json --out-dir out/ --bundle
  ... the same echo, confirm again (see above) ...
```

or in one step, with one confirmation:

```bash
$ autoeif derive-report --ask "the ATE of A on Y adjusting for W" --model claude-sonnet-5-5 --bundle
```

The bundle that comes out is the same one a hand-written spec produces:
`spec.json`, `report.md`, `report.json`, `candidate.json`, `canonical_ir.txt`,
`estimator.py`, `manifest.json`, `REPRODUCE.md`, `SHA256SUMS` and
`verify_bundle.sh`, plus `certificate.lean` and `axioms.txt` when the Lean
check ran (the full list is in [proof-bundles.md](proof-bundles.md)). The
semantic-audit record, `semantic_audit.json`, is written to the same `--out-dir`
(`autoeif-out` when none is given). Nothing downstream can tell
that the question arrived in English, which is exactly the property wanted: the
boundary is the parser, and everything after it behaves identically.
