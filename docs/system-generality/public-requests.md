# Public requests and replay

A public request is one closed JSON envelope that states a problem in one of
three families: a scalar problem, a fully observed Gaussian rank model, or a
finite predictable experiment. `autoeif.system_request.solve_request` solves it
and returns a uniform JSON-compatible report. It preserves the exact original
request, computes a canonical request hash, and creates a new
`request-<hash>-<unique>` directory below the supplied artifact directory for
every execution; earlier runs are kept. `request.json`, `report.json` and any
Lean artifacts live in that directory.

## Python

```python
import json
from autoeif.system_request import solve_request, replay_request

with open("request.json", encoding="utf-8") as handle:
    request = json.load(handle)
report = solve_request(request, artifact_dir="output/public", skip_formal=True)
replayed = replay_request(report, artifact_dir="output/replay", skip_formal=True)
assert replayed["evidence"] == report["evidence"]
```

Pass a `LeanConfig` as `lean_config=...` to select a pinned, read-only proof
environment. Without `skip_formal`, the applicable formal route is requested;
the call installs no dependencies and changes no toolchain. A missing
environment, a resource limit or an unsupported route is recorded in the report.

## Command line

```sh
autoeif solve --request request.json --out-dir artifacts/solve --output solve.json
autoeif replay-solve --request solve.json --out-dir artifacts/replay --output replay.json
```

`--no-formal` skips Lean on both commands; a successful run then ends
`NUMERICALLY_VERIFIED_ONLY` with exit status 10. `replay-solve` takes the saved
report as its `--request`. `autoeif execute-request` runs the same envelopes
with an optional provider; see [Executing typed public requests](request-execution.md).

## Scalar input

The `problem` is a typed `ProblemSpec`, the same JSON that `autoeif
derive-report --spec` reads:

```json
{
  "version": 1,
  "family": "scalar",
  "problem": {
    "estimand": {"kind": "variance", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]}
  }
}
```

This family runs the scalar pipeline and keeps its verdict, original candidate
and compiled derivative, numerical evidence, assumptions, sampling scope and
formal receipt. An adaptive sampling declaration is never turned into an iid
efficiency or inference claim.

## Fully observed Gaussian rank input

The program is a `TargetProgram` in the same JSON language as the `expression`
estimand. The model specifies the matrix shape, the exact rank, the row-major
coordinate layout and the full known positive definite observation covariance.
The mean point is separate from the unknown statistical parameter. This request
asks for `E[U]^2` on a real `1 by 2` mean matrix of exact rank one:

```json
{
  "version": 1,
  "family": "lowrank_gaussian",
  "program": {
    "version": 1,
    "definitions": {
      "mu": {"op": "expectation", "body": {"op": "coord", "name": "U"},
             "over": ["U", "V"], "law": "P"}
    },
    "body": {"op": "pow", "base": {"op": "ref", "name": "mu"}, "power": 2}
  },
  "model": {
    "kind": "lowrank_gaussian", "version": 1,
    "shape": [1, 2], "rank": 1,
    "entry_layout": [["U", [0, 0]], ["V", [0, 1]]],
    "known_covariance": [["1", "0"], ["0", "2"]]
  },
  "point": {"mean": [["1", "2"]]}
}
```

`row_permutation`, `column_permutation` and `observation_scheme` are optional.
The observation scheme must be `fully_observed`; matrix completion and adaptive
entry selection need a different observed experiment. Rectangular shapes,
other ranks and other covariance structures are accepted within the bounds of
the target grammar ([fixed-rank Gaussian mean](matrix-lowrank.md)). A point
with the wrong exact rank is refused; the solver never changes the rank to
obtain a result, and a singular pivot requires an explicit valid rechart.

## Predictable experiment input

The finite sampling class and a complete source-builder example are in
[Predictable finite-horizon sampling](adaptive.md). The envelope is:

```text
{
  "version": 1,
  "family": "predictable_functional",
  "components": [
    {"name": "left", "problem": <fixed-policy ProblemSpec JSON>},
    {"name": "right", "problem": <fixed-policy ProblemSpec JSON>}
  ],
  "expression": {
    "op": "div",
    "args": [
      {"op": "pow", "base": {"op": "ref", "name": "left"}, "power": 2},
      {"op": "ref", "name": "right"}
    ]
  },
  "law": {"coords": ["X", "A", "Y"],
          "support": <finite ordered atom arrays>, "probs": <exact rational strings>,
          "label": "population carrier"},
  "budget": {"max_leaves": 1024, "max_basis": 16, "max_gram_work": 30000}
}
```

The angle-bracket entries are placeholders for JSON data. Each component
carries a complete `finite_history_v1` table in its
`sampling_design.policy.definition`. All components share the same known
predictable assignment mapping and horizon, and may have different fixed target
policies. The `expression` composes the component targets arithmetically; it
supplies no EIF, derivative table or policy name.

`budget.max_leaves` is required; `max_basis` and `max_gram_work` have defaults.
Bounds apply to the aggregate work across components. Law coordinates and atom
order are explicit. Integers and rational strings are exact; floating-point
assignment probabilities are refused.

Unknown or estimated assignment probabilities, nonpredictable or law-dependent
policies, unsupported stopping, positivity violations, kernel drift and
mismatched experiments are refused. A finite-horizon experiment representation
supplies no asymptotic sequential EIF, no CLT and no uncertainty interval.
Gaussian rank observations and predictable finite sampling are distinct families
and cannot be combined by attaching a design label to a covariance calculation.

## Report and formal scope

Every family returns `schema`, `family`, the exact `request`, `request_sha256`,
`status`, `evidence`, `formal`, `scope`, `reason`, `trust`, `artifact_dir` and
`record_sha256`. A syntax error in the envelope raises `SystemRequestError`. A
well-formed envelope whose mathematics is unsupported returns status
`UNSUPPORTED`; a resource refusal is reported separately as `RESOURCE_LIMIT`.

For the Gaussian and predictable families, the exact checks give
`NUMERICALLY_VERIFIED_ONLY`. A requested proof uses the replaying finite-score
adapter and the hardened `check_artifact` runner, with its expected theorem
type, independent candidate and retained-derivative bindings, source, model and
point bindings, statement declarations, pinned preludes, axiom audit and OS
containment. `CONDITIONAL_CERTIFICATE` requires every one of these gates to
pass; a raw `VERIFIED` flag with a missing binding, an extra axiom or missing
containment cannot produce it.

The certificate is conditional on the centered L2 coordinates having the stated
covariance and on the tangent being the **declared common score span**. The
report keeps `statistical_model_tangent_kernel_proved=false` and
`compiled_dependencies_authenticated=false`. Symbolic differentiation and
normalisation are compiler steps whose results are checked numerically; no
Gaussian/QMD, adaptive score-attainability or asymptotic inference theorem is
inferred from a finite coefficient solve.

The finite-score Lean adapter has explicit size limits (64 trajectory
coordinates, 16 output coordinates, 32 scores and 200,000 covariance-pairing
terms). A request beyond them is still evaluated numerically, and the report
states the resource limit for the formal layer. The schema admits more inputs
than have a Lean route.

## Replay

`replay_request` checks the canonical saved-record digest and the source hash,
then recomputes the original problem and all source-bound numerical, candidate,
derivative and geometry evidence. A modified candidate with a recomputed hash
still fails the source replay. Hashes establish consistency; they do not
authenticate an old certificate, binary or external dependency.

Replaying with `skip_formal=True` returns only the fresh numerical scope, even
if the saved record claims a certificate. Replaying with a proof requested
produces a new runner receipt. Neither path transfers a saved formal success
flag: `saved_formal_receipt_authenticated` is always false. Fresh execution
artifacts are kept separately.
