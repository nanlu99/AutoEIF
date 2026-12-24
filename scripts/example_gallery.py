"""Regenerate docs/example-outputs.md by running every example spec.

Like the capability table, this is *measured*, not written. Every number and
verdict below came from a real run of the real pipeline, so the gallery cannot
advertise something the system does not do.

    PYTHONPATH=src python scripts/example_gallery.py [--no-formal] [-o PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _provenance import (
    identity_problems,  # noqa: E402
    write_sidecar,  # noqa: E402
)

from autoeif.pipeline import run  # noqa: E402
from autoeif.spec import ProblemSpec  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO / "examples" / "specs"
OUT = REPO / "docs" / "example-outputs.md"

HEADER = """# Example outputs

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

"""

#: What a verdict is allowed to say in the gallery.
#:
#: "for this exact candidate" was wrong on any route that supplies no structural
#: binding -- and most do not. The kernel accepted a theorem about the
#: certificate's own `candidate` definition; whether that definition is the
#: formula shown here is a separate question, answered only where the audit
#: elaborated the equality outside the artifact. The per-example report carries
#: `candidate_bound`; this gloss must not assert what that flag may deny.
VERDICT_NOTE = {
    "FORMALLY_VERIFIED":
        "The Lean kernel accepted this certificate and the audit re-checked "
        "every declaration it introduces. Whether the certificate's `candidate` "
        "definition is the formula displayed above is established only where "
        "the report says `candidate_bound`.",
    "NUMERICALLY_VERIFIED_ONLY":
        "The applicable numerical checks passed; their coverage and limitations "
        "are recorded above and below. **This is not a proof.** The reason no "
        "proof was produced is printed below.",
}


def _clip(text: str, limit: int) -> str:
    """The first clause of ``text`` (up to its first ";"), or, when that is longer
    than ``limit`` characters, its cut at a word boundary marked by "…"."""
    text = " ".join(str(text).split(";", 1)[0].split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,:") + " …"


def render(path: Path, skip_formal: bool) -> str:
    spec_dict = json.loads(path.read_text(encoding="utf-8"))
    spec = ProblemSpec.from_dict(spec_dict)
    spec.validate()
    with tempfile.TemporaryDirectory() as tmp:
        r = run(spec, artifact_dir=tmp, skip_formal=skip_formal)

    lines = [f"## `{path.name}`", ""]
    lines.append(f"**{spec.estimand.describe()}**")
    lines.append("")
    lines.append(f"Model: {spec.model.describe()}")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(
        {k: v for k, v in spec_dict.items() if k != "_comment"}, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("```")
    lines.append(f"verdict            {r.verdict}")
    lines.append(f"candidate          {r.candidate_sympy}")
    lines.append(f"candidate sha256   {r.candidate_sha}")
    lines.append(f"numeric discrete   {r.numerical.status if r.numerical else '-'}"
                 f"   (exact rational arithmetic"
                 f"{'' if r.numerical and r.numerical.exact_arithmetic else '?'})")
    c = r.numerical_continuous
    if c is not None:
        detail = (f"   {c.n_directions} score-direction × path checks"
                  if c.status != "UNSUPPORTED" else f"   ({_clip(c.reason, 80)})")
        lines.append(f"numeric continuous {c.status}{detail}")
    if r.formal is not None:
        lines.append(f"formal             {r.formal.status}")
        lines.append(f"  route            {r.route}")
        lines.append(f"  theorem          {r.formal.theorem}")
        lines.append(f"  #print axioms    {', '.join(r.formal.axioms)}")
        lines.append(f"  sorryAx          "
                     f"{'YES' if 'sorryAx' in r.formal.axioms else 'no'}")
    else:
        lines.append("formal             NOT ATTEMPTED")
        if r.route_unsupported_reason:
            lines.append(f"  reason           {_clip(r.route_unsupported_reason, 100)}")
    lines.append("```")
    lines.append("")
    note = VERDICT_NOTE.get(r.verdict)
    if note:
        lines.append(f"> {note}")
        lines.append("")
    if r.warnings:
        lines.append("Warnings:")
        for w in r.warnings:
            lines.append(f"* {w}")
        lines.append("")
    return "\n".join(lines)


#: Where `--only` drops its rendered section. Each spec writes its own file, so
#: no two concurrent jobs ever touch the same path.
SHARDS = REPO / "build" / "gallery-shards"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-formal", action="store_true")
    ap.add_argument("-o", "--out", default=str(OUT))
    # Each example costs one Lean compilation, ~40 s, and the examples are
    # completely independent. Sharding turns a serial ten minutes into the time
    # of the slowest single case.
    ap.add_argument("--only", metavar="STEM",
                    help="render one spec (by filename stem) into a shard file")
    ap.add_argument("--merge", action="store_true",
                    help="assemble the shards written by --only into the page")
    args = ap.parse_args(argv)

    specs = sorted(SPEC_DIR.glob("*.json"))
    if not specs:
        print(f"no specs found in {SPEC_DIR}", file=sys.stderr)
        return 1

    if args.only:
        match = [p for p in specs if p.stem == args.only]
        if not match:
            print(f"no spec named {args.only!r}; have: "
                  f"{', '.join(p.stem for p in specs)}", file=sys.stderr)
            return 2
        SHARDS.mkdir(parents=True, exist_ok=True)
        out = SHARDS / f"{args.only}.md"
        out.write_text(render(match[0], args.no_formal), encoding="utf-8")
        # A Markdown shard has nowhere to put structured provenance without
        # polluting the rendered page, so the identity goes in a sidecar. The
        # merge below treats a missing sidecar exactly like a mismatched
        # commit: an unidentified shard IS the stale-shard case.
        write_sidecar(out)
        print(f"wrote shard {out}")
        return 0

    if args.merge:
        # Refuse a partial merge. A gallery silently missing an example would
        # read as "that example was dropped", which is a claim about coverage.
        missing = [p.stem for p in specs if not (SHARDS / f"{p.stem}.md").is_file()]
        if missing:
            print(f"missing shards: {', '.join(missing)}", file=sys.stderr)
            return 1
        # Same refusal as the capability table: the gallery states what the
        # pipeline does at THIS commit, so a section measured at another one
        # must not be folded in silently.
        problems = identity_problems(
            [(p.stem, SHARDS / f"{p.stem}.md") for p in specs],
            rerun="PYTHONPATH=src python scripts/example_gallery.py "
                  "--only {label}",
        )
        if problems:
            print("REFUSING to merge: shard provenance disagrees.",
                  file=sys.stderr)
            for p in problems:
                print(p if p.startswith("  ") else f"  {p}", file=sys.stderr)
            return 1
        body = HEADER + "\n".join(
            (SHARDS / f"{p.stem}.md").read_text(encoding="utf-8") for p in specs
        )
        Path(args.out).write_text(body, encoding="utf-8")
        print(f"wrote {args.out} ({len(specs)} examples, merged from shards)")
        return 0

    body = HEADER + "\n".join(render(p, args.no_formal) for p in specs)
    Path(args.out).write_text(body, encoding="utf-8")
    print(f"wrote {args.out} ({len(specs)} examples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
