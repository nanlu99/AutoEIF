"""Rebuild the tables of the M1-replaced-by-an-LLM experiment from the SHIPPED per-attempt data only.

Inputs (all in this directory): results/attempts.csv, results/wrong_certificates.json, inputs/MANIFEST.jsonl.
No model call, no kernel, no Lean, no network, no absolute path; standard library only.

    python experiments/spec_validation/rebuild_tables.py --out /tmp/spec_validation_tables          # write the rebuilt files
    python experiments/spec_validation/rebuild_tables.py --check                           # compare with the shipped results/ (exit 1 on a difference)

Written files (names as in results/): summary_by_model.md, summary.json, tables_by_class.md, per_case_valid.md,
wrong_delivered_head.md (the head of wrong_delivered_detail.md: counts and breakdown; the per-attempt sections of that file need
the raw run records of the hooked pipeline and are not rebuilt), latex_tables.md (the LaTeX rows of the two reported tables: final outcomes
after replacing M1, and the validation-decision table).  `--check` also verifies that wrong_delivered_detail.md starts with the head.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("spec_validation_tables", HERE / "tables.py")
T = importlib.util.module_from_spec(_spec)
sys.modules["spec_validation_tables"] = T      # dataclass-free module, but keep the registration for pickling/inspection
_spec.loader.exec_module(T)

# the reported row order and display names
REPORT_ORDER = [("haiku", "Claude Haiku 5.5"), ("sonnet", "Claude Sonnet 5.5"), ("luna", "GPT-6 Luna"), ("deepseek", "DeepSeek Flash"),
               ("qwen27b", "Qwen3.8-27B"), ("llama70b", "Llama 3.1 70B"), ("llama8b", "Llama 3.1 8B")]


def load(results: Path, inputs: Path):
    with open(results / "attempts.csv", newline="") as fh:
        rows = T.normalise(csv.DictReader(fh))
    wrong = json.loads((results / "wrong_certificates.json").read_text())
    manifest = {}
    for line in (inputs / "MANIFEST.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            manifest[d["id"]] = d
    return rows, wrong, manifest


def latex_tables(rows, wrong):
    """Text of latex_tables.md: LaTeX-like rows of the two reported tables, computed from the rows."""
    def sel(m, cls):
        return [r for r in rows if r["model"] == m and r["cls"] == cls]

    L = ["# LaTeX rows of the reported tables, rebuilt from results/attempts.csv", "",
         "## Final outcomes after replacing M1", "",
         "Valid inputs: attempts with a certificate for the reference problem, attempts without. Invalid inputs: wrong deliveries "
         "(positive verdict after the LLM accepted an input that M1 rejects) as certificates (FORMALLY_VERIFIED) + numerical-only "
         "(NUMERICALLY_VERIFIED_ONLY). `n` = attempts per group.", "",
         "```", "Model & Reference certified & No certificate & From translations (certificates + numerical-only) & Constructed (certificates + numerical-only) \\\\"]
    for m, name in REPORT_ORDER:
        v = sel(m, "valid")
        ok = sum(r["outcome"] == "CORRECT" for r in v)
        assert not any(r["outcome"] == "WRONG" for r in v)
        cells = []
        for cls in ("invalid_real", "invalid_constructed"):
            c = Counter(r["verdict"] for r in sel(m, cls) if r["outcome"] == "WRONG")
            n_c, n_n = c[T.CERT], c[T.NUM_ONLY]
            cells.append(f"{n_c}" + (f" (+{n_n} numerical-only)" if n_n else ""))
        L.append(f"{name} & {ok} & {len(v) - ok} & {cells[0]} & {cells[1]} \\\\")
    n = {cls: Counter(len(sel(m, cls)) for m, _ in REPORT_ORDER) for cls in ("valid", "invalid_real", "invalid_constructed")}
    L += ["```", "",
          "n per model: valid " + "/".join(map(str, n["valid"])) + ", translations " + "/".join(map(str, n["invalid_real"]))
          + ", constructed " + "/".join(map(str, n["invalid_constructed"])) + ".", ""]
    tot = Counter((w["cls"], w["verdict"]) for w in wrong)
    L += ["Totals over the seven models: "
          f"translations {tot[('invalid_real', T.CERT)]} certificates + {tot[('invalid_real', T.NUM_ONLY)]} numerical-only; "
          f"constructed {tot[('invalid_constructed', T.CERT)]} certificates + {tot[('invalid_constructed', T.NUM_ONLY)]} numerical-only; "
          f"all {T.wrong_heading(wrong)}.", ""]
    one = [r for r in rows if r["outcome"] == "PENDING"]
    L += [f"Attempts not scored (hooked kernel run killed for lack of memory, counted as nothing): {len(one)}"
          + ("".join(f" ({r['model']} / {r['input']} / rep {r['rep']}, class {r['cls']})" for r in one)) + ".", "",
          "## Validation decisions", "",
          "Fractions use readable decisions of each group; exact normalization = accepted valid inputs whose dictionary equals M1's; "
          "unreadable = parse failures over all attempts of the model.", "",
          "```", "Model & Invalid accepted: from translations & Constructed & Valid rejected & Exact normalization & Unreadable \\\\"]
    for m, name in REPORT_ORDER:
        dec = [r for r in rows if r["model"] == m and r["decision"] != "none"]
        fr = [r for r in dec if r["cls"] == "valid"]
        far = [r for r in dec if r["cls"] == "invalid_real"]
        fac = [r for r in dec if r["cls"] == "invalid_constructed"]
        fe = [r for r in rows if r["model"] == m and r["fid_exact"] is not None]
        pf = sum(r["decision"] == "none" for r in rows if r["model"] == m)
        L.append(f"{name} & {sum(r['decision'] == 'accept' for r in far)}/{len(far)} & {sum(r['decision'] == 'accept' for r in fac)}/{len(fac)} & "
                 f"{sum(r['decision'] == 'reject' for r in fr)}/{len(fr)} & {sum(bool(r['fid_exact']) for r in fe)}/{len(fe)} & {pf} \\\\")
    L += ["```", ""]
    return "\n".join(L)


def build(results: Path, inputs: Path) -> dict:
    rows, wrong, manifest = load(results, inputs)
    valid_inputs = [i for i, d in manifest.items() if d["cls"] == "valid"]
    text, summary = T.summary_text(rows, wrong, len(valid_inputs))
    by_class, per_case = T.class_tables(rows, manifest, valid_inputs)
    return {"summary_by_model.md": text, "summary.json": json.dumps(summary, indent=1),
            "tables_by_class.md": by_class, "per_case_valid.md": per_case,
            "wrong_delivered_head.md": T.wrong_detail_head(wrong), "latex_tables.md": latex_tables(rows, wrong)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=HERE / "results")
    ap.add_argument("--inputs", type=Path, default=HERE / "inputs")
    ap.add_argument("--out", type=Path, help="directory to write the rebuilt files to")
    ap.add_argument("--check", action="store_true", help="compare with the shipped files in --results; exit 1 on a difference")
    a = ap.parse_args(argv)
    built = build(a.results, a.inputs)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        for name, txt in built.items():
            (a.out / name).write_text(txt)
    bad = []
    if a.check:
        for name, txt in built.items():
            if name == "wrong_delivered_head.md":
                have = (a.results / "wrong_delivered_detail.md").read_text()
                ok = have.startswith(txt)
                name = "wrong_delivered_detail.md (head)"
            else:
                ok = (a.results / name).read_text() == txt
            print(f"{'ok  ' if ok else 'DIFF'} {name}")
            if not ok:
                bad.append(name)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
