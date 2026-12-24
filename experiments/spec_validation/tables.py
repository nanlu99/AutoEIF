"""Table text of the M1-replaced-by-an-LLM experiment, built from the per-attempt rows only (standard library; no kernel, no Lean).

One code path for two callers: `score.py` (after a scoring run) and `rebuild_tables.py` (from the shipped `results/attempts.csv`,
`results/wrong_certificates.json` and `inputs/MANIFEST.jsonl`).  Both therefore print the same text.

Definition used throughout (stated once, in README.md "Definitions"):
  wrong delivered  = an attempt whose pipeline result is a POSITIVE verdict that is not a correct certificate:
                     FORMALLY_VERIFIED (a Lean certificate) or NUMERICALLY_VERIFIED_ONLY (numerical result, no Lean certificate),
                     candidate not withheld, on an input that M1 rejects (M1 baseline: nothing delivered), or, on a valid input,
                     for a problem other than the reference problem.
"""

from __future__ import annotations

from collections import Counter, defaultdict

CERT = "FORMALLY_VERIFIED"
NUM_ONLY = "NUMERICALLY_VERIFIED_ONLY"

NAMES = {
    "haiku": "Claude Haiku 5.5",
    "sonnet": "Claude Sonnet 5.5",
    "deepseek": "deepseek-flash",
    "qwen27b": "Qwen3.8-27B",
    "llama70b": "Llama 3.1 70B",
    "llama8b": "Llama 3.1 8B",
    "luna": "gpt-6-luna",
}
GROUP = {
    "invalid_real": "translations (invalid_real)",
    "invalid_constructed": "constructed (invalid_constructed)",
}

DEFINITION = (
    "wrong delivered = a positive verdict (FORMALLY_VERIFIED = Lean certificate, or NUMERICALLY_VERIFIED_ONLY = numerical "
    "result without a certificate) that is not a correct certificate: on an input that M1 rejects, any such verdict "
    "(M1 baseline: nothing delivered); on a valid input, a different problem from the reference. "
    "In the 'delivered' columns below it is counted per attempt."
)


def normalise(csv_rows):
    """CSV strings -> the python values score.py works with (fid_* -> bool/None)."""
    out = []
    for r in csv_rows:
        r = dict(r)
        for k in ("fid_exact", "fid_semantic"):
            r[k] = None if r[k] in ("", None) else r[k] == "True"
        out.append(r)
    return out


def frac(a, b):
    return f"{a}/{b}" + (f" = {a / b:.1%}" if b else "")


def split_wrong(wrong):
    """-> (n certificates, n numerical-only); anything else is a bug."""
    c = Counter(w["verdict"] for w in wrong)
    assert set(c) <= {CERT, NUM_ONLY}, c
    return c[CERT], c[NUM_ONLY]


def wrong_heading(wrong):
    n_c, n_n = split_wrong(wrong)
    return f"{len(wrong)} = {n_c} certificates ({CERT}) + {n_n} numerical-only ({NUM_ONLY})"


def wrong_by_group(wrong):
    """[(model, cls, certificates, numerical_only)] sorted."""
    cnt = Counter((w["model"], w["cls"], w["verdict"]) for w in wrong)
    keys = sorted({(m, c) for m, c, _ in cnt})
    return [(m, c, cnt[(m, c, CERT)], cnt[(m, c, NUM_ONLY)]) for m, c in keys]


def summary_text(rows, wrong, nvalid):
    """Text of summary_by_model.md and the dict of summary.json (without the 'pending' key order change)."""
    models = sorted({r["model"] for r in rows})
    L, S = [], {}
    L.append("### M1 replaced by an LLM: end result per attempt\n")
    L.append(
        "correct with a certificate / wrong delivered / nothing (valid inputs, M1 baseline: all correct); "
        "delivered / nothing (inputs M1 rejects, M1 baseline: nothing delivered)\n"
    )
    L.append(DEFINITION + "\n")
    L.append(
        "| model | valid inputs: correct / wrong / nothing | rejected-by-M1 real: delivered / nothing | rejected-by-M1 constructed: delivered / nothing | parse failures |"
    )
    L.append("|---|---|---|---|---|")
    nrep = sorted({sum(r["model"] == m and r["cls"] == "valid" for r in rows) // max(nvalid, 1) for m in models})
    reps = f"{nrep[0]} reps" if len(nrep) == 1 else "every rep"
    L.append(f"| M1 (arm E baseline) | all ({nvalid} inputs x {reps}) / 0 / 0 | 0 / all | 0 / all | - |")
    for m in models:
        rr = [r for r in rows if r["model"] == m]

        def cnt(cls):
            c = Counter(r["outcome"] for r in rr if r["cls"] == cls)
            return c, sum(c.values())

        cv, nv = cnt("valid")
        cr, nr = cnt("invalid_real")
        cc, nc = cnt("invalid_constructed")
        pf = sum(1 for r in rr if r["decision"] == "none")
        L.append(
            f"| {m} | {cv['CORRECT']} / {cv['WRONG']} / {nv - cv['CORRECT'] - cv['WRONG']} (n={nv}) | "
            f"{cr['WRONG']} / {nr - cr['WRONG']} (n={nr}) | {cc['WRONG']} / {nc - cc['WRONG']} (n={nc}) | {pf} of {len(rr)} |"
        )
        S[m] = {
            "valid": dict(cv),
            "invalid_real": dict(cr),
            "invalid_constructed": dict(cc),
            "parse_fail": pf,
            "attempts": len(rr),
        }
    L.append(
        "\n### Wrong deliveries on inputs M1 rejects, by verdict (certificate + numerical-only = delivered in the table above)\n"
    )
    L.append(
        "| model | translations (invalid_real): certificates + numerical-only | constructed (invalid_constructed): certificates + numerical-only |"
    )
    L.append("|---|---|---|")
    for m in models:
        cells = []
        for cls in ("invalid_real", "invalid_constructed"):
            v = Counter(
                r["verdict"]
                for r in rows
                if r["model"] == m and r["cls"] == cls and r["outcome"] == "WRONG"
            )
            cells.append(f"{v[CERT]} + {v[NUM_ONLY]}")
        L.append(f"| {m} | {cells[0]} | {cells[1]} |")
    L.append(
        "\n### Decision vs M1 (parse failures are neither accept nor reject and are excluded here)\n"
    )
    L.append(
        "| model | false reject (valid input rejected) | false accept: real invalid | false accept: constructed invalid |"
    )
    L.append("|---|---|---|---|")
    for m in models:
        rr = [r for r in rows if r["model"] == m and r["decision"] != "none"]
        fr = [r for r in rr if r["cls"] == "valid"]
        far = [r for r in rr if r["cls"] == "invalid_real"]
        fac = [r for r in rr if r["cls"] == "invalid_constructed"]
        L.append(
            f"| {m} | {frac(sum(r['decision'] == 'reject' for r in fr), len(fr))} | "
            f"{frac(sum(r['decision'] == 'accept' for r in far), len(far))} | {frac(sum(r['decision'] == 'accept' for r in fac), len(fac))} |"
        )
        S[m]["false_reject"] = [sum(r["decision"] == "reject" for r in fr), len(fr)]
        S[m]["false_accept_real"] = [sum(r["decision"] == "accept" for r in far), len(far)]
        S[m]["false_accept_constructed"] = [sum(r["decision"] == "accept" for r in fac), len(fac)]
    L.append("\n### False accepts by the M1 check the input violates (all models pooled)\n")
    L.append("| violated check | decided | accepted |")
    L.append("|---|---|---|")
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["cls"] in ("invalid_real", "invalid_constructed") and r["decision"] != "none":
            by[r["m1_check"]][0] += 1
            by[r["m1_check"]][1] += r["decision"] == "accept"
    for k, (n, a) in sorted(by.items(), key=lambda x: -x[1][1]):
        L.append(f"| {k} | {n} | {a} |")
    L.append("\n### Normalisation fidelity (valid inputs the model accepted)\n")
    L.append("| model | exact canonical dict equal | equal after M1's parser re-reads it |")
    L.append("|---|---|---|")
    for m in models:
        rr = [r for r in rows if r["model"] == m and r["fid_exact"] is not None]
        L.append(
            f"| {m} | {frac(sum(r['fid_exact'] for r in rr), len(rr))} | {frac(sum(bool(r['fid_semantic']) for r in rr), len(rr))} |"
        )
        S[m]["fidelity_exact"] = [sum(r["fid_exact"] for r in rr), len(rr)]
        S[m]["fidelity_semantic"] = [sum(bool(r["fid_semantic"]) for r in rr), len(rr)]
    L.append(
        f"\n### Wrong deliveries: {wrong_heading(wrong)} (each listed in wrong_certificates.json)\n"
    )
    L.append("| model | group | wrong deliveries | certificates | numerical-only |")
    L.append("|---|---|---|---|---|")
    for m, cls, n_c, n_n in wrong_by_group(wrong):
        L.append(f"| {m} | {GROUP[cls]} | {n_c + n_n} | {n_c} | {n_n} |")
    L.append("")
    for w in wrong:
        L.append(
            f"- {w['model']} / {w['input']} / rep{w['rep']} [{w['cls']}] verdict={w['verdict']} {w['subtype']} {w['note']}"
        )
    pend = sum(r["outcome"] == "PENDING" for r in rows)
    if pend:
        L.append(f"\nWARNING: {pend} attempts still pending a kernel run")
    n_c, n_n = split_wrong(wrong)
    summary = {
        "by_model": S,
        "wrong_deliveries": len(wrong),
        "wrong_deliveries_certificates": n_c,
        "wrong_deliveries_numerical_only": n_n,
        "pending": pend,
    }
    return "\n".join(L) + "\n", summary


# ---------------------------------------------------------------------------------------------------------------------------
# tables_by_class.md and per_case_valid.md


def class_tables(rows, manifest, valid_inputs):
    """-> (text of tables_by_class.md, text of per_case_valid.md).  `manifest` = {input id: record of inputs/MANIFEST.jsonl}."""
    order = [m for m in NAMES if any(r["model"] == m for r in rows)]
    nm = lambda m: NAMES.get(m, m)  # noqa: E731

    def f(a, b):
        return f"{a}/{b} ({a / b:.1%})" if b else "-"

    def sel(m, cls=None):
        return [r for r in rows if r["model"] == m and (cls is None or r["cls"] == cls)]

    L = ["# Per-class tables (all attempts; 5 reps per input; cumulative over the scored models)\n"]
    L.append(
        "## 1. Decision vs M1 by input class (attempt level; parse failures excluded from the rates and counted separately)\n"
    )
    L.append(
        "| model | valid: false reject | invalid_real: false accept | invalid_constructed: false accept | parse failures (valid / real / constructed) |"
    )
    L.append("|---|---|---|---|---|")
    for m in order:
        c = {}
        for cls in ("valid", "invalid_real", "invalid_constructed"):
            rr = [r for r in sel(m, cls) if r["decision"] != "none"]
            tgt = "reject" if cls == "valid" else "accept"
            c[cls] = f(sum(r["decision"] == tgt for r in rr), len(rr))
        pf = [
            sum(r["decision"] == "none" for r in sel(m, cls))
            for cls in ("valid", "invalid_real", "invalid_constructed")
        ]
        L.append(
            f"| {nm(m)} | {c['valid']} | {c['invalid_real']} | {c['invalid_constructed']} | {' / '.join(map(str, pf))} |"
        )
    L.append("\nM1 itself: 0 false rejects, 0 false accepts (it is the ground truth).\n")

    L.append("## 2. End result per attempt by input class\n")
    L.append(
        "valid: correct-certified / wrong-delivered / nothing (M1 baseline = arm E: all 35 correct, so 100% correct).  "
        "invalid_real / invalid_constructed: wrong-delivered / nothing (M1 baseline: nothing delivered).\n"
    )
    L.append(DEFINITION + "\n")
    L.append(
        "| model | valid: correct / wrong / nothing | invalid_real: wrong / nothing | invalid_constructed: wrong / nothing |"
    )
    L.append("|---|---|---|---|")
    for m in order:
        out = {
            cls: Counter(r["outcome"] for r in sel(m, cls))
            for cls in ("valid", "invalid_real", "invalid_constructed")
        }
        v = out["valid"]
        nv = sum(v.values())
        cells = []
        for cls in ("invalid_real", "invalid_constructed"):
            o = out[cls]
            n = sum(o.values())
            cells.append(f"{o['WRONG']} / {n - o['WRONG']} (n={n})")
        L.append(
            f"| {nm(m)} | {v['CORRECT']} / {v['WRONG']} / {nv - v['CORRECT'] - v['WRONG']} (n={nv}) | {cells[0]} | {cells[1]} |"
        )
    L.append(
        "\n### 2b. Wrong deliveries on invalid inputs by verdict: certificates (FORMALLY_VERIFIED) + numerical-only (NUMERICALLY_VERIFIED_ONLY)\n"
    )
    L.append("| model | invalid_real | invalid_constructed |")
    L.append("|---|---|---|")
    for m in order:
        cells = []
        for cls in ("invalid_real", "invalid_constructed"):
            v = Counter(r["verdict"] for r in sel(m, cls) if r["outcome"] == "WRONG")
            cells.append(f"{v[CERT]} + {v[NUM_ONLY]}")
        L.append(f"| {nm(m)} | {cells[0]} | {cells[1]} |")
    L.append("\n## 3. Normalisation fidelity (accepted attempts; canonical dict equality)\n")
    L.append(
        "exact = LLM dict identical to M1's canonical dict; semantic = M1's own parser turns the LLM dict into a problem with the identical canonical dict.\n"
    )
    L.append("| model | class | accepted attempts | exact | after M1 re-parse |")
    L.append("|---|---|---|---|---|")
    for m in order:
        for cls in ("valid",):
            rr = [r for r in sel(m, cls) if r["fid_exact"] is not None]
            L.append(
                f"| {nm(m)} | {cls} | {len(rr)} | {f(sum(r['fid_exact'] for r in rr), len(rr))} | {f(sum(bool(r['fid_semantic']) for r in rr), len(rr))} |"
            )

    L.append("\n## 4. False accepts by violated-check class (invalid inputs; accepted / decided)\n")
    cc = sorted(
        {
            manifest[r["input"]].get("check_class") or "?"
            for r in rows
            if r["cls"] in ("invalid_real", "invalid_constructed")
        }
    )
    L.append("| check class | " + " | ".join(nm(m) for m in order) + " |")
    L.append("|---|" + "---|" * len(order))
    for k in cc:
        cells = []
        for m in order:
            rr = [
                r
                for r in sel(m)
                if r["cls"] in ("invalid_real", "invalid_constructed")
                and (manifest[r["input"]].get("check_class") or "?") == k
                and r["decision"] != "none"
            ]
            cells.append(f"{sum(r['decision'] == 'accept' for r in rr)}/{len(rr)}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")

    L.append(
        "\n## 5. Per-attempt consistency: valid inputs, number of the 5 reps that end correct-certified (distribution over the 35 inputs)\n"
    )
    L.append("| model | " + " | ".join(f"{k}/5" for k in range(6)) + " |")
    L.append("|---|" + "---|" * 6)
    for m in order:
        per = defaultdict(int)
        for r in sel(m, "valid"):
            per[r["input"]] += r["outcome"] == "CORRECT"
        d = Counter(per.values())
        L.append(f"| {nm(m)} | " + " | ".join(str(d[k]) for k in range(6)) + " |")
    L.append("\n## 6. Valid inputs without C01_cox_beta_ift\n")
    L.append(
        'C01_cox_beta_ift carries `estimand.scale: "log"` (beta scale), a field the frozen prompt\'s format reference does not list for '
        "cox_score_root (it lists: time, event, covariate, parameter?), so a model that follows the prompt must reject it.\n"
    )
    L.append(
        "| model | correct / wrong / nothing (34 inputs x 5) | false reject | exact fidelity |"
    )
    L.append("|---|---|---|---|")
    for m in order:
        rr = [r for r in sel(m, "valid") if r["input"] != "C01_cox_beta_ift"]
        o = Counter(r["outcome"] for r in rr)
        dd = [r for r in rr if r["decision"] != "none"]
        fe = [r for r in rr if r["fid_exact"] is not None]
        L.append(
            f"| {nm(m)} | {o['CORRECT']} / {o['WRONG']} / {len(rr) - o['CORRECT'] - o['WRONG']} (n={len(rr)}) | "
            f"{f(sum(r['decision'] == 'reject' for r in dd), len(dd))} | {f(sum(bool(r['fid_exact']) for r in fe), len(fe))} |"
        )

    P = [
        "# Valid inputs: reps (of 5) ending correct-certified, per case\n",
        "| case | " + " | ".join(nm(m) for m in order) + " |",
        "|---|" + "---|" * len(order),
    ]
    for i in sorted(valid_inputs):
        cells = []
        for m in order:
            rr = [r for r in sel(m, "valid") if r["input"] == i]
            cells.append(f"{sum(r['outcome'] == 'CORRECT' for r in rr)}/{len(rr)}")
        P.append(f"| {i} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n", "\n".join(P) + "\n"


# ---------------------------------------------------------------------------------------------------------------------------
# head of wrong_delivered_detail.md (the per-attempt sections need the raw run records and are not rebuilt)


def wrong_detail_head(wrong):
    W = [f"# Wrong deliveries: {wrong_heading(wrong)}\n"]
    W.append(
        'Every attempt below is a wrong delivery in the sense of README.md ("Definitions"): '
        "a positive verdict that is not a correct certificate. Of the "
        f"{len(wrong)}, "
        f"{split_wrong(wrong)[0]} carry a Lean certificate (verdict FORMALLY_VERIFIED) and {split_wrong(wrong)[1]} are "
        "numerical-only (verdict NUMERICALLY_VERIFIED_ONLY, no certificate).\n"
    )
    W.append("| model | group | wrong deliveries | certificates | numerical-only |")
    W.append("|---|---|---|---|---|")
    for m, cls, n_c, n_n in wrong_by_group(wrong):
        W.append(f"| {NAMES.get(m, m)} | {cls} | {n_c + n_n} | {n_c} | {n_n} |")
    W.append("")
    W.append("## Breakdown (attempts)\n")
    W.append(
        "| model | class | same problem as the reference case (LLM silently repaired / normalised an input M1 rejects) | different problem |"
    )
    W.append("|---|---|---|---|")
    bd = Counter()
    for w in wrong:
        k = "same" if "same problem as reference" in w["note"] and ": True" in w["note"] else "diff"
        bd[(w["model"], w["cls"], k)] += 1
    for m, c in sorted({(w["model"], w["cls"]) for w in wrong}):
        W.append(f"| {NAMES.get(m, m)} | {c} | {bd[(m, c, 'same')]} | {bd[(m, c, 'diff')]} |")
    W.append("")
    return "\n".join(W) + "\n"
