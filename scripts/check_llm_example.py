#!/usr/bin/env python3
"""Re-verify the LLM-written end-to-end statements and proofs under ``experiments/proof_end_to_end/``.

Each case directory holds a frozen ``Statement.lean`` (an end-to-end statement written
by an LLM), one or two ``Proof.<level>.lean`` files (LLM-written
proofs), and a ``SHA256`` manifest (``sha256sum`` format, paths relative to the case).

Static checks (no Lean, fast; always run)
  1. every file listed in the case's ``SHA256`` manifest exists and has the recorded hash,
     and every file of the case is listed;
  2. each ``Proof.<level>.lean`` equals ``Statement.lean`` outside the allowed edits: extra
     ``import`` lines at the top of the file or appended to the import block; one block between
     ``-- BEGIN PROVER LEMMAS`` / ``-- END PROVER LEMMAS``; lines that were exactly ``sorry`` in
     the statement replaced by proof text; trailing ``#print axioms`` lines. The added text is
     scanned for forbidden tokens (``sorry``, ``admit``, ``axiom``, ``native_decide``, ``unsafe``,
     ``macro``/``syntax``/``elab``/``notation``, ``set_option`` other than maxHeartbeats/maxRecDepth,
     ``attribute [...]``, ``run_cmd``, ``#eval``, ...).
  3. hygiene: no machine-specific absolute path, redaction placeholder or unfinished-work marker
     (see ``HYGIENE``) in any ``Statement.lean`` / ``Proof.<level>.lean``;
  4. the record ``experiments/proof_end_to_end/VERIFICATION.csv`` matches the shipped files:
     it lists every proof file with its current sha256, ``VERIFIED`` status, Lean exit
     code 0, no ``sorry`` and axioms inside the standard set (a proof edited after verification fails).

Lean check (``--lean``; needs the pinned toolchain, see docs/formal-verification.md)
  5. ``lean Proof.<level>.lean`` is run with the repository's Lean configuration
     (``autoeif.formal.config.DEFAULT_CONFIG``; set ``AUTOEIF_LEAN_BIN``,
     ``AUTOEIF_LEAN_PREBUILT``, ... as for the formal layer). The check passes when the exit
     code is 0, no ``sorry`` is reported, and every printed axiom set is a subset of
     ``propext``, ``Classical.choice``, ``Quot.sound`` (and non-empty output proves the
     ``#print axioms`` lines ran).

Usage::

    python scripts/check_llm_example.py                       # static, every case
    python scripts/check_llm_example.py D03_ipsi_delta_one    # static, one case
    python scripts/check_llm_example.py --lean D03_ipsi_delta_one            # + compile all levels
    python scripts/check_llm_example.py --lean --level sonnet D03_ipsi_delta_one

Exit status 0 means every requested check passed. Compiling the large cases takes tens of
minutes and several GiB of memory.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "experiments" / "proof_end_to_end"
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

FORBIDDEN = [r"\bsorry\b", r"\badmit\b", r"^\s*axiom\b", r"\baxiom\s", r"native_decide",
             r"implemented_by", r"@\[extern", r"\bunsafe\b", r"^\s*opaque\b", r"^\s*macro\b",
             r"^\s*syntax\b", r"^\s*elab\b", r"^\s*notation\b", r"^\s*infix", r"^\s*prefix",
             r"open private", r"^\s*set_option\s+(?!maxHeartbeats|maxRecDepth)",
             r"\bdecide\s*:=\s*true", r"^\s*attribute\s*\[", r"^\s*local\s+instance",
             r"run_cmd", r"#eval"]

BEGIN, END = "-- BEGIN PROVER LEMMAS", "-- END PROVER LEMMAS"

# Patterns that must not occur in any shipped Lean file: an absolute path into a home,
# cluster or scratch directory of the machine the file was written on, a redaction
# placeholder, and an unfinished-work marker.
HYGIENE = [r"(?<![\w./-])/(?:home\d*|Users|n|scratch|mnt|tmp)/[\w.~-]+",
           r"<REDACTED>|\[REDACTED\]",
           r"\b(?:TODO|FIXME|XXX)\b"]


def case_dirs() -> List[Path]:
    return sorted(p for p in EXAMPLES.iterdir() if (p / "Statement.lean").is_file())


def proof_files(case: Path) -> List[Path]:
    return sorted(case.glob("Proof.*.lean"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_manifest(case: Path) -> List[str]:
    """The SHA256 manifest must list exactly the files of the case, with correct hashes."""
    manifest = case / "SHA256"
    if not manifest.is_file():
        return ["missing SHA256 manifest"]
    listed = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, _, name = line.partition("  ")
            listed[name.strip()] = digest.strip()
    errors = []
    actual = {str(p.relative_to(case)) for p in case.rglob("*") if p.is_file() and p.name != "SHA256"}
    for name in sorted(actual - set(listed)):
        errors.append(f"file not in manifest: {name}")
    for name, digest in sorted(listed.items()):
        path = case / name
        if not path.is_file():
            errors.append(f"manifest lists a missing file: {name}")
        elif sha256_file(path) != digest:
            errors.append(f"hash mismatch: {name}")
    return errors


def check_proof_static(frozen_path: Path, proof_path: Path) -> List[str]:
    """Returns the list of errors."""
    frozen = frozen_path.read_text(encoding="utf-8").splitlines()
    proof = proof_path.read_text(encoding="utf-8").splitlines()
    errors: List[str] = []
    if proof.count(BEGIN) > 1 or proof.count(END) > 1:
        errors.append("more than one prover block marker")
    if BEGIN in proof and END in proof:
        b, e = proof.index(BEGIN), proof.index(END)
        block, body = proof[b + 1:e], proof[:b] + proof[e + 1:]
    elif BEGIN in proof or END in proof:
        return ["unbalanced prover block marker"]
    else:
        block, body = [], proof[:]
    while body and (body[-1].strip() == "" or body[-1].lstrip().startswith("#print axioms")):
        body.pop()
    fz = frozen[:]
    while fz and (fz[-1].strip() == "" or fz[-1].lstrip().startswith("#print axioms")):
        fz.pop()
    added = list(block)
    sm = difflib.SequenceMatcher(a=fz, b=body, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        old, new = fz[i1:i2], body[j1:j2]
        if tag == "insert":
            if all(x.strip() == "" for x in new):
                continue
            near_imports = all(x.startswith("import ") or x.strip() == "" or x.lstrip().startswith("--")
                               for x in fz[max(0, i1 - 5):i1])
            if all(x.startswith("import ") or x.strip() == "" for x in new) and (i1 <= 40 or near_imports):
                continue
            errors.append(f"insert at frozen line {i1 + 1}: {new[:2]}")
        elif all(x.strip() == "" for x in old) and all(x.strip() == "" for x in new):
            continue
        else:  # replace / delete
            if all(x.strip() in ("sorry", "by sorry", ":= by sorry", ":= sorry", "") for x in old) \
                    and any("sorry" in x for x in old):
                added.extend(new)
                continue
            errors.append(f"{tag} frozen lines {i1 + 1}-{i2}: {old[:2]} -> {new[:2]}")
    for line in added:
        code = line.split("--")[0]
        for pat in FORBIDDEN:
            if re.search(pat, code):
                errors.append(f"forbidden /{pat}/ in added text: {line.strip()[:100]}")
    return errors[:40]


def check_hygiene(path: Path) -> List[str]:
    """``HYGIENE`` matches in one Lean file."""
    errors = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        for pat in HYGIENE:
            if re.search(pat, line):
                errors.append(f"line {n}: /{pat}/: {line.strip()[:100]}")
    return errors[:20]


def latest_verification_record() -> Optional[Path]:
    rec = EXAMPLES / "VERIFICATION.csv"
    return rec if rec.is_file() else None


def check_verification_record() -> List[str]:
    """``VERIFICATION.csv`` must cover every shipped proof file, with its current hash."""
    import csv
    rec = latest_verification_record()
    if rec is None:
        return ["no VERIFICATION.csv record"]
    with rec.open(encoding="utf-8", newline="") as fh:
        rows = {(r["case"], r["level"]): r for r in csv.DictReader(fh)}
    errors = []
    shipped = {(c.name, p.name.split(".")[1]): p for c in case_dirs() for p in proof_files(c)}
    for key in sorted(set(shipped) - set(rows)):
        errors.append(f"{rec.name}: no row for {key[0]} {key[1]}")
    for key in sorted(set(rows) - set(shipped)):
        errors.append(f"{rec.name}: row for a missing proof {key[0]} {key[1]}")
    for key, row in sorted(rows.items()):
        if key not in shipped:
            continue
        if row["sha256"] != sha256_file(shipped[key]):
            errors.append(f"{rec.name}: {key[0]} {key[1]}: file changed after verification (sha256 differs)")
        axioms = {a for a in row["axioms_union"].split(";") if a}
        if row["status"] != "VERIFIED" or row["lean_exit"] != "0" or row["sorry_count"] != "0" \
                or not axioms or not axioms <= STANDARD_AXIOMS:
            errors.append(f"{rec.name}: {key[0]} {key[1]}: not VERIFIED ({row['status']}, exit {row['lean_exit']})")
    return errors


def parse_axiom_sets(output: str) -> List[set]:
    """All axiom sets printed by ``#print axioms`` (they may wrap over several lines)."""
    sets = []
    for m in re.finditer(r"depends on axioms: \[([^\]]*)\]", output):
        sets.append({a.strip() for a in m.group(1).replace("\n", " ").split(",") if a.strip()})
    return sets


def lean_environment():
    """(lean executable, LEAN_PATH) from the repo's Lean configuration, else from PATH/env."""
    try:
        sys.path.insert(0, str(REPO / "src"))
        from autoeif.formal.config import DEFAULT_CONFIG
        if DEFAULT_CONFIG.available():
            return str(DEFAULT_CONFIG.lean_exe), DEFAULT_CONFIG.lean_path()
    except Exception:
        pass
    import shutil
    exe = shutil.which("lean")
    if exe and os.environ.get("LEAN_PATH"):
        return exe, os.environ["LEAN_PATH"]
    return None, None


def compile_proof(proof_path: Path, timeout: int = 3 * 3600) -> List[str]:
    exe, lean_path = lean_environment()
    if exe is None:
        return ["Lean is not available (set the AUTOEIF_LEAN_* variables, see docs/formal-verification.md)"]
    env = dict(os.environ, LEAN_PATH=lean_path)
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "Proof.lean"
        target.write_bytes(proof_path.read_bytes())
        try:
            run = subprocess.run([exe, str(target)], cwd=tmp, env=env, capture_output=True,
                                 text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return [f"lean timed out after {timeout} s"]
    out = run.stdout + run.stderr
    errors = []
    if run.returncode != 0:
        errors.append(f"lean exit code {run.returncode}: " + " | ".join(
            ln for ln in out.splitlines() if "error" in ln)[:400])
    if "declaration uses 'sorry'" in out or "sorryAx" in out:
        errors.append("sorry / sorryAx reported")
    sets = parse_axiom_sets(out)
    if not sets:
        errors.append("no '#print axioms' output (the proof file must print its axioms)")
    for s in sets:
        if not s <= STANDARD_AXIOMS:
            errors.append(f"non-standard axioms: {sorted(s - STANDARD_AXIOMS)}")
    return errors


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cases", nargs="*", help="case directory names (default: all)")
    ap.add_argument("--lean", action="store_true", help="also compile the proofs with Lean")
    ap.add_argument("--level", choices=["sonnet", "haiku"], help="restrict --lean to one proof level")
    args = ap.parse_args(argv)
    dirs = [EXAMPLES / c for c in args.cases] if args.cases else case_dirs()
    failed = 0
    for case in dirs:
        errs = [f"manifest: {e}" for e in check_manifest(case)]
        proofs = proof_files(case)
        if not proofs:
            errs.append("no Proof.<level>.lean")
        for proof in proofs:
            errs += [f"{proof.name}: {e}" for e in check_proof_static(case / "Statement.lean", proof)]
        for lean_file in [case / "Statement.lean"] + proofs:
            errs += [f"{lean_file.name}: hygiene: {e}" for e in check_hygiene(lean_file)]
        status = "STATIC PASS" if not errs else "STATIC FAIL"
        if args.lean and not errs:
            for proof in proofs:
                if args.level and proof.name != f"Proof.{args.level}.lean":
                    continue
                lerrs = compile_proof(proof)
                errs += [f"{proof.name}: {e}" for e in lerrs]
                print(f"{case.name}: {proof.name} LEAN {'PASS' if not lerrs else 'FAIL'}", flush=True)
            status = "PASS" if not errs else "FAIL"
        print(f"{case.name}: {status} ({', '.join(p.name for p in proofs)})", flush=True)
        for e in errs:
            print("  " + e)
        failed += bool(errs)
    print(f"{len(dirs) - failed}/{len(dirs)} cases passed")
    if not args.cases:
        rerrs = check_verification_record()
        print("verification record:", "PASS" if not rerrs else "FAIL")
        for e in rerrs:
            print("  " + e)
        failed += bool(rerrs)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
