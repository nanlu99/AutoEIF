"""Driver for arm C2 scoring. Run from anywhere; needs $MR_WORK (work dir) and a hooked kernel on PYTHONPATH (make_hooked_kernel.sh).

  c2_driver.py refs CASE...            reference candidate nodes (refs/<case>.candidate.pkl) from the unchanged kernel; no Lean
  c2_driver.py slots MODEL            prep: injections + list of runs for the parsed replies of MODEL (work/c2/replies/MODEL)
  c2_driver.py run CASE KEY MODE       one injection through the kernel (Lean on): writes work/c2/runs/KEY.MODE.json (= c2run.py)
  c2_driver.py table MODEL...          per-slot outcomes -> work/c2/scored/MODEL.json and a CSV in the format of data/C2_slots.csv (stdout)
"""
import json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c2common import *   # noqa


def refs(cases):
    for c in cases:
        jdump(C2 / "injections" / f"{c}.none.json", {"case": c, "kind": "none"})
        subprocess.run([sys.executable, str(HERE / "c2run.py"), c, f"{c}.none", "default", "--nolean"], check=True)


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "refs":
        refs(args or CASES35)
    elif cmd == "slots":
        subprocess.run([sys.executable, str(HERE / "prep_replies.py"), args[0]], check=True)
    elif cmd == "run":
        subprocess.run([sys.executable, str(HERE / "c2run.py"), *args], check=True)
    elif cmd == "table":
        import c2_table
        c2_table.main(args)
    else:
        sys.exit(__doc__)


main()
