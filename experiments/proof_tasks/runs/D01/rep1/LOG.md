# D01-rep1 log (one line per Lean submission)
start: 2026-12-06 (wall clock started at first tool call)
- spec via lift_dsl_estimand(D01_ipsi_single).spec_dict -> spec.json; `python -m autoeif` has no __main__ (docs say it does); used .venv/bin/autoeif. emit OK.
- job 66718498: v1 skeleton (setup of DevPrefix olean + Full1 baseline + Dev1 with first half of proof, tail sorry) -- result: pending
- job 66718498: setup + v1 (first half) : DevPrefix olean built OK; Full file compiles in ~120s; dev-import file ~50s; v1 had 2 errors (abs_mul orientation), rest OK
- job 66719530: Dev3 (full proof draft, import-prefix mode): 2 errors only (integral_sub rewrite shape)
- job 66719735: Dev3 fixed: exit 0, no errors (47s)
- job (check.sh, jobid in logs/): proof-task check on Proof.lean (region_v3, 427 lines): ACCEPTED exit 0
- derive-report (derive.sh) --require-end-to-end: exit 0, scope PROVED_BOUNDED_SCORE_PATH_CLASS
