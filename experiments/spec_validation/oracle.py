"""Perfect replies from M1's own ground truth: model "oracle", rep 0.   usage: python -m experiments.spec_validation.oracle TRUTH.json
valid input   -> {"decision": "accept", "reason": ..., "normalized": <M1's own canonical dict>}
invalid input -> {"decision": "reject", "reason": <M1's refusal>}
Written to REPLIES/oracle/<input_id>/rep0.txt (plain JSON text, so parse_reply is exercised too)."""
import json
import sys

from .common import REPLIES

truth = json.load(open(sys.argv[1]))
for i, t in truth.items():
    rep = ({"decision": "accept", "reason": "oracle: M1 accepts", "normalized": t["canonical"]} if t["decision"] == "accept"
           else {"decision": "reject", "reason": "oracle: " + str(t["check"])})
    p = REPLIES / "oracle" / i / "rep0.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep))
print(len(truth), "oracle replies")
