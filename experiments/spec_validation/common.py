"""Shared paths, ids and the canonical dict.  Pure helpers; importing this does not need Lean."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

M1LLM = Path(os.environ.get("M1LLM_DIR", str(Path.cwd() / "spec_validation_work")))
INPUTS = Path(os.environ.get("M1LLM_INPUTS", M1LLM / "inputs"))     # INPUTS/<class>/<input_id>.json (+ optional <input_id>.meta.json)
REPLIES = Path(os.environ.get("M1LLM_REPLIES", M1LLM / "replies"))  # REPLIES/<model>/<input_id>/rep<k>.txt  (raw reply text)
WORK = Path(os.environ.get("M1LLM_WORK", M1LLM / "work"))
RAW = Path(os.environ.get("M1LLM_RAW", M1LLM / "raw"))              # RAW/<model>/<input_id>.rep<k>.json (collector record; reply text = "content")
CLASSES = ("valid", "invalid_real", "invalid_constructed", "constructed_m1_accepted")
# Input classes that are not part of the evaluation: inputs that M1 accepts other than the valid group (the frozen request set
# contains such inputs, see README.md, "Design"); score.py drops them from every table.
NOT_REPORTED = ("constructed_m1_accepted",)


def list_replies(model: str):
    """-> [(input_id, rep)] for a model: collector records first (RAW), plain-text replies (REPLIES/<model>/<id>/rep<k>.txt) otherwise."""
    out = []
    d = RAW / model
    if d.is_dir():
        for p in sorted(d.glob("*.rep*.json")):
            i, _, k = p.name[:-5].rpartition(".rep")
            out.append((i, k))
    d = REPLIES / model
    if d.is_dir():
        for ip in sorted(d.iterdir()):
            for rp in sorted(ip.glob("rep*.txt")):
                out.append((ip.name, rp.stem[3:]))
    return out


def read_reply(model: str, input_id: str, rep) -> tuple[str | None, str]:
    """-> (text or None, why).  None = no usable reply (file missing, or the collector marks the slot incomplete / errored)."""
    p = RAW / model / f"{input_id}.rep{rep}.json"
    if p.exists():
        try:
            r = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            return None, "raw_unreadable"
        if not r.get("complete") or r.get("error") or not isinstance(r.get("content"), str):
            return None, "no_reply_recorded"
        return r["content"], ""
    p = REPLIES / model / input_id / f"rep{rep}.txt"
    if p.exists():
        return p.read_text(errors="replace"), ""
    return None, "reply_file_missing"


def canon_json(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def key_of(normalized) -> str:
    """Identity of a normalized dict (kernel runs are shared by identical dicts)."""
    return hashlib.sha256(canon_json(normalized).encode()).hexdigest()[:20]


_DERIVED = ("_symbolic",)          # parser-derived flags that have no input spelling (delta_symbolic, epsilon_symbolic, gamma_symbolic)


def _val(v):
    from fractions import Fraction
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, Fraction):
        return int(v) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
    if isinstance(v, (tuple, list)):
        return [_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _val(x) for k, x in v.items()}
    if hasattr(v, "to_dict"):
        return v.to_dict()
    raise TypeError(f"canonical_dict: unsupported value {type(v).__name__}")


def _indicator_at(ab):
    a, b = ab
    if a == 0:
        return _val(b)
    if a == 1 and b == 0:
        return "parameter"
    return {"parameter_coeff": _val(a), "constant": _val(b)}


def _terms_json(terms):
    return [{"coeff": _val(c), "moments": [{m: e for m, e in mono} for mono in monos]} for c, monos in terms]


def _estimand_dict(spec) -> dict:
    p = dict(spec.estimand.params)
    kind = spec.estimand.kind
    if kind == "expression":
        return {"kind": "expression", "program": p["program"].to_dict()}
    out = {"kind": kind}
    for k, v in p.items():
        if k.endswith(_DERIVED) or (k == "gamma_name" and v is None):
            continue
        if kind == "estimating_equation" and k == "score":
            v = [{"coeff": _val(c), "parameter_power": pw, "monomial": {m: e for m, e in mono},
                  "indicators": [{"of": of, "op": op, "at": _indicator_at(ab)} for of, op, ab in inds]}
                 for c, pw, mono, inds in v]
        elif kind == "modified_treatment_policy_longitudinal" and k == "policy":
            v = [[[_val(a), _val(l), _val(img)] for (a, l), img in tab] for tab in v]
        elif k == "terms" and kind == "polynomial_moment":
            v = _terms_json(v)
        elif kind == "ratio_of_polynomials" and k in ("numerator", "denominator"):
            v = {"terms": _terms_json(v)}
        elif k == "reference_law" and v is not None:
            v = {"points": [_val(x) for x, _ in v], "weights": [_val(w) for _, w in v]}
        else:
            v = _val(v)
        out[k] = v
    return out


def canonical_dict(spec) -> dict:
    """The canonical dict of a typed ProblemSpec: the exact input syntax with every parser default filled and every rational
    spelled exactly (int, or "n/d" string).  Estimand = kind + the parsed parameters written back in input syntax; model, sampling
    design and inference request = bundle.spec_record (the kernel's own replay record).  ``from_dict(canonical_dict(s))`` rebuilds the
    same problem and the same canonical dict (checked on all reference specs and alternates by roundtrip_check.py)."""
    from autoeif.bundle import spec_record
    rec = spec_record(spec, typed_stages=True)
    rec["estimand"] = _estimand_dict(spec)
    return json.loads(json.dumps(rec))


def case_of(input_id: str, cases) -> str | None:
    best = None
    for c in cases:
        if input_id == c or input_id.startswith(c + "__") or input_id.startswith(c + "."):
            if best is None or len(c) > len(best):
                best = c
    return best
