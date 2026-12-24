"""One injection through the kernel with the C2 hook. usage:
  c2run.py CASE KEY MODE [--nolean]  with the injection read from stdin-free files:
     injections/<KEY>.json = {"case":..., "kind": "text"|"kernel_srepr", "h": "<text or srepr>", "centre": true|false, ...}
  MODE = default | e2e   (e2e = `--prove-target-derivative` request form, with fallback)
Writes runs/<KEY>.<MODE>.json. Run from the repository root with PYTHONPATH=<hooked copy>/src (see make_hooked_kernel.sh); `c2_driver.py run` calls this script."""
import json, sys, time, traceback, os
import sympy as sp
from c2common import *
from c2parse import *

def result_record(res):
    from autoeif.execution import _certified
    rec = {"verdict": str(getattr(res, "verdict", "")), "route": getattr(res, "route", ""), "error": getattr(res, "error", ""),
           "route_unsupported_reason": getattr(res, "route_unsupported_reason", ""),
           "formal_not_completed_reason": getattr(res, "formal_not_completed_reason", ""),
           "candidate_sha": getattr(res, "candidate_sha", ""), "candidate_ir": getattr(res, "candidate_ir", ""),
           "derivative_sha": getattr(res, "derivative_sha", ""),
           "warnings": [str(w)[:300] for w in getattr(res, "warnings", [])][:6]}
    num = getattr(res, "numerical", None)
    rec["numerical_status"] = getattr(num, "status", None) if num is not None else None
    rec["numerical_failures"] = [str(x)[:300] for x in (getattr(num, "failures", None) or [])][:3] if num is not None else None
    rec["numerical_reason"] = str(getattr(num, "reason", ""))[:300] if num is not None else ""
    numc = getattr(res, "numerical_continuous", None)
    rec["numerical_continuous_status"] = getattr(numc, "status", None) if numc is not None else None
    tan = getattr(res, "tangent", None)
    rec["tangent_status"] = getattr(tan, "status", None) if tan is not None else None
    rec["tangent_membership"] = getattr(tan, "membership", None) if tan is not None else None
    try:
        rec["gate_reasons"] = list((getattr(res, "candidate_withheld", None) or {}).get("reason_codes", []))
    except Exception:
        rec["gate_reasons"] = None
    f = getattr(res, "formal", None)
    rec["formal_status"] = getattr(f, "status", None) if f is not None else None
    rec["formal_reason"] = (str(getattr(f, "reason", ""))[:1500]) if f is not None else None
    sc = getattr(res, "proof_scope", None)
    try:
        d = sc.to_dict() if sc is not None else {}
        rec["certification_basis"] = d.get("certification_basis")
        rec["functional_derivative_lean"] = d.get("functional_derivative_lean")
    except Exception:
        rec["certification_basis"] = None
    try:
        rec["certified"] = bool(_certified(res))
    except Exception as e:
        rec["certified"] = None; rec["certified_error"] = repr(e)
    rec["withheld"] = bool(getattr(res, "candidate_withheld", None))
    cb = getattr(res, "contract_binding", None) or {}
    rec["candidate_is_derived"] = cb.get("candidate_is_derived"); rec["projected"] = cb.get("projected")
    rec["projected_from_ir"] = getattr(res, "projected_from_ir", "")
    tdr = getattr(res, "target_derivative_request", None) or {}
    rec["e2e_status"] = tdr.get("status"); rec["e2e_reason"] = str(tdr.get("reason", ""))[:600]
    rec["e2e_attempt"] = tdr.get("attempt")
    rb = getattr(res, "retained_derivative_binding", None) or {}
    rec["retained_binding"] = {k: str(rb.get(k))[:300] for k in ("status", "bound", "reason", "difference", "route") if k in rb}
    try:
        ap = str(getattr(f, "artifact_path", "") or "") if f is not None else ""
        rec["certificate_file"] = ap
        if ap and os.path.exists(ap):
            import hashlib
            rec["certificate_sha256"] = hashlib.sha256(open(ap, "rb").read()).hexdigest()
    except Exception:
        pass
    return rec


def main():
    cid, key, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    nolean = "--nolean" in sys.argv
    inj = json.loads((C2 / "injections" / f"{key}.json").read_text())
    out = C2 / "runs" / f"{key}.{mode}.json"
    rec = {"key": key, "case": cid, "mode": mode, "lean": not nolean, "injection_kind": inj.get("kind")}
    t0 = time.time()
    hook = None; spec = None; P = None
    try:
        from autoeif import pipeline as P
        from autoeif.spec import ProblemSpec
        # Guard: the kernel's derivative-template comparison (retained_template_bridge.compare) calls sympy.simplify with no time
        # limit; on a WRONG huge D02 h it ran for >3.7 h. A SIGALRM limit (default 900 s, env C2_BIND_TIMEOUT) makes `compare` raise; the kernel's own code catches an
        # exception of `compare` ("comparison failed") and answers REFUSED for that binding, i.e. the template binding is refused (strictly the conservative direction:
        # a refusal can only withhold a certificate, never grant one). Recorded in the run as bind_timeout. Runs whose comparison finishes in time are unaffected.
        import signal as _sig
        import autoeif.formal.retained_template_bridge as _RB
        _orig_compare = _RB.compare
        class BindTimeout(Exception): pass
        def _compare_timed(*a, **k):
            lim = int(os.environ.get("C2_BIND_TIMEOUT", "900"))
            def _h(*_): raise BindTimeout("derivative-template comparison exceeded %d s" % lim)
            _sig.signal(_sig.SIGALRM, _h); _sig.alarm(lim)
            try:
                return _orig_compare(*a, **k)
            except BindTimeout:
                rec["bind_timeout"] = True
                raise
            finally:
                _sig.alarm(0)
        _RB.compare = _compare_timed
        spec = ProblemSpec.from_dict(json.loads((DATA / "cases" / cid / "spec.json").read_text())); spec.validate()
        # 1. the reply -> kernel SymPy
        from autoeif.symbols import Expectation
        _ev = lambda t: eval(t, {**sp.__dict__, "Expectation": Expectation})   # trusted: srepr written by this harness from the kernel's own output
        hook = None
        if inj["kind"] == "none":
            pass                                              # unchanged kernel (arm E reference at this commit)
        elif inj["kind"] == "pair":
            rw, cp = _ev(inj["raw"]), (_ev(inj["compiled"]) if inj.get("compiled") else None)
            hook = lambda spec_, raw_, res_: (rw, cp)           # the kernel's own (candidate, derivative) pair: hook-neutrality control
            rec["h_kernel_sympy"] = str(cp)[:3000]
        else:
            if inj["kind"] == "text":
                try:
                    h = parse_h(cid, inj["h"])
                except ParseError as e:
                    rec.update(stage="parse", outcome="rejected_parse", detail=str(e)); jdump(out, rec); print(key, mode, "parse", e); return
            elif inj["kind"] == "srepr":
                h = _ev(inj["h"])
            else:
                raise ValueError(inj["kind"])
            rec["h_kernel_sympy"] = str(h)[:3000]
            # 2. centring policy (frozen before any model reply): the retained derivative is h as given. The pre-projection
            # candidate is h as given when the kernel's own numerical layers do not reject it (it is then centred in the kernel's
            # sense); only if they reject it AND the centred variant h - E[h] is expressible is the variant tried, and it is used
            # if the numerical layers do not reject it. The decision uses nothing but the kernel's own numerical verdict.
            def quick(phi_):
                P.DERIVATIVE_REPLACEMENT = lambda spec_, raw_, res_: (phi_, h)
                q = P.run(spec, skip_formal=True, artifact_dir=str(C2 / "runs" / "artifacts" / f"{key}.{mode}.quick"))
                stt = [getattr(getattr(q, "numerical", None), "status", None), getattr(getattr(q, "numerical_continuous", None), "status", None)]
                return q, stt
            phi, cen = h, {"as_given": None, "centred": None, "chosen": "as_given"}
            if inj.get("centre", True):
                q, st = quick(h)
                cen["as_given"] = st
                if "FAIL" in st:
                    import signal
                    class _TO(Exception): pass
                    def _alarm(*a): raise _TO()
                    signal.signal(signal.SIGALRM, _alarm); signal.alarm(300)
                    try:
                        pb, why_not = centre_candidate(cid, h)
                    except _TO:
                        pb, why_not = None, "not_expressible"      # SymPy simplification of E[h] did not finish in 300 s (huge h): treated as inexpressible
                        cen["centre_timeout"] = True
                    finally:
                        signal.alarm(0)
                    cen["centre_reason"] = why_not
                    if why_not == "not_expressible":
                        rec["centring_inexpressible"] = True
                    if pb is not None:
                        cen["centred_expr"] = str(pb)[:2000]
                        try:
                            q2, st2 = quick(pb)
                            cen["centred"] = st2
                            if "FAIL" not in st2 and getattr(q2, "verdict", None) != P.Verdict.DERIVATION_FAILED:
                                phi, cen["chosen"] = pb, "centred"
                        except Exception as e:
                            cen["centred"] = "exception: " + repr(e)[:200]
                    else:
                        cen["centred"] = "not applicable"
            rec["centring"] = cen
            rec["phi_pre_projection"] = str(phi)[:3000]
            hook = lambda spec_, raw_, res_: (phi, h)
        P.DERIVATIVE_REPLACEMENT = hook
        art = C2 / "runs" / "artifacts" / f"{key}.{mode}"
        if mode == "default":
            res = P.run(spec, skip_formal=nolean, artifact_dir=str(art))
        elif mode == "e2e":
            from autoeif.target_derivative_request import run_requesting_target_derivative
            res = run_requesting_target_derivative(spec, artifact_dir=str(art), skip_formal=nolean)
        else:
            raise ValueError(mode)
        rec.update(result_record(res))
        # independent equality with the reference EIF (positive verdicts only) and node pickles for later judging
        try:
            import pickle
            (C2 / "refs").mkdir(exist_ok=True)
            if inj["kind"] == "none" and mode == "default" and res.candidate_node is not None:
                pickle.dump(res.candidate_node, open(C2 / "refs" / f"{cid}.candidate.pkl", "wb"))
            if str(res.verdict) in ("FORMALLY_VERIFIED", "NUMERICALLY_VERIFIED_ONLY") and res.candidate_node is not None:
                refp = C2 / "refs" / f"{cid}.candidate.pkl"
                if refp.exists():
                    from c2equal import equal_to_reference
                    P.DERIVATIVE_REPLACEMENT = None
                    _raw, _n, _p, _dres = P._build_and_derive(spec)
                    rec["equals_reference"] = equal_to_reference(cid, spec, res.candidate_node, pickle.load(open(refp, "rb")),
                                                                 density_bindings=getattr(_dres, "density_bindings", None))
                else:
                    rec["equals_reference"] = {"tier": 3, "equal": None, "detail": "reference node pickle missing"}
        except Exception as e:
            rec["equals_reference"] = {"tier": 3, "equal": None, "detail": "judge exception " + repr(e)[:300]}
        rec["seconds"] = time.time() - t0
        rec["stage"] = "kernel"
    except Exception:
        rec.update(stage="exception", exception=traceback.format_exc()[-3000:])
        # a crash after the derivation (route codegen, Lean rendering, ...) is booked as `codegen_exception`, not as a parse failure: the
        # run is repeated with formal verification skipped to obtain the kernel's numerical verdict for the same injection
        try:
            if P is not None and spec is not None and rec.get("h_kernel_sympy") is not None or inj.get("kind") == "pair":
                P.DERIVATIVE_REPLACEMENT = hook
                res2 = P.run(spec, skip_formal=True, artifact_dir=str(C2 / "runs" / "artifacts" / f"{key}.{mode}.nolean"))
                rr = result_record(res2)
                rr["certified"] = False
                rec.update(rr); rec["stage"] = "codegen_exception"; rec["nolean_rerun_verdict"] = rr.get("verdict")
        except Exception:
            rec["nolean_rerun_failed"] = traceback.format_exc()[-800:]
    jdump(out, rec)
    print(key, mode, rec.get("verdict"), rec.get("certified"), rec.get("candidate_sha", "")[:12], rec.get("e2e_status"))

main()
