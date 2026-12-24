"""Bridge C01_cox_beta_ift: NOT BRIDGED  -- see the exclusion list.  Partial atom table kept for the record
(typed reference spec data/ref_specs/C01_cox_beta_ift.json: kind cox_score_root, estimand.scale "log", i.e. the BETA scale, the
same target as the reference solution; data/ref_specs/C01_cox_beta_ift__w_scale.json is the hazard-ratio (w) spec, which is not a reference)."""

EXCLUDED = (
    "No atom-wise bridge exists. On the beta scale the target matches: the kernel's candidate for the "
    "beta-scale spec is phi_beta = phi_w / w, which is the reference solution when the compensator is read as the kernel's nuisance "
    "kappa(T, X) = e^{beta X}(K_T - X Lam_T). But the atoms of the reference solution, beta_cox (needs log(w): 'log' has no IR form), exp(X*beta_cox) "
    "(= w**X: 'only integer exponents are modelled'), Lam_T and K_T (need 1{T' <= T} inside an expectation over T': T_star read inside "
    "an expectation that integrates T is refused) have no kernel counterpart; the kernel carries the whole compensator as ONE registered "
    "nuisance kappa(T, X), a composite of three atoms of the reference solution, which an atom-wise map cannot reach. A composite (pattern) map is not built. "
    "Probe on the beta spec: the text of the reference solution itself is not_expressible "
    "(same atoms).")

DOC = r"""
Sources read: grading/refs/C01_cox_beta_ift.py; the system's run on the reference problem;
src/autoeif/numeric.py `cox_pieces` (S_k(t) = E[X^k w^X 1{T >= t}] at the law's own root w(P); kappa as above);
src/autoeif/spec.py (kind cox_score_root: 'w(P) is the root ... on the hazard-ratio scale ... reported on the w scale');
benchmarks/llm_alone_lit40/cases.v1.yaml (packet and reference are on the beta scale; a w-scale
candidate is the wrong target).

Kernel candidate (beta-scale spec): phi_beta = [Delta(X - S1/S0(T)) + kappa(T,X)] / E[Delta(S2/S0 - S1^2/S0^2)(T)]
                        = reference solution if kappa = e^{beta X}(K_T - X Lam_T)   [Breslow increments dLambda_0 = dE[Delta 1{T<=s}]/S0(s)].
(The w-scale spec gives w * phi_beta = e^beta * reference solution, the WRONG-TARGET control of the reference C01_w_scale.)

atom      kernel text                                                   status
X         X_star                                                        ok
Delta     Delta_star                                                    ok (kernel writes the raw coordinate)
E_T       S1(T_star)/S0(T_star)                                         ok
I_eff     Expectation(Delta*S2(T)/S0(T) - Delta*S1(T)**2/S0(T)**2)      ok (= int (S2 - S1^2/S0) dLambda_0, Breslow)
I_S2      Expectation(Delta*S2(T)/S0(T))                                ok
I_S1sq    Expectation(Delta*S1(T)**2/S0(T)**2)                          ok
beta_cox, Lam_T, K_T, I_par                                             NOT expressible (see NOT_EXPRESSIBLE)
"""

BRIDGE = {
    "X": "X_star",
    "Delta": "Delta_star",
    "E_T": "S1(T_star)/S0(T_star)",
    "I_eff": "Expectation(Delta*S2(T)/S0(T) - Delta*S1(T)**2/S0(T)**2)",
    "I_S2": "Expectation(Delta*S2(T)/S0(T))",
    "I_S1sq": "Expectation(Delta*S1(T)**2/S0(T)**2)",
}

NOT_EXPRESSIBLE = {
    "beta_cox": "beta = log(w) has no IR form ('log' is not modelled) and e^{beta X} = w**X is refused (only integer exponents); "
                "the kernel reports beta by the delta method (phi_w / w), in which neither w nor beta appears",
    "Lam_T": "Lambda_0(T) = E[Delta 1{T' <= T}/S0(T')]: T_star read inside an expectation that integrates T is refused; "
             "no registered nuisance denotes it (only the composite kappa(T, X))",
    "K_T": "int_[0,T] S1/S0 dLambda_0: same obstruction as Lam_T",
    "I_par": "parametric information E[(Delta X - X e^{beta X} Lambda_0(T))^2]: built on Lam_T and e^{beta X}",
}
