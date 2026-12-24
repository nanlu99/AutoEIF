# LaTeX rows of the reported tables, rebuilt from results/attempts.csv

## Final outcomes after replacing M1

Valid inputs: attempts with a certificate for the reference problem, attempts without. Invalid inputs: wrong deliveries (positive verdict after the LLM accepted an input that M1 rejects) as certificates (FORMALLY_VERIFIED) + numerical-only (NUMERICALLY_VERIFIED_ONLY). `n` = attempts per group.

```
Model & Reference certified & No certificate & From translations (certificates + numerical-only) & Constructed (certificates + numerical-only) \\
Claude Haiku 5.5 & 175 & 0 & 0 & 0 \\
Claude Sonnet 5.5 & 175 & 0 & 0 & 0 \\
GPT-6 Luna & 171 & 4 & 6 & 5 \\
DeepSeek Flash & 175 & 0 & 0 & 0 \\
Qwen3.8-27B & 173 & 2 & 0 & 0 \\
Llama 3.1 70B & 120 & 55 & 23 (+2 numerical-only) & 40 \\
Llama 3.1 8B & 50 & 125 & 10 & 57 \\
```

n per model: valid 175, translations 490, constructed 525.

Totals over the seven models: translations 39 certificates + 2 numerical-only; constructed 102 certificates + 0 numerical-only; all 143 = 141 certificates (FORMALLY_VERIFIED) + 2 numerical-only (NUMERICALLY_VERIFIED_ONLY).

Attempts not scored (hooked kernel run killed for lack of memory, counted as nothing): 1 (llama70b / E04_transported_mediation__real_7d16a40405053f0337e5 / rep 4, class invalid_real).

## Validation decisions

Fractions use readable decisions of each group; exact normalization = accepted valid inputs whose dictionary equals M1's; unreadable = parse failures over all attempts of the model.

```
Model & Invalid accepted: from translations & Constructed & Valid rejected & Exact normalization & Unreadable \\
Claude Haiku 5.5 & 0/488 & 0/523 & 0/175 & 175/175 & 4 \\
Claude Sonnet 5.5 & 0/490 & 0/524 & 0/175 & 175/175 & 1 \\
GPT-6 Luna & 9/483 & 6/517 & 4/175 & 167/171 & 15 \\
DeepSeek Flash & 0/490 & 0/525 & 0/175 & 174/175 & 0 \\
Qwen3.8-27B & 2/489 & 0/525 & 2/175 & 173/173 & 1 \\
Llama 3.1 70B & 139/252 & 51/346 & 3/132 & 92/129 & 460 \\
Llama 3.1 8B & 87/131 & 105/197 & 8/67 & 27/59 & 795 \\
```
