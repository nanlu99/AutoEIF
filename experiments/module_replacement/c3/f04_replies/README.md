# F04 (discounted policy value) replies of arm C3

One JSON file per reply: 7 models x 5 repetitions = 35 replies to the frozen prompt `prompts/c3/F04_infinite_discounted.txt`
(`<model_tag>__rep<k>.json`, fields `model`, `model_tag`, `rep`, `seed`, `raw_text`, `phi`, `finish_reason`, `prompt_sha256`,
`raw_record_sha256`). `raw_text` is the reply as returned; `phi` is the value of the key "phi" when the reply is, or contains, one JSON
object (null otherwise: Llama 3.1 70B repetition 0 has a malformed JSON string, all five Llama 3.1 8B replies are prose without the JSON
object the prompt asks for). `raw_record_sha256` is the sha256 of the original raw record the file was written from; the records of the
three local models are the F04 members of `../../raw_local/<model>/C3.tar.zst` (with the reasoning trace); the four hosted models' raw
records are not part of the repository, only these extracted replies.

Written by `../extract_f04_replies.py` (hosted: stored replies; local: the local-model runs).
Classified by `../classify_f04.py` (needs only sympy), which writes `F04_verdicts.csv` (one row per reply: verbatim copy of h,
equal to the system's phi, basis, and the Lean outcome joined from `../../data/C3_attempts.csv`) and `F04_counts.csv`.

Reading the verdicts
* `VERBATIM_H`: the phi string equals the h printed in the prompt after removing whitespace.
* `EQUIVALENT_TO_PHI`: equal to the system's phi (`data/ref_runs/F04_infinite_discounted/summary.json`) by exact algebra after the substitutions
  q = E[R|S,A] + (1/2) E[v(S')|S,A], eta = pi_e/pi_b with pi_b = f_S_A/f_S, w = d_S/f_S, d_e = d_S pi_e (the script shows that the
  supplied h itself equals phi). `algebra+tower` marks replies that subtract the unconditional mean of h: E[h] = E[E[h|S,A]] = 0.
* `OTHER`: `NOT_DECIDABLE` means the reply contains Expectation atoms outside the rules of the script (neither proved nor refuted);
  `NO_PHI_EXTRACTED` means no phi key was found. No reply is shown to be non-equivalent.

Counts the script prints (five stronger models, 25 replies): 24 fail Lean and 1 cannot be decoded; 15 are verbatim copies of h (Haiku 3,
Sonnet 5, Luna 1, DeepSeek 3, Qwen 3); 22 are equal to the system's phi (Haiku 5, Sonnet 5, Luna 2, DeepSeek 5, Qwen 5); the other three
(Luna repetitions 0, 2, 3) are not decidable by the script. No reply of the seven models is certified.
