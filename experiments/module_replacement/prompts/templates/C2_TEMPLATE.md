You are given a statistical estimation problem in three parts: an English description, a typed specification of the same problem, and an alphabet. The task follows them.

# PART 1. PROBLEM (English)

{{PACKET}}

# PART 2. TYPED SPECIFICATION (JSON)

{{SPEC_JSON}}

# PART 3. ALPHABET

{{ALPHABET}}

# TASK

Return a function h of the observation O such that the pathwise derivative of Psi at P in any mean-zero direction s equals E[h(O) s(O)]. Any version is acceptable (centred or not). Use only the listed symbols. Answer with JSON {"h": "<SymPy expression>"} and nothing else after it; you may reason before it.
