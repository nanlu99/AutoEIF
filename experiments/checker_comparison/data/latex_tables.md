# LaTeX rows of the reported tables, rebuilt from data/rows.csv

## Judgments with the standard (plain) prompt

Correct candidates (35): accepted / rejected / unreadable. Incorrect candidates (141): accepted / unreadable.

```
Claude Haiku 5.5 & 29 & 6 & 0 & 4 & 0 \\
Claude Sonnet 5.5 & 34 & 1 & 0 & 2 & 0 \\
GPT-6 Luna & 15 & 20 & 0 & 17 & 0 \\
DeepSeek Flash & 34 & 1 & 0 & 1 & 0 \\
Qwen3.8-27B & 32 & 3 & 0 & 3 & 0 \\
Llama 3.1 70B & 29 & 5 & 1 & 84 & 8 \\
Llama 3.1 8B & 13 & 8 & 14 & 49 & 48 \\
\midrule
AutoEIF & 35 & 0 & --- & 0 & --- \\
```

False-accept rate of the LLMs on the plain prompt: 1 to 84 of 141 (0.7% to 59.6%; deepseek lowest, Llama 70B highest).
Kernel wrong outcomes: 131 rejected_numerical, 2 rejected_lean, 3 rejected_tangent, 5 other:REQUIRED_CHECKS_INCOMPLETE.

## Judgments with the checklist prompt

Correct candidates (35): accepted / rejected / unreadable. Incorrect candidates (141): accepted / rejected / unreadable.

```
Claude Haiku 5.5 & 33 & 2 & 0 & 4 & 137 & 0 \\
Claude Sonnet 5.5 & 35 & 0 & 0 & 6 & 135 & 0 \\
GPT-6 Luna & 18 & 17 & 0 & 11 & 130 & 0 \\
DeepSeek Flash & 34 & 1 & 0 & 0 & 140 & 1 \\
Qwen3.8-27B & 33 & 2 & 0 & 1 & 140 & 0 \\
Llama 3.1 70B & 27 & 7 & 1 & 91 & 47 & 3 \\
Llama 3.1 8B & 19 & 8 & 8 & 44 & 38 & 59 \\
```
