# Experiment 002 – reproducibility and absolute savings

## Hypotheses (recorded before running Experiment 002)
H1: soft adaptive weighting reduces the max absolute English-relative token ratio deviation compared with pooled BPE at equal vocabulary size.
H2: parity requires no material increase in total non-English held-out token count. Quantify signed changes rather than assume this holds.
H3: fair-max (Foroutan et al., ACL 2026) is a strong direct comparator; the soft weighting is not the first parity-oriented BPE. Compare held-out compression and parity under identical bytes, pretokenization, train sample, and budget.
H4: at 1,024 tokens, tiny next-token models trained with the selected weighting do not necessarily improve bytes-normalized loss. Compare five paired training seeds. This is not a downstream supervised accuracy evaluation.

## Design
- Train from the official SALT v1.1 archive, 6,000 aligned rows per seed, four languages (English, Luganda, Runyankole, Acholi); seed values 11, 23, 37, 53, 71 (not pilot seed 42).
- Train nested merge sequences up to 8,192 tokens, evaluate exactly equal budgets 1,024 / 2,048 / 4,096 / 8,192 with 256 byte base. UTF-8, whitespace/non-whitespace pretokenization, no normalization. C++ incremental pair bookkeeping preserves the Python trainer scoring and deterministic tie ordering.
- Baselines: globally pooled counts; inverse-initial-byte-frequency balanced counts; fair-max maximizes pair frequency in the most tokenized group on the *same aligned training rows*, not a separate parallel dev set. This matched reimplementation is not the authors' complete tokenizer system.
- Adaptive candidates: alpha = 0.5, 1, 2, 4; base inverse initial byte counts, per-language multiplier min(9, (current token total / smallest current total)^alpha). Choose **one alpha per vocabulary budget**, averaged over the five train seeds on SALT development split only. Prespecified objective: max absolute deviation from 1 + max(0, fractional total non-English token growth vs pooled) + max(0, fractional all-language token growth vs pooled). All terms are dimensionless. Ties choose smaller alpha. Save candidate dev results and freeze selection before test scoring.
- The SALT official test set was already observed in Experiment 001; use it as a replication benchmark, **not** a newly blind confirmation. Do not use it to select candidates in Experiment 002.
- External evaluation: an independently published multilingual aligned corpus, exclude any source row with normalized exact overlap in any selected language with any SALT split, deduplicate remaining English rows, report source license/revision/hash, actual remaining count and sampling. No external corpus text is used in training/tuning. If access unavailable, report this and use a separately licensed open corpus if possible, clearly label coverage.
- Report aggregate English-relative ratio per language, max abs deviation, total and non-English token totals, signed changes from pooled, token/byte, token/word, Gini of aggregate aligned token counts. For each budget/corpus/method, use paired five-run mean and Student-t 95% interval over seed-level deltas (small n, conditional on fixed corpus, not a population claim).
- Tiny LM: the same 89,184-parameter JAX architecture, 250 steps × 24 sentences, 64-token context at 1,024 budget, same seed and raw indices per method, as Experiment 001. Train 4 selected methods × 5 seeds; report per-language and byte-weighted BPB, paired intervals, no generation latency claim. Downstream task accuracy and larger LM scaling remain future validation.
- Runtime code, version, and results must be retained. No raw corpus data in the GitHub repo.

Supplementary before model training: also score the same trained tiny models on the frozen external MPTC sample. Use identical paired-seed BPB comparison; no external corpus updates, hyperparameter changes or model selection. This is a supplementary diagnostic, not downstream accuracy.
