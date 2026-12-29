# ParityBPE: Controlled language-tokenization pilot

## Research question
At a fixed byte-level vocabulary budget, can adaptive language weights improve parity in token counts for aligned text, and what tradeoff does this present in absolute compression and tiny next-token modeling quality?

## Pilot design
- Public SALT v1.1 archive, exact revision `a58f054ee111500bb52bd7b033ecb07d1a79f12c`. The archived files were measured as 23,947 available training rows, 500 development rows, and 500 test rows after checking the four selected languages for non-blank strings.
- English (eng), Luganda (lug), Runyankole (nyn), Acholi (ach); 6,000 aligned training rows sampled using Python's seeded random sample, seed 42. All methods use the same rows and splits. Test set not used in training or hyperparameter optimization. A 4,096-vocabulary sensitivity experiment was added after observing the initial 1,024 pilot; treat it as exploratory rather than preregistered.
- Lossless UTF-8 bytes; pretokenization is Unicode whitespace / non-whitespace chunks. No lowercasing or Unicode normalization. Standard deterministic BPE pair selection. Pooled sums actual frequencies. Balanced weights each language by inverse initial byte count. Parity multiplies the balanced weight by a squared current train token total / minimum train token total, clipped at 9. This boosts groups with longer aggregate tokenizations of aligned texts; it is a heuristic, not a guarantee of fairness.
- Metrics: token sum, mean tokens per sentence, tokens per whitespace-delimited word, tokens per UTF-8 byte, total token ratio to English, mean and median sentencewise token ratio. 1,000 paired bootstrap resamples give a percentile interval for the *mean sentencewise ratio*, not the ratio of totals. Compare token sums as well as ratios; parity alone can be misleading.
- Reference encodings cl100k_base / o200k_base run via bundled gpt-tokenizer 4.1.2. Their budgets differ substantially from the learned tokenizers; comparisons to them are descriptive, not controlled causal tests.

## Tiny transformer experiment (1K vocabularies only)
- From scratch in JAX 0.12.2; 2 causal transformer layers, model dimension 48, 4 heads, FFN 96, tied token embeddings, learned positional embeddings, 64-token context, 89,184 parameters, BOS/PAD in addition to the 1,024-byte-BPE vocabulary.
- AdamW-style update, 250 steps × 24 documents, same initialization seed, same raw sentence indices and fixed padded compute shape. Train on the first 64 tokens of long documents; report truncation and scored-token counts. Dev and test evaluate every token with context resets at window boundaries; divide total held-out negative log likelihood by log(2) and exact UTF-8 bytes to obtain bits per byte (BPB), lower is better.
- Single seed, minuscule model, local domain; no downstream accuracy, latency guarantee, model generalization, or hosted-model cost reduction claim. Teacher-forced throughput is machine-specific and not generation latency. Per-token training loss traces are diagnostic, not comparable language quality across vocabularies.

## Reproduce
Node 22+ and Python 3.12 were used. Create a clean virtual environment, install `research/requirements.txt`, run:
```bash
bash research/run_all.sh
python research/score_model.py --model parity "Webale nnyo."
python -m http.server 8000 --directory dist
```
No training API keys are needed. Code runs on CPU. Numerical results may vary slightly by JAX/XLA platform.

## Data attribution
SALT (Sunbird African Language Technology) public archive: https://github.com/SunbirdAI/salt-data-archive
Akera, B., Mukiibi, J., Naggayi, L. S., Babirye, C., Owomugisha, I., Nsumba, S., Nakatumba-Nabende, J., Bainomugisha, E., Mwebaze, E., & Quinn, J. (2022). *Machine Translation For African Languages: Community Creation Of Datasets And Models In Uganda*. Third Workshop on African Natural Language Processing. Data licensed CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/. This project does not redistribute the source corpus; derived vocabularies and data-derived artifacts carry the same attribution and CC BY-SA 4.0 terms. The browser GPT tokenizer has its own MIT license (see dist/lib).

## Pilot findings (observed held-out test)
- Reference cl100k_base allocated 2.206×, 2.303× and 1.839× as many tokens to Luganda, Runyankole and Acholi as English respectively, on this particular aligned sample. o200k_base ratios were 1.840×, 1.968× and 1.679×.
- At 1K vocabulary, maximum absolute deviation from an English ratio of 1 fell from 8.13% (pooled) to 6.36% (adaptive), a relative reduction of 21.8%. Total tokens changed from 57,187 to 57,183. This is a parity result on a fixed small budget, not a claim that language-wide compute or cost decreased.
- At 4K vocabulary, the same deviation fell from 9.11% to 6.59% (27.7% smaller) and total tokens changed from 45,639 to 45,592. The adaptive 4K vocabulary used 10,855 Luganda tokens and 11,101 Runyankole tokens versus cl100k_base's 11,780 and 12,298, but it used more English and Acholi tokens. Budget differences prevent causal comparison with reference tokenizers.
- The tiny 1K-vocabulary model experiment does not establish a quality benefit from adaptive weighting: pooled BPE had the lowest aggregate held-out next-token BPB, as reported in the dashboard. This negative result motivates multiple seeds, larger models, more vocabulary sizes, and downstream task evaluation before any stronger conclusion.

Next research milestone: characterize the tradeoff across vocabulary sizes and training language proportions with multiple seeds, then evaluate a downstream supervised task using a separate benchmark. Do not treat the pilot as a finished thesis or publish an improvement claim without these controls.

## Follow-up study

[Experiment 002](exp2/README.md) adds five new seed draws and four vocabulary budgets, a matched fair-max baseline based on [Foroutan et al., ACL 2026](https://aclanthology.org/2026.acl-long.342/), exact-deduplicated external Makerere MPTC evaluation, and paired tiny-model experiments. Tokenization parity is established prior work; the distinguishing research question is the relationship among parity, absolute savings for the target languages, and modeling quality in this Ugandan-language setting.
