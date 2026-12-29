# ParityBPE — The Token Tax

Can a fairness-aware byte-pair tokenizer reduce the representation gap for Ugandan languages without compromising language modeling quality?

ParityBPE is an experimental, reproducible research project that studies this question using the SALT corpus. It includes a live browser-native tokenizer lab, trained vocabularies, deterministic benchmarks, and three tiny JAX language models.

> **Status:** v0.1 research pilot, not a production tokenizer or a completed thesis.

## Experiment 002: five seeds, two corpora, four vocabulary sizes

[Full report and research protocol](research/exp2/results/REPORT.md) · [Reproduction instructions](research/exp2/README.md)

At the 4,096-token vocabulary budget on 1,000 exact-deduplicated external MPTC aligned rows, the adaptive tokenizer reduced the worst English-relative parity gap by **27.34%** on average across five paired seeds (95% seed interval 26.08–28.59%). But total non-English token count increased by **422.6** on average (95% seed interval 314.8–530.4). Published fair-max gave a larger parity improvement, with a larger absolute cost.

![Experiment 002: parity versus absolute token cost](research/exp2/results/parity-vs-cost.svg)

The 20 matched tiny-model runs at 1K vocabulary also found no clear aggregate BPB difference: adaptive minus pooled was −0.0092 on MPTC (95% paired-seed interval −0.0330 to +0.0147). All three alternatives’ intervals included zero. This does not establish equivalence or downstream accuracy.

![Experiment 002: language-model BPB differences](research/exp2/results/lm-differences.svg)

**Takeaway:** measuring parity alone is insufficient. Report per-language absolute counts as well. This is a reproducible trade-off study, not a claim that all languages become cheaper or that parity-aware BPE is itself novel.

## Experiment 001 pilot results

On the 500 held-out aligned test sentences, existing reference encodings allocate substantially different token counts to the same content.

| Encoding | English | Luganda | Runyankole | Acholi |
|---|---:|---:|---:|---:|
| cl100k_base | 1.00× | 2.21× | 2.30× | 1.84× |
| o200k_base | 1.00× | 1.84× | 1.97× | 1.68× |
| Pooled BPE (4K) | 1.00× | 0.91× | 0.93× | 1.03× |
| ParityBPE (4K) | 1.00× | 0.93× | 0.96× | 1.03× |

The 4K adaptive strategy reduced the maximum absolute deviation from a 1:1 token ratio by **27.7% relative to pooled BPE**, with total held-out tokens moving from 45,639 to 45,592. This exploratory result is not a claim about languages as a whole, and the commercial reference tokenizers have different vocabulary sizes.

Three controlled 89,184-parameter JAX models using the learned 1K vocabularies scored:

| Strategy | Test bits per byte (lower is better) |
|---|---:|
| Pooled BPE | 3.153 |
| Balanced BPE | 3.174 |
| ParityBPE | 3.178 |

Improved parity did not yield an improvement in this single-seed language-model pilot. That tradeoff motivates future work.

## Explore the dashboard

The web app is dependency-free at runtime. Serve the checked-in static site:

```bash
python -m http.server 8000 --directory dist
```

Open http://localhost:8000. You can inspect eight actual tokenizers, switch benchmark splits and metrics, project illustrative token costs, and download results and the research kit.

## Reproduce the pipeline

Requires Python 3.12 and Node.js 22+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r research/requirements.txt

bash research/run_all.sh
python research/score_model.py --model parity "Webale nnyo."
```

The pipeline downloads the pinned public SALT archive independently. It does not include raw corpus text in the repository. Training runs locally on CPU without API keys.

## Project structure

- `research/paritybpe.py`: byte BPE, pooled/balanced/adaptive merge strategies.
- `research/run_benchmark.py`: controlled held-out evaluation.
- `research/train_tiny_lm.py`: tiny causal transformers in JAX.
- `research/score_model.py`: load and score text using the saved checkpoint.
- `research/README.md`: dataset, algorithm, experiment protocol, results and limitations.
- `dist/research/`: learned vocabularies, metrics, checkpoints, attribution, and research kit.
- `dist/`: interactive lab, local browser codecs and vendored reference tokenizer (MIT).

## Data and related work

Uses the [SALT v1.1 public archive](https://github.com/SunbirdAI/salt-data-archive) (CC BY-SA 4.0; Akera et al., AfricaNLP 2022), pinned to revision `a58f054ee111500bb52bd7b033ecb07d1a79f12c`. Derived data artifacts retain attribution and license terms. See `dist/research/ATTRIBUTION.txt` and `research/README.md`.

Direct comparator: [Parity-Aware Byte-Pair Encoding (Foroutan et al., ACL 2026)](https://aclanthology.org/2026.acl-long.342/), benchmarked in Experiment 002. Related: [The Token Tax: Systematic Bias in Multilingual Tokenization](https://aclanthology.org/2026.africanlp-main.10/), and [Tokenizer Choice for LLM Training: Negligible or Crucial?](https://arxiv.org/abs/2310.08754).

## Next steps

Experiment 002 adds multiple seeds, four vocabulary budgets and an external corpus. Next: optimize absolute target-language token reductions under an explicit parity/English-efficiency constraint, then evaluate downstream supervised tasks and larger models before broad claims.
