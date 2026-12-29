# ParityBPE — The Token Tax

Can a fairness-aware byte-pair tokenizer reduce the representation gap for Ugandan languages without compromising language modeling quality?

ParityBPE is an experimental, reproducible research project that studies this question using the SALT corpus. It includes a live browser-native tokenizer lab, trained vocabularies, deterministic benchmarks, and three tiny JAX language models.

> **Status:** v0.1 research pilot, not a production tokenizer or a completed thesis.

## Pilot results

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

Related: [The Token Tax: Systematic Bias in Multilingual Tokenization](https://aclanthology.org/2026.africanlp-main.10/), and [Tokenizer Choice for LLM Training: Negligible or Crucial?](https://arxiv.org/abs/2310.08754).

## Next steps

Multiple independent seeds, larger vocabulary sweeps, out-of-domain evaluation and downstream task accuracy are needed before drawing strong conclusions about fairness or model quality.
