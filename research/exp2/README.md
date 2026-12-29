# Experiment 002

This is the multi-seed follow-up to Experiment 001. Read the [locked protocol](protocol.md), the [results report](results/REPORT.md), and the [validation-only choices](results/frozen-selection.json).

## Reproduce

Use Python 3.12, Node.js 22+ for the original project, a C++17 compiler and curl; Linux CPU affinity is optional. Install the experiment requirements in a virtual environment, then run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r research/exp2/requirements.txt
bash research/exp2/reproduce.sh
```

The script downloads only authorized public dataset versions at runtime. SALT v1.1 is pinned in the original project fetcher. Makerere MPTC v1.0 is publicly distributed through Harvard Dataverse, with file ID 7648900 and published MD5 `d59bff501f0037f123d8e46d37ee17c2`. Our script verifies the file hash against the official metadata, deduplicates using normalized exact text in all four languages against all SALT splits, and fixes the external sample before tokenizer evaluation. No raw data or derived text is committed.

## Results artifacts

- `results/dev-candidates.json`: development metrics across all candidate trajectories and budgets.
- `results/frozen-selection.json`: selected alpha per vocabulary budget (dev only).
- `results/per-run-results.json` / `tokenizer-results.csv`: all seed × method × budget × held-out-corpus metrics.
- `results/summary.json`: aggregate means and paired-seed intervals.
- `results/sweep-vocabularies.zip`: all fitted full merge trajectories (prefix vocabulary size − 256).
- `results/lm-per-run.json`: the model metrics, including external BPB.
- `results/model-seed-*.zip`: four matching 1K tokenizers, model metadata, and checkpoints per seed.

For model scoring, unzip a seed-specific archive to a local directory and run:
```bash
python research/score_model.py --out /path/to/extracted/seed --model parity "Webale nnyo."
```

## Data and comparator attribution

- Akera et al., *Machine Translation For African Languages: Community Creation of Datasets and Models in Uganda*, AfricaNLP 2022. [SALT v1.1 public archive](https://github.com/SunbirdAI/salt-data-archive), CC BY-SA 4.0. Learned tokenizer/model artifacts retain its attribution; raw corpus excluded.
- Babirye, Claire; Tusubira, Francis Jeremy; Nakatumba-Nabende, Joyce; Katumba, Andrew; Ssentanda, Medadi; Nabende, Peter; Mukiibi, Jonathan; Wairagala, Eric Peter; Bateesa, Tobius. *Multilingual Parallel Text Corpora for East African Languages*, Harvard Dataverse, V1. [doi:10.7910/DVN/BEROE0](https://doi.org/10.7910/DVN/BEROE0), CC BY 4.0. External held-out evaluation only.
- Foroutan, Negar; Meister, Clara; Paul, Debjit; Niklaus, Joel; Ahmadi, Sina; Bosselut, Antoine; Sennrich, Rico. [Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization](https://aclanthology.org/2026.acl-long.342/), ACL 2026. Fair-max baseline is independently implemented in the shared algorithmic setup rather than claiming their idea as original.
