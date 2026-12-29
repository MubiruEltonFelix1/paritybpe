#!/usr/bin/env bash
set -euo pipefail
D="${1:-data/salt-v1.1}"
python research/fetch_data.py "$D"
python research/test_paritybpe.py
node research/score_reference.mjs "$D"
for budget in 1024 4096; do
  OUT=dist/research
  if [[ "$budget" = 4096 ]]; then OUT=dist/research/budget4096; fi
  python research/run_benchmark.py --data "$D" --out "$OUT" --vocab "$budget" --sample 6000
  python research/assemble_results.py --data "$D" --out "$OUT"
done
python research/verify_codecs.py "$D"
for mode in pooled balanced parity; do
 python research/train_tiny_lm.py --data "$D" --mode "$mode"
done
python research/combine_budgets.py
