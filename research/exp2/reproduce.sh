#!/usr/bin/env bash
set -euo pipefail
D="${1:-data/salt-v1.1}"
W="${2:-data/exp2-work}"
OUT=research/exp2/results
mkdir -p "$W" "$OUT"
python research/fetch_data.py "$D"
curl -fL 'https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/BEROE0' -o "$W/mptc-meta.json"
curl -fL 'https://dataverse.harvard.edu/api/access/datafile/7648900' -o "$W/mptc.xlsx"
g++ -std=c++17 -O3 research/exp2/fast_bpe.cpp -o "$W/fast_bpe"
python -B research/exp2/run_sweep.py --data "$D" --work "$W" --out "$OUT" --workers 6 --verify
python -B research/exp2/run_models.py --data "$D" --work "$W" --output "$OUT" --workers 3
python -B research/exp2/summarize.py --out "$OUT"
python -B research/exp2/validate_results.py --out "$OUT"
python -B research/exp2/figures.py --out "$OUT"
python -B research/exp2/package_artifacts.py --work "$W" --out "$OUT"
