# Experiment 002 — Multi-seed validation

**Design:** Five paired training seeds (11, 23, 37, 53, 71), same 6,000 aligned SALT training rows per method/seed, 1K–8K vocabularies. Adaptive alpha selected on the SALT development split before the test evaluations. 35 fitted merge trajectories; 80 selected seed/method/budget combinations evaluated on each of two corpora.

**External check:** 1,000 aligned sentences from Makerere's Multilingual Parallel Text Corpora (MPTC, DOI 10.7910/DVN/BEROE0, CC BY 4.0), excluding normalized exact-string overlap in any selected language with every SALT split. 5,065 rows read, 34 overlap exclusions and 13 duplicates removed, 5,018 eligible. Fixed sample seed 2027. This reduces exact overlap, but cannot establish semantic or source independence.

**Uncertainty:** For each metric, brackets contain a five-seed Student-t 95% interval (df=4); differences use paired seed-level contrasts, conditional on the fixed evaluation corpus. Small sample, no correction for multiple comparisons; these are exploratory intervals, not language-population confidence bounds.

## Executive interpretation

At the 4K budget (the prior pilot size), the adaptive heuristic reduced the external MPTC worst parity gap from **11.89 pp to 8.64 pp**, corresponding to a mean 27.34% relative reduction (95% seed interval 26.08–28.59%). Absolute costs tell a different story: across the same 1,000 rows, it produced on average 341.4 more Luganda tokens and 363.6 more Runyankole tokens, offset by 282.4 fewer Acholi tokens and 330.8 fewer English tokens. Net non-English tokens **increased by 422.6** (314.8–530.4), whereas the all-language change +91.8 (−12.1 to +195.7) is uncertain.

Published fair-max achieved a smaller 4K external max gap of 3.61 pp while adding 1,743.6 non-English tokens. The soft adaptive objective represents a less extreme parity/compression trade-off, not a universal efficiency improvement.

![Parity and absolute token cost](parity-vs-cost.svg)

The 20 paired tiny JAX runs at 1K found no clear aggregate BPB difference: adaptive vs pooled was −0.0102 (95% seed interval −0.0332 to +0.0127) on SALT and −0.0092 (−0.0330 to +0.0147) on MPTC. Every alternative's difference interval included zero on both sets. No inference of equivalence or downstream accuracy follows from this small experiment.

![Tiny-model paired BPB effects](lm-differences.svg)

**Implication:** the next algorithm should explicitly optimize absolute target-language savings, under a prespecified parity and English-efficiency constraint. A closer-to-one ratio alone can penalize the people the method was intended to help.

## Validation-only alpha selection

| Budget | Selected alpha |
|---:|---:|
| 1024 | 4.0 |
| 2048 | 4.0 |
| 4096 | 4.0 |
| 8192 | 4.0 |

## SALT test (replication)

Max gap: worst absolute deviation from 1:1 relative token counts, in percentage points (lower is better). Gap reduction is positive when closer to parity. Signed token deltas are method − pooled; negative means fewer tokens.

| Budget | Method | Max gap pp | Gap reduction pp | Non-English token delta | All-language token delta |
|---:|:---|---:|---:|---:|---:|
| 1024 | pooled | 8.17 [8.06, 8.27] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 1024 | balanced | 7.50 [7.36, 7.63] | 0.67 [0.49, 0.85] | 60.2 [41.4, 79.0] | 6.4 [-28.0, 40.8] |
| 1024 | fairmax | 1.24 [0.95, 1.52] | 6.93 [6.63, 7.23] | 1262.6 [1203.4, 1321.8] | 634.8 [577.8, 691.8] |
| 1024 | adaptive | 5.67 [5.23, 6.12] | 2.50 [2.04, 2.96] | 332.8 [309.2, 356.4] | 100.8 [67.3, 134.3] |
| 2048 | pooled | 8.97 [8.67, 9.28] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 2048 | balanced | 8.27 [8.12, 8.41] | 0.71 [0.51, 0.91] | 65.2 [56.3, 74.1] | 20.4 [-1.8, 42.6] |
| 2048 | fairmax | 1.08 [0.83, 1.32] | 7.90 [7.45, 8.34] | 1160.8 [1131.3, 1190.3] | 693.0 [639.6, 746.4] |
| 2048 | adaptive | 5.60 [5.42, 5.78] | 3.38 [3.08, 3.68] | 323.2 [299.7, 346.7] | 98.6 [68.8, 128.4] |
| 4096 | pooled | 9.06 [8.75, 9.36] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 4096 | balanced | 8.19 [7.78, 8.59] | 0.87 [0.53, 1.22] | 57.0 [30.7, 83.3] | -2.2 [-17.0, 12.6] |
| 4096 | fairmax | 1.56 [1.38, 1.73] | 7.50 [7.05, 7.96] | 1043.6 [1003.4, 1083.8] | 789.0 [746.5, 831.5] |
| 4096 | adaptive | 5.69 [5.36, 6.02] | 3.37 [3.01, 3.73] | 253.8 [223.2, 284.4] | 47.4 [21.2, 73.6] |
| 8192 | pooled | 10.08 [9.96, 10.20] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 8192 | balanced | 9.47 [9.29, 9.65] | 0.61 [0.36, 0.87] | 80.8 [66.5, 95.1] | 18.4 [1.2, 35.6] |
| 8192 | fairmax | 2.30 [2.03, 2.57] | 7.78 [7.52, 8.05] | 1581.6 [1533.0, 1630.2] | 1644.8 [1583.4, 1706.2] |
| 8192 | adaptive | 8.12 [7.71, 8.53] | 1.96 [1.51, 2.42] | 262.0 [227.4, 296.6] | 95.2 [41.4, 149.0] |

### Signed per-language differences (adaptive vs pooled)

| Budget | English | Luganda | Runyankole | Acholi |
|---:|---:|---:|---:|---:|
| 1024 | -232.0 [-271.0, -193.0] | 155.6 [122.4, 188.8] | 231.2 [212.0, 250.4] | -54.0 [-72.3, -35.7] |
| 2048 | -224.6 [-258.1, -191.1] | 236.4 [220.8, 252.0] | 213.2 [195.2, 231.2] | -126.4 [-144.1, -108.7] |
| 4096 | -206.4 [-235.9, -176.9] | 202.6 [186.4, 218.8] | 241.4 [213.3, 269.5] | -190.2 [-215.2, -165.2] |
| 8192 | -166.8 [-204.3, -129.3] | 192.4 [166.4, 218.4] | 239.8 [209.1, 270.5] | -170.2 [-194.2, -146.2] |

## MPTC external

Max gap: worst absolute deviation from 1:1 relative token counts, in percentage points (lower is better). Gap reduction is positive when closer to parity. Signed token deltas are method − pooled; negative means fewer tokens.

| Budget | Method | Max gap pp | Gap reduction pp | Non-English token delta | All-language token delta |
|---:|:---|---:|---:|---:|---:|
| 1024 | pooled | 10.42 [10.19, 10.65] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 1024 | balanced | 9.52 [9.14, 9.90] | 0.90 [0.65, 1.14] | 122.0 [67.4, 176.6] | 48.2 [13.6, 82.8] |
| 1024 | fairmax | 2.53 [2.35, 2.70] | 7.89 [7.70, 8.08] | 2398.8 [2265.4, 2532.2] | 1354.8 [1168.4, 1541.2] |
| 1024 | adaptive | 7.62 [7.39, 7.86] | 2.79 [2.66, 2.93] | 581.8 [496.6, 667.0] | 187.0 [103.5, 270.5] |
| 2048 | pooled | 11.40 [11.11, 11.69] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 2048 | balanced | 10.34 [10.04, 10.65] | 1.06 [0.94, 1.17] | 130.8 [92.1, 169.5] | 46.4 [9.6, 83.2] |
| 2048 | fairmax | 3.07 [2.78, 3.36] | 8.33 [8.17, 8.49] | 1933.6 [1816.7, 2050.5] | 1098.0 [975.2, 1220.8] |
| 2048 | adaptive | 8.07 [7.84, 8.30] | 3.33 [3.00, 3.66] | 601.2 [534.1, 668.3] | 205.0 [160.9, 249.1] |
| 4096 | pooled | 11.89 [11.63, 12.14] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 4096 | balanced | 10.96 [10.60, 11.32] | 0.93 [0.69, 1.16] | 102.0 [58.7, 145.3] | 3.8 [-36.9, 44.5] |
| 4096 | fairmax | 3.61 [3.43, 3.79] | 8.28 [7.96, 8.60] | 1743.6 [1661.8, 1825.4] | 1289.8 [1225.2, 1354.4] |
| 4096 | adaptive | 8.64 [8.44, 8.84] | 3.25 [3.07, 3.43] | 422.6 [314.8, 530.4] | 91.8 [-12.1, 195.7] |
| 8192 | pooled | 12.31 [11.86, 12.76] | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| 8192 | balanced | 11.16 [10.66, 11.66] | 1.15 [0.99, 1.30] | 125.4 [107.8, 143.0] | 30.8 [-3.5, 65.1] |
| 8192 | fairmax | 3.78 [3.51, 4.04] | 8.53 [8.16, 8.91] | 2604.6 [2505.0, 2704.2] | 2726.8 [2645.2, 2808.4] |
| 8192 | adaptive | 9.27 [8.99, 9.54] | 3.05 [2.71, 3.38] | 405.8 [278.4, 533.2] | 144.2 [37.3, 251.1] |

### Signed per-language differences (adaptive vs pooled)

| Budget | English | Luganda | Runyankole | Acholi |
|---:|---:|---:|---:|---:|
| 1024 | -394.8 [-442.4, -347.2] | 282.8 [203.0, 362.6] | 356.2 [321.6, 390.8] | -57.2 [-117.5, 3.1] |
| 2048 | -396.2 [-434.5, -357.9] | 391.8 [343.0, 440.6] | 398.4 [353.9, 442.9] | -189.0 [-209.9, -168.1] |
| 4096 | -330.8 [-370.5, -291.1] | 341.4 [296.7, 386.1] | 363.6 [328.4, 398.8] | -282.4 [-354.6, -210.2] |
| 8192 | -261.6 [-309.0, -214.2] | 375.0 [308.0, 442.0] | 329.2 [300.7, 357.7] | -298.4 [-345.1, -251.7] |

## Tiny model quality (1K vocabulary only)

89,184 parameters, same 250 steps and raw sentence indices per seed, four methods × five seeds. BPB is byte-weighted across languages (lower is better). Signed differences are method minus pooled.

| Method | BPB | Paired BPB delta | English | Luganda | Runyankole | Acholi |
|:---|---:|---:|---:|---:|---:|---:|
| salt_test / pooled | 3.145 [3.122, 3.168] | 0.000 [0.000, 0.000] | 3.390 [3.327, 3.453] | 3.071 [3.050, 3.092] | 3.071 [3.047, 3.095] | 3.056 [3.044, 3.068] |
| salt_test / balanced | 3.148 [3.128, 3.168] | 0.003 [-0.020, 0.025] | 3.396 [3.348, 3.444] | 3.083 [3.068, 3.098] | 3.087 [3.063, 3.111] | 3.031 [3.018, 3.043] |
| salt_test / fairmax | 3.123 [3.104, 3.143] | -0.021 [-0.048, 0.005] | 3.232 [3.201, 3.263] | 3.119 [3.112, 3.126] | 3.096 [3.074, 3.118] | 3.047 [3.001, 3.093] |
| salt_test / adaptive | 3.135 [3.104, 3.166] | -0.010 [-0.033, 0.013] | 3.329 [3.262, 3.396] | 3.082 [3.063, 3.101] | 3.089 [3.058, 3.120] | 3.044 [3.020, 3.068] |
| mptc_external / pooled | 3.138 [3.106, 3.170] | 0.000 [0.000, 0.000] | 3.280 [3.215, 3.345] | 3.126 [3.097, 3.154] | 3.028 [3.000, 3.055] | 3.124 [3.102, 3.147] |
| mptc_external / balanced | 3.141 [3.120, 3.163] | 0.003 [-0.019, 0.026] | 3.286 [3.235, 3.336] | 3.135 [3.120, 3.150] | 3.042 [3.019, 3.065] | 3.106 [3.084, 3.128] |
| mptc_external / fairmax | 3.121 [3.103, 3.139] | -0.017 [-0.049, 0.014] | 3.126 [3.096, 3.156] | 3.172 [3.163, 3.181] | 3.074 [3.056, 3.093] | 3.111 [3.069, 3.152] |
| mptc_external / adaptive | 3.129 [3.093, 3.165] | -0.009 [-0.033, 0.015] | 3.220 [3.151, 3.288] | 3.136 [3.110, 3.163] | 3.044 [3.011, 3.076] | 3.120 [3.089, 3.151] |

## Scope and citation

Fair-max baseline adapts the published rule by Foroutan et al. (ACL 2026), [Parity-Aware Byte-Pair Encoding](https://aclanthology.org/2026.acl-long.342/), to one aligned training corpus and this study's common pretokenizer. It is not an exact reproduction of their full training system. The soft weighting studied here is a different heuristic; parity-aware BPE itself is prior work.

SALT test performance was already observed in the first pilot; use MPTC for the external check. Results do not establish downstream supervised accuracy, general model quality, or production cost savings. No raw dataset is included.
