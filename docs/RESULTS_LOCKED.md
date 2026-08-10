# RESULTS_LOCKED — A2 (BEAM 2 @ ECCV 2026)

Frozen 2026-07-27 from the gate-certified final run. Every number below is reproduced by the released code from `results_final/`; nothing is hand-entered. If a number is not in this file, it is not frozen and must not enter the manuscript.

## Provenance

| item | value |
|---|---|
| run directory | `results_final/` |
| units | 567 / 567 scored, 0 failed |
| compute | 197.9 GPU-h on one A800 80GB |
| gate | A1 PASS (15 declared chunks), B1 PASS, E1 PASS, F1 PASS, G1 PASS |
| prompt-set hash | `85ffe3be23bbbde2e12a7124faa300946709d961a4eadf7f5997485830b23b81` |
| gate self-test | 13 / 13 |
| primary source | `analysis/out_a2_final/a2_corrected.json` (= `eas_report.json`) |
| Friedman / CD source | `analysis/out_a2_final/a2_stats.json`, `results_final/stats/*.json` |

Cross-checks performed before freezing: `eas_report.json` is byte-identical to `a2_corrected.json`; single-order, circular and text-only accuracies agree exactly between `run_a2` and `reanalyse_a2` for all 21 model-dataset cells (0 discrepancies); no cell carries a control or reference condition inside its permutation set (0 / 21).

## Design decisions fixed at freeze

- **Permutation set** = `perm0` + `perm_rand_0..7` x seeds 0-2 = **25 distinct orderings**. `circular` is the order-invariant reference, `txt` the text-only control; neither is a permutation.
- **EAS** = fraction of items answered with the SAME original option under every one of those orderings. An unparsable answer is its own category (a letter -> unparsable transition is a flip); an item unparsable under every ordering is not credited. `EAS_strict` is the reported figure.
- **Cochran's Q** is computed over all 25 permutation presentations (df = 24). The seed-0-only variant in `a2_stats.json` (df = 8) is a lower-powered subset and is NOT the reported test.
- **Rank-stability judges** = each of the 25 orderings actually run (the most granular and most conservative of the three designs available; see the ranking table).

## Per-model results (frozen)

### MMMU (val) — 843 scored MCQ items

| model | EAS | prior-driven | single-order | circular | gap | text-only | txt/single | first-opt | RStd | Cochran p |
|---|---|---|---|---|---|---|---|---|---|---|
| internvl35_8b | 0.439 | 56.1% | 0.6109 | 0.4128 | +19.8 pp | 0.4840 | 79% | 0.290 | 0.197 | 1.76e-01 |
| internvl3_8b | 0.462 | 53.8% | 0.5801 | 0.4377 | +14.2 pp | 0.5302 | 91% | 0.259 | 0.093 | 8.52e-01 |
| qwen3vl_8b | 0.392 | 60.8% | 0.5611 | 0.3654 | +19.6 pp | 0.4674 | 83% | 0.112 | 0.174 | 6.20e-03 |
| qwen25vl_7b | 0.420 | 58.0% | 0.5457 | 0.3582 | +18.7 pp | 0.4413 | 81% | 0.148 | 0.190 | 4.45e-01 |
| gemma3_12b | 0.305 | 69.5% | 0.4852 | 0.2989 | +18.6 pp | 0.4069 | 84% | 0.229 | 0.161 | 9.44e-01 |
| llava16_7b | 0.250 | 75.0% | 0.3938 | 0.1767 | +21.7 pp | 0.3321 | 84% | 0.264 | 0.082 | 4.26e-01 |
| llava16_13b | 0.283 | 71.7% | 0.3843 | 0.1910 | +19.3 pp | 0.3606 | 94% | 0.342 | 0.225 | 7.78e-01 |

### MMBench (dev) — 4329 scored MCQ items

| model | EAS | prior-driven | single-order | circular | gap | text-only | txt/single | first-opt | RStd | Cochran p |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3vl_8b | 0.859 | 14.1% | 0.8979 | 0.8494 | +4.9 pp | 0.3950 | 44% | 0.147 | 0.015 | 1.19e-02 |
| internvl3_8b | 0.867 | 13.3% | 0.8912 | 0.8457 | +4.6 pp | 0.3941 | 44% | 0.219 | 0.008 | 3.33e-01 |
| internvl35_8b | 0.843 | 15.7% | 0.8746 | 0.8145 | +6.0 pp | 0.4045 | 46% | 0.232 | 0.007 | 2.17e-01 |
| qwen25vl_7b | 0.848 | 15.2% | 0.8720 | 0.8205 | +5.2 pp | 0.3807 | 44% | 0.167 | 0.017 | 8.61e-01 |
| gemma3_12b | 0.761 | 23.9% | 0.8371 | 0.7681 | +6.9 pp | 0.3527 | 42% | 0.254 | 0.018 | 9.86e-01 |
| llava16_13b | 0.737 | 26.3% | 0.7725 | 0.6960 | +7.6 pp | 0.3788 | 49% | 0.246 | 0.013 | 6.14e-01 |
| llava16_7b | 0.693 | 30.7% | 0.7540 | 0.6614 | +9.3 pp | 0.3569 | 47% | 0.258 | 0.010 | 5.82e-01 |

### SEED-Bench (img) — 6000 scored MCQ items

| model | EAS | prior-driven | single-order | circular | gap | text-only | txt/single | first-opt | RStd | Cochran p |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3vl_8b | 0.804 | 19.6% | 0.7903 | 0.7305 | +6.0 pp | 0.4095 | 52% | 0.118 | 0.028 | 9.81e-01 |
| internvl35_8b | 0.829 | 17.1% | 0.7840 | 0.7283 | +5.6 pp | 0.4213 | 54% | 0.223 | 0.009 | 3.78e-02 |
| internvl3_8b | 0.848 | 15.2% | 0.7810 | 0.7345 | +4.6 pp | 0.4137 | 53% | 0.222 | 0.006 | 6.94e-01 |
| qwen25vl_7b | 0.837 | 16.3% | 0.7755 | 0.7290 | +4.6 pp | 0.4135 | 53% | 0.166 | 0.017 | 3.34e-01 |
| llava16_13b | 0.740 | 26.0% | 0.7175 | 0.6423 | +7.5 pp | 0.3913 | 55% | 0.219 | 0.009 | 4.45e-01 |
| gemma3_12b | 0.632 | 36.8% | 0.7098 | 0.5852 | +12.5 pp | 0.3758 | 53% | 0.262 | 0.049 | 8.15e-01 |
| llava16_7b | 0.705 | 29.5% | 0.6963 | 0.6073 | +8.9 pp | 0.3763 | 54% | 0.246 | 0.009 | 1.94e-01 |

## Headline ranges (for the abstract, Introduction and Conclusion)

| quantity | MMMU | MMBench | SEED-Bench |
|---|---|---|---|
| items | 843 | 4329 | 6000 |
| EAS | 0.250–0.462 | 0.693–0.867 | 0.632–0.848 |
| prior-driven | 53.8–75.0% | 13.3–30.7% | 15.2–36.8% |
| circular gap (pp) | +14.2–+21.7 | +4.6–+9.3 | +4.6–+12.5 |
| text-only accuracy | 0.332–0.530 | 0.353–0.404 | 0.376–0.421 |
| text-only / single-order | 79–94% | 42–49% | 52–55% |
| across-permutation spread (pp) | 2.89 max | 0.79 max | 0.69 max |
| RStd | 0.082–0.225 | 0.007–0.018 | 0.006–0.049 |
| first-option rate (chance 0.25) | 0.112–0.342 | 0.147–0.258 | 0.118–0.262 |
| Cochran p<0.05 | 1/7 | 1/7 | 1/7 |

## Ranking stability (frozen: per-presentation judges)

| dataset | judges | distinct top-1 | top-1 model(s) | mean tau | min tau |
|---|---|---|---|---|---|
| MMMU (val) | 25 | 2 | internvl35_8b, internvl3_8b | 0.895 | 0.781 |
| MMBench (dev) | 25 | 2 | internvl3_8b, qwen3vl_8b | 0.974 | 0.810 |
| SEED-Bench (img) | 25 | 1 | qwen3vl_8b | 0.949 | 0.714 |

The two coarser designs that the released code also emits are recorded for transparency; they are *less* conservative and are not the reported numbers.

| dataset | per-presentation (25) | per-condition, seed 0 (9) | seeds pooled (8) |
|---|---|---|---|
| MMMU (val) | top-1 2, min tau 0.781 | top-1 2, min tau 0.781 | top-1 2, min tau 0.810 |
| MMBench (dev) | top-1 2, min tau 0.810 | top-1 2, min tau 0.878 | top-1 1, min tau 0.905 |
| SEED-Bench (img) | top-1 1, min tau 0.714 | top-1 1, min tau 0.714 | top-1 1, min tau 0.905 |

## Friedman / Nemenyi over the permutation blocks

| dataset | blocks | Friedman p | CD | best-ranked model (avg rank) |
|---|---|---|---|---|
| MMMU (val) | 9 | 1.67e-09 | 3.003 | internvl35_8b (1.17) |
| MMBench (dev) | 9 | 1.15e-09 | 3.003 | qwen3vl_8b (1.33) |
| SEED-Bench (img) | 9 | 1.71e-09 | 3.003 | qwen3vl_8b (1.00) |
