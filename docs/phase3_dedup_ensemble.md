# Phase 3 and dedup Phase 7b image-score ensemble

Inputs
Use the Phase 3 RBF SVM outer-fold margins and the dedup Phase 7b top
reranker score per X-ray, regardless of the box cutoff. The top scores
from the five-box results match the maxima of the saved candidate scores.
The comparison uses the same 3,238 X-rays and 548 positives from the
retained dedup training folds for both models. The original Phase 3 and
dedup cascade models and scores are reused. No model is refit on the
held-out test set, and its labels and predictions are unused.

Weight calibration
For each original outer fold, both base-model scores come from models
fitted outside that fold. Split those score rows into five stratified
subfolds, grouping known near-duplicates together. For each subfold,
fit the score alignment and select a blend weight on the other four
subfolds of that same original outer fold. This avoids calibrating on
scores produced by models that may have seen the evaluation images.
Apply the calibrated weight to the held-out subfold so each X-ray
receives exactly one ensemble prediction from this procedure.

Alignment matches the calibration mean and standard deviation of the
top-box score to those of the Phase 3 margin. The ensemble is a weighted
average of the Phase 3 margin and aligned score. Weight zero returns the
original Phase 3 score. Search localization weights from 0 to 1 in steps
of 0.05, maximizing calibration average precision. In a tie choose the
smaller localization weight. For the secondary threshold comparison,
choose the highest score cutoff reaching at least 80% recall on the
calibration positives, separately for each model.

Primary evaluation
Average ranking metrics across the five original folds. The paired
interval uses 2,000 image bootstraps within those folds and holds the
saved predictions fixed. The fixed-weight sweep uses the cross-fitted
score alignment but is descriptive because its best weight is selected
on the same out-of-fold results used to compute its score.

Recorded result
Phase 3 averaged 0.574446 PR-AUC and the cross-fitted ensemble averaged
0.586854. The paired difference of +0.012408 has a 95% interval from
-0.002710 to +0.027973. ROC-AUC was 0.815359 and 0.819540, respectively.
At the calibration 80% recall target, Phase 3 matched 436 fractures
with 923 false positives. The ensemble matched 431 with 953 false
positives. Localization weights ranged from 0.10 to 0.50, with a median
of 0.35. The descriptive sweep peaked at weight 0.35 (PR-AUC 0.594595).

Files and reproduction
The per-image and fold CSVs in results/phase3_dedup_ensemble/ contain aligned per-image predictions, chosen weights, the
calibration search, the descriptive fixed-weight sweep, and fold and
paired summaries. run_config.json records the source file hashes.
From the repository root, use the fracture-detect Python environment:

```powershell
python -B src/phase3_dedup_ensemble.py
```

## Summary tables

- [phase3_dedup_ensemble.csv](../results/tables/phase3_dedup_ensemble.csv)
- [phase3_dedup_ensemble_paired_ranking.csv](../results/tables/phase3_dedup_ensemble_paired_ranking.csv)

## Comparison by anatomical region

This follow-up evaluates the saved Phase 3 and ensemble predictions on
the same X-rays within the original five training folds. The blend
weights, score alignment, and decisions are reused as saved. PR-AUC and
ROC-AUC are averaged over folds within each region. The intervals are
paired image bootstraps within folds and are unadjusted across regions.
The four displayed regions contain 3,219 X-rays and 541 positives.

| Region | Positive X-rays | Phase 3 PR-AUC | Ensemble PR-AUC | Difference and 95% interval | True positive change | False positive change |
|---|---:|---:|---:|---:|---:|---:|
| Hand | 291 | 0.6203 | 0.6267 | +0.0065 [-0.0094, +0.0232] | +8 | +76 |
| Leg | 158 | 0.5312 | 0.5559 | +0.0248 [+0.0059, +0.0451] | +5 | +30 |
| Hip | 44 | 0.4836 | 0.5324 | +0.0488 [-0.0329, +0.1199] | -8 | -41 |
| Shoulder | 48 | 0.6364 | 0.6274 | -0.0090 [-0.0704, +0.0504] | -8 | -34 |

The leg ranking gain is the clearest in this training-fold comparison.
Hip has the largest point estimate and a wide interval. At the saved
thresholds, the ensemble caught more fractured X-rays in hand and leg
with more false positives. Hip and shoulder had fewer false positives and
fewer detected fractures. The held-out test set remained closed.

From the repository root:

    python -B src/phase3_dedup_ensemble_regions.py

- [Regional summary](../results/tables/phase3_dedup_ensemble_by_region.csv)
- [Paired ranking differences by region](../results/tables/phase3_dedup_ensemble_region_paired_ranking.csv)
- [Per-region fold metrics](../results/phase3_dedup_ensemble/region_fold_metrics.csv)

## Region-specific weights and thresholds

This experiment reuses the saved scores, score alignment, and the original
calibration splits. Within each split, choose a localization weight by
calibration PR-AUC for each region, then set that region's threshold to the
highest score that meets the 80% calibration recall target. Evaluate both
settings on the disjoint subfold. Phase 3 and the shared ensemble keep
their saved scores and predictions for the main comparison.

All three models are compared on 3,219 X-rays with 541 positive labels
from hand, leg, hip, and shoulder. The overall PR-AUC averages across
original folds on these four regions together.

| Region | Phase 3 PR-AUC | Shared ensemble PR-AUC | Region-tuned ensemble PR-AUC |
|---|---:|---:|---:|
| Overall | 0.5729 | 0.5850 | 0.5674 |
| Hand | 0.6203 | 0.6267 | 0.6193 |
| Leg | 0.5312 | 0.5559 | 0.5632 |
| Hip | 0.4836 | 0.5324 | 0.4827 |
| Shoulder | 0.6364 | 0.6274 | 0.6199 |

Region tuning lowered overall PR-AUC by 0.0176 versus the shared ensemble
(paired 95% interval -0.0347 to -0.0013). The leg change versus the shared
ensemble was +0.0072 (interval -0.0160 to +0.0280). Hip calibration subsets
contained 5 to 9 fracture-positive X-rays, and fitted localization weights
there ranged from 0 to 1. The intervals are unadjusted across comparisons.

At the saved or calibrated cutoffs, Phase 3, the shared ensemble, and the
region-tuned ensemble caught 429, 426, and 419 positives with 915, 946,
and 954 false positives, respectively. The cutoff-only controls in the
threshold table keep the ranking scores fixed. In hip, keeping the shared
weight and using a regional cutoff caught 33 positives with 75 false
positives, compared with 24 and 40 at the saved shared cutoff. Full
regional tuning also caught 33 in hip, with 84 false positives.

Reproduce from the repository root using the saved predictions:

    python -B src/phase3_dedup_ensemble_regional_tuning.py

- [Regional tuning summary](../results/tables/phase3_dedup_ensemble_regional_tuning.csv)
- [Paired ranking differences](../results/tables/phase3_dedup_ensemble_regional_tuning_paired_ranking.csv)
- [Threshold-only controls](../results/tables/phase3_dedup_ensemble_regional_tuning_thresholds.csv)
- [Regional calibration choices](../results/phase3_dedup_ensemble/regional_tuning_calibration_weights.csv)
