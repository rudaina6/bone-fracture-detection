# Phase 7b cascade ablation on deduplicated training folds

All arms use the same 3,238 X-rays, 713 fracture boxes, and original fold
assignments from the dedup robustness retrain. The 28 excluded fractured
images remain outside the experiment. All arms use the same saved top-1,000
proposals, greedy NMS at IoU 0.3, and a five-box limit per image.

Full
  Saved dedup H-wc HGB reranker with 564 input features.
No context
  HGB fit with the same hyperparameters, seed, balanced sample weights,
  and sampled training windows as full. Drops the 188 context-ring columns.
  Keeps the window features, window type, and stage-1 score.
Linear
  Balanced LinearSVC with standardization and all 564 original features.
  For each outer fold, choose C from 0.0001, 0.001, 0.01, 0.1, and 1 using
  mean inner-fold AP on the saved-sampling training windows. Refit on all
  four eligible folds. Scores are decision margins.
Stage 1
  Saved dedup proposal margins with no reranker.

The primary metric is mean outer-fold AP at IoU 0.5. AP@50:95 and the
recall at the full cascade's false-box budget are secondary. The matched
budget selects cutoffs on pooled outer-fold detections and is descriptive.
Paired confidence intervals resample images inside the five folds, with
the fitted models fixed. The held-out test set is never used.

features/phase7b_cascade_ablation/scores/ has the two new pre-suppression score arrays per fold. The shared
boxes and existing full and stage-1 scores stay in the dedup retrain.
fit_details/ records inner-fold AP and selected C for every linear fit.
results/phase7b_cascade_ablation/ contains the per-fold detections, summaries, and comparisons.
Generated model binaries are in features/phase7b_cascade_ablation/models.

Rerun from the repository root in PowerShell

```powershell
conda activate fracture-detect
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B src/phase7b_ablation_train.py --folds 0 1 2 3 4 --jobs 4
python -B src/phase7b_ablation_evaluate.py --jobs 8 --bootstrap 2000
```

The rerun uses cached features and proposals from the earlier localization
experiments. Completed model and score archives are reusable.

## Recorded result

```
Variant                 Mean AP@50  Mean AP@50:95  Matches at 783 false boxes
Full                         0.022002       0.004282                       64
HGB without context          0.006444       0.001221                       31
Linear SVM with context      0.001167       0.000202                       12
Stage 1 alone                0.001083       0.000235                       10
```

The full cascade had higher AP@50 in each of the five folds. Removing
context lowered mean AP@50 by 0.015558 (paired 95% interval 0.009495 to
0.028312). Replacing HGB with the tuned linear SVM, with context held in
the input, lowered it by 0.020836 (0.015707 to 0.035014). The full cascade
beat stage 1 alone by 0.020919 (0.016001 to 0.035196). The selected linear
C values in fold order were 0.1, 0.01, 0.01, 0.1, and 0.01.

Each new variant has 3,238,000 candidate scores. The audit verified
the exact shared proposal IDs, unchanged control score hashes, identical
evaluation image IDs, the five-box cap, and the five model archives.

## Summary tables

- [phase7b_cascade_ablation.csv](../results/tables/phase7b_cascade_ablation.csv)
- [phase7b_cascade_ablation_paired_ap.csv](../results/tables/phase7b_cascade_ablation_paired_ap.csv)
