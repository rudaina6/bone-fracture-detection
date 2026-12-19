# Phase 7b deduplication robustness retrain

Exclusion rule
Use the repository's saved training-only pixel-similarity scan. A suspected
pair qualifies when full_corr is greater than 0.999 and the image fold IDs
differ. Remove the fractured members of those pairs from all stages of
fitting and from the paired evaluation cohort. Keep the frozen fold IDs.
The 34 fractured images in the broader scan included same-fold pairs.
This rule removes 28 distinct fractured images and 35 annotated boxes.
The retained cohort has 3,238 images and 713 annotated fracture boxes.
Near-duplicate normal images, same-fold-only pairs, and other patient
views are outside this exclusion rule.

Analysis
The control is the saved all-images Phase 7b replay using five output boxes
per X-ray. We apply its existing scores only to the 3,238 retained images.
The dedup arm refits the two cascade stages and keeps the original training
procedure, feature representation, C values, HGB settings, seeds, top
1,000 proposal budget, NMS at IoU 0.3, and five-box cap. No fine-feature
variant or new hyperparameter search is included. The shared image maps
are reused by retained image ID. Saved training patch rows are filtered
and mapped to the reduced cohort before training and proposal generation.
The held-out test set is never used.

Mean fold AP@50 on the same retained cohort is the primary endpoint.
AP@50:95, the original cutoff, proposal recall, and the descriptive
matched false-box budget are secondary. The clean proposal generator
alone provides a matching five-box reference for the clean cascade.
Paired intervals resample images within each training fold.

Files
removed_training_images.csv, retained_training_images.csv, and
matching_cross_fold_pairs.csv document the exact cohorts.
features/phase7b_dedup_retrain/scores/ contains pre-suppression scores, proposal IDs, and geometry. The
fold metrics, detections, proposal recall, budget comparison, and paired
intervals are under results/phase7b_dedup_retrain/. The refitted models, provenance, and stage-1
proposal caches are under features/phase7b_dedup_retrain/.

Rerun from the repository root in PowerShell

```powershell
conda activate fracture-detect
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B src/phase7b_dedup_train.py --stage1 --jobs 10
python -B src/phase7b_dedup_train.py --folds 0 1 2 3 4 --jobs 4
python -B src/phase7b_dedup_evaluate.py --jobs 8 --bootstrap 2000
```

These scripts use the existing box-limit replay artifacts and are resumable
from the completed proposal, model, and score archives.

## Recorded result

Five-box fold-mean AP@50 was 0.020125 for the all-images control and
0.022002 for the dedup refit, both on the same 3,238-image cohort.
The paired difference was +0.001878 (95% image-bootstrap interval
-0.006202 to +0.010862). At a pooled budget of 746 false boxes, the
control matched 62 of 713 boxes and the refit matched 64. At the
original common cutoff, the counts were 62 matches and 746 false
boxes for the control, and 64 matches and 783 false boxes for the refit.

The dedup proposal generator alone scored 0.001083 AP@50. Its cascade
improvement was +0.020919 (95% interval +0.016001 to +0.035196), so the
reranking gain persisted after the known cross-fold fractured matches
were removed. The dedup refit covered 584 of 713 boxes with its first-stage
proposals, against 580 from the all-images proposal generator.

The all-images model scored 0.029906 AP@50 on its original evaluation
cohort. With the same predictions restricted to the retained images,
its AP@50 was 0.020125. This describes sensitivity to the evaluation
cohort. The paired comparison above measures the retraining effect.

Verified all 3,238,000 pre-suppression scores and the five fold model
manifests, checked that every paired evaluation uses exactly the same
retained image IDs, and checked the five-box cap.

## Summary tables

- [phase7b_dedup_retrain.csv](../results/tables/phase7b_dedup_retrain.csv)
- [phase7b_dedup_retrain_paired_ap.csv](../results/tables/phase7b_dedup_retrain_paired_ap.csv)
