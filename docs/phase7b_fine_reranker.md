# Phase 7b fine interior features, training folds only

Comparison
The control is the saved H-wc reranker from the Phase 7b box-limit replay.
The experiment appends one 112-dimensional descriptor to its 564 inputs.
Take the central half of each proposal and divide it into 16 cells, each
one-eighth of the full window height and width. Per cell, compute a
six-bin unsigned gradient histogram and a log-scaled mean gradient
magnitude. L2-Hys normalizes the concatenated fine histograms. Features
come from the unchanged 448-pixel CLAHE image.

Controls
Both rerankers score identical proposal IDs and geometry. The baseline
saved margins and probabilities come from features/phase7b_box_limits/scores.
Training windows, positive/negative sampling, sample weights, outer
folds, HGB settings, and seed are unchanged. Both use greedy NMS at IoU
0.3 and a maximum of five boxes per image. The held-out test set is
unused. The control is the replay baseline and has already been compared
with the archival Phase 7b outputs in the box-limit experiment.

Evaluation
The primary metric is mean outer-fold AP@50. Also report AP@50:95,
the archived operating cutoff, and a pooled comparison at the baseline
false-positive budget. The equal-budget check sets cutoffs on the same
out-of-fold scores and is descriptive. Check recall by size quartile
using square root of annotated box area on the 448-pixel scale. Paired
intervals resample images within folds with the fitted models fixed.

Files
features/phase7b_fine_reranker/scores/ contains the new, pre-suppression reranker scores matched to
the original proposal IDs. results/phase7b_fine_reranker/ contains the five boxes per model
and image, region and fold summaries, and matched ground-truth outcomes.
Generated training matrices and fitted models are under
features/phase7b_fine_reranker. The shared Phase 7b proposal caches and
image overlay remain under features/phase7b_box_limits.

Reproduce from the repository root using PowerShell

```powershell
conda activate fracture-detect
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B src/phase7b_fine_prepare.py --jobs 8
python -B src/phase7b_fine_rerank.py --folds 0 1 2 3 4 --jobs 5
python -B src/phase7b_fine_evaluate.py --jobs 8 --bootstrap 2000
```

The scorer defaults to the FracAtlas directory next to the repository.
Pass --data-dir to use a different copy. Preparation and fitting reuse
completed artifacts. The scores must correspond to the saved box-limit
proposal indices, and evaluation checks the five-box baseline metrics.

## Recorded result

The fine reranker raised mean AP@50 from 0.029906 to 0.034003, a paired
difference of +0.004097 with a 95% image-bootstrap interval from -0.006565
to +0.014272. Fold 4 accounted for most of the increase (0.036199 to
0.072159). AP@50:95 moved from 0.005942 to 0.006709.

At the original score cutoff, the baseline matched 81 boxes and produced
774 false boxes. The fine reranker matched 77 boxes and produced 796 false
boxes. At the same budget of 774 false boxes, it still matched 77. The
smallest quartile moved from 12 to 14 matches out of 187 at that budget.
The third quartile went from 29 to 20, more than offsetting the small-box
gain. The operating-point comparison supports retaining the baseline.

The audit verified all 3,266,000 proposal IDs and image IDs against the
unchanged baseline archives, reproduced the baseline five-box results,
checked the five-box cap, and verified all five fitted models. The archived
test results and test locks were untouched.

## Summary tables

- [phase7b_fine_reranker.csv](../results/tables/phase7b_fine_reranker.csv)
- [phase7b_fine_reranker_paired_ap.csv](../results/tables/phase7b_fine_reranker_paired_ap.csv)
