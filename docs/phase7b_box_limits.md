# Phase 7b training-fold box-limit experiment

The experiment replays the selected Phase 7b H-wc cascade on the original five
training folds. The linear proposal generator keeps the saved C values,
cross-fitting plan, and top 1,000 windows. The reranker uses the hyperparameters
recorded for each outer fold, with no new model selection. Each box-limit
setting uses the same candidate boxes and scores, greedy NMS at IoU 0.3, and
the original Phase 7b detection threshold. The held-out test set is unused.

Files in this directory
- `src/phase7b_prepare.py` Rebuild the frozen-fold dense feature cache.
- `src/phase7b_restore_image.py` Restore one unreadable JPEG into an overlay.
  run_config.json               Original settings and software versions.
  recovered_image_provenance.json   Official archive source and image SHA-256.
- `src/phase7b_box_limits.py` Replay, save scores, validate, and evaluate.
- `features/phase7b_box_limits/scores/fold*_before_suppression.npz` Raw scores for every held-out-fold proposal.
- `results/phase7b_box_limits/` Fold results, pooled counts, and replay checks.

Each score file contains one row per training image in that fold. Columns
within a row are the stage-1 proposals in their original rank order.
proposal_score is the linear SVM margin. reranker_score is the H-wc probability
score, computed before any suppression or score cutoff. boxes_xywh stores the
window coordinates on the 448-pixel input. window_type and proposal_index
identify the original sliding window.

Metrics at the original cutoff pool the held-out training-fold counts. AP@50
and AP@50:95 average the five fold APs. max_recall50_without_cutoff is computed
over the retained boxes regardless of score. The before-suppression table
counts boxes with at least one overlapping candidate, since it describes
coverage before the one-to-one matching used for detector evaluation.
The original 10-box outputs and published CV metrics serve as replay checks.

From the project root in PowerShell:

```powershell
conda activate fracture-detect
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
```

After scores have been saved, repeat the evaluation without refitting:

```powershell
python -B src/phase7b_box_limits.py --evaluate-only --jobs 10 --box-limits 1 5 10 15 20 30 50 100
```

Full replay when the scores do not exist:

```powershell
python -B src/phase7b_restore_image.py features/phase7b_box_limits/recovered
python -B src/phase7b_prepare.py '..\FracAtlas' --replacement-dir features/phase7b_box_limits/recovered --jobs 10
python -B src/phase7b_box_limits.py --jobs 10
```

The restoration command downloads one training image from the official v6
archive via byte ranges. It writes only to an overlay inside the project.
If the original JPEG is readable, the restoration and overlay are optional.
The dense maps and model artifacts in features/ are generated caches.

## Recorded result

All 3,266,000 pre-suppression scores were verified against the frozen training
image IDs and the cached proposal indices. Every cap used the same score
arrays and the same NMS and score threshold.

```
Limit    True boxes   False boxes   Recall@50   Mean fold AP@50
1        67           512            8.96%       0.02553
5        81           774           10.83%       0.02991
10       81           829           10.83%       0.02940
15       81           860           10.83%       0.02885
20       81           877           10.83%       0.02848
30       81           898           10.83%       0.02807
50       81           938           10.83%       0.02758
100      81           956           10.83%       0.02749
```

Five boxes kept the same true matches as ten, with 55 fewer false boxes.
The same pattern holds in the two folds that reproduced the archived
reranker scores exactly. Without the score cutoff, the 100-box limit
matched 299 annotations versus 222 for ten, so some matches were available
at lower scores. Before suppression, just 104 of the 609 annotations
covered by the proposals had any overlapping window above the cutoff.

All reported proposal-coverage counts match the archive at IoU 0.5.
The stage-1 round-0 top-ten geometry matches on 32,594 of 32,660 archived
rows. The reranker replay fully matches folds 0 and 3 and differs on folds
1, 2, and 4. The archived 10-box AP@50 was 0.03213. The replayed baseline
is 0.02940. The table is a paired comparison within the replay, with no
comparison between an archived cap and a replayed cap.
Repeating folds 1 and 2 with the archived three-thread HGB setting produced identical scores to the four-thread replay.

## Summary tables

- [phase7b_box_limits.csv](../results/tables/phase7b_box_limits.csv)

## Held-out follow-up on the previously used test set

The follow-up was frozen before scoring. It uses the archived Phase 7b
H-wc model, the same 1,000 proposals and greedy NMS at IoU 0.3, and the
same score cutoff of 0.9694119744. The only change is the box limit, from
ten to five. The first five archived greedy-NMS boxes are exactly what the
frozen model would emit at that limit, so the run used those predictions
without retraining or repeating model inference. The ten-box point
metrics reproduced the archive before computing the five-box results.

| Previously used test cohort | Boxes matched, ten → five | False boxes, ten → five | AP@50, ten → five |
|---|---:|---:|---:|
| All 817 X-rays, 176 fracture boxes | 13 → 13 | 187 → 169 | 0.020940 → 0.021244 |
| 791 X-rays without known training near-duplicates, 171 fracture boxes | 12 → 12 | 170 → 157 | 0.020116 → 0.020323 |

The full test cohort had 18 fewer false boxes at the frozen cutoff and
the same 7.39% box recall. Its paired 95% interval for the change in
false boxes was -37 to -3. The AP@50 difference was +0.000304
(95% paired interval -0.000440 to +0.001128). This is a post-hoc follow-up
on the previously used test set. The archived evaluation and its lock
are unchanged.

- [Frozen protocol](../results/phase7b_five_box_test_followup/PROTOCOL.json)
- [Follow-up summary by cohort and region](../results/tables/phase7b_five_box_test_followup.csv)
- [Paired intervals](../results/tables/phase7b_five_box_test_followup_paired.csv)
