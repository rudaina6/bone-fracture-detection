# Training-fold fracture detection audit

These analyses use the five frozen training folds from main at 11073ac.
Both analyses leave the held-out test set closed.

- `src/fold_audit.py` Regenerates both analyses from saved predictions.
  src/refit_regional.py Recreates Phase 4 predictions for threshold transfer.
- `results/training_fold_audit/` Fold and box details.
- `results/tables/` Headline summaries.
- `results/training_fold_audit/refit/` Refit predictions and exact image manifest.

Matched recall uses nominal targets of 75%, 80%, and 85% within each region
and outer fold, rounding the required positive count up to a whole image.
The matched-on-outer-scores rows describe ranking, using outer-fold labels to
set cutoffs. The threshold-transfer rows choose cutoffs using inner folds.
The Phase 4 refit excluded one unreadable normal leg image, IMG0001960.jpg.
The threshold-transfer comparison uses the same evaluation cohort for all
three models. The ranking comparison uses the original saved predictions.

Localization uses IoU >= 0.5, the saved Phase 7b H-wc proposal counts, the ten
saved post-suppression detections per image, and the original score cutoff.
The saved detections provide a lower bound on ranking losses. An exact split
between suppression and ranking losses requires the pre-suppression scores.

Rerun both analyses from the repository root in PowerShell:

```powershell
conda activate fracture-detect
python -B src/fold_audit.py
```

That command uses saved predictions. To regenerate the optional Phase 4 refit,
set $dataDir to the local FracAtlas root. The example assumes FracAtlas is
next to the repository. Use a temporary folder for the generated arrays.

```powershell
$dataDir = '..\FracAtlas'
$scratch = Join-Path ([System.IO.Path]::GetTempPath()) ('fracture-refit-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $scratch | Out-Null
$audit = 'results/training_fold_audit'
python -B src/extract_features.py --master "$audit/refit/decodable_training_master.csv" --data-dir $dataDir --out-dir (Join-Path $scratch 'features') --n-jobs 4
python -B src/refit_regional.py . $scratch
python -B src/fold_audit.py . (Join-Path $scratch 'results') --refit-dir $scratch
```

Check each command succeeds before running the next one. The optional refit
writes its arrays, predictions, and result tables to scratch.

## Summary tables

- [training_fold_audit_matched_recall.csv](../results/tables/training_fold_audit_matched_recall.csv)
- [training_fold_audit_localization_stages.csv](../results/tables/training_fold_audit_localization_stages.csv)
