"""Compare Phase 3 and the saved ensemble predictions by anatomical region."""

import hashlib
import json

import numpy as np
import pandas as pd

from evaluate import ranking_metrics
from phase3_dedup_ensemble import BOOTSTRAP, DEDUP, FOLDS, OUT, ROOT, TABLES, point
from phase4_regional import fold_paired_bootstrap


PREDICTIONS = OUT / "out_of_fold_predictions.csv"
COHORT = DEDUP / "retained_training_images.csv"
REGIONS = ("hand", "leg", "hip", "shoulder")
MODELS = ("phase3", "ensemble")
BOOTSTRAP_SEED = 0


def read_predictions():
    predictions = pd.read_csv(PREDICTIONS, float_precision="round_trip")
    cohort = pd.read_csv(COHORT)
    keys = ["image_id", "fold", "region", "fractured"]
    paired = predictions[keys].merge(cohort[keys], on=keys, validate="one_to_one")
    assert len(paired) == len(predictions) == len(cohort) == 3238
    assert predictions.fractured.sum() == 548 and set(predictions.fold) == set(FOLDS)
    for model in MODELS:
        assert np.isfinite(predictions[f"{model}_score"]).all()
        assert predictions[f"{model}_prediction"].isin([0, 1]).all()
    return predictions


def region_results(region, data):
    folds, ranking = [], []
    assert set(data.fold) == set(FOLDS)
    for fold, group in data.groupby("fold", sort=True):
        y = group.fractured.to_numpy()
        assert np.unique(y).tolist() == [0, 1], (region, fold)
        for model in MODELS:
            row = dict(region=region, fold=fold, model=model, n=len(group), n_pos=int(y.sum()))
            row.update(ranking_metrics(y, group[f"{model}_score"]))
            row.update(point(y, group[f"{model}_prediction"].to_numpy()))
            folds.append(row)

    frame = pd.DataFrame(folds)
    means = frame.groupby("model")[["pr_auc", "roc_auc"]].mean()
    y = data.fractured.to_numpy()
    boot = fold_paired_bootstrap(y, data.ensemble_score, data.phase3_score, data.fold,
                                 n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)
    summary = dict(region=region, n=len(data), n_pos=int(y.sum()))
    for metric, (diff, lo, hi, p) in boot.items():
        summary[f"phase3_{metric}"] = means.loc["phase3", metric]
        summary[f"ensemble_{metric}"] = means.loc["ensemble", metric]
        summary[f"delta_{metric}"] = diff
        summary[f"delta_{metric}_lo"] = lo
        summary[f"delta_{metric}_hi"] = hi
        assert abs(diff - (means.loc["ensemble", metric] - means.loc["phase3", metric])) < 1e-12
        ranking.append(dict(region=region, metric=metric, resamples_requested=BOOTSTRAP,
                            diff=diff, lo=lo, hi=hi, p_two_sided=p))
    for model in MODELS:
        for name, value in point(y, data[f"{model}_prediction"].to_numpy()).items():
            summary[f"{model}_{name}"] = value
    return summary, frame, ranking


def main():
    predictions = read_predictions()
    summary, per_fold, effects = [], [], []
    for region in REGIONS:
        result, folds, ranking = region_results(region, predictions[predictions.region.eq(region)])
        summary.append(result)
        per_fold.append(folds)
        effects.extend(ranking)
    report = pd.DataFrame(summary)
    report.to_csv(TABLES / "phase3_dedup_ensemble_by_region.csv", index=False, float_format="%.9f")
    pd.concat(per_fold, ignore_index=True).to_csv(OUT / "region_fold_metrics.csv", index=False, float_format="%.9f")
    pd.DataFrame(effects).to_csv(TABLES / "phase3_dedup_ensemble_region_paired_ranking.csv",
                                 index=False, float_format="%.9f")
    config = dict(regions=list(REGIONS), outer_folds=list(FOLDS), bootstrap_seed=BOOTSTRAP_SEED,
                  resamples_requested=BOOTSTRAP, threshold_source="saved Phase 3 and ensemble predictions",
                  input_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (PREDICTIONS, COHORT)})
    (OUT / "region_report_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    columns = ["region", "n", "n_pos", "phase3_pr_auc", "ensemble_pr_auc", "delta_pr_auc",
               "delta_pr_auc_lo", "delta_pr_auc_hi", "phase3_tp", "ensemble_tp", "phase3_fp", "ensemble_fp"]
    print(report[columns].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
