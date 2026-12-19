"""Cross-fit region-specific ensemble weights and recall cutoffs using saved scores."""

import hashlib
import json

import numpy as np
import pandas as pd

from evaluate import ranking_metrics
from phase3_dedup_ensemble import (
    BOOTSTRAP, FOLDS, OUT, RECALL_TARGET, ROOT, TABLES, WEIGHTS,
    alignment, blend, point, recall_threshold, score_columns,
)
from phase3_dedup_ensemble_regions import COHORT, PREDICTIONS, REGIONS, read_predictions
from phase4_regional import _fast_ap, fold_paired_bootstrap


CALIBRATION = OUT / "calibration_weights.csv"
COMPARISONS = ("phase3", "ensemble", "regional")
CONTROL_THRESHOLDS = ("phase3_region_cutoff", "shared_weight_region_cutoff")
FILENAME = "regional_tuning"
BOOTSTRAP_SEED = 0


def regional_crossfit(data):
    """Hold the original calibration partition and score scale fixed."""
    shared = pd.read_csv(CALIBRATION).set_index(["fold", "weight_split"])
    assert shared.index.is_unique
    pieces, choices, search = [], [], []
    for fold, outer in data.groupby("fold", sort=True):
        assert tuple(sorted(outer.weight_split.unique())) == tuple(range(5))
        for split, held in outer.groupby("weight_split", sort=True):
            cal_all = outer[outer.weight_split.ne(split)]
            record = shared.loc[(fold, split)]
            assert len(cal_all) == record.calibration_n and len(held) == record.evaluation_n
            assert not set(cal_all.near_duplicate_group) & set(held.near_duplicate_group)
            transform = alignment(cal_all)
            expected = record[["phase3_mean", "localization_mean", "scale_ratio"]].to_numpy(dtype=float)
            assert np.allclose(transform, expected, rtol=0, atol=2e-9)
            shared_weight = float(record.localization_weight)
            assert held.localization_weight.eq(shared_weight).all()

            for region in REGIONS:
                cal = cal_all[cal_all.region.eq(region)]
                ev = held[held.region.eq(region)].copy()
                labels = cal.fractured.to_numpy()
                assert np.unique(labels).tolist() == [0, 1], (region, fold, split)
                ca_p3, ca_loc = score_columns(cal, transform)
                ap_scores = [_fast_ap(labels, blend(ca_p3, ca_loc, w)) for w in WEIGHTS]
                winner = int(np.argmax(ap_scores))
                weight = WEIGHTS[winner]
                cutoffs = {
                    "regional": recall_threshold(labels, blend(ca_p3, ca_loc, weight)),
                    "phase3_region_cutoff": recall_threshold(labels, ca_p3),
                    "shared_weight_region_cutoff": recall_threshold(labels, blend(ca_p3, ca_loc, shared_weight)),
                }
                ev_p3, ev_loc = score_columns(ev, transform)
                assert np.allclose(blend(ev_p3, ev_loc, shared_weight), ev.ensemble_score, rtol=0, atol=2e-10)
                ev["regional_score"] = blend(ev_p3, ev_loc, weight)
                ev["regional_localization_weight"] = weight
                for mode, scores in (("regional", ev.regional_score), ("phase3_region_cutoff", ev.phase3_score),
                                     ("shared_weight_region_cutoff", ev.ensemble_score)):
                    ev[f"{mode}_threshold"] = cutoffs[mode]
                    ev[f"{mode}_prediction"] = scores.ge(cutoffs[mode]).astype(int)
                choices.append(dict(region=region, fold=fold, weight_split=split, calibration_n=len(cal),
                                    calibration_positive=int(labels.sum()), evaluation_n=len(ev),
                                    evaluation_positive=int(ev.fractured.sum()), shared_localization_weight=shared_weight,
                                    regional_localization_weight=weight, calibration_ap_phase3=ap_scores[0],
                                    calibration_ap_regional=ap_scores[winner], **{f"{k}_threshold": v
                                                                                   for k, v in cutoffs.items()}))
                search.extend(dict(region=region, fold=fold, weight_split=split, localization_weight=w,
                                   calibration_ap=ap) for w, ap in zip(WEIGHTS, ap_scores))
                pieces.append(ev)
    predictions = pd.concat(pieces).sort_index()
    eligible = data.region.isin(REGIONS)
    assert predictions.index.equals(data[eligible].index) and predictions.image_id.is_unique
    return predictions, pd.DataFrame(choices), pd.DataFrame(search)


def metrics(predictions):
    cohorts = [("overall", predictions), *[(r, predictions[predictions.region.eq(r)]) for r in REGIONS]]
    summary, by_fold, paired, decisions = [], [], [], []
    for region, cohort in cohorts:
        y = cohort.fractured.to_numpy()
        assert tuple(sorted(cohort.fold.unique())) == FOLDS
        for model in (*COMPARISONS, *CONTROL_THRESHOLDS):
            outcome = point(y, cohort[f"{model}_prediction"].to_numpy())
            row = dict(region=region, model=model, n=len(cohort), n_pos=int(y.sum()), **outcome)
            decisions.append(row)
            if model not in COMPARISONS:
                continue
            fold_rank = []
            for k, fold in cohort.groupby("fold"):
                labels = fold.fractured.to_numpy()
                rank = ranking_metrics(labels, fold[f"{model}_score"].to_numpy())
                assert all(np.isfinite(list(rank.values()))), (region, k, model)
                fold_rank.append(rank)
                by_fold.append(dict(region=region, model=model, fold=k, n=len(fold), n_pos=int(labels.sum()),
                                    **rank, **point(labels, fold[f"{model}_prediction"].to_numpy())))
            summary.append({**row, **{f"{m}_fold_mean": np.mean([s[m] for s in fold_rank]) for m in rank}})
        for control in ("phase3", "ensemble"):
            diffs = fold_paired_bootstrap(y, cohort.regional_score, cohort[f"{control}_score"], cohort.fold,
                                          n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED)
            paired.extend(dict(region=region, comparison=f"regional - {control}", metric=m,
                               resamples_requested=BOOTSTRAP, diff=v[0], lo=v[1], hi=v[2], p_two_sided=v[3])
                          for m, v in diffs.items())
    return tuple(pd.DataFrame(rows) for rows in (summary, by_fold, paired, decisions))


def main():
    predictions, choices, search = regional_crossfit(read_predictions())
    assert len(predictions) == 3219 and int(predictions.fractured.sum()) == 541
    assert len(choices) == 100 and len(search) == len(choices) * len(WEIGHTS)
    predictions.to_csv(OUT / f"{FILENAME}_out_of_fold_predictions.csv", index=False, float_format="%.12g")
    choices.to_csv(OUT / f"{FILENAME}_calibration_weights.csv", index=False, float_format="%.9f")
    search.to_csv(OUT / f"{FILENAME}_calibration_search.csv", index=False, float_format="%.9f")
    summary, by_fold, paired, decisions = metrics(predictions)
    summary.to_csv(TABLES / "phase3_dedup_ensemble_regional_tuning.csv", index=False, float_format="%.9f")
    by_fold.to_csv(OUT / f"{FILENAME}_fold_metrics.csv", index=False, float_format="%.9f")
    paired.to_csv(TABLES / "phase3_dedup_ensemble_regional_tuning_paired_ranking.csv", index=False, float_format="%.9f")
    decisions.to_csv(TABLES / "phase3_dedup_ensemble_regional_tuning_thresholds.csv", index=False, float_format="%.9f")
    config = dict(regions=list(REGIONS), outer_folds=list(FOLDS), recall_target=RECALL_TARGET, weights=list(WEIGHTS),
                  alignment="shared-ensemble calibration scale, unchanged",
                  bootstrap_seed=BOOTSTRAP_SEED, resamples_requested=BOOTSTRAP,
                  input_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (PREDICTIONS, CALIBRATION, COHORT)})
    (OUT / f"{FILENAME}_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(summary[["region", "model", "pr_auc_fold_mean", "roc_auc_fold_mean", "tp", "fp", "recall"]]
          .round(6).to_string(index=False))
    print("\nRegional weight distribution")
    print(choices.groupby("region").regional_localization_weight.agg(["min", "median", "max"]).to_string())
    print("\nPaired PR-AUC differences")
    print(paired[paired.metric.eq("pr_auc")].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
