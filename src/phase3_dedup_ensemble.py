"""Cross-fit a Phase 3 and dedup Phase 7b score blend on the saved training folds."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3_dedup_ensemble"
TABLES = ROOT / "results" / "tables"
DEDUP = ROOT / "results" / "phase7b_dedup_retrain"
DEDUP_SCORES = ROOT / "features" / "phase7b_dedup_retrain" / "scores"
PHASE3 = ROOT / "results" / "phase3" / "oof_rbfsvm__none.csv"
PAIRS = ROOT / "results" / "phase7b" / "post_cv" / "near_duplicates.csv"
WEIGHTS = tuple(i / 20 for i in range(21))
FOLDS = tuple(range(5))
SUBFOLDS = 5
SEED = 42
RECALL_TARGET = 0.8
BOOTSTRAP = 2000

from evaluate import ranking_metrics
from phase4_regional import _fast_ap, fold_paired_bootstrap


def duplicate_groups(ids):
    """Keep known near-duplicate components together in score-weight splits."""
    pair_data = pd.read_csv(PAIRS)
    pairs = pair_data.loc[pair_data.full_corr.gt(0.999), ["a", "b"]]
    parent = dict.fromkeys(set(pairs.a) | set(pairs.b))
    for name in parent:
        parent[name] = name

    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for a, b in pairs.itertuples(index=False, name=None):
        u, v = sorted((root(a), root(b)))
        parent[v] = u
    return [root(name) if name in parent else name for name in ids]


def read_scores():
    keys = ["image_id", "fold", "region", "fractured"]
    manifest = DEDUP / "retained_training_images.csv"
    cohort = pd.read_csv(manifest)[keys]
    removed = set(pd.read_csv(DEDUP / "removed_training_images.csv").image_id)
    frozen = ROOT / "results" / "splits.csv"
    train = pd.read_csv(frozen).query("split == 'train'").rename(columns={"region_group": "region"})
    assert len(cohort) == 3238 and int(cohort.fractured.sum()) == 548
    assert set(cohort.image_id) == set(train.image_id) - removed and len(removed) == 28
    assert len(cohort.merge(train[keys], on=keys, validate="one_to_one")) == len(cohort)
    svm = pd.read_csv(PHASE3, float_precision="round_trip").rename(
        columns={"y": "fractured", "score": "phase3_score"})
    paired = cohort.merge(svm[keys + ["phase3_score"]], on=keys, validate="one_to_one")
    assert len(paired) == len(cohort)
    top_scores = []
    inputs = [manifest, PHASE3, PAIRS, frozen, DEDUP / "removed_training_images.csv"]
    for fold in FOLDS:
        score_path = DEDUP_SCORES / f"fold{fold}_before_suppression.npz"
        det_path = DEDUP / f"fold{fold}_five_box_detections.csv"
        inputs.extend([score_path, det_path])
        det = pd.read_csv(det_path, float_precision="round_trip")
        top = det.loc[det.model.eq("dedup") & det["rank"].eq(0), ["image_id", "fold", "region", "score"]]
        with np.load(score_path) as archive:
            names = archive["image_id"]
            aligned = top.set_index("image_id").loc[names].score.to_numpy()
            expected = paired.loc[paired.fold.eq(fold), "image_id"]
            assert set(names) == set(top.image_id) == set(expected) and top.image_id.is_unique
            assert np.array_equal(aligned, archive["reranker_score"].max(axis=1))
        top_scores.append(top.rename(columns={"score": "top_box_score"}))
    data = paired.merge(pd.concat(top_scores, ignore_index=True), on=["image_id", "fold", "region"],
                        validate="one_to_one").sort_values(["fold", "image_id"]).reset_index(drop=True)
    assert len(data) == len(cohort) and np.isfinite(data[["phase3_score", "top_box_score"]]).all().all()
    data["near_duplicate_group"] = duplicate_groups(data.image_id)
    return data, inputs


def recall_threshold(y, score):
    positives = score[y == 1]
    index = len(positives) - math.ceil(RECALL_TARGET * len(positives))
    return float(np.partition(positives, index)[index])


def alignment(cal):
    """Put top-box scores in Phase 3 margin units using calibration data only."""
    mu_s, mu_l = cal[["phase3_score", "top_box_score"]].mean()
    sd_s, sd_l = cal[["phase3_score", "top_box_score"]].std(ddof=0)
    assert sd_s > 0 and sd_l > 0
    return float(mu_s), float(mu_l), float(sd_s / sd_l)


def score_columns(data, calibration):
    svm_mean, loc_mean, ratio = calibration
    p3 = data.phase3_score.to_numpy()
    aligned = svm_mean + ratio * (data.top_box_score.to_numpy() - loc_mean)
    return p3, aligned


def blend(p3, aligned, weight):
    return (1.0 - weight) * p3 + weight * aligned


def crossfit(data):
    """Both models exclude outer k. Tune the blend on separate score rows within k."""
    pieces, choices, search_rows = [], [], []
    for outer, group in data.groupby("fold", sort=True):
        cv = StratifiedGroupKFold(n_splits=SUBFOLDS, shuffle=True, random_state=SEED)
        for j, (fit, val) in enumerate(cv.split(group, group.fractured, group.near_duplicate_group)):
            calibration, evaluation = group.iloc[fit], group.iloc[val].copy()
            assert not set(calibration.image_id) & set(evaluation.image_id)
            assert not set(calibration.near_duplicate_group) & set(evaluation.near_duplicate_group)
            assert calibration.fractured.nunique() == evaluation.fractured.nunique() == 2
            transform = alignment(calibration)
            ca_p3, ca_loc = score_columns(calibration, transform)
            labels = calibration.fractured.to_numpy()
            grid_scores = [_fast_ap(labels, blend(ca_p3, ca_loc, w)) for w in WEIGHTS]
            best = int(np.argmax(grid_scores))
            weight = WEIGHTS[best]
            p3_threshold = recall_threshold(labels, ca_p3)
            ensemble_threshold = recall_threshold(labels, blend(ca_p3, ca_loc, weight))
            p3, aligned = score_columns(evaluation, transform)
            fused = blend(p3, aligned, weight)
            evaluation = evaluation.assign(weight_split=j, localization_weight=weight, aligned_top_box=aligned,
                                           ensemble_score=fused, phase3_threshold=p3_threshold,
                                           ensemble_threshold=ensemble_threshold,
                                           phase3_prediction=(p3 >= p3_threshold).astype(int),
                                           ensemble_prediction=(fused >= ensemble_threshold).astype(int))
            pieces.append(evaluation)
            choices.append(dict(fold=outer, weight_split=j, calibration_n=len(calibration),
                                calibration_positive=int(labels.sum()), evaluation_n=len(evaluation),
                                evaluation_positive=int(evaluation.fractured.sum()), localization_weight=weight,
                                calibration_ap_phase3=grid_scores[0], calibration_ap_ensemble=grid_scores[best],
                                phase3_mean=transform[0], localization_mean=transform[1],
                                scale_ratio=transform[2], phase3_threshold=p3_threshold,
                                ensemble_threshold=ensemble_threshold))
            search_rows.extend(dict(fold=outer, weight_split=j, localization_weight=w, calibration_ap=ap)
                               for w, ap in zip(WEIGHTS, grid_scores))
    predictions = pd.concat(pieces).sort_index()
    assert predictions.index.equals(data.index) and predictions.image_id.is_unique
    return predictions, pd.DataFrame(choices), pd.DataFrame(search_rows)


def point(y, pred):
    true_pos = int((y * pred).sum())
    false_pos = int(((1 - y) * pred).sum())
    fn = int(y.sum()) - true_pos
    tn = len(y) - int(y.sum()) - false_pos
    return dict(tp=true_pos, fp=false_pos, fn=fn, tn=tn, recall=true_pos / (true_pos + fn),
                precision=true_pos / max(1, true_pos + false_pos), specificity=tn / (tn + false_pos))


def summarize(data):
    rank_cols = (("phase3", "phase3_score"), ("localization", "top_box_score"), ("ensemble", "ensemble_score"))
    rows = []
    for fold, group in data.groupby("fold", sort=True):
        y = group.fractured.to_numpy()
        for label, score in rank_cols:
            row = dict(fold=fold, model=label, n=len(group), n_pos=int(y.sum()), **ranking_metrics(y, group[score]))
            if label != "localization":
                row.update(point(y, group[f"{label}_prediction"].to_numpy()))
            rows.append(row)
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "fold_metrics.csv", index=False, float_format="%.9f")
    summary = folds.groupby("model")[["pr_auc", "roc_auc"]].mean().add_suffix("_fold_mean")
    y = data.fractured.to_numpy()
    for label in ("phase3", "ensemble"):
        for name, value in point(y, data[f"{label}_prediction"].to_numpy()).items():
            summary.loc[label, name] = value
    summary["n"] = len(data)
    summary["n_pos"] = int(y.sum())
    summary.to_csv(TABLES / "phase3_dedup_ensemble.csv", float_format="%.9f")
    paired = fold_paired_bootstrap(y, data.ensemble_score, data.phase3_score, data.fold,
                                  n_boot=BOOTSTRAP, seed=0)
    effects = pd.DataFrame([dict(metric=m, resamples=BOOTSTRAP, diff=t[0], lo=t[1], hi=t[2],
                                 p_two_sided=t[3]) for m, t in paired.items()])
    effects.to_csv(TABLES / "phase3_dedup_ensemble_paired_ranking.csv", index=False, float_format="%.9f")

    sweep = []
    for w in WEIGHTS:
        aps = [_fast_ap(g.fractured.to_numpy(), blend(g.phase3_score.to_numpy(), g.aligned_top_box.to_numpy(), w))
               for _, g in data.groupby("fold", sort=True)]
        sweep.append(dict(localization_weight=w, mean_fold_ap=float(np.mean(aps))))
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT / "descriptive_fixed_weight_sweep.csv", index=False, float_format="%.9f")
    return summary, effects, sweep


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, inputs = read_scores()
    predictions, choices, grid = crossfit(data)
    predictions.to_csv(OUT / "out_of_fold_predictions.csv", index=False, float_format="%.12g")
    choices.to_csv(OUT / "calibration_weights.csv", index=False, float_format="%.9f")
    grid.to_csv(OUT / "calibration_weight_search.csv", index=False, float_format="%.9f")
    summary, effects, sweep = summarize(predictions)
    config = dict(n=len(data), n_positive=int(data.fractured.sum()), outer_folds=list(FOLDS), weight_subfolds=SUBFOLDS,
                  weights=list(WEIGHTS), seed=SEED, bootstrap_resamples=BOOTSTRAP, bootstrap_seed=0,
                  recall_calibration_target=RECALL_TARGET,
                  input_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (OUT / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(summary.round(6).to_string())
    print("\nPaired ranking differences (ensemble minus Phase 3)")
    print(effects.round(6).to_string(index=False))
    print("\nSelected weight counts")
    print(choices.localization_weight.value_counts().sort_index().to_string())
    print("\nBest fixed-weight points (descriptive)")
    print(sweep.nlargest(5, "mean_fold_ap").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
