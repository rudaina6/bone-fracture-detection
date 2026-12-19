"""Evaluate four localization variants on the same deduplicated five-box folds."""

import argparse
import hashlib

import numpy as np
import pandas as pd

import phase7b_ablation_train as train_run

clean = train_run.clean
from phase7b_fine_evaluate import max_at_false_positive_budget, operating_point
from phase7_windows import nms


MODELS = train_run.MODELS
BOX_COLUMNS = ["x", "y", "w", "h"]
REGIONS = ("overall", *clean.detector.REGIONS, "other")


def five_box_chunk(rows):
    detections = []
    for n, image_id, region, fold, boxes, window_type, variants in rows:
        for model, scores in zip(MODELS, variants):
            keep = nms(boxes, scores, clean.detector.NMS_IOU, clean.BOX_LIMIT)
            for rank, i in enumerate(keep):
                detections.append((n, image_id, region, fold, model, rank, float(scores[i]), *boxes[i], int(window_type[i])))
    return detections


def fold_detections(train, fold, jobs):
    file = f"fold{fold}_before_suppression.npz"
    original = train_run.PROPOSALS / "scores" / file
    config = clean.read_json(train_run.RESULTS / "run_config.json")
    assert hashlib.sha256(original.read_bytes()).hexdigest() == config["reference_score_sha256"][file]
    with np.load(original) as a, np.load(train_run.WORK / "scores" / file) as b:
        ids = np.flatnonzero(train.fold.to_numpy() == fold)
        names = a["image_id"]
        assert np.array_equal(names, train.image_id.iloc[ids].to_numpy())
        assert np.array_equal(names, b["image_id"])
        assert np.array_equal(a["proposal_index"], b["proposal_index"])
        score_arrays = (a["reranker_score"], b["no_context_score"], b["linear_score"], a["proposal_score"])
        assert all(scores.shape == (len(ids), 1000) and np.isfinite(scores).all() for scores in score_arrays)
        rows = [(int(n), name, train.region.iloc[n], fold, boxes, kinds, variant_scores)
                for n, name, boxes, kinds, variant_scores in zip(ids, names, a["boxes_xywh"], a["window_type"],
                                                                zip(*score_arrays))]
    vals = clean.detector.run_parallel(five_box_chunk, rows, jobs)
    frame = pd.DataFrame(vals, columns=["image_index", "image_id", "region", "fold", "model", "rank", "score",
                                        *BOX_COLUMNS, "window_type"])
    frame = frame.sort_values(["image_index", "model", "rank"], kind="stable").reset_index(drop=True)
    groups = frame.groupby(["image_id", "model"]).size()
    assert len(groups) == len(ids) * len(MODELS) and groups.max() == clean.BOX_LIMIT
    return frame


def fold_metrics(train, variants, truth):
    result = []
    for fold in clean.FOLDS:
        for region in REGIONS:
            keep = train.fold.eq(fold)
            if region != "overall":
                keep &= train.region.eq(region)
            for model, det in variants.items():
                es = clean.detector.EvalSet(train.image_id[keep], det, truth)
                ap = es.ap()
                result.append(dict(fold=fold, region=region, model=model, n_images=int(keep.sum()),
                                   n_boxes=int(es.n_gt.sum()), ap50=ap[0.5],
                                   ap50_95=np.mean([ap[t] for t in clean.detector.AP_IOUS])))
    return pd.DataFrame(result)


def summarize(train, variants, truth, out_dir, budget_cutoff):
    per_fold = fold_metrics(train, variants, truth)
    per_fold.to_csv(out_dir / "metrics_by_fold_region.csv", index=False, float_format="%.9f")
    group = per_fold.groupby(["region", "model"])
    summary = group[["n_images", "n_boxes"]].sum().join(
        group[["ap50", "ap50_95"]].mean().add_suffix("_fold_mean"))
    prior = pd.read_csv(train_run.TABLES / "phase7b_dedup_retrain.csv").set_index(["region", "model"])
    for variant, reference in (("full", "dedup"), ("stage1", "dedup_stage1")):
        row = summary.loc[("overall", variant)]
        expected = prior.loc[("overall", reference)]
        for key in ("n_images", "n_boxes", "ap50_fold_mean", "ap50_95_fold_mean"):
            assert abs(row[key] - expected[key]) < 1e-8, (variant, key, row[key], expected[key])
    summary.to_csv(train_run.TABLES / "phase7b_cascade_ablation.csv", float_format="%.9f")

    eval_sets = {model: clean.detector.EvalSet(train.image_id, det, truth) for model, det in variants.items()}
    budget_point = operating_point(eval_sets["full"], budget_cutoff)
    budget = budget_point["fp50"]
    assert budget == int(prior.loc[("overall", "dedup")].fp50)
    comparison = []
    for model, es in eval_sets.items():
        cutoff = max_at_false_positive_budget(es, budget)
        metrics = operating_point(es, cutoff)
        assert metrics["fp50"] <= budget
        comparison.append(dict(model=model, fp_budget=budget, cutoff=cutoff, **metrics))
    matched = pd.DataFrame(comparison)
    matched.to_csv(out_dir / "matched_false_positive_budget.csv", index=False, float_format="%.9f")
    return summary, matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    _, train, _, _ = clean.cohort()
    geometry = clean.detector.geometry_table(train_run.ROOT / "results" / "phase7")
    truth = clean.detector.gt_448(train, geometry)
    out = train_run.RESULTS
    out.mkdir(exist_ok=True)
    all_folds = []
    for fold in clean.FOLDS:
        det = fold_detections(train, fold, args.jobs)
        det.to_csv(out / f"fold{fold}_five_box_detections.csv", index=False)
        print(f"Saved four-way five-box predictions for fold {fold}", flush=True)
        all_folds.append(det)
    predictions = pd.concat(all_folds, ignore_index=True)
    variants = {model: predictions[predictions.model.eq(model)] for model in MODELS}
    cutoff = clean.read_json(clean.SAVED / "cv_summary.json")["threshold"]
    summary, matched = summarize(train, variants, truth, out, cutoff)
    if args.bootstrap:
        print(f"Paired image bootstrap ({args.bootstrap:,} resamples across all four variants)", flush=True)
        sampled = clean.cascade.boot_ap(train, truth, variants, ["overall"], args.bootstrap, 0)
        rows = [
            dict(comparison=f"full - {model}", metric=metric, resamples=args.bootstrap,
                 **clean.cascade.paired(sampled, "full", model, metric=metric))
            for model in MODELS[1:] for metric in ("ap50", "ap50_95")
        ]
        pd.DataFrame(rows).to_csv(train_run.TABLES / "phase7b_cascade_ablation_paired_ap.csv", index=False)
    print("Four-way summary:\n" + summary.loc["overall"].round(6).to_string(), flush=True)
    print("Matched false-box budget:\n" + matched.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
