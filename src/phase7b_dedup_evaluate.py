"""Compare the two five-box cascades on exactly the same retained training images."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import phase7b_dedup_train as run

from phase7b_fine_evaluate import max_at_false_positive_budget, operating_point


CASCADE_MODELS = ("all_images", "dedup")
ALL_MODELS = (*CASCADE_MODELS, "dedup_stage1")
REGIONS = ("overall", *run.detector.REGIONS, "other")
COORDS = ["x", "y", "w", "h"]


def kept_chunk(rows):
    from phase7_windows import nms

    det = []
    for n, im, region, fold, variants in rows:
        for model, (boxes, kinds, scores) in zip(ALL_MODELS, variants):
            keep = nms(boxes, scores, run.detector.NMS_IOU, run.BOX_LIMIT)
            for rank, q in enumerate(keep):
                det.append((n, im, region, fold, model, rank, float(scores[q]), *boxes[q], int(kinds[q])))
    return det


def fold_detections(original, train, fold, jobs):
    file = f"fold{fold}_before_suppression.npz"
    all_path = run.BASE_CACHE / "scores" / file
    reduced_path = run.WORK / "scores" / file
    locked = run.read_json(run.RESULTS / "run_config.json")["baseline_score_sha256"]
    assert hashlib.sha256(all_path.read_bytes()).hexdigest() == locked[file]
    with np.load(all_path) as old, np.load(reduced_path) as clean:
        ids = np.flatnonzero(train.fold.to_numpy() == fold)
        names = train.image_id.iloc[ids].to_numpy()
        assert np.array_equal(clean["image_id"], names)
        assert np.array_equal(old["image_id"], original.image_id[original.fold.eq(fold)].to_numpy())
        indices = pd.Index(old["image_id"]).get_indexer(names)
        assert (indices >= 0).all()
        a = tuple(old[key][indices] for key in ("boxes_xywh", "window_type", "reranker_score"))
        b = tuple(clean[key] for key in ("boxes_xywh", "window_type", "reranker_score"))
        c = (b[0], b[1], clean["proposal_score"])
        batch = [(int(n), im, train.region.iloc[n], fold, (x, y, z))
                 for n, im, x, y, z in zip(ids, names, zip(*a), zip(*b), zip(*c))]
    kept = run.detector.run_parallel(kept_chunk, batch, jobs)
    det = pd.DataFrame(kept, columns=["image_index", "image_id", "region", "fold", "model", "rank", "score",
                                      *COORDS, "window_type"])
    det = det.sort_values(["image_index", "model", "rank"], kind="stable").reset_index(drop=True)
    sizes = det.groupby(["image_id", "model"]).size()
    assert len(sizes) == len(ids) * len(ALL_MODELS) and sizes.max() == run.BOX_LIMIT
    return det


def proposal_recall(original, train):
    retained = set(train.image_id)
    details = []
    for fold in run.FOLDS:
        old = (run.BASE_CACHE, original, "all_images")
        clean = (run.WORK, train, "dedup")
        for cache, dataset, model in (old, clean):
            with np.load(cache / "proposals" / f"not{fold}.npz") as p:
                ids = dataset.image_id.iloc[p["box_n"]].to_numpy()
                mask = np.array([im in retained for im in ids], dtype=bool)
                covered = p["box_iou"][mask] >= 0.5
                regions = dataset.region.iloc[p["box_n"][mask]].to_numpy()
                for region in REGIONS:
                    which = np.ones(len(covered), bool) if region == "overall" else regions == region
                    details.append(dict(fold=fold, region=region, model=model, n_boxes=int(which.sum()),
                                        n_covered=int(covered[which].sum())))
    detail = pd.DataFrame(details)
    assert detail.groupby(["fold", "region"]).n_boxes.nunique().eq(1).all()
    return detail


def point_results(train, dets, truth, cutoff):
    rows = []
    for fold in run.FOLDS:
        for region in REGIONS:
            select = train.fold.eq(fold)
            if region != "overall":
                select &= train.region.eq(region)
            for model, det in dets.items():
                es = run.detector.EvalSet(train.image_id[select], det, truth)
                ap = es.ap()
                out = dict(fold=fold, region=region, model=model, n_images=int(select.sum()),
                           n_boxes=int(es.n_gt.sum()), ap50=ap[0.5],
                           ap50_95=float(np.mean([ap[iou] for iou in run.detector.AP_IOUS])))
                if model in CASCADE_MODELS:
                    if out["n_boxes"]:
                        out.update(operating_point(es, cutoff))
                    else:
                        out.update(tp50=0, fp50=int((es.score >= cutoff).sum()))
                rows.append(out)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    original, train, _, _ = run.cohort()
    cutoff = run.read_json(run.SAVED / "cv_summary.json")["threshold"]
    out = run.RESULTS
    out.mkdir(exist_ok=True)
    geometry = run.detector.geometry_table(run.ROOT / "results" / "phase7")
    truth = run.detector.gt_448(train, geometry)
    assert sum(map(len, truth.values())) == run.read_json(run.RESULTS / "cohort_summary.json")["retained_boxes"]
    parts = []
    for fold in run.FOLDS:
        det = fold_detections(original, train, fold, args.jobs)
        det.to_csv(out / f"fold{fold}_five_box_detections.csv", index=False)
        parts.append(det)
        print(f"Saved paired five-box outputs from fold {fold}", flush=True)
    all_det = pd.concat(parts, ignore_index=True)
    dets = {model: all_det[all_det.model.eq(model)] for model in ALL_MODELS}
    points = point_results(train, dets, truth, cutoff)
    points.to_csv(out / "five_box_metrics_by_fold_region.csv", index=False, float_format="%.9f")
    groups = points.groupby(["region", "model"])
    summary = groups[["n_images", "n_boxes"]].sum().join(groups[["ap50", "ap50_95"]].mean().add_suffix("_fold_mean"))
    summary = summary.join(groups[["tp50", "fp50"]].sum(min_count=1))
    summary["recall50"] = summary.tp50 / summary.n_boxes.replace(0, np.nan)
    summary["precision50"] = summary.tp50 / (summary.tp50 + summary.fp50).clip(lower=1)
    summary["fp_per_image"] = summary.fp50 / summary.n_images
    summary.to_csv(run.TABLES / "phase7b_dedup_retrain.csv", float_format="%.9f")
    budget = int(summary.loc[("overall", "all_images"), "fp50"])
    threshold = []
    for model in CASCADE_MODELS:
        es = run.detector.EvalSet(train.image_id, dets[model], truth)
        fp_cutoff = max_at_false_positive_budget(es, budget)
        metrics = operating_point(es, fp_cutoff)
        assert metrics["fp50"] <= budget
        threshold.append(dict(model=model, fp_budget=budget, cutoff=fp_cutoff, **metrics))
    equal_fp = pd.DataFrame(threshold)
    equal_fp.to_csv(out / "matched_false_positive_budget.csv", index=False, float_format="%.9f")
    proposal = proposal_recall(original, train)
    proposal.to_csv(out / "proposal_recall_by_fold_region.csv", index=False)
    proposal_summary = proposal.groupby(["region", "model"], as_index=False)[["n_boxes", "n_covered"]].sum()
    proposal_summary["proposal_recall50"] = proposal_summary.n_covered / proposal_summary.n_boxes
    proposal_summary.to_csv(out / "proposal_recall_summary.csv", index=False, float_format="%.9f")
    if args.bootstrap:
        print(f"Paired image bootstrap on matched cohort ({args.bootstrap:,} resamples)", flush=True)
        draws = run.cascade.boot_ap(train, truth, dets, ["overall"], args.bootstrap, 0)
        comparisons = [dict(compare=f"{a} - {b}", metric=metric, resamples=args.bootstrap,
                            **run.cascade.paired(draws, a, b, metric=metric))
                       for a, b in (("dedup", "all_images"), ("dedup", "dedup_stage1"))
                       for metric in ("ap50", "ap50_95")]
        pd.DataFrame(comparisons).to_csv(run.TABLES / "phase7b_dedup_retrain_paired_ap.csv", index=False)
    print("Paired cohort results:\n" + summary.loc["overall"].round(6).to_string(), flush=True)
    print("Matched false-positive budget:\n" + equal_fp.round(6).to_string(index=False), flush=True)
    print("Proposal recall:\n" + proposal_summary.query("region == 'overall'").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
