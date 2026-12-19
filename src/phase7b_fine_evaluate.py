"""Compare the saved baseline and finer reranker at five boxes per training image."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import phase7b_fine_common as common


MODELS = ("baseline", "fine")
COORDS = ["x", "y", "w", "h"]
GROUPS = ("overall", *common.detector.REGIONS, "other")


def evaluate_chunk(rows):
    out = []
    for n, image_id, region, fold, boxes, kinds, baseline, fine in rows:
        for model, scores in zip(MODELS, (baseline, fine)):
            keep = common.windows.nms(boxes, scores, common.detector.NMS_IOU, common.BOX_LIMIT)
            for rank, q in enumerate(keep):
                out.append((n, image_id, region, fold, model, rank, float(scores[q]), *boxes[q], int(kinds[q])))
    return out


def fold_detections(train, fold, jobs):
    name = f"fold{fold}_before_suppression.npz"
    path = common.REPLAY_SCORES / name
    common.check_proposals(path, train, fold)
    with np.load(path) as a, np.load(common.WORK / "scores" / name) as b:
        assert np.array_equal(a["image_id"], b["image_id"])
        assert np.array_equal(a["proposal_index"], b["proposal_index"])
        ids = a["image_index"]
        assert np.array_equal(ids, np.flatnonzero(train.fold.to_numpy() == fold))
        assert np.isfinite(b["reranker_score"]).all() and a["reranker_score"].shape == b["reranker_score"].shape
        rows = [(int(n), im, train.region.iloc[int(n)], fold, boxes, kinds, baseline, fine)
                for n, im, boxes, kinds, baseline, fine in zip(ids, a["image_id"], a["boxes_xywh"],
                                                              a["window_type"], a["reranker_score"], b["reranker_score"])]
    kept = common.detector.run_parallel(evaluate_chunk, rows, jobs)
    det = pd.DataFrame(kept, columns=["image_index", "image_id", "region", "fold", "model", "rank", "score",
                                      *COORDS, "window_type"])
    det = det.sort_values(["image_index", "model", "rank"], kind="stable").reset_index(drop=True)
    counts = det.groupby(["image_id", "model"]).size()
    assert len(counts) == len(ids) * len(MODELS) and counts.max() <= common.BOX_LIMIT
    return det


def operating_point(es, cutoff):
    selected = es.score >= cutoff
    true = int(es.flags[selected, common.detector.EVAL_IOUS.index(0.5)].sum())
    false = int(selected.sum() - true)
    return dict(tp50=true, fp50=false, recall50=true / es.n_gt.sum(),
                precision50=true / max(1, true + false), fp_per_image=false / len(es.images))


def max_at_false_positive_budget(es, budget):
    tp = es.flags[:, common.detector.EVAL_IOUS.index(0.5)].astype(int)
    false = np.cumsum(1 - tp)
    cut_indices = np.r_[np.flatnonzero(np.diff(es.score) != 0), len(es.score) - 1]
    available = cut_indices[false[cut_indices] <= budget]
    if not len(available):
        return float(np.nextafter(es.score[0], np.inf))
    return float(es.score[available[-1]])


def per_box_results(train, field, truth, cutoff, matched_cutoffs):
    """Recover the matched annotation identity by the repository's greedy IoU rule."""
    rows = []
    for model in MODELS:
        selected = field[field.model.eq(model)]
        by_image = dict(tuple(selected.groupby("image_id", sort=False)))
        for item in train.itertuples():
            gt = truth[item.image_id]
            if not len(gt):
                continue
            det = by_image[item.image_id].sort_values("score", ascending=False, kind="stable")
            overlaps = common.windows.iou_matrix(det[COORDS].to_numpy(), gt)
            scores = np.full(len(gt), -np.inf)
            available = np.ones(len(gt), dtype=bool)
            for d, score in enumerate(det.score):
                candidates = np.where(available, overlaps[d], -1)
                k = int(candidates.argmax())
                if candidates[k] >= 0.5:
                    scores[k], available[k] = score, False
            for i, box in enumerate(gt):
                rows.append((item.image_id, item.region, item.fold, model, i, float(np.sqrt(box[2] * box[3])),
                             bool(np.isfinite(scores[i])), bool(scores[i] >= cutoff),
                             bool(scores[i] >= matched_cutoffs[model])))
    detail = pd.DataFrame(rows, columns=["image_id", "region", "fold", "model", "box_index", "side_448",
                                         "matched_without_cutoff", "matched_original_cutoff", "matched_fp_budget"])
    detail["size_quartile"] = pd.qcut(detail.side_448, 4, labels=False) + 1
    return detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    detector, cascade = common.detector, common.cascade
    train = common.training_table()
    truth = detector.gt_448(train, detector.geometry_table(common.ROOT / "results" / "phase7"))
    cutoff = json.loads((common.ARCHIVED / "cv_summary.json").read_text())["threshold"]
    out = common.RESULTS
    out.mkdir(exist_ok=True)
    parts = []
    for fold in common.FOLDS:
        part = fold_detections(train, fold, args.jobs)
        part.to_csv(out / f"fold{fold}_five_box_detections.csv", index=False)
        parts.append(part)
        print(f"Applied fixed NMS and five-box limit to fold {fold}", flush=True)
    all_det = pd.concat(parts, ignore_index=True)
    dets = {model: all_det[all_det.model.eq(model)] for model in MODELS}
    fold_rows = []
    for fold in common.FOLDS:
        for group in GROUPS:
            images = train[train.fold.eq(fold)]
            if group != "overall":
                images = images[images.region.eq(group)]
            for model, det in dets.items():
                es = detector.EvalSet(images.image_id, det, truth)
                scores = es.ap()
                fold_rows.append(dict(fold=fold, region=group, model=model, n_images=len(images),
                                      n_boxes=int(es.n_gt.sum()), ap50=scores[0.5],
                                      ap50_95=float(np.mean([scores[iou] for iou in detector.AP_IOUS])),
                                      **operating_point(es, cutoff)))
    frame = pd.DataFrame(fold_rows)
    frame.to_csv(out / "five_box_metrics_by_fold_region.csv", index=False, float_format="%.9f")
    group = frame.groupby(["region", "model"])
    summary = group[["n_images", "n_boxes", "tp50", "fp50"]].sum()
    summary = summary.join(group[["ap50", "ap50_95"]].mean().add_suffix("_fold_mean"))
    summary["recall50"] = summary.tp50 / summary.n_boxes
    summary["precision50"] = summary.tp50 / (summary.tp50 + summary.fp50).clip(lower=1)
    summary["fp_per_image"] = summary.fp50 / summary.n_images
    baseline = summary.loc[("overall", "baseline")]
    box_limits = pd.read_csv(common.TABLES / "phase7b_box_limits.csv")
    prior = box_limits.query("region == 'overall' and box_limit == 5").iloc[0]
    assert int(baseline.tp50) == int(prior.tp50) and int(baseline.fp50) == int(prior.fp50)
    assert abs(float(baseline.ap50_fold_mean) - float(prior.ap50_fold_mean)) < 1e-8
    summary.to_csv(common.TABLES / "phase7b_fine_reranker.csv", float_format="%.9f")
    equal_fp = []
    matched_cutoffs = {}
    budget = int(baseline.fp50)
    for model, det in dets.items():
        es = detector.EvalSet(train.image_id, det, truth)
        matched_cutoffs[model] = max_at_false_positive_budget(es, budget)
        meters = operating_point(es, matched_cutoffs[model])
        assert meters["fp50"] <= budget
        equal_fp.append(dict(model=model, cutoff=matched_cutoffs[model], fp_budget=budget, **meters))
    pd.DataFrame(equal_fp).to_csv(out / "matched_false_positive_budget.csv", index=False, float_format="%.9f")
    detail = per_box_results(train, all_det, truth, cutoff, matched_cutoffs)
    detail.to_csv(out / "per_box_matches.csv", index=False, float_format="%.6f")
    size = detail.groupby(["size_quartile", "model"]).agg(
        n_boxes=("box_index", "size"), min_side_448=("side_448", "min"), max_side_448=("side_448", "max"),
        matches_no_cutoff=("matched_without_cutoff", "sum"), matches_original_cutoff=("matched_original_cutoff", "sum"),
        matches_fp_budget=("matched_fp_budget", "sum"),
    )
    size.to_csv(out / "size_quartiles.csv", float_format="%.6f")
    if args.bootstrap:
        print(f"Paired bootstrap across training-fold images ({args.bootstrap:,} resamples)", flush=True)
        samples = cascade.boot_ap(train, truth, dets, ["overall"], args.bootstrap, 0)
        pd.DataFrame([dict(metric=metric, n_boot=args.bootstrap, **cascade.paired(samples, "fine", "baseline",
                                                                                 metric=metric))
                      for metric in ("ap50", "ap50_95")]).to_csv(common.TABLES / "phase7b_fine_reranker_paired_ap.csv", index=False)
    print("Overall summary:\n" + summary.loc["overall"].round(6).to_string(), flush=True)
    print("Matched false-positive budget:\n" + pd.DataFrame(equal_fp).round(6).to_string(index=False), flush=True)
    print("Fracture size quartiles:\n" + size.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
