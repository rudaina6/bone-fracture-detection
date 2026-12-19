"""Replay the selected Phase 7b cascade on training folds and vary only the box cap."""

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]

import phase7_detect as detector
import phase7_windows as windows
import phase7b_cascade as cascade


RESULTS = ROOT / "results" / "phase7b_box_limits"
TABLES = ROOT / "results" / "tables"
ORIGINAL = ROOT / "results" / "phase7b"
WORK = ROOT / "features" / "phase7b_box_limits"
FOLDS = tuple(range(5))
BOX_COLUMNS = ["x", "y", "w", "h"]
BASE_LIMIT = detector.KEEP_PER_IMAGE


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_npz(path, compressed=False, **arrays):
    temporary = path.with_suffix(".partial.npz")
    saver = np.savez_compressed if compressed else np.savez
    saver(temporary, **arrays)
    os.replace(temporary, path)


def stage_one(train, patches, args):
    saved = read_json(ORIGINAL / "stage1.json")
    (args.work_dir / "proposals").mkdir(parents=True, exist_ok=True)
    models = {}
    assert saved["k_prop"] == cascade.K_PROP == 1000
    for tag, (fit_folds, score_folds) in cascade.stage1_plan(FOLDS).items():
        meta = saved["models"][tag]
        assert fit_folds == meta["train_folds"] and score_folds == list(map(int, meta["scores_folds"]))
        mask = train.fold.isin(fit_folds).to_numpy()
        x, y, folds, _ = detector.round0_set(patches, train, mask)
        assert set(folds) == set(fit_folds)
        assert int(y.sum()) == meta["n_pos"] and int((y == 0).sum()) == meta["n_neg"]
        c = meta["C"]
        w, b = detector.fit_linear(x, y, c, args.seed)
        model = dict(folds=fit_folds, C=c, w=w, b=b)
        models[tag] = model
        path = cascade.prop_path(args, tag)
        if not path.exists():
            pred = cascade.make_proposals(train, model, score_folds, args)
            assert len(pred["n"]) == meta["n_images"]
            write_npz(path, **pred)
            print(f"Stage 1 {tag}: scored {len(pred['n'])} images", flush=True)
        else:
            print(f"Stage 1 {tag}: reusing cached proposals", flush=True)
    write_npz(args.work_dir / "stage1_models.npz", models=np.array(models, dtype=object))
    replayed = cascade.proposal_recall_table(train, args)
    original = saved["proposal_recall_heldout"]
    write_json(args.out_dir / "proposal_reproduction.json", {"original": original, "replayed": replayed})
    if any(
        replayed[group]["boxes"] != original[group]["boxes"]
        or abs(replayed[group]["iou50"] - original[group]["iou50"]) > 1e-12
        for group in original
    ):
        raise ValueError("Replay failed the original top-1,000 proposal recall gate at IoU 0.5")
    return models


def score_chunk(rows, cache_dir, model):
    scored = []
    with threadpool_limits(1, user_api="openmp"):
        for row in rows:
            item = cascade._heldout_chunk([row], cache_dir)[0]
            boxes = item["B"].astype(np.uint16)
            assert np.array_equal(boxes, item["B"])
            scored.append((item["n"], boxes, item["Tt"], cascade.predict(model, item["X"])))
    return scored


def stage_two(train, patches, models, args, folds=FOLDS, scores_dir=WORK / "scores"):
    scores_dir.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        path = scores_dir / f"fold{fold}_before_suppression.npz"
        if path.exists():
            print(f"Fold {fold}: reusing pre-suppression scores", flush=True)
            continue
        meta = read_json(ORIGINAL / f"cv_fold{fold}.json")
        cfg = meta["models"]["hgb-wc"]["cfg"]
        started = time.monotonic()
        sets = cascade.stage2_sets(train, patches, args, fold, models, want_val=False)
        cascade.check_sets(sets, train, fold)
        for key in ("n_pos", "n_neg", "n_train_images"):
            assert sets["provenance"][key] == meta["provenance"][key], (fold, key, sets["provenance"][key], meta["provenance"][key])
        assert list(map(int, sets["provenance"]["train_folds"])) == list(map(int, meta["provenance"]["train_folds"]))
        model = cascade.fit_fixed("hgb", "wc", cfg, sets, args, want_oof=False)["model"]
        del sets
        print(f"Fold {fold}: fixed H-wc model fit in {time.monotonic() - started:.0f}s", flush=True)
        props = cascade.load_props(args, cascade.tag_outer(fold))
        ids = props["n"]
        assert np.array_equal(ids, np.flatnonzero(train.fold.to_numpy() == fold))
        rows = [(int(n), train.image_id.iloc[n], props["prop"][i], props["s1"][i]) for i, n in enumerate(ids)]
        scored = sorted(detector.run_parallel(score_chunk, rows, args.n_jobs, args.cache_dir, model))
        assert np.array_equal(ids, [row[0] for row in scored])
        scores = np.stack([row[3] for row in scored])
        assert scores.shape == (len(ids), cascade.K_PROP) and np.isfinite(scores).all()
        write_npz(path, compressed=True, image_id=train.image_id.iloc[ids].to_numpy(dtype=str),
                  image_index=ids, boxes_xywh=np.stack([row[1] for row in scored]),
                  window_type=np.stack([row[2] for row in scored]), proposal_index=props["prop"],
                  proposal_score=props["s1"], reranker_score=scores)
        print(f"Fold {fold}: saved {scores.size:,} scores before suppression in "
              f"{time.monotonic() - started:.0f}s", flush=True)


def evaluate_chunk(rows, max_limit, cutoff):
    out = []
    for image_id, region, boxes, window_type, scores, gt in rows:
        keep = windows.nms(boxes, scores, detector.NMS_IOU, max_limit)
        kept_boxes = boxes[keep]
        kept_scores = scores[keep]
        flags = np.column_stack([
            detector.match_flags(kept_boxes, kept_scores, gt, iou) for iou in detector.AP_IOUS
        ])
        overlaps = windows.iou_matrix(boxes, gt) >= 0.5
        before = (overlaps & (scores >= cutoff)[:, None]).any(axis=0)
        out.append((image_id, region, len(gt), kept_boxes, kept_scores, window_type[keep], flags,
                    int(overlaps.any(axis=0).sum()), int(before.sum())))
    return out


def fold_reproduction(fold, rows):
    saved = pd.read_csv(ORIGINAL / f"cv_fold{fold}_detections.csv", float_precision="round_trip")
    saved = saved[saved.variant.eq("H-wc")].set_index(["image_id", "rank"]).sort_index()
    replayed = []
    for image_id, _, _, boxes, scores, window_types, *_ in rows:
        for rank, (box, score, kind) in enumerate(zip(boxes[:BASE_LIMIT], scores, window_types)):
            replayed.append((image_id, rank, *box, score, kind))
    actual = pd.DataFrame(replayed, columns=["image_id", "rank", *BOX_COLUMNS, "score", "wtype"])
    actual = actual.set_index(["image_id", "rank"]).sort_index()
    assert actual.index.equals(saved.index), "Expected matching 10-box baseline image/rank keys"
    keys = BOX_COLUMNS + ["wtype"]
    same_box = (actual[keys] == saved[keys]).all(axis=1)
    diff = (actual.score - saved.score).abs()
    return dict(fold=fold, boxes=len(actual), same_box=int(same_box.sum()),
                exact_score_and_box=int((same_box & diff.eq(0)).sum()),
                max_abs_score_diff_on_same_boxes=float(diff[same_box].max()))


def point_metrics(rows, limit, cutoff):
    n_boxes = sum(row[2] for row in rows)
    scores = np.concatenate([row[4][:limit] for row in rows])
    flags = np.concatenate([row[6][:limit] for row in rows])
    chosen = scores >= cutoff
    tp = int(flags[chosen, 0].sum())
    fp = int(chosen.sum() - tp)
    ap = [detector.average_precision(scores, flags[:, k], n_boxes) for k in range(flags.shape[1])]
    return dict(n_images=len(rows), n_boxes=n_boxes, ap50=ap[0], ap50_95=np.mean(ap),
                tp50=tp, fp50=fp, det_count=int(chosen.sum()), recall50=tp / n_boxes,
                precision50=tp / max(1, tp + fp), fp_per_image=fp / len(rows),
                max_matches50=int(flags[:, 0].sum()))


def proposal_baseline_chunk(rows):
    out = []
    for boxes, scores, saved_boxes, saved_scores in rows:
        keep = windows.nms(boxes, scores, detector.NMS_IOU, BASE_LIMIT)
        common = min(len(keep), len(saved_scores))
        keep = keep[:common]
        same = (boxes[keep] == saved_boxes[:common]).all(axis=1)
        diffs = np.abs(scores[keep][same] - saved_scores[:common][same])
        out.append((int(same.sum()), len(saved_scores), float(diffs.max(initial=0))))
    return out


def verify_proposals(fold, data, jobs):
    baseline = pd.read_csv(ROOT / "results" / "phase7" / f"cv_fold{fold}_detections.csv",
                           float_precision="round_trip")
    baseline = baseline[baseline["round"].eq(0)].sort_values(["image_id", "rank"])
    images = dict(tuple(baseline.groupby("image_id", sort=False)))
    rows = [(boxes, scores, images[image_id][BOX_COLUMNS].to_numpy(), images[image_id].score.to_numpy())
            for image_id, boxes, scores in zip(data["image_id"], data["boxes_xywh"], data["proposal_score"])]
    stats = detector.run_parallel(proposal_baseline_chunk, rows, jobs)
    return dict(fold=fold, same_box=sum(row[0] for row in stats), boxes=sum(row[1] for row in stats),
                max_abs_score_diff_on_same_boxes=max(row[2] for row in stats))


def evaluate(train, jobs, limits, out_dir):
    info = read_json(ORIGINAL / "cv_summary.json")
    assert info["selection"]["selected"]["variant"] == "H-wc"
    cutoff = info["threshold"]
    geometry = detector.geometry_table(ROOT / "results" / "phase7")
    truth = detector.gt_448(train, geometry)
    all_metrics, reproduction, proposal_reproduction, before = [], [], [], []
    for fold in FOLDS:
        path = WORK / "scores" / f"fold{fold}_before_suppression.npz"
        with np.load(path) as data:
            ids = data["image_id"]
            assert np.array_equal(ids, train.image_id[train.fold.eq(fold)].to_numpy())
            rows = [(image_id, train.region.iloc[int(i)], boxes, kind, scores, truth[image_id])
                    for image_id, i, boxes, kind, scores in zip(
                        ids, data["image_index"], data["boxes_xywh"], data["window_type"], data["reranker_score"]
                    )]
            proposal_reproduction.append(verify_proposals(fold, data, jobs))
        order = {image_id: pos for pos, image_id in enumerate(ids)}
        kept = sorted(detector.run_parallel(evaluate_chunk, rows, jobs, max(limits), cutoff),
                      key=lambda row: order[row[0]])
        reproduction.append(fold_reproduction(fold, kept))
        for group in ("overall", *detector.REGIONS, "other"):
            selected = kept if group == "overall" else [row for row in kept if row[1] == group]
            before.append(dict(fold=fold, region=group, n_boxes=sum(row[2] for row in selected),
                               in_proposals=sum(row[7] for row in selected), above_cutoff=sum(row[8] for row in selected)))
            for limit in limits:
                all_metrics.append(dict(fold=fold, region=group, box_limit=limit, **point_metrics(selected, limit, cutoff)))
        print(f"Fold {fold}: evaluated limits {limits}; baseline check {reproduction[-1]}", flush=True)
    replay = pd.DataFrame(reproduction)
    replay.to_csv(out_dir / "baseline_reproduction.csv", index=False)
    pd.DataFrame(proposal_reproduction).to_csv(out_dir / "proposal_baseline_10_box_check.csv", index=False)
    matches_archived = bool((replay.same_box == replay.boxes).all() and
                            replay.max_abs_score_diff_on_same_boxes.max() <= 1e-9)
    frame = pd.DataFrame(all_metrics)
    frame.to_csv(out_dir / "metrics_by_fold_and_region.csv", index=False, float_format="%.9f")
    pre = pd.DataFrame(before)
    pre.to_csv(out_dir / "before_suppression_by_fold_and_region.csv", index=False)
    sum_columns = ["n_images", "n_boxes", "tp50", "fp50", "det_count", "max_matches50"]
    key = ["region", "box_limit"]
    grouped = frame.groupby(key)
    summary = grouped[sum_columns].sum().join(grouped[["ap50", "ap50_95"]].mean().add_suffix("_fold_mean"))
    summary["recall50"] = summary.tp50 / summary.n_boxes
    summary["precision50"] = summary.tp50 / summary.det_count.clip(lower=1)
    summary["fp_per_image"] = summary.fp50 / summary.n_images
    summary["max_recall50_without_cutoff"] = summary.max_matches50 / summary.n_boxes
    summary = summary.reset_index()
    baseline = summary.query("region == 'overall' and box_limit == @BASE_LIMIT").iloc[0]
    old = pd.read_csv(ROOT / "results" / "tables" / "phase7b_cv_localizer.csv").iloc[0]
    frozen = dict(ap50_fold_mean=float(old["H-wc_ap50"]), recall50=float(old.recall),
                  precision50=float(old.precision))
    current = {key: float(baseline[key]) for key in frozen}
    write_json(out_dir / "baseline_comparison.json", {
        "archived_and_replayed_match": matches_archived, "archived": frozen, "replayed": current,
    })
    if matches_archived:
        assert all(abs(current[key] - frozen[key]) < 1e-5 for key in frozen)
    else:
        print("The replay differs from the archived reranker on some folds. "
              "All limits use the same replay scores.", flush=True)
    summary.to_csv(TABLES / "phase7b_box_limits.csv", index=False, float_format="%.9f")
    pre_summary = pre.groupby("region", as_index=False)[["n_boxes", "in_proposals", "above_cutoff"]].sum()
    pre_summary.to_csv(out_dir / "before_suppression_summary.csv", index=False)
    print(summary.query("region == 'overall'").round(5).to_string(index=False), flush=True)
    print("Before suppression:", pre_summary.round(5).to_string(index=False), sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--box-limits", type=int, nargs="+", default=[1, 5, 10, 15, 20, 30, 50, 100])
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--replay-folds-only", type=int, nargs="+", choices=FOLDS)
    parser.add_argument("--fit-threads", type=int, default=None)
    cli = parser.parse_args()
    limits = sorted(set(cli.box_limits + [BASE_LIMIT]))
    if min(limits) <= 0 or max(limits) > cascade.K_PROP:
        parser.error(f"box limits must be in 1..{cascade.K_PROP}")
    out_dir = RESULTS
    out_dir.mkdir(exist_ok=True)
    args = SimpleNamespace(cache_dir=WORK / "cache", work_dir=WORK, out_dir=out_dir,
                           n_jobs=cli.jobs, seed=42, no_log=True)
    train = detector.train_table()
    assert len(train) == 3266 and set(train.fold) == set(FOLDS)
    cascade.configure_threads(cli.jobs)
    if cli.fit_threads is not None:
        cascade.HGB_THREADS = cli.fit_threads
    cascade.keep_awake()
    if cli.replay_folds_only:
        patches = detector.load_round0(args.cache_dir, train)
        models = cascade.load_stage1(args)
        diagnostic_scores = WORK / f"diagnostic_fit_threads_{cascade.HGB_THREADS}"
        stage_two(train, patches, models, args, folds=cli.replay_folds_only, scores_dir=diagnostic_scores)
        return
    if not cli.evaluate_only:
        if not (args.cache_dir / "round0.npz").exists():
            detector.build_patches(train, args)
        patches = detector.load_round0(args.cache_dir, train)
        models = stage_one(train, patches, args)
        stage_two(train, patches, models, args)
    evaluate(train, cli.jobs, limits, out_dir)


if __name__ == "__main__":
    main()
