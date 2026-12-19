import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REGIONS = ("hand", "leg", "hip", "shoulder")
TARGETS = (0.75, 0.80, 0.85)
MODELS = {
    "Shared": ("phase6/oof_baseline_rbfsvm.csv", "phase6/inner_baseline_rbfsvm.csv"),
    "Regional": ("phase4/oof_rbfsvm__none.csv", None),
    "Region kernel": ("phase6/oof_mtrbf_all.csv", "phase6/inner_mtrbf_all.csv"),
}
KEYS = ["image_id", "fold", "y", "region"]


def threshold(frame, score, target):
    pos = frame.loc[frame.y.eq(1), score].to_numpy()
    assert len(pos) > 0
    rank = math.ceil(target * len(pos))
    return np.partition(pos, len(pos) - rank)[len(pos) - rank]


def counts(frame, cutoff):
    selected = frame.score.ge(cutoff)
    return int(selected[frame.y.eq(1)].sum()), int(selected[frame.y.eq(0)].sum())


def matched_recall(repo, scratch, out, splits, tables):
    allowed = splits[splits.region.isin(REGIONS)]
    have_regional_refit = (scratch / "regional_inner.csv").exists()
    nested_ids = allowed
    if have_regional_refit:
        nested_ids = allowed[allowed.image_id.ne("IMG0001960.jpg")]
    cells = []
    for name, (outer_file, inner_file) in MODELS.items():
        frame = pd.read_csv(repo / "results" / outer_file, float_precision="round_trip")
        frame = frame[frame.region.isin(REGIONS)]
        assert len(frame) == len(allowed)
        assert set(map(tuple, frame[KEYS].itertuples(index=False, name=None))) == set(
            map(tuple, allowed[KEYS].itertuples(index=False, name=None))
        )
        inner_path = repo / "results" / inner_file if inner_file else scratch / "regional_inner.csv"
        inner = pd.read_csv(inner_path, float_precision="round_trip") if inner_path.exists() else None
        if name == "Regional" and have_regional_refit:
            nested_outer = pd.read_csv(scratch / "regional_outer_refit.csv", float_precision="round_trip")
        else:
            nested_outer = frame[frame.image_id.isin(nested_ids.image_id)]
        if inner is not None:
            assert set(map(tuple, nested_outer[KEYS].itertuples(index=False, name=None))) == set(
                map(tuple, nested_ids[KEYS].itertuples(index=False, name=None))
            )
        for (fold, region), g in frame.groupby(["fold", "region"]):
            cal = None
            if inner is not None:
                cal = inner[inner.outer_fold.eq(fold) & inner.region.eq(region)]
                if have_regional_refit:
                    cal = cal[cal.image_id.ne("IMG0001960.jpg")]
                expected = nested_ids[nested_ids.region.eq(region) & nested_ids.fold.ne(fold)]
                assert len(cal) == len(expected)
                assert set(map(tuple, cal[KEYS].itertuples(index=False, name=None))) == set(
                    map(tuple, expected[KEYS].itertuples(index=False, name=None))
                )
                validation = nested_outer[nested_outer.fold.eq(fold) & nested_outer.region.eq(region)]
            for target in TARGETS:
                sources = [("Matched on outer scores", g, threshold(g, "score", target))]
                if cal is not None:
                    sources.append(("Threshold selected on inner folds", validation,
                                    threshold(cal, "inner_score", target)))
                for method, evaluated, cutoff in sources:
                    tp, fp = counts(evaluated, cutoff)
                    cells.append(dict(method=method, target=target, model=name, fold=fold, region=region,
                                      positives=int(evaluated.y.sum()), negatives=int(evaluated.y.eq(0).sum()),
                                      true_positives=tp, false_positives=fp, cutoff=cutoff))
    detail = pd.DataFrame(cells)
    assert detail.query("method == 'Matched on outer scores'").groupby(
        ["target", "fold", "region"]
    ).true_positives.nunique().eq(1).all(), "ties prevented matching"
    count_cols = ["positives", "negatives", "true_positives", "false_positives"]
    group = ["method", "target", "model"]
    regional = detail.groupby(group + ["region"], as_index=False)[count_cols].sum()
    pooled = detail.groupby(group, as_index=False)[count_cols].sum().assign(region="overall")
    summary = pd.concat([pooled, regional], ignore_index=True)
    summary["recall"] = summary.true_positives / summary.positives
    summary["specificity"] = 1 - summary.false_positives / summary.negatives
    detail.to_csv(out / "matched_recall_by_fold.csv", index=False)
    summary.to_csv(tables / "training_fold_audit_matched_recall.csv", index=False, float_format="%.5f")
    cols = ["method", "target", "model", "region", "true_positives", "false_positives", "recall", "specificity"]
    print(summary.loc[summary.region.eq("overall") | summary.target.eq(0.8), cols].round(4).to_string(index=False))


def greedy_matches(det, overlaps, keep):
    used = np.zeros(overlaps.shape[1], dtype=bool)
    for row in np.argsort(-det.score.to_numpy(), kind="stable"):
        if keep[row]:
            best = np.where(used, -1.0, overlaps[row])
            index = int(best.argmax())
            if best[index] >= 0.5:
                used[index] = True
    return used


def localizer(repo, out, splits, tables):
    sys.path.insert(0, str(repo / "src"))
    import phase7_detect as detect
    import phase7_windows as windows

    phase = repo / "results" / "phase7b"
    selections = json.loads((phase / "cv_summary.json").read_text())
    variant = selections["selection"]["selected"]["variant"]
    cutoff = selections["threshold"]
    stage1 = json.loads((phase / "stage1.json").read_text())["proposal_recall_heldout"]
    geometry = detect.geometry_table(repo / "results" / "phase7")
    fold_map = splits.set_index("image_id").fold
    detections = []
    for fold in sorted(splits.fold.unique()):
        rows = pd.read_csv(phase / f"cv_fold{fold}_detections.csv", float_precision="round_trip")
        rows = rows.loc[rows.variant.eq(variant)].copy()
        assert rows.image_id.map(fold_map).eq(fold).all()
        assert rows.groupby("image_id")["rank"].agg(list).map(lambda seq: seq == list(range(len(seq)))).all()
        detections.append(rows)
    detections = pd.concat(detections, ignore_index=True)
    by_image = dict(tuple(detections.groupby("image_id")))
    train = detect.train_table()
    assert set(train.image_id) == set(splits.image_id) == set(geometry) == set(by_image)
    assert all(len(g) == detect.KEEP_PER_IMAGE for g in by_image.values())
    truth = detect.gt_448(train, geometry)
    boxes = []
    for image in train.itertuples():
        gt = truth[image.image_id]
        if not len(gt):
            continue
        det = by_image[image.image_id]
        dt = det[["x", "y", "w", "h"]].to_numpy()
        grid, _ = windows.index_boxes(windows.window_index(geometry[image.image_id]["content"]))
        eligible = windows.iou_matrix(grid, gt) >= 0.5
        reachable = eligible.any(axis=0)
        ovar = windows.iou_matrix(dt, gt)
        overlaps = ovar >= 0.5
        scores = det.score.to_numpy()
        above = scores >= cutoff
        matched = greedy_matches(det, ovar, above)
        matched_all = greedy_matches(det, ovar, np.ones(len(scores), dtype=bool))
        assert np.array_equal(matched, (matched & matched_all))
        assert int(matched.sum()) == int(detect.match_flags(dt, scores, gt, 0.5)[above].sum())
        for j, bbox in enumerate(gt):
            hit = np.flatnonzero(overlaps[:, j])
            any_suppressible = bool(
                reachable[j] and np.any(windows.iou_matrix(grid[eligible[:, j]], dt) > detect.NMS_IOU)
            )
            boxes.append(dict(image_id=image.image_id, fold=image.fold, region=image.region, box_index=j,
                              side_448=np.sqrt(bbox[2] * bbox[3]), grid_reachable=reachable[j],
                              any_grid_match_could_be_suppressed=any_suppressible,
                              any_in_saved_top10=bool(len(hit)),
                              best_saved_rank=int(hit[0]) + 1 if len(hit) else None,
                              above_cutoff_overlap=bool(np.any(overlaps[above, j])),
                              matched_top10=matched_all[j], matched_at_cutoff=matched[j]))
    detail = pd.DataFrame(boxes)
    detail["size_bin"] = pd.qcut(detail.side_448, 4, duplicates="raise").astype(str)
    assert len(detail) == stage1["overall"]["boxes"]
    assert not (detail.any_in_saved_top10 & ~detail.grid_reachable).any()
    known_proposals = {label: round(row["iou50"] * row["boxes"]) for label, row in stage1.items()}
    known_proposals["other"] = known_proposals["overall"] - sum(known_proposals[r] for r in REGIONS)
    summary = []
    for dimension, groups in [("overall", [("overall", detail)]),
                              ("region", detail.groupby("region")),
                              ("size", detail.groupby("size_bin"))]:
        for label, g in groups:
            proposed = known_proposals.get(label) if dimension != "size" else None
            reachable_missed_without_possible_suppression = int(
                (g.grid_reachable & ~g.any_in_saved_top10 & ~g.any_grid_match_could_be_suppressed).sum()
            )
            reachable_boxes = int(g.grid_reachable.sum())
            rank_only_min = (
                max(0, reachable_missed_without_possible_suppression - (reachable_boxes - proposed))
                if proposed is not None else None
            )
            summary.append(dict(dimension=dimension, group=label, n_boxes=len(g),
                                grid_reachable=reachable_boxes, in_top1000_proposals=proposed,
                                any_saved_top10=int(g.any_in_saved_top10.sum()), matches_saved_top10=int(g.matched_top10.sum()),
                                any_above_cutoff=int(g.above_cutoff_overlap.sum()),
                                matches_at_cutoff=int(g.matched_at_cutoff.sum()),
                                reachable_missed_without_possible_suppression=reachable_missed_without_possible_suppression,
                                rank_limit_losses_at_least=rank_only_min))
    stages = pd.DataFrame(summary)
    stages["in_top1000_proposals"] = stages.in_top1000_proposals.astype("Int64")
    stages["rank_limit_losses_at_least"] = stages.rank_limit_losses_at_least.astype("Int64")
    assert (stages.any_saved_top10 <= stages.grid_reachable).all()
    assert stages.dropna(subset=["in_top1000_proposals"]).eval(
        "any_saved_top10 <= in_top1000_proposals <= grid_reachable"
    ).all()
    detail.to_csv(out / "localization_by_box.csv", index=False, float_format="%.6f")
    stages.to_csv(tables / "training_fold_audit_localization_stages.csv", index=False)
    es = detect.EvalSet(splits.image_id, detections, truth)
    cv_recall = pd.read_csv(repo / "results" / "tables" / "phase7b_cv_localizer.csv").iloc[0].recall
    assert abs(es.at_threshold(cutoff)["recall"] - cv_recall) < 1e-5
    print(stages.to_string(index=False))
    for t in (cutoff, 0.95, 0.90, 0.0):
        print(f"cutoff {t:.6f}, {sum(es.score >= t)} detections, {es.at_threshold(t)}")
    print("Best overlapping saved rank counts:", detail.best_saved_rank.value_counts().sort_index().to_dict())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--tables-dir", type=Path)
    parser.add_argument("--matched-only", action="store_true")
    parser.add_argument("--refit-dir", type=Path)
    args = parser.parse_args()
    default_out = args.repo / "results" / "training_fold_audit"
    out = args.out or default_out
    refit = args.refit_dir or default_out / "refit"
    tables = args.tables_dir or args.out or args.repo / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.repo / "results" / "splits.csv").query("split == 'train'").rename(
        columns={"region_group": "region", "fractured": "y"})
    assert len(data) == 3266 and set(data.fold) == set(range(5))
    matched_recall(args.repo, refit, out, data, tables)
    if not args.matched_only:
        localizer(args.repo, out, data, tables)


if __name__ == "__main__":
    main()
