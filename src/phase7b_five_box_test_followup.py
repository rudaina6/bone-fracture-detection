"""One locked follow-up on the previously used test set, replaying Phase 7b at cap five."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import phase7_detect as detector
import phase7_windows as windows
from paths import REPO_ROOT


OUT = REPO_ROOT / "results" / "phase7b_five_box_test_followup"
TABLES = REPO_ROOT / "results" / "tables"
ARCHIVE = REPO_ROOT / "results" / "phase7b"
MASTER = REPO_ROOT / "data" / "master.csv"
SPLITS = REPO_ROOT / "results" / "splits.csv"
ARCHIVE_LOCK = ARCHIVE / "TEST_EVALUATED.json"
ARCHIVE_BOXES = ARCHIVE / "test_detections.csv"
DUPLICATES = ARCHIVE / "test_train_duplicates.json"
ARCHIVE_TABLES = {
    "all": TABLES / "phase7b_test_localizer.csv",
    "without_known_near_duplicates": TABLES / "phase7b_test_localizer_dedup.csv",
}
PROTOCOL = OUT / "PROTOCOL.json"
LOCK = OUT / "TEST_EVALUATED.json"
INPUTS = (Path(__file__).resolve(), ARCHIVE_LOCK, ARCHIVE_BOXES, DUPLICATES, MASTER, SPLITS, *ARCHIVE_TABLES.values())
FROZEN_MODEL = {
    "variant": "H-wc",
    "cfg": {"max_leaf_nodes": 63, "min_samples_leaf": 20},
    "calibration": None,
    "stage1_C": 0.1,
    "threshold": 0.9694119744214414,
    "k_prop": 1000,
    "neg_ratio": 10,
    "nms_iou": 0.3,
    "keep_per_image": 10,
}
FOLLOW_UP_CAP = 5
RESAMPLES = 2000
SEED = 0
GROUPS = ("overall", *detector.REGIONS)
COMPARABLE = ("ap50", "ap50_95", "recall", "precision", "f1", "recall_iou30")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def locked_settings():
    prior = read_json(ARCHIVE_LOCK)
    for name, expected in FROZEN_MODEL.items():
        if prior[name] != expected:
            raise ValueError(f"Archived Phase 7b setting {name} changed")
    return {
        "label": "post-hoc follow-up on the previously used FracAtlas test set",
        "method": "Exact prefix of archived greedy-NMS detections. No retraining or new model inference.",
        "archived_model": FROZEN_MODEL,
        "followup_keep_per_image": FOLLOW_UP_CAP,
        "cohorts": list(ARCHIVE_TABLES),
        "groups": list(GROUPS),
        "primary_metric": "AP@50 for cap five and paired difference from archived cap ten",
        "secondary_metrics": [*COMPARABLE[1:], "true_boxes", "false_boxes", "false_boxes_per_image"],
        "bootstrap": {"method": "paired image resampling within each displayed group and cohort",
                      "resamples": RESAMPLES, "seed": SEED, "confidence": 0.95},
        "input_sha256": {str(path.relative_to(REPO_ROOT)): digest(path) for path in INPUTS},
    }


def write_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(PROTOCOL, {**locked_settings(), "frozen_at_utc": now()})
    print(f"Frozen protocol saved to {PROTOCOL}", flush=True)


def map_geometry(height, width):
    """Phase 7 scale and offsets, using the annotation-frame dimensions."""
    scale = windows.MID / max(height, width)
    scaled_h, scaled_w = round(height * scale), round(width * scale)
    side = max(scaled_h, scaled_w)
    resize = windows.SIZE / side
    return dict(scale=scale * resize, off_x=((side - scaled_w) // 2) * resize,
                off_y=((side - scaled_h) // 2) * resize)


def test_inputs():
    master = pd.read_csv(MASTER)
    membership = pd.read_csv(SPLITS)
    test_ids = membership.loc[membership.split.eq("test"), ["image_id"]]
    data = master.merge(test_ids, on="image_id", validate="one_to_one")
    assert len(data) == 817 and data.image_id.is_unique
    truth = {
        r.image_id: windows.map_boxes(json.loads(r.boxes_xywh), map_geometry(r.height, r.width))
        for r in data.itertuples()
    }
    assert sum(map(len, truth.values())) == 176
    archived = pd.read_csv(ARCHIVE_BOXES, float_precision="round_trip")
    assert set(archived.image_id) == set(data.image_id)
    for _, frame in archived.groupby("image_id", sort=False):
        assert len(frame) <= FROZEN_MODEL["keep_per_image"]
        assert np.array_equal(frame["rank"], np.arange(len(frame)))
        assert frame.score.is_monotonic_decreasing
    prior_scan = read_json(DUPLICATES)
    dup_ids = set(prior_scan["test_images_with_duplicate"])
    assert len(dup_ids) == 26 and dup_ids.issubset(data.image_id)
    cohorts = {"all": data, "without_known_near_duplicates": data[~data.image_id.isin(dup_ids)]}
    assert len(cohorts["without_known_near_duplicates"]) == 791
    return cohorts, archived, truth


def point(es, m=None):
    apr = es.ap(m)
    cutoff = FROZEN_MODEL["threshold"]
    sel = es.score >= cutoff
    weights = np.ones(len(es.score)) if m is None else m[es.img]
    tp = float(weights[sel] @ es.flags[sel, detector.EVAL_IOUS.index(0.5)])
    fp = float(weights[sel].sum() - tp)
    n_images = len(es.images) if m is None else m.sum()
    return {
        "ap50": apr[0.5],
        "ap50_95": float(np.mean([apr[iou] for iou in detector.AP_IOUS])),
        **es.at_threshold(cutoff, m),
        "true_boxes": tp,
        "false_boxes": fp,
        "false_boxes_per_image": fp / n_images,
    }


def verify_archived_points(cohorts, archived, truth):
    """Check the reference against published point metrics before scoring cap five."""
    checks = []
    baselines = {}
    for name, data in cohorts.items():
        published = pd.read_csv(ARCHIVE_TABLES[name]).set_index("group")
        for group in GROUPS:
            ids = data.image_id if group == "overall" else data.loc[data.region_group.eq(group), "image_id"]
            evaluation = detector.EvalSet(ids, archived, truth)
            old = point(evaluation)
            reference = published.loc[group]
            assert len(ids) == reference.n_images and evaluation.n_gt.sum() == reference.n_boxes
            max_diff = max(abs(old[k] - float(reference[k])) for k in COMPARABLE)
            if max_diff > 0.0000051:
                raise ValueError(f"Archived ten-box metrics failed reproduction: {name}/{group}, delta {max_diff}")
            baselines[(name, group)] = (evaluation, old)
            checks.append(dict(cohort=name, region=group, n_images=len(ids), n_boxes=int(evaluation.n_gt.sum()),
                               max_abs_difference_vs_archive=max_diff))
    return baselines, pd.DataFrame(checks)


def compare(baselines, five, truth):
    summary, differences = [], []
    for (cohort, region), (before, old) in baselines.items():
        after = detector.EvalSet(before.images, five, truth)
        new = point(after)
        rng = np.random.default_rng(SEED)
        count = len(before.images)
        probabilities = np.full(count, 1 / count)
        draws = {metric: [] for metric in old}
        for _ in range(RESAMPLES):
            m = rng.multinomial(count, probabilities)
            old_b, new_b = point(before, m), point(after, m)
            for metric in draws:
                draws[metric].append((new_b[metric], new_b[metric] - old_b[metric]))
        keys = dict(cohort=cohort, region=region, n_images=count, n_boxes=int(before.n_gt.sum()))
        for cap, metrics in ((FROZEN_MODEL["keep_per_image"], old), (FOLLOW_UP_CAP, new)):
            summary.append(dict(**keys, cap=cap, **metrics))
        for metric, values in draws.items():
            interval = np.nanquantile(values, [0.025, 0.975], axis=0)
            differences.append(dict(**keys, metric=metric, cap5=new[metric], cap10=old[metric],
                                    cap5_lo=interval[0, 0], cap5_hi=interval[1, 0],
                                    diff=new[metric] - old[metric], diff_lo=interval[0, 1], diff_hi=interval[1, 1]))
    return pd.DataFrame(summary), pd.DataFrame(differences)


def evaluate():
    frozen = read_json(PROTOCOL)
    if {k: v for k, v in frozen.items() if k != "frozen_at_utc"} != locked_settings():
        raise ValueError("Frozen settings or source hashes differ from the protocol")
    write_json(LOCK, {"label": frozen["label"], "protocol_sha256": digest(PROTOCOL),
                      "evaluation_started_utc": now()})
    cohorts, archived, truth = test_inputs()
    baselines, checks = verify_archived_points(cohorts, archived, truth)
    print("Reproduced archived cap-ten point metrics for both cohorts and all four regions.", flush=True)
    five = archived.loc[archived["rank"].lt(FOLLOW_UP_CAP)].copy()
    assert five.groupby("image_id").size().max() == FOLLOW_UP_CAP
    assert np.array_equal(five.loc[five["rank"].eq(0), "score"], archived.loc[archived["rank"].eq(0), "score"])
    summary, paired = compare(baselines, five, truth)
    checks.to_csv(OUT / "archive_reproduction_check.csv", index=False)
    five.to_csv(OUT / "test_detections.csv", index=False)
    stem = "phase7b_five_box_test_followup"
    summary.to_csv(TABLES / f"{stem}.csv", index=False, float_format="%.9f")
    paired.to_csv(TABLES / f"{stem}_paired.csv", index=False, float_format="%.9f")
    write_json(OUT / "COMPLETED.json", {"evaluation_completed_utc": now(), "n_test_images": len(cohorts["all"]),
                                      "n_saved_detections": len(five), "n_bootstrap_resamples": RESAMPLES})
    print(summary.loc[summary.region.eq("overall")].round(6).to_string(index=False), flush=True)
    show = paired.region.eq("overall") & paired.metric.isin(["ap50", "recall", "false_boxes"])
    print(paired.loc[show, ["cohort", "metric", "diff", "diff_lo", "diff_hi"]].round(6).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true", help="write the protocol and source hashes before evaluation")
    action.add_argument("--evaluate", action="store_true", help="run the frozen follow-up once")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    else:
        evaluate()


if __name__ == "__main__":
    main()
