"""Append a finer centre-window gradient descriptor to the fixed Phase 7b reranker."""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import phase7b_fine_common as common
from preprocess import load_gray, preprocess


BINS = 6
CELL_X, CELL_Y = np.meshgrid(np.arange(2, 6), np.arange(2, 6))
CELL_X, CELL_Y = CELL_X.ravel(), CELL_Y.ravel()
FINE_DIM = len(CELL_X) * (BINS + 1)


def fine_features(image, boxes):
    """Six unsigned gradient bins and one magnitude per fine cell in the central half."""
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=1, scale=0.5)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=1, scale=0.5)
    magnitude = cv2.magnitude(dx, dy)
    angle = cv2.phase(dx, dy, angleInDegrees=True) % 180 * (BINS / 180)
    coords = boxes.astype(np.intp)
    x, y, width, height = coords.T[:, :, None]
    assert (width % 8 == 0).all() and (height % 8 == 0).all()
    cell_width, cell_height = width // 8, height // 8
    x0, y0 = x + cell_width * CELL_X, y + cell_height * CELL_Y
    x1, y1 = x0 + cell_width, y0 + cell_height
    assert x0.min() >= 0 and y0.min() >= 0 and x1.max() <= image.shape[1] and y1.max() <= image.shape[0]
    counts = []
    for b in range(BINS):
        distance = np.abs(angle - b)
        weight = np.maximum(1 - np.minimum(distance, BINS - distance), 0)
        integral = cv2.integral(weight * magnitude, sdepth=cv2.CV_64F)
        sums = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        counts.append(np.maximum(sums, 0))
    hist = np.stack(counts, axis=-1)
    energy = np.log1p(255 * hist.sum(axis=-1) / (cell_width * cell_height))
    flat = hist.reshape(len(boxes), -1)
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    np.minimum(flat, 0.2, out=flat)
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    return np.c_[flat, energy].astype(np.float32)


def load_preprocessed(rel_path, raw, overlay, expected_content):
    cv2.setNumThreads(1)
    source = overlay if (overlay / rel_path).is_file() else raw
    image, geom = preprocess(load_gray(rel_path, source), size=448, mid=448, norm="clahe")
    if tuple(geom["content"]) != tuple(expected_content):
        raise ValueError(f"Geometry mismatch on {rel_path}")
    return image


def training_chunk(rows, raw, overlay):
    out = []
    for row_idx, window_indices, rel_path, content in rows:
        image = load_preprocessed(rel_path, raw, overlay, content)
        boxes, _ = common.windows.index_boxes(common.windows.window_index(content))
        out.append((row_idx, fine_features(image, boxes[window_indices])))
    return out


def append_training_features(row, train, geometry, args):
    by_image = {}
    for row_idx, image_idx in enumerate(row["img"]):
        by_image.setdefault(int(image_idx), []).append(row_idx)
    jobs = [(idx, row["win"][idx], train.file_path.iloc[n], geometry[train.image_id.iloc[n]]["content"])
            for n, idx in by_image.items()]
    fine = np.empty((len(row["img"]), FINE_DIM), dtype=np.float32)
    for idx, values in common.detector.run_parallel(training_chunk, jobs, args.jobs, args.data_dir, args.overlay):
        fine[idx] = values
    assert np.isfinite(fine).all()
    return np.column_stack([row["X"], fine])


def score_chunk(rows, cache_dir, raw, overlay, model):
    out = []
    with threadpool_limits(1, user_api="openmp"):
        for n, im, rel_path, proposal, linear_score, known_boxes, content in rows:
            base = common.cascade._heldout_chunk([(n, im, proposal, linear_score)], cache_dir)[0]
            if not np.array_equal(known_boxes, base["B"]):
                raise ValueError(f"{im}: the frozen proposal boxes changed")
            image = load_preprocessed(rel_path, raw, overlay, content)
            x = np.column_stack([base["X"], fine_features(image, known_boxes)])
            out.append((n, common.cascade.predict(model, x)))
    return out


def run_fold(train, geometry, fold, args):
    cascade, detector = common.cascade, common.detector
    scores_path = common.WORK / "scores" / f"fold{fold}_before_suppression.npz"
    if scores_path.exists():
        print(f"Fold {fold}: using saved fine-reranker scores", flush=True)
        return
    start = time.monotonic()
    baseline_path = common.REPLAY_SCORES / scores_path.name
    common.check_proposals(baseline_path, train, fold)
    rows_path = common.WORK / "baseline_train" / f"fold{fold}.npz"
    deadline = time.monotonic() + 1200
    while not rows_path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Training rows unavailable for fold {fold}")
        time.sleep(5)
    with np.load(rows_path) as archive:
        row = {key: archive[key] for key in archive.files}
    assert fold not in set(row["fold"])
    assert np.array_equal(row["fold"], train.fold.to_numpy()[row["img"]])
    spec = json.loads((common.ARCHIVED / f"cv_fold{fold}.json").read_text())
    cfg = spec["models"]["hgb-wc"]["cfg"]
    assert len(row["y"]) == spec["provenance"]["n_pos"] + spec["provenance"]["n_neg"]
    model_path = common.WORK / "models" / f"fine_reranker_fold{fold}.joblib"
    if model_path.exists():
        model = joblib.load(model_path)
    else:
        x = append_training_features(row, train, geometry, args)
        assert x.shape == (len(row["y"]), cascade.N_ALL + FINE_DIM)
        print(f"Fold {fold}: fitting HGB with {x.shape[1]} features on {len(x):,} rows", flush=True)
        model = cascade.fit_clf("hgb", cfg, x, row["y"], common.SEED, threads=4)
        tmp = model_path.with_suffix(".partial.joblib")
        joblib.dump(model, tmp, compress=3)
        os.replace(tmp, model_path)
        del x
    print(f"Fold {fold}: fitted model ready in {time.monotonic() - start:.0f}s", flush=True)
    del row
    with np.load(baseline_path) as baseline:
        ids = baseline["image_index"]
        image_ids = baseline["image_id"]
        proposals = baseline["proposal_index"]
        jobs = [(int(n), image_id, train.file_path.iloc[n], p, linear, boxes, geometry[image_id]["content"])
                for n, image_id, p, linear, boxes in zip(ids, image_ids, proposals, baseline["proposal_score"],
                                                         baseline["boxes_xywh"])]
    scored = sorted(detector.run_parallel(score_chunk, jobs, args.jobs, common.REPLAY_CACHE / "cache",
                                          args.data_dir, args.overlay, model))
    assert np.array_equal(ids, [n for n, score in scored])
    scores = np.stack([score for n, score in scored])
    assert scores.shape == proposals.shape and np.isfinite(scores).all()
    common.write_npz(scores_path, compressed=True, image_id=image_ids, proposal_index=proposals, reranker_score=scores)
    print(f"Fold {fold}: saved {scores.size:,} pre-suppression scores in {time.monotonic() - start:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, nargs="+", choices=common.FOLDS, required=True)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=common.ROOT.parent / "FracAtlas")
    parser.add_argument("--overlay", type=Path, default=common.REPLAY_CACHE / "recovered")
    args = parser.parse_args()
    (common.WORK / "scores").mkdir(exist_ok=True)
    (common.WORK / "models").mkdir(parents=True, exist_ok=True)
    train = common.training_table()
    geometry = common.detector.geometry_table(common.ROOT / "results" / "phase7")
    common.cascade.keep_awake()
    for fold in dict.fromkeys(args.folds):
        run_fold(train, geometry, fold, args)


if __name__ == "__main__":
    main()
