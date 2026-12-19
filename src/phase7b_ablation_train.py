"""Fit two ablated rerankers on the frozen deduplicated training folds."""

import argparse
import os
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase7b_cascade_ablation"
TABLES = ROOT / "results" / "tables"
WORK = ROOT / "features" / "phase7b_cascade_ablation"

import phase7b_dedup_train as clean
from model_zoo import build


PROPOSALS = ROOT / "features" / "phase7b_dedup_retrain"
LINEAR_C = (0.0001, 0.001, 0.01, 0.1, 1.0)
MODELS = ("full", "no_context", "linear", "stage1")


def fit_linear(rows):
    """Choose C by mean inner-fold AP on the same sampled training windows."""
    x, y, fold = rows["X"], rows["y"], rows["fold"]
    folds = sorted(np.unique(fold))
    scores = np.empty((len(LINEAR_C), len(folds)))
    with threadpool_limits(1):
        for j, k in enumerate(folds):
            inner = fold != k
            x_train, y_train = x[inner], y[inner]
            x_val, y_val = x[~inner], y[~inner]
            for i, c in enumerate(LINEAR_C):
                learner = build("linsvm", "balanced", {"C": c}, None, clean.SEED, kbest=None)
                learner.fit(x_train, y_train)
                scores[i, j] = average_precision_score(y_val, learner.decision_function(x_val))
        select = int(np.argmax(scores.mean(axis=1)))
        chosen = LINEAR_C[select]
        estimator = build("linsvm", "balanced", {"C": chosen}, None, clean.SEED, kbest=None).fit(x, y)
    stats = dict(inner_folds=list(map(int, folds)), c_grid=list(LINEAR_C), ap_by_c_and_fold=scores.tolist(),
                 selected_C=chosen)
    return estimator, stats


def score_chunk(rows, cache, contextless, linear):
    cascade = clean.cascade
    out = []
    with threadpool_limits(1):
        for n, im, indices, margin, boxes in rows:
            held = cascade._heldout_chunk([(n, im, indices, margin)], cache)[0]
            if not np.array_equal(held["B"], boxes):
                raise ValueError(f"Frozen proposal boxes changed for {im}")
            x = held["X"]
            out.append((n, cascade.predict(contextless, x[:, cascade.FEAT_COLS["w"]]),
                        linear.decision_function(x)))
    return out


def fold_models(train, patches, stage1, args, fold, models_path):
    if models_path.exists():
        return joblib.load(models_path)
    cascade = clean.cascade
    sets = cascade.stage2_sets(train, patches, args, fold, stage1, want_val=False)
    cascade.check_sets(sets, train, fold)
    reference = clean.read_json(PROPOSALS / "models" / f"fold{fold}_fit.json")
    for name in ("n_pos", "n_neg", "n_train_images", "train_folds"):
        if sets["provenance"][name] != reference["provenance"][name]:
            raise ValueError(f"Fold {fold}: training sample provenance changed for {name}")
    cfg, rows = reference["cfg"], sets["train"]
    print(f"Fold {fold}: fitting HGB without the context ring on {len(rows['y']):,} windows", flush=True)
    no_context = cascade.fit_fixed("hgb", "w", cfg, sets, args, want_oof=False)["model"]
    print(f"Fold {fold}: tuning the linear reranker on its inner folds", flush=True)
    linear, linear_details = fit_linear(rows)
    print(f"Fold {fold}: selected linear C={linear_details['selected_C']}", flush=True)
    models = {"no_context": no_context, "linear": linear}
    temporary = models_path.with_suffix(".partial.joblib")
    joblib.dump(models, temporary, compress=3)
    os.replace(temporary, models_path)
    clean.write_json(RESULTS / "fit_details" / f"fold{fold}.json",
                     dict(provenance=sets["provenance"], hgb_no_context=cfg,
                          hgb_input_features=len(cascade.FEAT_COLS["w"]), linear_input_features=cascade.N_ALL,
                          linear=linear_details))
    return models


def fit_and_score(train, patches, stage1, args, fold):
    start = time.monotonic()
    name = f"fold{fold}_before_suppression.npz"
    target = WORK / "scores" / name
    if target.exists():
        print(f"Fold {fold}: using saved ablation scores", flush=True)
        return
    models = fold_models(train, patches, stage1, args, fold, WORK / "models" / f"fold{fold}.joblib")
    ids = np.flatnonzero(train.fold.to_numpy() == fold)
    with np.load(PROPOSALS / "scores" / name) as reference:
        image_ids = reference["image_id"]
        proposal_index = reference["proposal_index"]
        assert np.array_equal(image_ids, train.image_id.iloc[ids].to_numpy(dtype=str))
        rows = [(int(n), im, indices, margin, boxes) for n, im, indices, margin, boxes in zip(
            ids, image_ids, proposal_index, reference["proposal_score"], reference["boxes_xywh"])]
    scored = sorted(clean.detector.run_parallel(score_chunk, rows, args.n_jobs, args.cache_dir,
                                                models["no_context"], models["linear"]))
    assert np.array_equal(ids, [item[0] for item in scored])
    no_context = np.stack([item[1] for item in scored])
    linear = np.stack([item[2] for item in scored])
    assert no_context.shape == linear.shape == proposal_index.shape
    assert np.isfinite(no_context).all() and np.isfinite(linear).all()
    clean.write_npz(target, compressed=True, image_id=image_ids, proposal_index=proposal_index,
                    no_context_score=no_context, linear_score=linear)
    print(f"Fold {fold}: saved {no_context.size:,} scores per variant in {time.monotonic() - start:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, nargs="+", choices=clean.FOLDS, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    cli = parser.parse_args()
    clean.cascade.configure_threads(cli.jobs)
    clean.cascade.keep_awake()
    for path in (WORK / "scores", RESULTS / "fit_details", WORK / "models"):
        path.mkdir(parents=True, exist_ok=True)
    original, train, mask, _ = clean.cohort()
    assert len(train) == 3238
    args = SimpleNamespace(cache_dir=clean.BASE_CACHE / "cache", work_dir=PROPOSALS, n_jobs=cli.jobs, seed=clean.SEED)
    patches = clean.subset_round0(clean.detector.load_round0(args.cache_dir, original), mask)
    assert np.array_equal(patches["image_id"], train.image_id)
    models = clean.cascade.load_stage1(args)
    for fold in dict.fromkeys(cli.folds):
        fit_and_score(train, patches, models, args, fold)


if __name__ == "__main__":
    main()
