"""Refit the Phase 7b cascade without cross-fold near-duplicate fractured images."""

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase7b_dedup_retrain"
TABLES = ROOT / "results" / "tables"
WORK = ROOT / "features" / "phase7b_dedup_retrain"
BASE_CACHE = ROOT / "features" / "phase7b_box_limits"
SAVED = ROOT / "results" / "phase7b"
FOLDS = (0, 1, 2, 3, 4)
BOX_LIMIT = 5
SEED = 42

import phase7_detect as detector
import phase7b_cascade as cascade
from phase7b_box_limits import score_chunk, write_npz


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda item: item.item()) + "\n", encoding="utf-8")


def cohort():
    original = detector.train_table()
    indexed = original.set_index("image_id")
    assert len(original) == 3266 and set(original.fold) == set(FOLDS)
    pairs = pd.read_csv(SAVED / "post_cv" / "near_duplicates.csv")
    pairs = pairs[pairs.full_corr.gt(0.999) & pairs.fold_a.ne(pairs.fold_b)].copy()
    removed = set()
    for side in ("a", "b"):
        assert pairs[side].isin(indexed.index).all()
        assert np.array_equal(pairs[f"fold_{side}"], indexed.loc[pairs[side], "fold"])
        assert np.array_equal(pairs[f"fr_{side}"], indexed.loc[pairs[side], "fractured"])
        removed.update(pairs.loc[pairs[f"fr_{side}"].eq(1), side])
    keep = ~original.image_id.isin(removed)
    train = original[keep].reset_index(drop=True)
    assert train.fractured.sum() == original.fractured.sum() - len(removed)
    assert len(train) == len(original) - len(removed) and set(train.fold) == set(FOLDS)
    return original, train, keep.to_numpy(), pairs


def subset_round0(full, keep):
    remap = np.full(len(keep), -1, dtype=int)
    remap[keep] = np.arange(keep.sum())
    pos, pool = keep[full["img_pos"]], keep[full["img_pool"]]
    subset = dict(X_pos=full["X_pos"][pos], img_pos=remap[full["img_pos"][pos]],
                  X_pool=full["X_pool"][pool], img_pool=remap[full["img_pool"][pool]],
                  rank_pool=full["rank_pool"][pool], n_elig=full["n_elig"][keep], image_id=full["image_id"][keep])
    assert min(subset["img_pool"]) >= 0 and min(subset["img_pos"]) >= 0
    assert max(subset["img_pool"]) < keep.sum()
    return subset


def manifest(original, train, keep, pairs):
    removed = original[~keep].copy()
    removed["n_boxes"] = removed.boxes.map(len)
    train_columns = ["image_id", "fold", "region", "fractured"]
    removed[train_columns + ["n_boxes"]].to_csv(RESULTS / "removed_training_images.csv", index=False)
    train[train_columns].to_csv(RESULTS / "retained_training_images.csv", index=False)
    pairs[pairs.fr_a.eq(1) | pairs.fr_b.eq(1)].to_csv(RESULTS / "matching_cross_fold_pairs.csv", index=False)
    sizes = {
        "original_images": len(original), "original_fractured": int(original.fractured.sum()),
        "removed_images": len(removed), "removed_boxes": int(removed.n_boxes.sum()),
        "retained_images": len(train), "retained_fractured": int(train.fractured.sum()),
        "retained_boxes": int(train.boxes.map(len).sum()),
    }
    write_json(RESULTS / "cohort_summary.json", sizes)
    print(f"Matched training-fold cohort: {sizes}", flush=True)


def refit_proposals(train, patches, args):
    (WORK / "proposals").mkdir(parents=True, exist_ok=True)
    recorded = read_json(SAVED / "stage1.json")
    assert recorded["k_prop"] == cascade.K_PROP == 1000
    models, details = {}, {}
    for tag, (fit_folds, score_folds) in cascade.stage1_plan(FOLDS).items():
        meta = recorded["models"][tag]
        assert fit_folds == meta["train_folds"] and score_folds == list(map(int, meta["scores_folds"]))
        x, y, fold, ids = detector.round0_set(patches, train, train.fold.isin(fit_folds).to_numpy())
        assert set(fold) == set(fit_folds) and set(train.fold.iloc[ids]) == set(fit_folds)
        w, b = detector.fit_linear(x, y, meta["C"], SEED)
        model = dict(folds=fit_folds, C=meta["C"], w=w, b=b)
        models[tag] = model
        path = cascade.prop_path(args, tag)
        if not path.exists():
            pred = cascade.make_proposals(train, model, score_folds, args)
            assert np.array_equal(pred["n"], np.flatnonzero(train.fold.isin(score_folds)))
            write_npz(path, **pred)
        details[tag] = dict(train_folds=fit_folds, score_folds=score_folds, C=meta["C"],
                            train_patches=len(y), fractured_patches=int(y.sum()),
                            score_images=int(train.fold.isin(score_folds).sum()))
        print(f"Dedup stage 1 {tag}: {details[tag]['score_images']} scored images", flush=True)
    write_npz(WORK / "stage1_models.npz", models=np.array(models, dtype=object))
    write_json(RESULTS / "stage1_config.json", details)


def refit_reranker(train, patches, args, folds):
    models = cascade.load_stage1(args)
    model_dir = WORK / "models"
    scores_dir = WORK / "scores"
    model_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(exist_ok=True)
    for fold in folds:
        score_path = scores_dir / f"fold{fold}_before_suppression.npz"
        if score_path.exists():
            print(f"Fold {fold}: using saved dedup scores", flush=True)
            continue
        started = time.monotonic()
        cfg = read_json(SAVED / f"cv_fold{fold}.json")["models"]["hgb-wc"]["cfg"]
        model_path = model_dir / f"fold{fold}.joblib"
        if model_path.exists():
            model = joblib.load(model_path)
        else:
            sets = cascade.stage2_sets(train, patches, args, fold, models, want_val=False)
            cascade.check_sets(sets, train, fold)
            assert set(sets["train"]["fold"]) == (set(FOLDS) - {fold})
            write_json(model_dir / f"fold{fold}_fit.json", dict(cfg=cfg, provenance=sets["provenance"]))
            print(f"Fold {fold}: fitting H-wc on {len(sets['train']['y']):,} retained window samples", flush=True)
            model = cascade.fit_clf("hgb", cfg, sets["train"]["X"], sets["train"]["y"], SEED, threads=4)
            del sets
            temp = model_path.with_suffix(".partial.joblib")
            joblib.dump(model, temp, compress=3)
            os.replace(temp, model_path)
        print(f"Fold {fold}: model ready in {time.monotonic() - started:.0f}s", flush=True)
        props = cascade.load_props(args, cascade.tag_outer(fold))
        ids = props["n"]
        assert np.array_equal(ids, np.flatnonzero(train.fold.to_numpy() == fold))
        rows = [(int(n), train.image_id.iloc[n], props["prop"][i], props["s1"][i]) for i, n in enumerate(ids)]
        scored = sorted(detector.run_parallel(score_chunk, rows, args.n_jobs, args.cache_dir, model))
        assert np.array_equal(ids, [row[0] for row in scored])
        scores = np.stack([row[3] for row in scored])
        assert scores.shape == (len(ids), cascade.K_PROP) and np.isfinite(scores).all()
        write_npz(score_path, compressed=True, image_id=train.image_id.iloc[ids].to_numpy(dtype=str),
                  boxes_xywh=np.stack([row[1] for row in scored]), window_type=np.stack([row[2] for row in scored]),
                  proposal_index=props["prop"], proposal_score=props["s1"], reranker_score=scores)
        print(f"Fold {fold}: saved {scores.size:,} dedup scores in {time.monotonic() - started:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", action="store_true")
    parser.add_argument("--folds", type=int, nargs="+", choices=FOLDS)
    parser.add_argument("--jobs", type=int, default=8)
    cli = parser.parse_args()
    if not cli.stage1 and not cli.folds:
        parser.error("select --stage1 or --folds")
    cascade.keep_awake()
    original, train, keep, pairs = cohort()
    if cli.stage1:
        RESULTS.mkdir(parents=True, exist_ok=True)
        manifest(original, train, keep, pairs)
    patches = subset_round0(detector.load_round0(BASE_CACHE / "cache", original), keep)
    assert np.array_equal(patches["image_id"], train.image_id)
    args = SimpleNamespace(cache_dir=BASE_CACHE / "cache", work_dir=WORK, n_jobs=cli.jobs)
    if cli.stage1:
        refit_proposals(train, patches, args)
    if cli.folds:
        refit_reranker(train, patches, args, cli.folds)


if __name__ == "__main__":
    main()
