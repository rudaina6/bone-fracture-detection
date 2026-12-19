"""Recreate the baseline's fixed training examples from the cached Phase 7b proposals."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import phase7b_fine_common as common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    cascade, detector = common.cascade, common.detector
    cascade.keep_awake()
    train = common.training_table()
    work = SimpleNamespace(cache_dir=common.REPLAY_CACHE / "cache", work_dir=common.REPLAY_CACHE,
                           n_jobs=args.jobs)
    patches = detector.load_round0(work.cache_dir, train)
    models = cascade.load_stage1(work)
    output = common.WORK / "baseline_train"
    output.mkdir(parents=True, exist_ok=True)
    for fold in common.FOLDS:
        target = output / f"fold{fold}.npz"
        if target.exists():
            print(f"Fold {fold}: using saved training feature rows", flush=True)
            continue
        sets = cascade.stage2_sets(train, patches, work, fold, models, want_val=False)
        cascade.check_sets(sets, train, fold)
        spec = json.loads((common.ARCHIVED / f"cv_fold{fold}.json").read_text())
        for key in ("n_pos", "n_neg", "n_train_images"):
            assert sets["provenance"][key] == spec["provenance"][key], (fold, key)
        recorded = common.REPLAY_SCORES / f"fold{fold}_before_suppression.npz"
        common.check_proposals(recorded, train, fold)
        row = sets["train"]
        common.write_npz(target, **row)
        print(f"Fold {fold}: saved {len(row['y']):,} original training rows", flush=True)


if __name__ == "__main__":
    main()
