import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from cv_protocol import nested_cv
    from feature_utils import load_features
    from model_zoo import grid_for

    features = load_features(features_dir=args.scratch / "features")
    assert len(features["y"]) == 3265 and np.all(features["split"] == "train")
    calibration, outer = [], []
    original = pd.read_csv(args.repo / "results/phase4/oof_rbfsvm__none.csv")
    meta = json.loads((args.repo / "results/phase4/run_rbfsvm__none.json").read_text())
    for region in ("hand", "leg", "hip", "shoulder"):
        mask = features["region"] == region
        y, x, folds, ids = (features[key][mask] for key in ("y", "X", "fold", "image_id"))
        fit = nested_cv(x, y, folds, "rbfsvm", "none", features["col_weights"],
                        grid=grid_for("rbfsvm"), seed=meta["seed"], n_jobs=4, return_inner=True)
        outer.append(pd.DataFrame(dict(image_id=ids, fold=folds, y=y, region=region, score=fit["oof"])))
        for fold, (idx, scores) in sorted(fit["inner"].items()):
            calibration.append(pd.DataFrame(dict(outer_fold=fold, image_id=ids[idx], fold=folds[idx],
                                                 region=region, y=y[idx], inner_score=scores)))
        saved = original.set_index("image_id").loc[ids].score.to_numpy()
        delta = np.abs(saved - fit["oof"])
        params_same = all(a["params"] == b["params"]
                          for a, b in zip(fit["folds"], meta["regions"][region]["folds"]))
        print(f"{region}: {len(y)} images, original hyperparameters matched={params_same}, "
              f"maximum score difference={delta.max():.6f}, median={np.median(delta):.6f}", flush=True)
    pd.concat(outer, ignore_index=True).to_csv(args.scratch / "regional_outer_refit.csv", index=False)
    pd.concat(calibration, ignore_index=True).to_csv(args.scratch / "regional_inner.csv", index=False)


if __name__ == "__main__":
    main()
