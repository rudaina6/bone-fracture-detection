"""Shared paths and invariants for the Phase 7b finer-window experiment."""

import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase7b_fine_reranker"
TABLES = ROOT / "results" / "tables"
REPLAY_CACHE = ROOT / "features" / "phase7b_box_limits"
REPLAY_SCORES = REPLAY_CACHE / "scores"
ARCHIVED = ROOT / "results" / "phase7b"
WORK = ROOT / "features" / "phase7b_fine_reranker"
FOLDS = (0, 1, 2, 3, 4)
BOX_LIMIT = 5
SEED = 42

import phase7_detect as detector
import phase7_windows as windows
import phase7b_cascade as cascade


def training_table():
    train = detector.train_table()
    assert len(train) == 3266 and set(train.fold) == set(FOLDS)
    return train


def check_proposals(path, train, fold):
    metadata = REPLAY_CACHE / "proposals" / f"not{fold}.npz"
    with np.load(path) as saved, np.load(metadata) as proposals:
        ids = np.flatnonzero(train.fold.to_numpy() == fold)
        assert np.array_equal(ids, proposals["n"])
        assert np.array_equal(saved["image_id"], train.image_id.iloc[ids].to_numpy(dtype=str))
        assert np.array_equal(saved["proposal_index"], proposals["prop"])
        assert np.array_equal(saved["proposal_score"], proposals["s1"])


def write_npz(path, compressed=False, **arrays):
    temp = path.with_suffix(".partial.npz")
    (np.savez_compressed if compressed else np.savez)(temp, **arrays)
    os.replace(temp, path)
