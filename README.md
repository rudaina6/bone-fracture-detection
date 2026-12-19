# fracture-detect

Multi-region bone fracture detection and localization on FracAtlas using classical ML
(CS-245, Fall 2026, NUST SEECS).

**Where are we?** See [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) (status, decisions, open items). The plan is `Fracture_Project_Phases.md`.

## Setup
```
conda create -n fracture-detect python=3.11 -y
conda activate fracture-detect
pip install -r requirements.txt
```

## Data
Download FracAtlas and extract it to `data/FracAtlas/` (it must contain `dataset.csv`, `images/`, `Annotations/`).
`data/master.csv` stores image paths relative to that folder; resolve them with `src/paths.py::image_path()`.
To keep the dataset elsewhere, set the environment variable `FRACATLAS_DIR` to its location.

## Phase 2 (preprocessing and features) - complete, see `docs/phase2_features.md`
```
python src/preview_preprocessing.py     # sanity-check figure: boxes must follow the anatomy
python src/extract_features.py          # -> features/s256_m448_clahe_c16/*.npy   (not committed, ~6-8 min)
python src/compare_families.py --block-weight --C 0.1      # feature-family comparison (CV, training images only)
python src/freeze_requirements.py       # pin requirements.txt to the installed versions
```
Later phases load the features with `from feature_utils import load_features, make_preprocessor`.
Preprocessing is in `src/preprocess.py`, the feature families in `src/feature_extractors.py`, and every
comparison run is appended to `results/experiment_log.csv` by `src/expt_log.py`.

## Phase 3 (unified classifier) - complete, see `docs/phase3_unified.md`
```
python src/evaluate.py                                    # self-test of the shared metrics (used by every phase)
python src/phase3_unified.py --models linsvm logreg_l2 logreg_l1 rbfsvm --imbalance balanced   # nested CV, ~10 min
python src/phase3_unified.py --models rf hgb --imbalance balanced        # ~45 min; add --fast for coarser grids
python src/phase3_unified.py --models rbfsvm linsvm --imbalance none smote
python src/phase3_unified.py --summarize                  # -> results/tables/phase3_cv_summary.csv, phase3_cv_per_region.csv
python src/phase3_final_test.py --model rbfsvm --imbalance none      # test set, ONCE (lock: results/phase3/TEST_EVALUATED.json)
```
Models, grids and imbalance strategies: `src/model_zoo.py`; CV protocol: `src/cv_protocol.py`; metrics and bootstrap CIs: `src/evaluate.py`.

## Phase 4 (region-specific classifiers) - complete, see `docs/phase4_regional.md`
```
python src/phase4_regional.py --models rbfsvm --imbalance none                                  # nested CV per region, ~2 min
python src/phase4_regional.py --models rbfsvm --imbalance none --fixed-params C=10 gamma=0.05   # sensitivity: no per-region tuning
python src/phase4_regional.py --models linsvm --imbalance none                                  # family check
python src/phase4_regional.py --summarize               # -> results/tables/phase4_cv_summary.csv, phase4_cv_paired.csv
python src/phase4_final_test.py --model rbfsvm --imbalance none   # test set, ONCE (lock: results/phase4/TEST_EVALUATED.json)
```
Each region model uses the same `model_zoo` / `cv_protocol` / `evaluate` code as Phase 3; the comparison partner is the
Phase 3 unified model on the same images (`results/phase3/oof_*.csv` in CV, `results/phase3/test_scores.csv` on the test set).

## Phase 5 (comparative analysis) - complete, see `docs/phase5_analysis.md`
```
python src/phase5_main.py            # 5.1 unified vs region-specific, saved scores only, ~2 min
python src/phase5_curves.py          # 5.2 learning curves + cross-region transfer, 1,410 fits, ~11 min on 4 cores
python src/phase5_features.py        # 5.2 PCA/t-SNE, region separability, per-region family importance, ~2 min
python src/phase5_errors.py          # 5.3 error analysis, saved scores only, ~1 min
python src/phase5_box_contrast.py    # 5.3 optional: box-local contrast, reads the images, ~10 s
```
`--summarize` rebuilds tables and figures from saved runs (`phase5_curves.py`, `phase5_features.py`);
`--quick` on `phase5_curves.py` is a fast sanity pass. **Phase 5 fits nothing on the test set and chooses no
model or threshold**: it re-reads the per-image scores Phases 3 and 4 already wrote, and the test locks
(`results/phase3|phase4/TEST_EVALUATED.json`) are untouched. Two scripts self-check against the earlier
phases and stop if they disagree - `phase5_main.py` must reproduce the Phase 4 paired differences, and
`phase5_curves.py`'s region arm at full training size must reproduce
`results/phase4/oof_rbfsvm__none__fixed.csv` exactly.

## Phase 6 (gap-closing) - complete, see `docs/phase6_gap_closing.md`
```
python tests/test_phase6.py                                   # synthetic self-tests (~6 min), must pass first
python src/phase6_thresholds.py                               # gate G1 (fresh unified baseline) + lever 1 per-region thresholds
python src/phase6_kernel.py --gate                            # gate G2: kernel at lambda=0 bit-identical to the baseline
python src/phase6_kernel.py --kernels mtrbf_all               # primary shared-plus-region-specific kernel, ~12 min
python src/phase6_kernel.py --kernels mtrbf_hip               # secondary (hip-only region term), ~12 min
python src/phase6_kernel.py --diagnostic --kernels mtrbf_all  # fixed-lambda diagnostics (never used to choose lambda)
python src/phase6_kernel.py --summarize                       # tables, figure, verdicts K1-K4, rule S
python src/phase6_final_test.py --phase6-model kernel+R-shrunk --kernel mtrbf_all   # test set, ONCE (lock: results/phase6/TEST_EVALUATED.json)
```
The kernel is `model_zoo.RegionKernelSVC` (`mtrbf_all`, `mtrbf_hip`); the region travels as the last column of X
(`model_zoo.with_region_tag`). `cv_protocol.nested_cv(..., return_inner=True)` returns the inner out-of-fold scores
the thresholds are chosen on. Run everything with the same `--n-jobs` (G2 compares runs bit for bit). Outputs go to
`results/phase6/`, `results/tables/phase6_*.csv` and `results/figures/phase6_*.png`, never to `results/phase3|4/`.

## Phase 7b (localization improvement, two-stage cascade) - complete, see `docs/phase7b_improvement.md`
```
python tests/test_phase7b.py                          # unit tests, debug CV, mock final test (~1.8 h), must pass first
python src/phase7b_cascade.py --gates                 # real-data gates incl. leakage gates L1-L4 (training images)
python src/phase7b_cascade.py --timing                # timing and runtime projection
python src/phase7b_cascade.py --stage1 --n-jobs 3     # stage-1 models and cross-fitted proposals, ~8 min
python src/phase7b_cascade.py --cv-fold 0 --n-jobs 3  # one outer fold per call (0 .. 4), ~20-28 min each
python src/phase7b_cascade.py --select                # variant selection B1-B3
python src/phase7b_cascade.py --final-params --n-jobs 3   # final detector's stage-2 hyperparameters, ~21 min
python src/phase7b_cascade.py --threshold-cv 0 1 2 3 4    # only if B4 needs it (not needed in the recorded run)
python src/phase7b_cascade.py --summarize             # B4 threshold, tables, figures, B6 verdict
python results/phase7b/post_cv/near_duplicates.py     # post-CV observation: near-duplicate training images
python results/phase7b/post_cv/dup_sensitivity.py     # CV AP@50 without near-duplicate images (descriptive)
python src/phase7b_final_test.py --n-jobs 3           # test set, ONCE, only if B6 passed (lock: results/phase7b/TEST_EVALUATED.json), ~36 min
```
`results/phase7b/run_cv.sh` runs the CV steps (stage 1 to summarize) in order, with one log and one commit per step.
Stage 1 is Phase 7's round-0 detector; stage 2 is `HistGradientBoostingClassifier` on window + context features.
Long steps keep the machine awake (`phase7b_cascade.keep_awake`); `--n-jobs` sets the stage-2 threads and gives the
same predictions at any setting. Test images are read only by `phase7b_final_test.py`, after its lock; it also scans
the test images for near-duplicates in training and reports the test metrics on all and on deduplicated images.
Outputs go to `results/phase7b/`, `results/tables/phase7b_*.csv` and `results/figures/phase7b_*.png`; work files to
`features/phase7b/` (not committed).

## Layout
| Folder | Purpose |
|---|---|
| `data/` | FracAtlas images and labels (not committed) |
| `notebooks/` | EDA and experiments |
| `src/` | feature extraction, evaluation helpers |
| `features/` | generated feature matrices, models, and scores (not committed) |
| `results/` | experiment log, tables, figures |
| `docs/` | design note, report drafts |

## Training-fold follow-up experiments

Each note documents the training-fold procedure, rerun commands, and summary tables.

- [Training-fold audit](docs/training_fold_audit.md)
- [Phase 7b box-limit sweep and held-out follow-up](docs/phase7b_box_limits.md)
- [Finer-window reranker](docs/phase7b_fine_reranker.md)
- [Deduplication robustness retrain](docs/phase7b_dedup_retrain.md)
- [Cascade ablation](docs/phase7b_cascade_ablation.md)
- [Phase 3 and localization ensemble](docs/phase3_dedup_ensemble.md)

Each experiment has a run folder in `results/` and headline tables in `results/tables/`.
To rerun the score-based evaluations, retain the local pre-suppression scores in
`features/<experiment>/scores/`. Git ignores generated artifacts in `features/`.

## Experiment log
Log every run in `results/experiment_log.csv`
(date, run id, regions, feature set, model, imbalance strategy, key hyperparameters, CV score, test metrics, notes).
