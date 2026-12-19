"""Build resumable Phase 7 dense maps, reading only the frozen training images."""

import argparse
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--replacement-dir", type=Path, help="optional overlay for a restored source JPEG")
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]

    import cv2
    from joblib import Parallel, delayed
    from PIL import UnidentifiedImageError

    import phase7_detect as detector
    import phase7_windows as windows
    from preprocess import load_gray, preprocess

    cache = root / "features" / "phase7b_box_limits" / "cache"
    (cache / "maps").mkdir(parents=True, exist_ok=True)
    train = detector.train_table()
    assert len(train) == 3266 and set(train.fold) == set(range(5))
    original_geometry = detector.geometry_table(root / "results" / "phase7")

    def cache_one(image_id, file_path):
        path = detector.map_path(cache, image_id)
        if path.exists():
            return None
        cv2.setNumThreads(1)
        try:
            use_overlay = args.replacement_dir and (args.replacement_dir / file_path).is_file()
            gray = load_gray(file_path, args.replacement_dir if use_overlay else args.data_dir)
        except (FileNotFoundError, UnidentifiedImageError, OSError) as error:
            return image_id, f"{type(error).__name__}: {error}"
        image, geometry = preprocess(gray, size=windows.SIZE, mid=windows.MID, norm="clahe")
        expected = original_geometry[image_id]
        if tuple(geometry["content"]) != tuple(expected["content"]) or abs(geometry["scale"] - expected["scale"]) > 1e-12:
            raise ValueError(f"{image_id}: geometry differs from the original Phase 7 run")
        temporary = path.with_suffix(".partial.npz")
        windows.save_maps(temporary, windows.image_maps(image), geometry)
        os.replace(temporary, path)
        return None

    started = time.monotonic()
    pending = [row for row in train.itertuples() if not detector.map_path(cache, row.image_id).exists()]
    print(f"Building {len(pending)} training-image caches with {args.jobs} workers", flush=True)
    with Parallel(n_jobs=args.jobs, backend="loky", return_as="generator_unordered", batch_size=4) as parallel:
        failures = []
        for count, result in enumerate(
            parallel(delayed(cache_one)(row.image_id, row.file_path) for row in pending), 1
        ):
            if result is not None:
                failures.append(result)
                print(f"Unreadable: {result}", flush=True)
            if count % 100 == 0:
                print(f"Maps: {count}/{len(pending)} in {time.monotonic() - started:.0f}s", flush=True)
    print(f"Cache pass complete: {len(pending) - len(failures)} built, {len(failures)} unavailable", flush=True)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
