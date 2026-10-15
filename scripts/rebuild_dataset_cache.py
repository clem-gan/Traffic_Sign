"""Rebuild the Ultralytics label *.cache files for a dataset at fraction=1.0.

Why this exists
---------------
Ultralytics keeps the label cache next to the labels, for example
`datasets/TT100K-45/labels/train.cache`. The cache key (hash) is computed from
the *resolved* image list, so a partial run (fraction < 1 -- for instance a
one-epoch smoke test) overwrites that same file with a much smaller cache. The
next full run would then silently use the reduced cache, and if the file is left
half-written it makes the next run crash while unpickling.

Run this after any smoke / partial run to restore full-size caches.

Usage:
    conda run --no-capture-output -n sign python scripts/rebuild_dataset_cache.py
    conda run --no-capture-output -n sign python scripts/rebuild_dataset_cache.py --splits train
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ultralytics"))

from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset, img2label_paths
from ultralytics.utils import DEFAULT_CFG, LOGGER


def cache_path_for(img_path: str) -> Path:
    """Return the *.cache path Ultralytics derives from a split's label folder."""
    first_image = next(iter(sorted(Path(img_path).glob("*.*"))))
    first_label = img2label_paths([str(first_image)])[0]
    return Path(first_label).parent.with_suffix(".cache")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(REPO / "datasets" / "TT100K-45" / "TT100K-45.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    cfg = get_cfg(DEFAULT_CFG)
    cfg.imgsz = args.imgsz
    cfg.batch = args.batch
    data = check_det_dataset(args.data)

    failures = 0
    for split in args.splits:
        img_path = data.get(split)
        if not img_path or not Path(img_path).is_dir():
            LOGGER.info(f"skip {split}: not defined in {args.data}")
            continue

        found = sorted(Path(img_path).glob("*.*"))
        if not found:
            LOGGER.warning(f"skip {split}: no images under {img_path}")
            continue
        cache_path = cache_path_for(img_path)
        if cache_path.exists():
            cache_path.unlink()  # force a clean rescan; also clears half-written files

        # augment=False and cache=None: only the label scan is needed, not images in RAM.
        dataset = YOLODataset(
            img_path=img_path,
            data=data,
            task="detect",
            imgsz=args.imgsz,
            cache=None,
            augment=False,
            hyp=cfg,
            rect=False,
            batch_size=args.batch,
            stride=32,
            fraction=1.0,
        )
        size = cache_path.stat().st_size if cache_path.exists() else 0
        ok = len(dataset.labels) == len(found) and size > 0
        failures += 0 if ok else 1
        LOGGER.info(
            f"{split}: {len(dataset.labels)} labels for {len(found)} images -> {cache_path} "
            f"({size} bytes) [{'ok' if ok else 'MISMATCH'}]"
        )

    LOGGER.info("Rebuild complete." if not failures else f"Rebuild finished with {failures} problem(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
