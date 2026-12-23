"""
Sanity-check that GEO-Bench data and the CloudSEN12+ cloud data are present
before any training begins.

Usage:
    python scripts/verify_datasets.py --config configs/default.yaml
"""
import argparse
from pathlib import Path

import yaml


def check_dir(path: Path, label: str, min_files: int = 1) -> bool:
    if not path.exists():
        print(f"[MISSING] {label}: {path} does not exist")
        return False
    n_files = sum(1 for _ in path.rglob("*") if _.is_file())
    if n_files < min_files:
        print(f"[EMPTY]   {label}: {path} has only {n_files} file(s)")
        return False
    print(f"[OK]      {label}: {path} ({n_files} files)")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    geobench_dir = Path(cfg["data"]["geobench_dir"])
    results = []

    cls_cfg = cfg["data"]["classification"]
    seg_cfg = cfg["data"]["segmentation"]

    results.append(
        check_dir(
            geobench_dir / cls_cfg["benchmark_subdir"] / cls_cfg["dataset_name"],
            f"GEO-Bench classification ({cls_cfg['dataset_name']})",
        )
    )
    results.append(
        check_dir(
            geobench_dir / seg_cfg["benchmark_subdir"] / seg_cfg["train_dataset_name"],
            f"GEO-Bench segmentation train ({seg_cfg['train_dataset_name']})",
        )
    )
    results.append(
        check_dir(
            geobench_dir / seg_cfg["benchmark_subdir"] / seg_cfg["test_dataset_name"],
            f"GEO-Bench segmentation OOD test ({seg_cfg['test_dataset_name']})",
        )
    )
    results.append(
        check_dir(Path(cfg["data"]["cloud"]["raw_path"]), "CloudSEN12+ (cloud task)")
    )

    print()
    if all(results):
        print("All datasets present. Ready for preprocessing/training.")
    else:
        print("One or more datasets missing/incomplete — see above.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
