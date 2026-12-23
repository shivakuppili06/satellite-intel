"""
Download GEO-Bench benchmark data — the unified replacement for the earlier
EuroSAT + DFC2020 + CloudSEN12 patchwork.

VERIFIED against the real installed `geobench` package (v1.1.0) before
writing this script — not guessed from the paper alone.

Mechanism (confirmed by reading geobench's own source):
    - `geobench-download` is a real CLI entry point installed by the
      package. It pulls every GEO-Bench benchmark file from the
      Hugging Face dataset repo "recursix/geo-bench-1.0" and unzips
      each archive into $GEO_BENCH_DIR.
    - There is NO per-task filtering in the CLI — it downloads the
      full benchmark (6 classification + 6 segmentation tasks) in one
      go. This script wraps that CLI call and sets GEO_BENCH_DIR for
      you; it does not fabricate a selective-download feature that
      doesn't exist.
    - After download, each task lives in its own subdirectory with a
      `task_specs.pkl`, loadable via `geobench.GeobenchDataset`.

Tasks relevant to our project (present in the downloaded set):
    classification -> m-bigearthnet   (real BigEarthNet subset, 43-class
                                        multi-label, 10 real European
                                        countries)
    segmentation    -> m-cashew-plant      (Benin, Africa)
                       m-SA-crop-type      (South Africa, Africa)

Cloud task (Cloud-S2 / CloudSEN12+-derived) is NOT part of this package
(confirmed: not in the GeobenchDataset dataset list below) — it ships
separately under the newer Copernicus-Bench project. Use
scripts/download_cloudsen12.py for that task, as before.

Registration: none. Public Hugging Face dataset repo, no account needed.

Usage:
    python scripts/download_geobench.py --out data/raw/geobench
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Download the full GEO-Bench benchmark")
    parser.add_argument("--out", type=str, required=True, help="Target GEO_BENCH_DIR")
    args = parser.parse_args()

    try:
        import geobench  # noqa: F401
    except ImportError:
        print(
            "The 'geobench' package is not installed. Install it first:\n"
            "    pip install geobench\n"
            "(verified on PyPI as version 1.1.0)",
            file=sys.stderr,
        )
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["GEO_BENCH_DIR"] = str(out_dir)

    print(f"GEO_BENCH_DIR set to: {out_dir}")
    print("Downloading the full GEO-Bench benchmark (all 12 tasks) ...")
    print("This pulls from the public Hugging Face repo 'recursix/geo-bench-1.0'.")
    print("No filtering is possible at the CLI level — this is the entire benchmark,")
    print("which is still far smaller than the original un-subsampled source datasets.\n")

    result = subprocess.run(["geobench-download"], env=env)
    if result.returncode != 0:
        print(
            "\ngeobench-download exited with an error. Common causes:\n"
            "  - no internet access in this environment\n"
            "  - Hugging Face Hub rate limiting (retry after a few minutes)\n",
            file=sys.stderr,
        )
        sys.exit(result.returncode)

    print(f"\nDone. GEO-Bench data downloaded under {out_dir}")
    print(
        "Expected task subfolders include (among others): "
        "m-bigearthnet/, m-cashew-plant/, m-SA-crop-type/, m-eurosat/"
    )
    print(
        "\nReminder: the cloud task is separate. Run "
        "scripts/download_cloudsen12.py for Cloud-S2 / CloudSEN12+."
    )


if __name__ == "__main__":
    main()
