"""
Download CloudSEN12-high (cloud segmentation) — SELECTIVE download only.

CORRECTED against the real Hugging Face file listing (fetched live, not
guessed) at:
    https://huggingface.co/datasets/csaybar/CloudSEN12-high/tree/main/val

Real facts confirmed from that page:
    - Full repo: 250 GB total (train + val + test)
    - "val" split alone: 16.7 GB (train is far larger)
    - Files live nested under their split folder, e.g. "val/L1C_B2.dat",
      NOT a flat "val_B02.dat" as a prior version of this script assumed.
    - Band naming is "L1C_B2", "L1C_B3", ... "L1C_B8A" (Sentinel-2 L1C),
      or "L2A_B2" etc. for L2A — NOT "B02"/"B03" zero-padded.
    - There are MULTIPLE label files per split, one per labeling method:
        LABEL_manual_hq.dat     <- real expert high-quality label (USE THIS)
        LABEL_manual_sc.dat     <- expert "scribble" label (weak supervision)
        LABEL_s2cloudless.dat, LABEL_fmask.dat, LABEL_sen2cor.dat,
        LABEL_kappamask_L1C.dat, LABEL_kappamask_L2A.dat,
        LABEL_cd_fcnn_rgbi.dat, LABEL_cd_fcnn_rgbi_swir.dat, LABEL_qa60.dat
      (these last several are OTHER cloud-detection ALGORITHMS' outputs,
      not ground truth — do not train against them as if they were labels)
    - Each L1C/L2A band file is ~280MB; each LABEL file is ~140MB per split.

Default selection here: 4 L1C bands (RGB+NIR) + LABEL_manual_hq, val split
only -> approx (4 x 280MB) + 140MB =~ 1.26GB.

Usage:
    python scripts/download_cloudsen12.py --out data/raw/cloudsen12
    python scripts/download_cloudsen12.py --out data/raw/cloudsen12 --splits val train
    python scripts/download_cloudsen12.py --out data/raw/cloudsen12 --bands L1C_B2 L1C_B3 L1C_B4 L1C_B8 L1C_B8A
"""
import argparse
import sys
from pathlib import Path

DEFAULT_BANDS = ["L1C_B2", "L1C_B3", "L1C_B4", "L1C_B8"]  # Blue, Green, Red, NIR
DEFAULT_LABEL = "LABEL_manual_hq"  # real expert-annotated high-quality label


def main():
    parser = argparse.ArgumentParser(description="Selectively download CloudSEN12-high")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--repo-id", type=str, default="csaybar/CloudSEN12-high")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val"],
        help="Which splits to download (default: val only, 16.7GB total for ALL "
        "files in that split — this script further filters to only the bands/"
        "label requested, landing around ~1.3GB).",
    )
    parser.add_argument(
        "--bands",
        nargs="+",
        default=DEFAULT_BANDS,
        help=f"Real band file names (without .dat), default: {DEFAULT_BANDS}",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=DEFAULT_LABEL,
        help=f"Which LABEL file to use as ground truth (default: {DEFAULT_LABEL}, "
        "the real expert-annotated high-quality label — NOT one of the "
        "algorithm-output files like LABEL_s2cloudless or LABEL_fmask).",
    )
    parser.add_argument(
        "--full-repo",
        action="store_true",
        help="Ignore all filtering and download the ENTIRE repo (250GB). Not recommended.",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub not installed. Run: pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.full_repo:
        print(f"Downloading the FULL repo '{args.repo_id}' (250GB) to {out_dir} ...")
        allow_patterns = None
    else:
        allow_patterns = []
        for split in args.splits:
            for band in args.bands:
                allow_patterns.append(f"{split}/{band}.dat")
            allow_patterns.append(f"{split}/{args.label}.dat")
            allow_patterns.append(f"{split}/metadata.csv")
        print(f"Selective download: splits={args.splits}, bands={args.bands}, label={args.label}")
        print(f"Allowed file patterns: {allow_patterns}")

    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=allow_patterns,
    )

    downloaded = list(out_dir.rglob("*.dat"))
    print(f"\nDownloaded {len(downloaded)} .dat file(s) to {out_dir}")
    if not downloaded and not args.full_repo:
        print(
            "WARNING: 0 files matched. The repo's file layout may have changed "
            f"since this script was written. Check https://huggingface.co/datasets/"
            f"{args.repo_id}/tree/main/{args.splits[0]} manually before retrying — "
            "do not just retry with --full-repo (250GB).",
            file=sys.stderr,
        )
        sys.exit(1)

    total_bytes = sum(f.stat().st_size for f in downloaded)
    print(f"Total size: {total_bytes / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
