# Satellite Image Intelligence — Multi-Task Pipeline

Lightweight, domain-robust satellite image intelligence pipeline combining:
- **Classification** — GEO-Bench `m-bigearthnet` (real BigEarthNet data, 43-class multi-label, 10 real European countries)
- **Segmentation** — GEO-Bench `m-cashew-plant` (Benin) + `m-SA-crop-type` (South Africa) — real cross-continent domain-shift pair
- **Cloud detection / restoration** — CloudSEN12+ (separate source — not part of GEO-Bench, confirmed by inspecting the installed package)

## Why GEO-Bench

Earlier drafts of this project patched together EuroSAT + DFC2020 +
CloudSEN12 to fit disk constraints, but EuroSAT's domain-shift split was
synthetic, not real geographic diversity. GEO-Bench is a single,
harmonized benchmark package (`pip install geobench`, verified v1.1.0 on
PyPI) that keeps the **real** BigEarthNet multi-country diversity and
adds **real** cross-continent segmentation (Benin vs. South Africa),
while staying GPU-friendly in size. The cloud task is not part of
GEO-Bench and is kept as a separate download.

## Project Structure

```
satellite-intel/
├── data/
│   └── raw/
│       ├── geobench/          # GEO-Bench benchmark (classification + segmentation)
│       └── cloudsen12/        # CloudSEN12+ cloud data (separate source)
├── scripts/
│   ├── download_geobench.py   # wraps the real `geobench-download` CLI
│   ├── download_cloudsen12.py # Hugging Face snapshot_download
│   ├── verify_datasets.py     # sanity-checks all data is present
│   ├── train.py               # trainer: {classification|segmentation|cloud|multitask}, --ablation, --ood probe
│   └── evaluate.py            # evaluates checkpoints using src/utils/metrics.py
├── src/
│   ├── datasets/
│   │   ├── _bands.py                    # resolves [B2, B3, B4, B8] -> GEO-Bench band names
│   │   ├── geobench_classification.py   # wraps geobench.GeobenchDataset for m-bigearthnet
│   │   ├── geobench_segmentation.py     # wraps geobench.GeobenchDataset for the two segmentation tasks
│   │   └── cloudsen12.py                # standalone cloud dataset
│   ├── models/multitask_net.py          # shared ResNet50 encoder + 3 task heads
│   └── utils/metrics.py                 # F1, mAP, mIoU, domain_shift_report
├── configs/default.yaml
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`geobench` is in requirements.txt (verified real package, v1.1.0).

## Step 1 — Download the datasets

```bash
# GEO-Bench: classification (m-bigearthnet) + segmentation (both tasks)
# in one call — the real `geobench-download` CLI has no per-task filter,
# so this pulls the full benchmark (all 12 tasks, still GPU-friendly size).
python scripts/download_geobench.py --out data/raw/geobench

# CloudSEN12+ (cloud task, separate source, Hugging Face mirror)
python scripts/download_cloudsen12.py --out data/raw/cloudsen12
```

## Step 2 — Verify

```bash
python scripts/verify_datasets.py --config configs/default.yaml
```

## Step 3 — Train & Evaluate

```bash
# Joint multi-task training (shared encoder + all 3 heads)
python scripts/train.py --task multitask --config configs/default.yaml

# Single-task baseline / ablation (only the target head enabled)
python scripts/train.py --task classification --config configs/default.yaml
python scripts/train.py --task segmentation --ablation segmentation_only --config configs/default.yaml
python scripts/train.py --task cloud --ablation cloud_only --config configs/default.yaml

# Frozen-encoder OOD transfer probe (m-cashew-plant Benin 7 classes -> m-SA-crop-type South Africa 10 classes)
python scripts/train.py --task segmentation --ood --checkpoint outputs/checkpoints/segmentation_epoch50.pt --epochs 15 --config configs/default.yaml
python scripts/train.py --task segmentation --ood --checkpoint outputs/checkpoints/multitask_epoch50.pt --epochs 15 --config configs/default.yaml

# Evaluate saved checkpoints
python scripts/evaluate.py --task classification --checkpoint outputs/checkpoints/classification_epoch50.pt
python scripts/evaluate.py --task segmentation --checkpoint outputs/checkpoints/segmentation_epoch50.pt
python scripts/evaluate.py --task multitask --checkpoint outputs/checkpoints/multitask_epoch50.pt
```

By default, checkpoints save to `outputs/checkpoints/<run_name>_best.pt` and `<run_name>_latest.pt` (use `--save-all-epochs` for per-epoch snapshots).

## Known limitations (stated plainly, not hidden)

- `geobench-download` has no per-task filtering — it downloads the entire
  12-task benchmark even though we only use 3 of those tasks. Still far
  smaller than the original un-subsampled source datasets.
- The cloud task (CloudSEN12+) is NOT part of GEO-Bench. This was verified
  by inspecting the installed `geobench` package directly — it is kept as
  a separate, independently-downloaded dataset.
- `src/datasets/geobench_*.py` wrap real, verified `geobench.GeobenchDataset`
  and `geobench.label` APIs (checked against the installed v1.1.0 source,
  not assumed from documentation alone).
- **Corrected after a real run:** the original repo IDs
  `csaybar/CloudSEN12-plus-mini` and `csaybar/CloudSEN12-plus` do not
  exist on Hugging Face (confirmed 401/404 on an actual download attempt).
  Fixed to `csaybar/CloudSEN12-high` (default, smaller) and
  `isp-uv-es/CloudSEN12Plus` (fallback, full size).
- **Corrected after inspecting the real repo:** CloudSEN12-high stores data
  as raw `.dat` memmap files (`<split>_<BAND>.dat`, `<split>_target.dat`,
  shape `(N, 512, 512)`), not GeoTIFFs. `src/datasets/cloudsen12.py` was
  rewritten to load this format directly. If the files you actually
  download use different band names or a different shape, that's the
  next thing to check — the loader infers N from file size but assumes
  512×512 int16/int8 patches.
- **Corrected after a real run, verified against the live HF file listing:**
  CloudSEN12-high is 250GB total; the "val" split alone is 16.7GB. The
  real file layout nests files under per-split folders
  (`val/L1C_B2.dat`, not a flat `val_B02.dat`), and band names are
  `L1C_B2`/`L1C_B3`/`L1C_B4`/`L1C_B8` (not `B02`/`B03`). There are also
  multiple `LABEL_*.dat` files per split — only `LABEL_manual_hq.dat` is
  the real expert ground truth; the others (`LABEL_s2cloudless`,
  `LABEL_fmask`, `LABEL_sen2cor`, etc.) are outputs of OTHER cloud-detection
  algorithms, not ground truth. `download_cloudsen12.py` and
  `src/datasets/cloudsen12.py` were rewritten to match this real structure
  — default download is now 4 bands + the real expert label from the val
  split only, landing around ~1.3GB instead of 250GB.
- **GEO-Bench local folder layout, confirmed from a real download:**
  task folders are nested under a benchmark-version subfolder, not
  directly under `geobench_dir`:
  `geobench/classification_v1.0/m-bigearthnet/`,
  `geobench/segmentation_v1.0/m-cashew-plant/` (not `m-cashew-plantation`),
  `geobench/segmentation_v1.0/m-SA-crop-type/` (capital SA, not
  `m-sa-crop-type`). `configs/default.yaml` and both `geobench_*.py`
  wrappers now use the correct `benchmark_subdir` + exact folder names.

## Roadmap (6 months)

| Month | Milestone |
|---|---|
| 1 | Download + verify GEO-Bench and CloudSEN12+; confirm dataloaders run end-to-end |
| 2 | Baseline classification (m-bigearthnet) + baseline segmentation (m-cashew-plant) |
| 3 | Cloud-aware restoration module (CloudSEN12+), measure end-task gain |
| 4 | Cross-continent domain-shift experiment: train Benin, zero-shot test South Africa (`--ood`) |
| 5 | Lightweight/edge optimization (quantization, pruning) for Jetson-class deployment |
| 6 | Evaluation writeup, ablations, polish, portfolio/paper packaging |
