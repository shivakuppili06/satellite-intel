# Satellite Image Intelligence — Multi-Task Pipeline

Experimental satellite image intelligence pipeline combining:
- **Classification** — GEO-Bench `m-bigearthnet` (real BigEarthNet data, 43-class multi-label, 10 real European countries)
- **Segmentation** — GEO-Bench `m-cashew-plant` (Benin) + `m-SA-crop-type` (South Africa) — real cross-hemisphere domain-shift pair
- **Cloud and shadow masking** — CloudSEN12+ (separate source — not part of GEO-Bench, confirmed by inspecting the installed package)

## Satellite Intel web app

Explore six Benin scenes, compare model predictions with a satellite image,
or upload a four-band tile, JPG or PNG. The app includes a searchable local library,
adjustable overlays, a vegetation index and PNG, TIFF and JSON exports.

From the project root, with the Python dependencies and four matched study
checkpoints available, run the following commands for the server and tests.

```powershell
.\venv\Scripts\python.exe webapp/server.py
# In another terminal
.\venv\Scripts\python.exe -m unittest webapp.test_server -v
```

Open [Scene explorer](http://127.0.0.1:8787/). To try a complete upload,
choose **Export → Four-band source**, then **Upload image** and select the TIFF.
The first launch processes sample tiles when the Benin dataset is present.
For four-band scenes, **All Three** uses `multitask_best.pt` by default. The
selector also offers **Segmentation Only**, **Seg + Classification** and
**Seg + Cloud**. Each model runs its enabled heads on one shared encoder pass.
The selector shows saved study scores alongside the current tile predictions.
South African scores come from adapted probes with a different label set.
The weights in `outputs/matched/checkpoints/`, the dataset
and the SQLite database are local files excluded from version control.

### Architecture and API

The responsive JavaScript client requests JSON metadata and separate image
layers from a Python HTTP server. CPU inference uses the saved ResNet-50.
SQLite stores source bytes, numeric class IDs, previews and statistics in
one transaction per scene in `outputs/atlas.sqlite3`. This single-user app
binds to loopback. It has no authentication or public deployment configuration.

| Method | Route | Response |
|---|---|---|
| GET | `/api/scenes` | Scene metadata, distributions and color palettes |
| POST | `/api/scenes` | A new scene ID after inference. Send raw bytes with content type `image/tiff`, `image/jpeg` or `image/png` and optional URL-encoded `X-Name`. |
| GET | `/api/scenes/{id}/{layer}` | Original file for `source` or PNG for `rgb`, `mask`, `labels` `cloud` or `ndvi` |
| GET | `/api/scenes/{id}/prediction?model=multitask` | Model-specific scores and counts. Use the same query on mask, labels and cloud layers. |

JPG and PNG screenshots up to 12 MiB and 24 megapixels support an RGB color overlay. The app counts pixels where green exceeds both red and blue by at least 10 on a 0?255 scale in a preview up to 2048 pixels per side. RGB scenes omit model labels and NDVI.

For model inference and NDVI, use one uncompressed, strip-based 256 × 256 TIFF with B2, B3, B4 and B8
in that order, up to 2 MiB. The app assumes values above one use a 10,000
scale. Supply reflectance data, since an ordinary RGBA image has no NIR band.
Numeric classes reflect the dataset metadata. The NDVI preview groups
valid pixels into five ranges and excludes zero denominators.

## Cross-hemisphere transfer study

Does adding cloud masking improve crop segmentation transfer from Benin to South Africa?
The source decoder learns seven classes. Each probe freezes the encoder, replaces the
last layer and trains the decoder on ten South African classes for 15 epochs.
Compare **South Africa test mIoU across regimes**. The two countries have different
label sets, so their score difference cannot isolate geographic shift.

| Source training | Benin valid mIoU | South Africa test mIoU | South Africa recalibrated mIoU |
|---|---:|---:|---:|
| Segmentation (FP32 transfer after instability) | 78.15% | 5.72% | 5.21% |
| Segmentation + classification | 58.79% | 9.33% | 11.25% |
| Segmentation + cloud | 58.92% | 8.85% | 5.73% |
| All three | 56.43% | 7.69% | 5.50% |

With original batch normalization statistics, adding cloud masking raised
South Africa test mIoU by 3.13 percentage points over segmentation alone.
Adding classification gave the highest test mIoU under both conditions.
Recalibration helped only the classification pair. The three-task model
dropped by 2.19 points after recalibration. These are single-seed results.

The three-task model reached 35.25% micro-F1 and 43.08% micro-average
precision on 1,000 classification validation images. Benin validation mIoU
was 56.43% on 400 tiles. Cloud mIoU was 30.94% on 535 training tiles.

### Encoder differences between the two validation sets

Each value is the L2 distance between the two channel-mean vectors divided
by the sum of their L2 norms. We used 400 Benin and 1,000 South African
validation tiles. Smaller values indicate more similar channel means.

| Source | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---:|---:|---:|---:|
| Segmentation (FP32 transfer) | 0.9718 | 0.9971 | 0.9983 | 0.9991 |
| Segmentation + classification | 0.7240 | 0.5767 | 0.3668 | 0.6635 |
| Segmentation + cloud | 0.2184 | 0.3001 | 0.3473 | 0.8212 |
| All three | 0.2820 | 0.3421 | 0.3653 | 0.8213 |

Both segmentation-only South Africa probes and the recalibrated multitask
probe switched to FP32 after numerical instability. Other probes used mixed
precision. These differences may affect comparisons. The downloaded CloudSEN12+
`val` split was used in training, so no held-out cloud test accuracy is claimed.

At seed 42, smaller layer-4 mean drift ranked the models in the same order
as higher standard South Africa test mIoU. Classification paired with
segmentation had 0.6635 drift and 9.33% mIoU, cloud masking had 0.8212 and
8.85%, all three had 0.8213 and 7.69%, and segmentation alone (FP32 transfer)
had 0.9991 and 5.72%. Cloud masking had the lowest drift in layers 1 through
3 but ranked second on transfer. The middle layer-4 values nearly tie. Four
models, a precision difference and a changed ranking after recalibration
limit this to a descriptive association. See [all 16 measurements](results/feature_shift.csv).

### Standard transfer across two seeds

| Source | Seed 42 SA | Seed 43 SA | SA mean ± SD | Benin validation mean ± SD |
|---|---:|---:|---:|---:|
| Segmentation + classification (mixed precision) | 9.33% | 8.56% | 8.95 ± 0.54% | 58.04 ± 1.07% |
| Segmentation only (FP32 transfer after instability) | 5.72% | 7.58% | 6.65 ± 1.32% | 79.05 ± 1.28% |

The classification pair led the baseline on South African test mIoU in both runs.
Its lead narrowed from 3.62 to 0.98 percentage points, averaging 2.30 points
using unrounded scores. The paired differences had a sample SD of 1.86
points. The direction held, but the evidence remains preliminary.
Two seeds establish the observed ordering only. They cannot establish
statistical significance, a stable effect size or a causal explanation.
The comparison with all three tasks and the recalibrated results remain
single-seed observations. SD is the sample standard deviation across seeds.

[Per-seed scores](results/seed_results.csv) · [Summary](results/seed_summary.csv) · [Original four-model results](results/results.csv)

### Generalization check on the selected seed-42 checkpoints

| Model | Train loss | Validation loss | Train mIoU | Validation mIoU | Gap |
|---|---:|---:|---:|---:|---:|
| Segmentation only (FP32 transfer) | 0.0254 | 1.2887 | 99.23% | 78.12% | 21.11 pp |
| All three | 0.7388 | 2.1059 | 80.11% | 56.41% | 23.70 pp |

The [audit](results/loss_audit.csv) measured both splits in FP32 evaluation
mode. The baseline nearly fit the training set. The three-task model had
the larger mIoU gap and the larger increase in cross-entropy. Both gaps
are consistent with overfitting. The audit cannot prove memorization,
quantify any inflation in the baseline validation score, or assess the
classification pair, which was outside this audit. The logged three-task
segmentation loss of 0.0057 at epoch 50 differs sharply from the fixed
checkpoint training loss of 0.7388. Training used changing weights and
batch statistics. Evaluation used saved weights and fixed statistics.
The audit cannot separate these effects or identify the onset of overfitting.
These measurements are separate from the original mixed-precision evaluation.

### Replication and demo checks

The four-model comparison used seed 42. Run `python scripts/seed_study.py` after the
matched study to fit only the classification pair and segmentation baseline
at seed 43. Each model gets 50 source epochs and one 15-epoch plain
transfer run. Keep one queue active. Recovery uses separate seed
folders. The script emits raw scores and reports mean and sample standard
deviation in percentage points only for complete two-seed groups.
Repeating seeds measures sensitivity to initialization and sample order.
It cannot resolve the FP32 versus mixed-precision comparison.

Run `python scripts/loss_audit.py` once to compare pixel cross-entropy and
mIoU for the selected seed-42 baseline and three-task checkpoints on all
1,350 training and 400 validation images in FP32 evaluation mode. This
checks the generalization gap at the saved weights. Historical validation
loss curves cannot be reconstructed from the best and last checkpoints.

The local explorer displays the three highest sigmoid scores using the
GEO-Bench class names and the mean winning pixel probability for each mask.
These scores are uncalibrated. Crop masks retain numeric class IDs.
`python scripts/package_demo.py` creates a local archive with four source
models, code, pinned dependencies and installation instructions. Keep
the server bound to localhost. The archive excludes user uploads and data.

Future work includes dedicated RGB modelling, ONNX and INT8 conversion,
an independent cloud test set and improving South Africa generalization.

The local smoke test uses two samples and random initialization for engineering checks only.

### Run from the repository root after dataset setup

```powershell
.\venv\Scripts\python.exe scripts/smoke.py
.\venv\Scripts\python.exe scripts/preview.py --index 0
.\venv\Scripts\python.exe scripts/experiment.py --dry-run
.\venv\Scripts\python.exe scripts/experiment.py --out outputs/comparison --batch-size 2
```

The preview writes outputs/preview.png from the historical multitask checkpoint.
Use --checkpoint to choose another three-head model. Class IDs are zero-based.
The experiment needs a new output directory, several GB of checkpoint space and
pretrained weights (downloaded on first use). A CUDA runtime is recommended.
It trains all four sources for 50 epochs by default with one Benin loader per epoch
and equal update counts. Auxiliary loaders cycle as needed. Best checkpoints use
lowest training loss. The runner saves run.yaml, checkpoints, probe JSON, results.csv
and feature_shift.csv. Add --bn-recal for a separate probe with one unlabeled
South Africa train pass before decoder adaptation. The CloudSEN12 val split is
used for training here, so cloud evaluation on that split is a training diagnostic.

### Recoverable four-model comparison

Run from the repository root with the CUDA environment active. On the local
Windows installation the CUDA packages are in `outputs/cuda`.

```powershell
$env:PYTHONPATH = "$PWD\outputs\cuda;$PWD"
$env:SATELLITE_MULTITASK_BN_FP32 = "1"
.\venv\Scripts\python.exe -u scripts/experiment.py --out outputs/matched --recover --bn-recal
```

Run one copy at a time. After an interruption, repeat the same command.
Each completed epoch saves weights, optimizer, scheduler, mixed-precision
state and best loss. An interrupted epoch restarts from the beginning.
The runner skips completed probe reports. Use a new folder for changed settings.

The order is segmentation with cloud masking, segmentation with classification,
segmentation alone, then all three tasks. Each source trains for 50 epochs.
Each frozen encoder is tested with two 15-epoch South Africa decoder runs,
one using the original batch normalization statistics and one recalibrated
on target training tiles before adaptation. Compare South Africa mean IoU
within the same condition. The primary contrast is cloud plus segmentation
minus segmentation alone with the original statistics.

The [local results table](outputs/matched/study-results.md) and
[comparison report](outputs/matched/transfer-study.pdf) update after
each probe and after feature analysis. Missing scores are pending. The
`outputs/matched` directory also holds the probe JSON files with per-class IoU,
pixel accuracy and confusion matrices (rows are true classes), `results.csv`
and `feature_shift.csv`. Regenerate the PDF with
`python scripts/study_report.py outputs/matched`. Generated data stays local.

### Earlier Benin model

The recovered epoch 28 model reached 84.52% pixel accuracy and 70.54% mean
IoU on 400 validation images. A combined fine-tuning trial peaked at 61.93%
pixel accuracy. On the first 32 validation images the original model scored
81.55% in the original orientation, 36.45% after a horizontal flip and 23.70%
after a 90-degree rotation, with predictions transformed back before scoring.
This small check suggests orientation sensitivity. It cannot separate the
effects of loss and learning rate during fine-tuning. The controlled study
keeps the original orientation. The 95% validation target remains open.

### Feature drift

```bash
python scripts/feature_shift.py outputs/checkpoints/segmentation_epoch50.pt outputs/checkpoints/multitask_epoch50.pt --samples 32 --out outputs/baseline32.csv
```

For each ResNet stage, pool each channel over validation tiles and spatial positions.
Compare country vectors of means and population variances separately using
||a-b|| / (||a|| + ||b||), with identical zero vectors scored zero.
Omit --samples for full validation. A local seed-42 sample of 32 tiles per country gave

| Stage | Segmentation mean drift | Multitask mean drift | Segmentation variance drift | Multitask variance drift |
|---|---:|---:|---:|---:|
| 1 | 0.8550 | 0.2419 | 0.8902 | 0.7324 |
| 2 | 0.7629 | 0.4346 | 0.7655 | 0.7499 |
| 3 | 0.7202 | 0.3943 | 0.7378 | 0.7194 |
| 4 | 0.7820 | 0.5797 | 0.7191 | 0.7138 |

Lower drift alone does not establish useful transfer. The old multitask model
also scored poorly on Benin. Use the matched runs to evaluate the auxiliary tasks.

## Why GEO-Bench

Earlier drafts of this project patched together EuroSAT + DFC2020 +
CloudSEN12 to fit disk constraints, but EuroSAT's domain-shift split was
synthetic, not real geographic diversity. GEO-Bench is a single,
harmonized benchmark package (`pip install geobench`, verified v1.1.0 on
PyPI) that keeps the **real** BigEarthNet multi-country diversity and
adds **real** cross-hemisphere segmentation (Benin vs. South Africa),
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
