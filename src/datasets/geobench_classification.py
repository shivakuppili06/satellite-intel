"""
Classification dataset wrapper around GEO-Bench's "m-bigearthnet" task —
real BigEarthNet data (multi-label, real European countries), subsampled
by GEO-Bench's own curation to a GPU-friendly size.

API usage below was verified directly against the installed `geobench`
v1.1.0 source (geobench/dataset.py, geobench/label.py) rather than
assumed from documentation.
"""
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from ._bands import resolve_geobench_bands

try:
    from geobench import GeobenchDataset
except ImportError:
    GeobenchDataset = None  # lets the rest of the repo import without geobench installed


class GeoBenchClassificationDataset(Dataset):
    """
    Wraps GEO-Bench's m-bigearthnet (or any MultiLabelClassification/
    Classification) task.

    Args:
        geobench_dir: root GEO_BENCH_DIR path (where download_geobench.py put the data)
        dataset_name: GEO-Bench task folder name, default "m-bigearthnet"
        split: "train" | "valid" | "test"
        band_names: subset of bands to load; None loads the task's default bands
        transform: optional albumentations-style callable, applied to the
            channel-last numpy array before converting to a tensor
    """

    def __init__(
        self,
        geobench_dir: str,
        dataset_name: str = "m-bigearthnet",
        benchmark_subdir: str = "classification_v1.0",
        split: str = "train",
        band_names: Optional[list] = None,
        bands: Optional[list] = None,
        transform=None,
    ):
        """
        benchmark_subdir: the benchmark-version folder GEO-Bench nests task
        folders under locally (e.g. "classification_v1.0"), confirmed from
        a real downloaded copy — GEO-Bench does NOT put task folders
        directly under geobench_dir.
        """
        if GeobenchDataset is None:
            raise ImportError(
                "The 'geobench' package is required for this dataset. "
                "Install it with: pip install geobench"
            )

        dataset_dir = Path(geobench_dir) / benchmark_subdir / dataset_name
        if not dataset_dir.exists():
            raise FileNotFoundError(
                f"{dataset_dir} not found. Run "
                f"'python scripts/download_geobench.py --out {geobench_dir}' first, "
                f"and confirm the folder name under {geobench_dir}/{benchmark_subdir}/ "
                f"matches '{dataset_name}' exactly."
            )

        resolved_bands = resolve_geobench_bands(band_names=band_names, bands=bands)
        self.inner = GeobenchDataset(
            dataset_dir=str(dataset_dir),
            partition_name="default",
            split=split,
            band_names=resolved_bands,
            format="hdf5",
        )
        self.transform = transform

        # task_specs.label_type carries n_classes for both single- and
        # multi-label classification tasks (geobench/label.py).
        self.num_classes = self.inner.task_specs.label_type.n_classes
        self.is_multilabel = hasattr(self.inner.task_specs.label_type, "class_name")

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, idx: int):
        sample = self.inner[idx]  # geobench.dataset.Sample

        # pack_to_3d requires explicit band_names; reuse what the inner
        # dataset resolved so "default bands" behavior is preserved.
        image, _ = sample.pack_to_3d(band_names=self.inner.band_names, resample=True)
        image = image.astype(np.float32)
        # GEO-Bench stores raw Sentinel-2 reflectance; keep the standard
        # BigEarthNet 0-10000 -> 0-1 scaling.
        image = np.clip(image / 10000.0, 0.0, 1.0)

        if self.transform:
            image = self.transform(image=image)["image"]
        image = torch.as_tensor(image).permute(2, 0, 1).float()  # (C,H,W)

        # sample.label is already a numpy array for MultiLabelClassification
        # (shape (n_classes,), values in {0,1}), or a plain int for
        # single-label Classification.
        if isinstance(sample.label, np.ndarray):
            target = torch.as_tensor(sample.label, dtype=torch.float32)
        else:
            target = torch.zeros(self.num_classes, dtype=torch.float32)
            target[int(sample.label)] = 1.0

        return image, target
