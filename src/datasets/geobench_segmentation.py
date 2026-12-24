"""
Segmentation dataset wrapper around GEO-Bench's cross-hemisphere tasks:
    m-cashew-plantation  (Benin, Africa)
    m-sa-crop-type       (South Africa, Africa)

Both use geobench's SemanticSegmentation label type, which stores a
per-pixel (H, W) integer mask — verified directly against
geobench/label.py and geobench/dataset.py.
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
    GeobenchDataset = None


class GeoBenchSegmentationDataset(Dataset):
    """
    Wraps a single GEO-Bench segmentation task directory.

    Args:
        geobench_dir: root GEO_BENCH_DIR path
        dataset_name: e.g. "m-cashew-plantation" or "m-sa-crop-type"
        split: "train" | "valid" | "test"
        band_names: subset of bands to load; None loads the task's default bands
        transform: optional callable(image=..., mask=...) -> {"image":..., "mask":...}
    """

    def __init__(
        self,
        geobench_dir: str,
        dataset_name: str,
        benchmark_subdir: str = "segmentation_v1.0",
        split: str = "train",
        band_names: Optional[list] = None,
        bands: Optional[list] = None,
        transform=None,
    ):
        """
        benchmark_subdir: the benchmark-version folder GEO-Bench nests task
        folders under locally (e.g. "segmentation_v1.0"), confirmed from a
        real downloaded copy.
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
                f"matches '{dataset_name}' exactly (e.g. 'm-cashew-plant', 'm-SA-crop-type')."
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
        self.num_classes = self.inner.task_specs.label_type.n_classes

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, idx: int):
        sample = self.inner[idx]

        image, _ = sample.pack_to_3d(band_names=self.inner.band_names, resample=True)
        image = np.clip(image.astype(np.float32) / 10000.0, 0.0, 1.0)

        # For SemanticSegmentation tasks, sample.label is a Band whose
        # .data holds the (H, W) integer mask.
        label_band = sample.label
        mask = np.asarray(label_band.data if hasattr(label_band, "data") else label_band)
        mask = mask.astype(np.int64)
        if mask.ndim == 3:
            mask = mask.squeeze()

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = torch.as_tensor(augmented["image"]).permute(2, 0, 1).float()
            mask = torch.as_tensor(augmented["mask"]).long()
        else:
            image = torch.as_tensor(image).permute(2, 0, 1).float()
            mask = torch.as_tensor(mask).long()

        return image, mask
