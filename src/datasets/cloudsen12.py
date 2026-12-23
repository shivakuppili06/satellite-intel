"""
CloudSEN12-high cloud segmentation dataset.

CORRECTED against the real Hugging Face file listing (fetched live):
    https://huggingface.co/datasets/csaybar/CloudSEN12-high/tree/main/val

Real file layout (not what earlier versions of this file assumed):
    data/raw/cloudsen12/<split>/L1C_B2.dat      (Blue,  int16, 280MB @ val)
    data/raw/cloudsen12/<split>/L1C_B3.dat      (Green)
    data/raw/cloudsen12/<split>/L1C_B4.dat      (Red)
    data/raw/cloudsen12/<split>/L1C_B8.dat      (NIR)
    data/raw/cloudsen12/<split>/LABEL_manual_hq.dat   (expert label, int8)

Files are nested under a per-split folder (val/, train/, test/), and each
file is a flat memmap of shape (N, 512, 512) — N differs per split and is
inferred here from file size, same approach as before, just corrected
paths and band names.

LABEL_manual_hq is the real expert-annotated ground truth. The repo also
contains several OTHER "LABEL_*" files (LABEL_s2cloudless, LABEL_fmask,
LABEL_sen2cor, etc.) which are outputs of other cloud-detection
*algorithms*, not ground truth — do not substitute those in as if they
were labels.
"""
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

PATCH_SIZE = 512
BAND_DTYPE = np.int16
TARGET_DTYPE = np.int8
DEFAULT_BANDS = ["L1C_B2", "L1C_B3", "L1C_B4", "L1C_B8"]  # Blue, Green, Red, NIR
DEFAULT_LABEL = "LABEL_manual_hq"


class CloudSEN12Dataset(Dataset):
    def __init__(
        self,
        processed_path: str,
        split: str = "val",
        bands: Optional[List[str]] = None,
        label_name: str = DEFAULT_LABEL,
        max_label_fraction: Optional[float] = None,
        transform=None,
    ):
        """
        processed_path: directory containing the per-split subfolders
            downloaded by scripts/download_cloudsen12.py (points at
            data/raw/cloudsen12 — files live under <processed_path>/<split>/).
        split: "train" | "val" | "test" — matches the folder name.
        label_name: which LABEL_*.dat file to use as ground truth. Default
            is LABEL_manual_hq, the real expert annotation.
        max_label_fraction: if set, use only this fraction of the split
            (first N*fraction patches) — reproduces the low-label-data
            regime used in the "supervision dip" experiments.
        """
        self.root = Path(processed_path) / split
        self.split = split
        self.bands = bands or DEFAULT_BANDS
        self.transform = transform

        target_path = self.root / f"{label_name}.dat"
        if not target_path.exists():
            raise FileNotFoundError(
                f"{target_path} not found. Run "
                f"'python scripts/download_cloudsen12.py --out {processed_path} "
                f"--splits {split}' first, and confirm the label file name "
                f"matches '{label_name}.dat' under that split's folder."
            )

        n_bytes = target_path.stat().st_size
        itemsize = np.dtype(TARGET_DTYPE).itemsize
        n_patches = n_bytes // (PATCH_SIZE * PATCH_SIZE * itemsize)
        if n_patches * PATCH_SIZE * PATCH_SIZE * itemsize != n_bytes:
            raise ValueError(
                f"{target_path} size does not divide evenly into "
                f"(N, {PATCH_SIZE}, {PATCH_SIZE}) int8 patches — "
                f"the real file layout may differ from what's assumed here."
            )

        if max_label_fraction is not None:
            n_patches = max(1, int(n_patches * max_label_fraction))
        self.n_patches = n_patches

        shape = (n_patches, PATCH_SIZE, PATCH_SIZE)
        self.target_mm = np.memmap(target_path, dtype=TARGET_DTYPE, mode="r", shape=shape)

        self.band_mms = {}
        for band in self.bands:
            band_path = self.root / f"{band}.dat"
            if not band_path.exists():
                raise FileNotFoundError(
                    f"{band_path} not found — check the actual downloaded band "
                    f"file names (e.g. 'L1C_B2.dat', not 'B02.dat') and update "
                    f"DEFAULT_BANDS / the --bands arg accordingly."
                )
            self.band_mms[band] = np.memmap(
                band_path, dtype=BAND_DTYPE, mode="r", shape=shape
            )

    def __len__(self) -> int:
        return self.n_patches

    def __getitem__(self, idx: int):
        band_arrays = [np.array(self.band_mms[b][idx]).astype(np.float32) for b in self.bands]
        image = np.stack(band_arrays, axis=-1)  # (H, W, C)
        # Sentinel-2 L1C reflectance is typically scaled 0-10000; clip defensively.
        image = np.clip(image / 10000.0, 0.0, 1.0)

        mask = np.array(self.target_mm[idx]).astype(np.int64)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = torch.as_tensor(augmented["image"]).permute(2, 0, 1).float()
            mask = torch.as_tensor(augmented["mask"]).long()
        else:
            image = torch.as_tensor(image).permute(2, 0, 1).float()
            mask = torch.as_tensor(mask).long()

        return image, mask
