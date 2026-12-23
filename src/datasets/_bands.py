"""Shared Sentinel-2 band alias resolution for GEO-Bench dataset wrappers."""
from typing import List, Optional, Sequence

# Maps common Sentinel-2 band IDs (matching CloudSEN12's B2/B3/B4/B8 RGB+NIR
# convention) to GEO-Bench's canonical SpectralBand names in task_specs.pkl.
SENTINEL2_TO_GEOBENCH_BANDS = {
    "B2": "02 - Blue",
    "L1C_B2": "02 - Blue",
    "B3": "03 - Green",
    "L1C_B3": "03 - Green",
    "B4": "04 - Red",
    "L1C_B4": "04 - Red",
    "B8": "08 - NIR",
    "L1C_B8": "08 - NIR",
}


def resolve_geobench_bands(
    band_names: Optional[Sequence[str]] = None,
    bands: Optional[Sequence[str]] = None,
) -> Optional[List[str]]:
    """Normalize band aliases (e.g., B2/B3/B4/B8) to GEO-Bench band names."""
    selected = band_names if band_names is not None else bands
    if selected is None:
        return None
    return [SENTINEL2_TO_GEOBENCH_BANDS.get(b, b) for b in selected]
