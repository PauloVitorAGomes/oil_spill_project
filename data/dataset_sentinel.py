"""Datasets para cenas Sentinel-1 do Brasil: não rotuladas e de inferência."""
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from .augmentations import sar_to_unit, get_unlabeled_transforms, add_speckle


def list_tifs(root, recursive=True):
    root = Path(root)
    pattern = "**/*.tif" if recursive else "*.tif"
    files = sorted([p for p in root.glob(pattern) if p.suffix.lower() in {".tif", ".tiff"}])
    files += sorted([p for p in root.glob(pattern.replace(".tif", ".tiff"))])
    if not files:
        raise FileNotFoundError(f"Nenhum GeoTIFF encontrado em {root}")
    return files


class SentinelUnlabeledDataset(Dataset):
    """Patches sem rótulo. Retorna (limpo, com speckle) para o Mean Teacher."""

    def __init__(self, paths, cfg):
        self.paths = paths
        d = cfg["data"]
        self.bands = list(d.get("bands", [1]))
        self.db_min = d["db_min"]
        self.db_max = d["db_max"]
        self.tf = get_unlabeled_transforms(d["patch_size"])
        self.rng = np.random.default_rng(cfg.get("seed", 42))
        
    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with rasterio.open(self.paths[i]) as src:
            raw = src.read(self.bands).astype(np.float32)
        img = np.stack([sar_to_unit(b, self.db_min, self.db_max) for b in raw], axis=-1)
        crop = self.tf(image=img)["image"].astype(np.float32)
        clean = np.ascontiguousarray(np.transpose(crop, (2, 0, 1)))
        noisy = add_speckle(clean, rng=self.rng)
        return torch.from_numpy(clean), torch.from_numpy(noisy)