"""Leitura e escrita de GeoTIFF preservando georreferenciamento."""
from pathlib import Path

import numpy as np
import rasterio


def read_scene(path):
    with rasterio.open(path) as src:
        return {
            "image": src.read(1),
            "profile": src.profile.copy(),
            "transform": src.transform,
            "crs": src.crs,
            "bounds": src.bounds,
        }


def write_prediction(path, class_map, oil_prob, entropy, confidence, profile):
    """GeoTIFF de 4 bandas float32: classe, prob. de óleo, entropia, confiança."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    prof = profile.copy()
    prof.update(count=4, dtype="float32", compress="deflate", nodata=None)

    stack = np.stack([
        class_map.astype(np.float32),
        oil_prob.astype(np.float32),
        entropy.astype(np.float32),
        confidence.astype(np.float32),
    ])
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(stack)
        dst.set_band_description(1, "classe")
        dst.set_band_description(2, "prob_oleo")
        dst.set_band_description(3, "entropia")
        dst.set_band_description(4, "confianca")
    return path