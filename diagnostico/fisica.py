import numpy as np
import rasterio
from data import SARDataset, discover_pairs
from utils.common import load_config

cfg = load_config("config/default.yaml")
pares = discover_pairs(cfg["paths"]["sar_root"])
ds = SARDataset(pares, cfg, train=False)
ds._palette = ds._build_palette() if ds._palette is None else ds._palette

difs, usadas = [], 0
for i in range(len(ds)):
    ip, mp = ds.pairs[i]
    with rasterio.open(ip) as s:
        vv = s.read(1).astype("float32")
    with rasterio.open(mp) as s:
        m = s.read()
    idx = ds._to_index(m)
    oleo = idx == 1
    if oleo.sum() < 200:
        continue
    usadas += 1
    difs.append(float(vv[oleo].mean() - vv[~oleo].mean()))

print(f"amostras com oleo: {usadas}")
if difs:
    print(f"VV dentro - VV fora: media {np.mean(difs):+.2f} dB "
          f"| min {np.min(difs):+.2f} | max {np.max(difs):+.2f}")
    print(f"negativas (esperado): {sum(d < 0 for d in difs)} de {len(difs)}")