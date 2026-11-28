import numpy as np
from data import SARDataset, discover_pairs, split_by_image
from data.augmentations import sar_to_unit
from utils.common import load_config

cfg = load_config("config/default.yaml")
pares = discover_pairs(cfg["paths"]["sar_root"])
_, val = split_by_image(pares, cfg["data"]["val_fraction"], cfg["seed"])
ds = SARDataset(val, cfg, train=False)

print("idx | oleo%   | b1 std | b2 std | b1 mean | b2 mean")
for i in range(len(ds)):
    x, y = ds[i]
    oleo = (y == 1).float().mean().item() * 100
    print(f"{i:3d} | {oleo:5.1f}% | {x[0].std():.4f} | {x[1].std():.4f} "
          f"| {x[0].mean():.4f} | {x[1].mean():.4f}")