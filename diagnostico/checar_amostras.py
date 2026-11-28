import torch
from data import SARDataset, discover_pairs, split_by_image
from utils.common import load_config

cfg = load_config("config/default.yaml")
pares = discover_pairs(cfg["paths"]["sar_root"])
_, val = split_by_image(pares, cfg["data"]["val_fraction"], cfg["seed"])
ds = SARDataset(val, cfg, train=False)

for i in range(len(ds)):
    x, y = ds[i]
    oleo = (y == 1).float().mean().item() * 100
    print(f"idx {i:3d} | VV mean={x[0].mean():.4f} std={x[0].std():.4f} "
          f"| VH mean={x[1].mean():.4f} | classes={torch.unique(y).tolist()} "
          f"| oleo={oleo:.1f}%")