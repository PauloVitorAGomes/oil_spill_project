"""Descobre em qual etapa a banda se perde: arquivo -> sar_to_unit -> dataset."""
import inspect
import numpy as np
import rasterio

from data import SARDataset, discover_pairs, split_by_image
from data import augmentations as aug
from utils.common import load_config

cfg = load_config("config/default.yaml")
pares = discover_pairs(cfg["paths"]["sar_root"])
_, val = split_by_image(pares, cfg["data"]["val_fraction"], cfg["seed"])

IDX = 6
img, msk = val[IDX]
print(f"=== val[{IDX}] = {img.name} ===\n")

print("1) LEITURA CRUA DO ARQUIVO")
with rasterio.open(img) as s:
    arr = s.read()
print(f"   shape={arr.shape} dtype={arr.dtype}")
for b in range(arr.shape[0]):
    print(f"   b{b+1}: min={arr[b].min():.3f} max={arr[b].max():.3f} "
          f"std={arr[b].std():.4f}")

print("\n2) FONTE DE sar_to_unit")
print(inspect.getsource(aug.sar_to_unit))

print("3) sar_to_unit ISOLADO")
try:
    y = aug.sar_to_unit(arr.astype("float32"),
                        cfg["data"]["db_min"], cfg["data"]["db_max"])
    y = np.asarray(y)
    print(f"   saida: shape={y.shape} min={np.nanmin(y):.4f} "
          f"max={np.nanmax(y):.4f} std={np.nanstd(y):.4f}")
    for b in range(y.shape[0] if y.ndim == 3 else 1):
        print(f"   b{b+1}: std={np.nanstd(y[b]):.4f}")
except Exception as e:
    print(f"   ERRO: {type(e).__name__}: {e}")

print("\n4) FONTE DE SARDataset.__getitem__")
print(inspect.getsource(SARDataset.__getitem__))

print("\n5) TENSOR FINAL DO DATASET")
ds = SARDataset(val, cfg, train=False)
x, t = ds[IDX]
for b in range(x.shape[0]):
    print(f"   b{b+1}: min={x[b].min():.4f} max={x[b].max():.4f} "
          f"std={x[b].std():.4f} mean={x[b].mean():.4f}")
print(f"   mascara: unique={t.unique().tolist()}")