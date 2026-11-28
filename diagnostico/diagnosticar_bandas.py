"""Verifica bandas e validade dos TIFs originais e dos patches preparados."""
import numpy as np
import rasterio
from pathlib import Path

from data import discover_pairs, split_by_image
from utils.common import load_config


def estatisticas(path):
    with rasterio.open(path) as src:
        n = src.count
        info = {"bands": n, "dtype": src.dtypes[0], "w": src.width, "h": src.height}
        for b in range(1, n + 1):
            a = src.read(b, out_shape=(min(512, src.height), min(512, src.width))).astype("float32")
            info[f"b{b}"] = (float(np.nanmin(a)), float(np.nanmax(a)),
                             float(np.nanmean(a)), float(np.nanstd(a)))
        return info


def mostrar(titulo, caminho):
    try:
        s = estatisticas(caminho)
    except Exception as ex:
        print(f"{titulo}: ERRO {type(ex).__name__} — {caminho.name}")
        return
    print(f"{titulo}: {caminho.name} | {s['bands']} banda(s) {s['dtype']} "
          f"{s['w']}x{s['h']}")
    for b in range(1, s["bands"] + 1):
        mn, mx, me, sd = s[f"b{b}"]
        flag = "  <-- VAZIA" if sd < 1e-8 else ""
        print(f"   banda {b}: min={mn:.4g} max={mx:.4g} mean={me:.4g} std={sd:.4g}{flag}")


cfg = load_config("config/default.yaml")
pares = discover_pairs(cfg["paths"]["sar_root"])
_, val = split_by_image(pares, cfg["data"]["val_fraction"], cfg["seed"])

print(f"Total de pares: {len(pares)} | validação: {len(val)}\n")

print("=== PATCHES PREPARADOS (5 primeiros da validação) ===")
for img, msk in val[:5]:
    mostrar("IMG", img)
    mostrar("MSK", msk)
    print()

print("=== ORIGINAIS DO DATASET (procura onde os patches foram gerados) ===")
raiz = Path(cfg["paths"]["sar_root"])
orig = sorted(list(raiz.rglob("*_*VV*.tif")) + list(raiz.rglob("*_*vv*.tif")))
print(f"arquivos VV encontrados: {len(orig)}")
for p in orig[:5]:
    mostrar("ORIG", p)