"""Mostra dtype e faixa real das bandas, na copia e no original."""
import numpy as np
import rasterio
from pathlib import Path

from data import discover_pairs, split_by_image
from utils.common import load_config

RAIZ_ORIG = Path(r"D:/oil_data/extracted")

cfg = load_config("config/default.yaml")
pares = discover_pairs(cfg["paths"]["sar_root"])
_, val = split_by_image(pares, cfg["data"]["val_fraction"], cfg["seed"])


def raio_x(caminho, rotulo):
    try:
        with rasterio.open(caminho) as s:
            a = s.read()
            print(f"{rotulo}: {caminho.name}")
            print(f"   bandas={s.count} dtype={s.dtypes[0]} {s.width}x{s.height}")
            for b in range(s.count):
                v = a[b].astype("float64")
                print(f"   b{b+1}: min={np.nanmin(v):.4g} max={np.nanmax(v):.4g} "
                      f"mean={np.nanmean(v):.4g} std={np.nanstd(v):.4g} "
                      f"p1={np.nanpercentile(v, 1):.4g} p99={np.nanpercentile(v, 99):.4g}")
    except Exception as e:
        print(f"{rotulo}: ERRO {type(e).__name__}: {e}")


for i in (6, 14, 2, 7):          # dois com óleo, dois sem
    img, _ = val[i]
    print(f"\n=== idx {i} ===")
    raio_x(img, "COPIA")

    achados = list(RAIZ_ORIG.rglob(img.name)) if RAIZ_ORIG.is_dir() else []
    if achados:
        raio_x(achados[0], "ORIGINAL")
    else:
        print(f"ORIGINAL: nao encontrado ({img.name})")