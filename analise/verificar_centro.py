"""Mede a fracao de oleo na cena inteira e em recortes centrais de varios tamanhos."""
import numpy as np
import rasterio

from data import discover_pairs, split_by_image
from utils.common import load_config

ALVOS = ["00800", "00927"]
LADOS = [128, 256, 512]

cfg = load_config("config/default.yaml")
seed = int(cfg["data"].get("split_seed", cfg.get("seed", 42)))
pares = discover_pairs(cfg["paths"]["sar_root"])
_, val = split_by_image(pares, cfg["data"]["val_fraction"], seed)
mascaras = {m.stem: m for _, m in val}

cabecalho = f"{'cena':8s} {'forma':14s} {'cena inteira':>13s}"
for lado in LADOS:
    cabecalho += f" {('centro ' + str(lado)):>12s}"
print(cabecalho)

for k in ALVOS:
    if k not in mascaras:
        print(f"{k}: fora da validacao")
        continue
    with rasterio.open(str(mascaras[k])) as s:
        m = s.read(1)

    total = 100.0 * float((m > 0).mean())
    linha = f"{k:8s} {str(m.shape):14s} {total:12.1f}%"

    for lado in LADOS:
        h, w = m.shape
        h0, w0 = h // 2 - lado // 2, w // 2 - lado // 2
        jan = m[h0:h0 + lado, w0:w0 + lado]
        linha += f" {100.0 * float((jan > 0).mean()):11.1f}%"

    print(linha)