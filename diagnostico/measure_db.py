"""Mede a faixa real de dB das imagens e sugere db_min / db_max."""
import sys
from pathlib import Path

import numpy as np
import rasterio

ORIGEM = Path(sys.argv[1] if len(sys.argv) > 1 else r"D:/oil_data/extracted")
LIMITE = int(sys.argv[2]) if len(sys.argv) > 2 else 150

tifs = sorted(p for p in ORIGEM.rglob("*") if p.suffix.lower() in {".tif", ".tiff"})[:LIMITE]
if not tifs:
    raise SystemExit(f"Nenhum TIFF encontrado em {ORIGEM}")

print(f"Lendo {len(tifs)} imagens de {ORIGEM}")

por_banda = {}
for p in tifs:
    with rasterio.open(p) as src:
        for b in range(1, src.count + 1):
            arr = src.read(b).astype(np.float32)
            arr = arr[np.isfinite(arr)]
            por_banda.setdefault(b, []).append(arr)

for b, blocos in sorted(por_banda.items()):
    v = np.concatenate(blocos)
    p1, p99 = np.percentile(v, [1, 99])
    print(
        f"banda {b}: min={v.min():.2f} p1={p1:.2f} "
        f"mediana={np.median(v):.2f} p99={p99:.2f} max={v.max():.2f}"
    )

print("\nSugestao para o YAML: use os valores de p1 e p99 da banda 1 e 2.")
print("Se a faixa nao estiver entre -35 e 15, as imagens NAO estao em dB.")