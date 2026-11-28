from pathlib import Path
import numpy as np
import tifffile as tif

DIR_MASCARAS = Path("data/masks")

arquivos = sorted(DIR_MASCARAS.glob("*.tif"))
if not arquivos:
    arquivos = sorted(DIR_MASCARAS.rglob("*.tif"))
if not arquivos:
    raise SystemExit(f"nenhum .tif em {DIR_MASCARAS.resolve()}")

m = tif.imread(arquivos[0])
print("arquivo:", arquivos[0].name)
print("shape:", m.shape, "| dtype:", m.dtype, "| min:", m.min(), "| max:", m.max())
print("valores unicos:", np.unique(m)[:10])

linhas = sorted(
    ((f.name, float((tif.imread(f) > 0).mean())) for f in arquivos),
    key=lambda x: x[1],
)
print(f"\n{len(arquivos)} mascaras")
print("menores:", [(n, round(v, 4)) for n, v in linhas[:3]])
print("maiores:", [(n, round(v, 4)) for n, v in linhas[-3:]])

sel = [n for n, v in linhas if 0.02 <= v <= 0.40]
Path("selected.txt").write_text("\n".join(sel), encoding="utf-8")
print(f"\nselecionadas (2% a 40% de oleo): {len(sel)} de {len(arquivos)}")
print("lista salva em selected.txt")