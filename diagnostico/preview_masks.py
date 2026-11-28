# preview_masks.py  (arquivo NOVO, na raiz do projeto)
import csv
from pathlib import Path
import tifffile as tif
import matplotlib.pyplot as plt

DIR_MASCARAS = Path("data/masks")
CSV_SELECAO = Path("selected.csv")

if not CSV_SELECAO.exists():
    raise SystemExit("rode select_masks.py antes: selected.csv nao encontrado")

with open(CSV_SELECAO, encoding="utf-8") as fh:
    registros = list(csv.DictReader(fh))

amostra = registros[:: max(1, len(registros) // 12)][:12]

fig, axes = plt.subplots(3, 4, figsize=(14, 10))
for ax, r in zip(axes.ravel(), amostra):
    m = tif.imread(DIR_MASCARAS / r["nome"])
    ax.imshow(m, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f'{r["nome"]}  {float(r["fracao"]):.1%}', fontsize=8)
    ax.axis("off")
for ax in axes.ravel()[len(amostra):]:
    ax.axis("off")

plt.tight_layout()
plt.savefig("amostra_mascaras.png", dpi=120)
print(f"{len(amostra)} mascaras salvas em amostra_mascaras.png")