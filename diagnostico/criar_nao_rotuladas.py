"""Cria pasta de imagens nao rotuladas do IPICYT com hardlinks (custo zero de disco)."""
import os
from pathlib import Path

EXTRAIDAS = Path(r"D:/oil_data/01_Train_Val_Oil_Spill_images/Oil")
SELECIONADOS = Path("selected.txt")
DESTINO = Path(r"D:/oil_data/unlabeled_ipicyt")

selecionados = {Path(l.strip()).stem
                for l in SELECIONADOS.read_text(encoding="utf-8").splitlines()
                if l.strip()}
DESTINO.mkdir(parents=True, exist_ok=True)

novos, repetidos, falhas = 0, 0, 0
for p in EXTRAIDAS.rglob("*"):
    if not p.is_file() or p.suffix.lower() not in {".tif", ".tiff"}:
        continue
    if p.stem in selecionados:
        continue
    alvo = DESTINO / p.name
    if alvo.exists():
        repetidos += 1
        continue
    try:
        os.link(p, alvo)
        novos += 1
    except OSError:
        falhas += 1

print(f"hardlinks criados: {novos} | ja existiam: {repetidos} | falhas: {falhas}")
print(f"total na pasta: {len(list(DESTINO.glob('*.tif')))}")
print(f"excluidos por estarem rotulados: {len(selecionados)}")