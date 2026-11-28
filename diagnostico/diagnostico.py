"""Diagnostico: onde estao os tif do dataset e quais estao rotulados."""
from pathlib import Path

CANDIDATOS = [
    Path(r"D:/oil_data/extracted"),
    Path(r"D:/oil_data"),
    Path(r"C:/DL/oil_spill_project"),
]

selecionados = {Path(l.strip()).stem
                for l in Path("selected.txt").read_text(encoding="utf-8").splitlines()
                if l.strip()}
print(f"stems em selected.txt: {len(selecionados)}")
print(f"exemplos: {sorted(selecionados)[:5]}\n")

for raiz in CANDIDATOS:
    print(f"=== {raiz} | existe: {raiz.exists()} ===")
    if not raiz.exists():
        continue
    tifs = [p for p in raiz.rglob("*")
            if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}]
    print(f"tif encontrados: {len(tifs)}")
    pais = {}
    for p in tifs:
        pais[p.parent] = pais.get(p.parent, 0) + 1
    for d, n in sorted(pais.items(), key=lambda kv: -kv[1])[:8]:
        print(f"   {n:6d}  {d}")
    if tifs:
        rotulados = sum(1 for p in tifs if p.stem in selecionados)
        print(f"   rotulados: {rotulados} | nao rotulados: {len(tifs) - rotulados}")
        print(f"   exemplos: {[p.name for p in tifs[:4]]}")
    print()