from pathlib import Path
import csv
import numpy as np
import tifffile as tif

DIR_MASCARAS = Path("data/masks")
ORCAMENTO = 150        # quantas imagens baixar
FAIXA_MIN, FAIXA_MAX = 0.02, 0.35

arquivos = sorted(DIR_MASCARAS.glob("*.tif"))
registros = []
for f in arquivos:
    m = tif.imread(f)
    mascara = m > 0
    registros.append({"nome": f.name, "fracao": float(mascara.mean())})

fracoes = np.array([r["fracao"] for r in registros])
print("n =", len(fracoes))
for p in [5, 25, 50, 75, 90, 95, 99]:
    print(f"p{p:>2}: {np.percentile(fracoes, p):.4f}")
print("abaixo de 1%:", int((fracoes < 0.01).sum()))
print("1% a 5%:", int(((fracoes >= 0.01) & (fracoes < 0.05)).sum()))
print("5% a 20%:", int(((fracoes >= 0.05) & (fracoes < 0.20)).sum()))
print("acima de 20%:", int((fracoes >= 0.20).sum()))

cand = sorted(
    [r for r in registros if FAIXA_MIN <= r["fracao"] <= FAIXA_MAX],
    key=lambda r: r["fracao"],
)
k = min(ORCAMENTO, len(cand))
idx = np.linspace(0, len(cand) - 1, num=k).round().astype(int)
sel = [cand[i] for i in sorted(set(idx))]

with open("selected.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["nome", "fracao"])
    w.writeheader()
    for r in sel:
        w.writerow({"nome": r["nome"], "fracao": round(r["fracao"], 4)})

Path("selected.txt").write_text("\n".join(r["nome"] for r in sel), encoding="utf-8")
print(f"\nselecionadas: {len(sel)} de {len(cand)} candidatas")
print("faixa coberta:", round(sel[0]["fracao"], 4), "a", round(sel[-1]["fracao"], 4))