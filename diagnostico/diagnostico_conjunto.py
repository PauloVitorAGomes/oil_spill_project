"""Diagnostico da composicao do conjunto rotulado.

Verifica se a selecao por alta fracao de oleo, descrita na secao qualitativa,
e compativel com a distribuicao observada nas 150 imagens. Nao carrega modelo.

Uso:
  python diagnostico_conjunto.py
"""
import argparse

import numpy as np
import rasterio

from data import discover_pairs
from utils.common import load_config


def fracoes(caminho_mascara, patch):
    with rasterio.open(str(caminho_mascara)) as src:
        m = src.read(1)
    lado = min(m.shape)
    off = max(0, (lado - patch) // 2)
    centro = m[off:off + patch, off:off + patch]
    return (float((m == 1).mean() * 100),
            float((centro == 1).mean() * 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    patch = int(cfg["data"]["patch_size"])
    pares = discover_pairs(cfg["paths"]["sar_root"])
    print(f"config {args.config} | pares {len(pares)} | patch central {patch}x{patch}")

    cheias, centrais = [], []
    for _, mp in pares:
        f, c = fracoes(mp, patch)
        cheias.append(f)
        centrais.append(c)

    cheias = np.array(cheias)
    centrais = np.array(centrais)

    print()
    print("CENA INTEIRA")
    print(f"  zero oleo           : {int((cheias == 0).sum())} de {len(cheias)}")
    print(f"  min / mediana / max : {cheias.min():.2f}% / "
          f"{np.median(cheias):.2f}% / {cheias.max():.2f}%")
    print(f"  quartis 25/50/75    : {np.percentile(cheias, 25):.2f}% / "
          f"{np.percentile(cheias, 50):.2f}% / {np.percentile(cheias, 75):.2f}%")
    print(f"  abaixo de 5%        : {int((cheias < 5).sum())} imagens")
    print(f"  acima de 20%        : {int((cheias > 20).sum())} imagens")

    print()
    print("RECORTE CENTRAL")
    print(f"  zero oleo           : {int((centrais == 0).sum())} de {len(centrais)}")
    print(f"  acima de 40%        : {int((centrais > 40).sum())} imagens")

    print()
    print("CONSISTENCIA COM A SELECAO DECLARADA")
    avisos = 0
    if (cheias == 0).sum() > 0:
        avisos += 1
        print(f"  ATENCAO: {int((cheias == 0).sum())} imagens sem nenhum "
              f"pixel de oleo.")
    if np.median(cheias) < 5:
        avisos += 1
        print(f"  ATENCAO: mediana de {np.median(cheias):.2f}% e baixa para um "
              f"conjunto escolhido por alta fracao.")
    if (centrais == 0).sum() > len(centrais) * 0.4:
        avisos += 1
        print(f"  ATENCAO: {int((centrais == 0).sum())} recortes centrais "
              f"vazios.")
    if avisos == 0:
        print("  Nenhuma contradicao encontrada.")

    print()
    print("10 menores fracoes de cena:")
    for i in np.argsort(cheias)[:10]:
        print(f"  img {i:03d} | cena {cheias[i]:6.2f}% | "
              f"centro {centrais[i]:6.2f}%")
    print("10 maiores fracoes de cena:")
    for i in np.argsort(-cheias)[:10]:
        print(f"  img {i:03d} | cena {cheias[i]:6.2f}% | "
              f"centro {centrais[i]:6.2f}%")


if __name__ == "__main__":
    main()
